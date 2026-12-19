"""Expected points.

Two parts:
  * team strength: attack/defence multipliers fitted on team xG (blended with
    real goals), recency weighted, shrunk towards average
  * player model: start/sub probabilities, minutes, and per-90 rates for each
    scoring event, shrunk towards the positional average

xP for a fixture = scoring rules applied to those rates, scaled by the
fixture's expected goals for/against and by availability.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    PEN_CONVERSION, PEN_HISTORY_DISCOUNT, PENS_PER_MATCH, SUSPENSION_RISK_CUT, YELLOW_BAN_THRESHOLDS,
)

PLAYER_HALF_LIFE = 4.0   # gameweeks (tuned on 2026/27 GW6-13)
TUNING_WINDOW = (6, 13)  # GW range PLAYER_HALF_LIFE above was tuned on -- backtest.py warns if asked
                          # to score any of these GWs, since that would be partly in-sample
TEAM_HALF_LIFE = 10.0
FINISHING_WEIGHT = 0.2   # share of real goals/assists blended into xG/xA
TEAM_FINISHING_WEIGHT = 0.3  # share of real goals blended into team xG (tuned separately, see model.py backtest notes)
RATE_PRIOR = 8.0         # matches of positional average mixed into each per-90 rate
BONUS_PRIOR = 8.0
START_PRIOR = 0.5        # games of evidence before trusting start/sub rate over the prior
DEF_FACTOR_CLIP = (0.8, 1.25)  # how far a player's own xGC record can nudge the team's clean-sheet math


@dataclass
class TeamStrength:
    mu: float
    home: float
    att: dict
    dfn: dict

    def goals(self, team, opp, is_home):
        venue = self.home if is_home else 1 / self.home
        return self.mu * self.att.get(team, 1.0) * self.dfn.get(opp, 1.0) * venue


def team_strength(season, upto_gw, half_life=None, prior_games=3.0, finishing_weight=None):
    half_life = half_life or TEAM_HALF_LIFE
    finishing_weight = TEAM_FINISHING_WEIGHT if finishing_weight is None else finishing_weight
    fx = season.fixtures
    played = fx[fx["finished"] & (fx["event"] < upto_gw)]
    teams = sorted(set(fx["team_h"]) | set(fx["team_a"]))

    h = season.history
    if len(h):
        team_xg = h[h["round"] < upto_gw].groupby(["fixture", "team"])["expected_goals"].sum()
    else:
        team_xg = pd.Series(dtype=float)

    rows = []
    for f in played.itertuples():
        w = 0.5 ** ((upto_gw - 1 - f.event) / half_life)
        for att, dfn, goals, home in ((f.team_h, f.team_a, f.team_h_score, 1), (f.team_a, f.team_h, f.team_a_score, 0)):
            xg = team_xg.get((f.id, att), np.nan)
            g = goals if np.isnan(xg) else (1 - finishing_weight) * xg + finishing_weight * goals
            rows.append((att, dfn, float(g), w, home))

    if not rows:
        return TeamStrength(1.35, 1.1, {t: 1.0 for t in teams}, {t: 1.0 for t in teams})

    d = pd.DataFrame(rows, columns=["att", "dfn", "g", "w", "home"])
    mu = np.average(d["g"], weights=d["w"])
    hg = np.average(d.loc[d.home == 1, "g"], weights=d.loc[d.home == 1, "w"])
    ag = np.average(d.loc[d.home == 0, "g"], weights=d.loc[d.home == 0, "w"])
    home = float(np.clip(np.sqrt(hg / ag), 1.0, 1.25)) if ag > 0 else 1.1

    att = pd.Series(1.0, index=teams)
    dfn = pd.Series(1.0, index=teams)
    venue = np.where(d["home"] == 1, home, 1 / home)
    wg = d["w"] * d["g"]
    for _ in range(25):
        base = d["w"] * mu * venue
        num = wg.groupby(d["att"]).sum().reindex(teams, fill_value=0) + prior_games * mu
        den = (base * d["dfn"].map(dfn)).groupby(d["att"]).sum().reindex(teams, fill_value=0) + prior_games * mu
        att = num / den
        att /= att.mean()

        num = wg.groupby(d["dfn"]).sum().reindex(teams, fill_value=0) + prior_games * mu
        den = (base * d["att"].map(att)).groupby(d["dfn"]).sum().reindex(teams, fill_value=0) + prior_games * mu
        dfn = num / den
        dfn /= dfn.mean()

    return TeamStrength(float(mu), home, att.to_dict(), dfn.to_dict())


def _drop_absences(h, status):
    """A starter who suddenly plays zero minutes for a run of games was almost
    always injured or banned, not dropped, so those games shouldn't drag down
    his start probability. Only runs that sit between two starts count (or a
    run still going for a player flagged unavailable right now). Squad players
    who just don't get on the pitch keep their zeros."""
    h = h.sort_values(["element", "round"]).copy()
    zero = h["minutes"] == 0
    el = h["element"]
    run_id = (zero != zero.groupby(el).shift()).cumsum()
    first = h.groupby(run_id).cumcount() == 0
    started = h["starts"] > 0

    prev_started = started.groupby(el).shift(1)
    before = prev_started.where(first).groupby(run_id).transform("first").eq(True)
    next_started = started.groupby(el).shift(-1)
    last_in_run = h.groupby(run_id).cumcount(ascending=False) == 0
    after = next_started.where(last_in_run).groupby(run_id).transform("last")
    is_last_run = run_id == run_id.groupby(el).transform("max")
    flagged = el.map(status).isin(["i", "s", "d"])

    absent = zero & before & (after.eq(True) | (is_last_run & flagged))
    return h[~absent]


def _trust(evidence, prior_weight, size_prior_by_evidence=False):
    """Evidence-sized shrinkage trust: evidence / (evidence + prior_weight).
    With size_prior_by_evidence, the prior weight itself shrinks as evidence
    accumulates (prior_weight / (1 + evidence / prior_weight), vanishing
    toward 0 as evidence grows) instead of staying a flat pseudo-count --
    a flat prior_weight never actually vanishes: trust still leaves a
    persistent prior_weight / (evidence + prior_weight) pull toward the
    prior even for a full-season sample (e.g. RATE_PRIOR=8 against a
    38-game season still leaves ~17% pulling a nailed player toward the
    positional average forever), which drags a genuine statistical outlier
    (a Haaland, not an average forward) toward the mean no matter how much
    evidence piles up. Off by default -- see backtest notes in CLAUDE.md
    for whether this was adopted."""
    if size_prior_by_evidence:
        prior_weight = prior_weight / (1 + evidence / prior_weight)
    return evidence / (evidence + prior_weight)


def player_params(season, upto_gw, half_life=None, minutes_sized_prior=False):
    half_life = half_life or PLAYER_HALF_LIFE
    players = season.players
    h = season.history
    h = h[h["round"] < upto_gw].copy() if len(h) else h

    out = pd.DataFrame(index=players.index)
    out["pos"] = players["element_type"]

    defaults = {
        "p_start": 0.25, "p_sub": 0.10, "mins_start": 82.0, "mins_sub": 20.0,
        "p60_start": 0.88, "xg90": 0.0, "xa90": 0.0, "bonus90": 0.0,
        "saves90": 0.0, "yc90": 0.1, "rc90": 0.0, "p_dc": 0.0, "games": 0.0,
        "def_factor": 1.0,
    }
    if not len(h):
        for k, v in defaults.items():
            out[k] = v
        return out

    h = _drop_absences(h, players["status"].to_dict())
    h["w"] = 0.5 ** ((upto_gw - 1 - h["round"]) / half_life)
    h["pos"] = h["element"].map(players["element_type"])
    h["started"] = (h["starts"] > 0).astype(float)
    h["subbed_on"] = ((h["starts"] == 0) & (h["minutes"] > 0)).astype(float)
    h["full"] = (h["minutes"] >= 60).astype(float)
    h["m90"] = h["minutes"] / 90
    fw = FINISHING_WEIGHT
    h["xg"] = (1 - fw) * h["expected_goals"] + fw * h["goals_scored"]
    h["xa"] = (1 - fw) * h["expected_assists"] + fw * h["assists"]
    thr = h["pos"].map(season.scoring["dc_threshold"])
    h["dc_hit"] = ((h["defensive_contribution"].fillna(0) >= thr) & (h["full"] == 1)).astype(float)

    def wsum(col, mask=None):
        v = h["w"] * h[col] if mask is None else h["w"] * h[col] * mask
        return v.groupby(h["element"]).sum().reindex(out.index, fill_value=0.0)

    W = h["w"].groupby(h["element"]).sum().reindex(out.index, fill_value=0.0)
    out["games"] = h.groupby("element").size().reindex(out.index, fill_value=0)

    # The recency-weighted rate (how often they started, weighted toward
    # recent games) is blended with the prior using *unweighted* games played
    # as the evidence size -- same split as the per-90 rates below. Sizing
    # the shrinkage on W (the weighted sum) instead would cap it: W approaches
    # a fixed ceiling (~1/(1-0.5**(1/half_life))) no matter how long a player
    # has been ever-present, so a nailed starter could never clear ~94%.
    recent_start = (wsum("started") / W.replace(0, np.nan)).fillna(defaults["p_start"])
    recent_sub = (wsum("subbed_on") / W.replace(0, np.nan)).fillna(defaults["p_sub"])
    trust = out["games"] / (out["games"] + START_PRIOR)
    out["p_start"] = trust * recent_start + (1 - trust) * defaults["p_start"]
    out["p_sub"] = trust * recent_sub + (1 - trust) * defaults["p_sub"]

    ws = wsum("started")
    out["mins_start"] = np.where(ws > 0, wsum("minutes", h["started"]) / ws.replace(0, 1), defaults["mins_start"])
    out["p60_start"] = (wsum("full", h["started"]) + 1 * defaults["p60_start"]) / (ws + 1)
    wsub = wsum("subbed_on")
    out["mins_sub"] = np.where(wsub > 0, wsum("minutes", h["subbed_on"]) / wsub.replace(0, 1), defaults["mins_sub"])
    out["mins_sub"] = out["mins_sub"].clip(5, 45)

    # Per-90 rates: the recency-weighted rate says where a player is now, the
    # unweighted minutes say how much evidence there is. Shrinkage towards the
    # positional mean is sized on the evidence, otherwise a nailed starter with
    # 1,000+ minutes gets pulled halfway to average just because old games are
    # down-weighted.
    played = h[h["minutes"] > 0]
    wm90 = wsum("m90")
    m90 = h["m90"].groupby(h["element"]).sum().reindex(out.index, fill_value=0.0)
    for col, name in [("xg", "xg90"), ("xa", "xa90"), ("bonus", "bonus90"),
                      ("saves", "saves90"), ("yellow_cards", "yc90"), ("red_cards", "rc90")]:
        pos_rate = (played.groupby("pos")[col].sum() / played.groupby("pos")["m90"].sum()).fillna(0)
        prior = out["pos"].map(pos_rate).fillna(0)
        recent = (wsum(col) / wm90.replace(0, np.nan)).fillna(prior)
        n = BONUS_PRIOR if col == "bonus" else RATE_PRIOR
        trust = _trust(m90, n, minutes_sized_prior)
        out[name] = trust * recent + (1 - trust) * prior

    # Personal defensive factor: nudges the clean-sheet/conceded-goals math
    # by comparing each player's own recency-weighted xGC/90 (expected
    # goals conceded by their team while they were on the pitch) against
    # their team's overall recency-weighted average. team_strength()'s
    # fixture rating stays the primary signal -- this only refines it per
    # player, e.g. for a defender whose own appearances have run leakier or
    # tighter than the team average predicts. Same evidence-sized
    # shrinkage as the per-90 rates above, clipped so a thin sample can't
    # swing it far.
    wm90_h = h["w"] * h["m90"]
    team_xgc90 = ((h["w"] * h["expected_goals_conceded"]).groupby(h["team"]).sum()
                  / wm90_h.groupby(h["team"]).sum().replace(0, np.nan))
    prior_rate = players["team"].map(team_xgc90)
    player_xgc90 = wsum("expected_goals_conceded") / wm90.replace(0, np.nan)
    trust = _trust(m90, RATE_PRIOR, minutes_sized_prior)
    blended_rate = trust * player_xgc90.fillna(prior_rate) + (1 - trust) * prior_rate
    out["def_factor"] = (blended_rate / prior_rate.replace(0, np.nan)).fillna(1.0).clip(*DEF_FACTOR_CLIP)

    full = h[h["full"] == 1]
    pos_dc = full.groupby("pos")["dc_hit"].mean().fillna(0) if season.has_dc_data else pd.Series(dtype=float)
    prior = out["pos"].map(pos_dc).fillna(0)
    out["p_dc"] = (wsum("dc_hit") + 3 * prior) / (wsum("full") + 3)
    out.loc[out["pos"] == 1, "p_dc"] = 0.0
    return out


def yellow_card_risk(season, thresholds=None):
    """Players currently one booking away from an automatic ban, as of the
    gameweek about to be projected (season.next_gw). Returns {player id:
    (cumulative yellows so far, threshold that applies)} -- empty once the
    cumulative-yellows cut-offs in YELLOW_BAN_THRESHOLDS run out (no window
    covers season.next_gw), or if there's no history yet."""
    thresholds = thresholds or YELLOW_BAN_THRESHOLDS
    h = season.history
    if not len(h):
        return {}
    threshold = next((t for cutoff, t in sorted(thresholds) if season.next_gw <= cutoff), None)
    if threshold is None:
        return {}
    cum = h[h["round"] <= season.current_gw].groupby("element")["yellow_cards"].sum()
    at_risk = cum[cum >= threshold - 1]
    return {int(pid): (int(n), threshold) for pid, n in at_risk.items()}


def availability(status, chance, k):
    """Chance a player is available k gameweeks after the next deadline (k=0 is next GW)."""
    if status == "a":
        return 1.0
    if status in ("u", "n"):
        return 0.0
    if status == "s":
        return 0.0 if k == 0 else 1.0
    c = (chance / 100.0) if chance == chance else (0.75 if status == "d" else 0.0)
    step = 0.5 if status == "d" else 0.25
    return min(1.0, c + (1 - c) * min(1.0, k * step))


def _expected_floor(lam, n):
    # E[floor(X/n)] for X ~ Poisson(lam), close enough for n = 2 or 3
    if n == 2:
        return lam / 2 - 0.25 + np.exp(-2 * lam) / 4
    return np.maximum(0.0, lam / n - (n - 1) / (2 * n) * (1 - np.exp(-lam)))


def _taker_shares(on_pitch_frac, order):
    """order: taker ids, first choice first. on_pitch_frac: {id: fraction of
    the match they're expected to be on the pitch} (minutes/90 is the proxy
    used everywhere this is called). Returns {id: share of the match's
    single penalty-taking responsibility}, summing to <=1: the first taker
    gets their own on-pitch fraction, whatever's left (them being off the
    pitch, or not yet on) cascades to the next taker, and so on."""
    shares = {}
    remaining = 1.0
    for pid in order:
        frac = min(1.0, max(0.0, on_pitch_frac.get(pid, 0.0)))
        shares[pid] = remaining * frac
        remaining *= (1 - frac)
    return shares


@dataclass
class Projection:
    xp: pd.DataFrame          # index player, columns gw
    rows: pd.DataFrame        # one row per player-fixture with components
    strength: TeamStrength
    params: pd.DataFrame
    congestion: dict = None   # raw congestion.build() output, for report.py's rotation-risk section


def project(season, gws, upto_gw=None, use_status=True, congestion=None, overrides=None, suspension_risk=False,
            half_life=None, finishing_weight=None, minutes_sized_prior=False):
    gws = list(gws)
    upto_gw = upto_gw or gws[0]
    strength = team_strength(season, upto_gw, finishing_weight=finishing_weight)
    params = player_params(season, upto_gw, half_life=half_life, minutes_sized_prior=minutes_sized_prior)
    sc = season.scoring
    players = season.players

    if overrides is not None:
        for pid, p_start in overrides.start_prob.items():
            if pid in params.index:
                params.at[pid, "p_start"] = p_start

        if overrides.penalties:
            # Historical xg90 already has whatever penalties a player has
            # scored baked in, with no way to split them back out (the FPL
            # API has no penalties-scored field -- see PENS_PER_MATCH's
            # comment in config.py). Back out an estimate of that here so
            # the explicit per-fixture penalty component added below isn't
            # double-counted on top of it.
            #
            # Only the first-choice taker gets this: backups cascade some
            # forward xP (model's own project, not history) but aren't
            # assumed to have a real penalty-scoring history to correct for.
            #
            # `since` (overrides.pen_since, optional) limits the correction
            # to the portion of their history where they were actually the
            # established taker, sized by weighted evidence (the same
            # half-life player_params() already uses) rather than a flat
            # whole-season assumption -- a taker named with `since` close to
            # upto_gw has very little real overlap to back out, so this
            # naturally shrinks toward ~0 for a brand-new taker without
            # needing a separate "new vs established" signal.
            #
            # The result (est_per_match) is a goals-per-MATCH-PLAYED figure;
            # xg90 is goals-per-90-MINUTES-PLAYED, so it's divided by the
            # player's own on-pitch fraction before subtracting -- without
            # that conversion the two quantities are in different units.
            season_frac = ((params["p_start"] * params["mins_start"] + params["p_sub"] * params["mins_sub"]) / 90)
            h = season.history
            for order in overrides.penalties.values():
                order = [p for p in order if p in params.index]
                if not order:
                    continue
                pid = order[0]
                on_pitch = season_frac.get(pid, 0.0)
                if on_pitch <= 0:
                    continue

                since = overrides.pen_since.get(pid)
                if since is None:
                    frac = 1.0
                elif len(h):
                    h_p = h[(h["element"] == pid) & (h["round"] < upto_gw)]
                    w = 0.5 ** ((upto_gw - 1 - h_p["round"]) / PLAYER_HALF_LIFE)
                    w_total = w.sum()
                    frac = (w[h_p["round"] >= since].sum() / w_total) if w_total > 0 else 0.0
                else:
                    frac = 0.0
                if frac <= 0:
                    continue

                est_per_match = PEN_HISTORY_DISCOUNT * frac * PENS_PER_MATCH * PEN_CONVERSION
                est_per90 = est_per_match / on_pitch
                params.at[pid, "xg90"] = max(0.0, params.at[pid, "xg90"] - est_per90)

    fx = season.fixtures[season.fixtures["event"].isin(gws)]
    sides = pd.concat([
        pd.DataFrame({"fixture": fx["id"], "gw": fx["event"], "team": fx["team_h"], "opp": fx["team_a"], "home": True}),
        pd.DataFrame({"fixture": fx["id"], "gw": fx["event"], "team": fx["team_a"], "opp": fx["team_h"], "home": False}),
    ])
    r = players[["id", "team", "element_type", "status", "chance_of_playing_next_round"]].merge(sides, on="team")
    r = r.rename(columns={"id": "player", "element_type": "pos"})
    r = r.join(params.drop(columns="pos"), on="player")

    first = gws[0]
    if use_status:
        r["avail"] = [availability(s, c, g - first) for s, c, g in
                      zip(r["status"], r["chance_of_playing_next_round"], r["gw"])]
    else:
        r["avail"] = 1.0

    if suspension_risk:
        # The GW right after the one a likely booking would happen in --
        # not next_gw itself, they're still expected to play that one.
        risk_gw = first + 1
        for pid in yellow_card_risk(season):
            mask = (r["player"] == pid) & (r["gw"] == risk_gw)
            r.loc[mask, "avail"] *= SUSPENSION_RISK_CUT

    if overrides is not None:
        for pid, per_gw in overrides.availability.items():
            for g, chance in per_gw.items():
                gw = first if g == "next" else g
                mask = (r["player"] == pid) & (r["gw"] == gw)
                r.loc[mask, "avail"] = min(1.0, max(0.0, chance / 100.0))

    r["gf"] = [strength.goals(t, o, hm) for t, o, hm in zip(r["team"], r["opp"], r["home"])]
    r["ga"] = [strength.goals(o, t, not hm) for t, o, hm in zip(r["team"], r["opp"], r["home"])]
    r["att_mult"] = r["gf"] / (strength.mu * r["team"].map(strength.att))
    r["opp_mult"] = r["ga"] / (strength.mu * r["team"].map(strength.dfn))

    # Fixture congestion/resting: every row's week falls into exactly one
    # category -- none / congested (look-back: a cup/Europe match shortly
    # BEFORE this PL game) / resting (look-ahead: one shortly AFTER it) /
    # both -- fit as ONE multiplier per category (congestion.player_effects())
    # rather than two independent before/after effects multiplied together,
    # which double-counts a "both" week. See congestion.py's module
    # docstring. cong_combined_mult is kept as the applied-multiplier name
    # report.py already reads; it's just cong_mult now, not a product.
    r["congested"] = False
    r["resting"] = False
    r["cong_category"] = "none"
    r["cong_mult"] = 1.0
    r["cong_source"] = "none"
    r["cong_rate_congested"] = np.nan
    r["cong_rate_normal"] = np.nan
    if congestion is not None:
        flagged = congestion["flagged"]
        eff = congestion["effects"]
        is_c = pd.Series([(t, g) in flagged["congested"] for t, g in zip(r["team"], r["gw"])], index=r.index)
        is_r = pd.Series([(t, g) in flagged["resting"] for t, g in zip(r["team"], r["gw"])], index=r.index)
        r["congested"] = is_c
        r["resting"] = is_r
        category = pd.Series("none", index=r.index)
        category[is_c & ~is_r] = "congested"
        category[~is_c & is_r] = "resting"
        category[is_c & is_r] = "both"
        r["cong_category"] = category
        for cat in ("congested", "resting", "both"):
            mask = category == cat
            if mask.any():
                cat_eff = eff[cat]
                r.loc[mask, "cong_mult"] = r.loc[mask, "player"].map(cat_eff["mult"]).fillna(1.0)
                r.loc[mask, "cong_source"] = r.loc[mask, "player"].map(cat_eff["source"]).fillna("none")
                r.loc[mask, "cong_rate_congested"] = r.loc[mask, "player"].map(cat_eff["rate_category"])
                r.loc[mask, "cong_rate_normal"] = r.loc[mask, "player"].map(cat_eff["rate_none"])

    r["cong_combined_mult"] = r["cong_mult"]

    ps = r["p_start"] * r["avail"] * r["cong_combined_mult"]
    pb = r["p_sub"] * r["avail"]
    r["p_app"] = (ps + pb).clip(upper=1.0)
    r["p60"] = ps * r["p60_start"]
    r["e_min"] = ps * r["mins_start"] + pb * r["mins_sub"]
    m = r["e_min"] / 90

    r["e_goals"] = r["xg90"] * r["att_mult"] * m
    r["e_pen_goals"] = 0.0
    if overrides is not None and overrides.penalties:
        for order in overrides.penalties.values():
            order = [p for p in order if p in params.index]
            rows = r[r["player"].isin(order)]
            if not len(rows):
                continue
            for (fixture, gw_), grp in rows.groupby(["fixture", "gw"]):
                on_pitch = (grp.set_index("player")["e_min"] / 90).to_dict()
                for pid, share in _taker_shares(on_pitch, order).items():
                    if share <= 0:
                        continue
                    idx = grp.index[grp["player"] == pid]
                    team_pens = PENS_PER_MATCH * r.loc[idx, "att_mult"]
                    r.loc[idx, "e_pen_goals"] = team_pens * PEN_CONVERSION * share
    r["e_assists"] = r["xa90"] * r["att_mult"] * m
    r["eff_ga"] = r["ga"] * r["def_factor"]
    r["p_cs"] = np.exp(-r["eff_ga"])
    r["e_saves"] = r["saves90"] * r["opp_mult"] * m
    r["e_bonus"] = r["bonus90"] * (0.6 + 0.4 * r["att_mult"]) * m
    pos = r["pos"]

    pts = (
        sc["short_play"] * r["p_app"]
        + (sc["long_play"] - sc["short_play"]) * r["p60"]
        + pos.map(sc["goals"]) * (r["e_goals"] + r["e_pen_goals"])
        + sc["assist"] * r["e_assists"]
        + pos.map(sc["clean_sheet"]) * r["p60"] * r["p_cs"]
        + pos.map(sc["conceded_per_2"]) * _expected_floor(r["eff_ga"], 2) * m
        + np.where(pos == 1, sc["saves_per_3"] * _expected_floor(r["e_saves"] / m.replace(0, 1), 3) * m, 0.0)
        + r["e_bonus"]
        + pos.map(sc["dc_points"]) * r["p60"] * r["p_dc"] * (0.85 + 0.15 * r["opp_mult"])
        + sc["yellow"] * r["yc90"] * m
        + sc["red"] * r["rc90"] * m
    )
    r["xp"] = pts.clip(lower=0)

    xp = r.pivot_table(index="player", columns="gw", values="xp", aggfunc="sum")
    xp = xp.reindex(index=players.index, columns=gws).fillna(0.0)
    return Projection(xp=xp, rows=r, strength=strength, params=params, congestion=congestion)
