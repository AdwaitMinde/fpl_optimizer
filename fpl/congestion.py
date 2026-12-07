"""Fixture-congestion rotation risk, fit from what actually happened.

A team's midweek cup/European fixture does NOT rotate every player equally --
some managers barely touch their XI for cup games, others strip it out
wholesale, and it varies player by player even within one squad. So instead
of a flat "extra game -> discount everyone" rule, this looks at each
player's own history: did their start rate actually drop in gameweeks that
followed a congesting fixture, versus their normal weeks? With too little
history for a given player it falls back to the team-wide average, and with
no evidence at all (no external data, or a brand new team-player pairing)
it's a no-op multiplier of 1.0.

Two directions feed this: "congested" is the look-back one (a cup/Europe
match shortly BEFORE a PL game -- short turnaround, fatigue); "resting" is
the look-ahead one (a cup/Europe match shortly AFTER a PL game -- a manager
easing off ahead of the bigger tie). A week can be flagged by either, both,
or neither -- every historical week is put into exactly ONE of four
categories (none/congested/resting/both) and fit as one multiplier per
category, rather than fitting "congested vs not" and "resting vs not" as two
separate binary comparisons. Fitting them separately double-counts a week
flagged both ways: the one true drop in that week's start rate gets measured
once as "the congested effect" and again, independently, as "the resting
effect" (same weeks on both sides of the comparison), and then model.py
would have multiplied both together -- a player whose rate genuinely drops
20% only in "both" weeks would end up discounted to ~0.8 * ~0.8 = ~0.64, not
~0.8. Categorising first fixes this: a "both" week's multiplier is fit
directly against "none" weeks, once.

This must never move the model's output when there's no external fixture
data -- see model.project()'s congestion=None default.
"""
import numpy as np
import pandas as pd

from .config import MULT_CLIP
from .model import _drop_absences

CONGESTION_WINDOW_DAYS = 4   # a cup/Europe match this close before a PL game counts as congesting
LOOKAHEAD_DAYS = 3           # a cup/Europe match this close after a PL game counts as resting-for-it
MIN_CONGESTED_WEEKS = 2      # player-level sample floor before trusting a player-specific effect
CATEGORIES = ("congested", "resting", "both")


def _team_pl_kickoffs(season, gws=None):
    """One row per (team, gw, kickoff_time) from the PL fixture list."""
    fx = season.fixtures.dropna(subset=["event"]).copy()
    if gws is not None:
        fx = fx[fx["event"].isin(gws)]
    sides = pd.concat([
        fx[["event", "team_h", "kickoff_time"]].rename(columns={"team_h": "team"}),
        fx[["event", "team_a", "kickoff_time"]].rename(columns={"team_a": "team"}),
    ])
    sides["kickoff_time"] = pd.to_datetime(sides["kickoff_time"], errors="coerce", utc=True)
    sides["event"] = sides["event"].astype(int)
    return sides.rename(columns={"event": "gw"}).dropna(subset=["kickoff_time"])


def _flag_fixtures(season, ext_fixtures, gws, window_days, before):
    """{(team, gw): [(competition, date), ...]} for every external fixture
    within `window_days` BEFORE (before=True) or AFTER (before=False) that
    team's PL kickoff in `gw`, closest first. Works the same whether `gws`
    are past rounds (for fitting the effect) or future ones (for applying
    it) -- the only difference is which gameweeks are passed in."""
    if ext_fixtures.empty:
        return {}

    ext = ext_fixtures.copy()
    ext["date"] = pd.to_datetime(ext["date"], errors="coerce", utc=True)
    sides = _team_pl_kickoffs(season, gws)

    flagged = {}
    for team, grp in sides.groupby("team"):
        team_ext = ext[ext["team"] == team]
        if team_ext.empty:
            continue
        for row in grp.itertuples():
            if before:
                delta_days = (row.kickoff_time - team_ext["date"]).dt.total_seconds() / 86400
            else:
                delta_days = (team_ext["date"] - row.kickoff_time).dt.total_seconds() / 86400
            within = (delta_days > 0) & (delta_days <= window_days)
            if within.any():
                hits = team_ext.loc[within].assign(_delta=delta_days[within]).sort_values("_delta")
                flagged[(team, int(row.gw))] = list(zip(hits["competition"], hits["date"]))
    return flagged


def flag_congested(season, ext_fixtures, gws, window_days=CONGESTION_WINDOW_DAYS):
    """Look-back: a cup/Europe match shortly BEFORE a PL game (fatigue)."""
    return _flag_fixtures(season, ext_fixtures, gws, window_days, before=True)


def flag_resting(season, ext_fixtures, gws, window_days=LOOKAHEAD_DAYS):
    """Look-ahead: a cup/Europe match shortly AFTER a PL game (resting for
    it)."""
    return _flag_fixtures(season, ext_fixtures, gws, window_days, before=False)


def categorize(flagged_congested, flagged_resting, team_weeks):
    """{(team, gw): category} for every (team, gw) in `team_weeks`, where
    category is "none", "congested", "resting" or "both" depending on which
    of the two flagged dicts (team, gw) appears in. Shared by the historical
    fit (team_weeks = every team/round in history) and the live application
    (team_weeks = the upcoming fixture rows)."""
    out = {}
    for tw in team_weeks:
        c = tw in flagged_congested
        r = tw in flagged_resting
        out[tw] = "both" if (c and r) else "congested" if c else "resting" if r else "none"
    return out


def _clean_history(season):
    """Same injury/suspension-filtered history player_params() uses, so a
    player out injured during a cup-heavy patch isn't misread as rotated."""
    h = season.history
    if not len(h):
        return h
    return _drop_absences(h, season.players["status"].to_dict())


def player_effects(season, flagged_congested, flagged_resting, min_congested_weeks=MIN_CONGESTED_WEEKS,
                    clip=MULT_CLIP, shrink_k=None):
    """{"congested"/"resting"/"both": DataFrame indexed by player id with
    mult (default 1.0), source ('player'/'team'/'none'), rate_category,
    rate_none}. Every historical (team, round) is put into exactly one of
    four categories (none/congested/resting/both -- see categorize()) and
    each non-"none" category's multiplier is fit directly against "none"
    weeks, once -- not as two separate binary splits that would double-
    count a "both" week (see this module's docstring).

    shrink_k, if given, pulls the clipped multiplier toward 1.0 by how many
    category weeks it was actually fit from: mult_shrunk = 1 + (mult - 1) *
    n / (n + shrink_k) -- a sample as thin as the min_congested_weeks floor
    still gets a fairly timid multiplier instead of the full ratio. None
    (default) applies no shrinkage, the original behaviour.

    TODO: shrink_k=CONGESTION_SHRINK_K (5) was pre-registered and backtested
    on GW5-13 against both the unshrunk fit and no congestion at all.
    Shrinking narrowed the damage a lot (overall MAE delta vs no-congestion
    shrank from +0.0025 to +0.0009; the European-flagged subset's from
    +0.0107 to +0.0028) but didn't close it -- shrunk still scored worse
    than no-congestion on both. Not wired into `--congestion`'s default as a
    result (still the unshrunk fit, per player_effects()'s own shrink_k=None
    default). Re-run this comparison after GW25, once there's roughly twice
    the per-team/per-player sample this was fit on -- see CLAUDE.md."""
    players = season.players

    def empty():
        return pd.DataFrame(
            {"mult": 1.0, "source": "none", "rate_category": np.nan, "rate_none": np.nan},
            index=players.index,
        )

    out = {cat: empty() for cat in CATEGORIES}
    if not flagged_congested and not flagged_resting:
        return out

    h = _clean_history(season)
    if not len(h):
        return out

    h = h.copy()
    h["started"] = (h["starts"] > 0).astype(float)
    team_weeks = set(zip(h["team"], h["round"]))
    cat_by_week = categorize(flagged_congested, flagged_resting, team_weeks)
    h["category"] = [cat_by_week[(t, r)] for t, r in zip(h["team"], h["round"])]

    player_rates = h.groupby(["element", "category"])["started"].agg(["mean", "count"])
    team_rates = h.groupby(["team", "category"])["started"].agg(["mean", "count"])

    def lookup(table, key, cat):
        return table.loc[(key, cat)] if (key, cat) in table.index else None

    def shrink(mult, n):
        if shrink_k is None:
            return mult
        return 1 + (mult - 1) * n / (n + shrink_k)

    for cat in CATEGORIES:
        rows = {}
        for pid in players.index:
            team = players.at[pid, "team"]
            p_cat, p_none = lookup(player_rates, pid, cat), lookup(player_rates, pid, "none")
            if p_cat is not None and p_none is not None and p_cat["count"] >= min_congested_weeks \
                    and p_none["mean"] > 0:
                mult = float(np.clip(p_cat["mean"] / p_none["mean"], *clip))
                mult = shrink(mult, p_cat["count"])
                rows[pid] = (mult, "player", p_cat["mean"], p_none["mean"])
                continue
            t_cat, t_none = lookup(team_rates, team, cat), lookup(team_rates, team, "none")
            if t_cat is not None and t_none is not None and t_cat["count"] >= min_congested_weeks \
                    and t_none["mean"] > 0:
                mult = float(np.clip(t_cat["mean"] / t_none["mean"], *clip))
                mult = shrink(mult, t_cat["count"])
                rows[pid] = (mult, "team", t_cat["mean"], t_none["mean"])
            # else: leave the default 1.0 / "none" -- not enough evidence either way
        if rows:
            upd = pd.DataFrame.from_dict(rows, orient="index",
                                          columns=["mult", "source", "rate_category", "rate_none"])
            out[cat].update(upd)
    return out


def build(season, ext_fixtures, upto_gw, gws, shrink_k=None):
    """Top-level entry point. Returns None (pure no-op) if there's no
    external fixture data at all; otherwise:

        {"effects": {"congested": DataFrame, "resting": DataFrame, "both": DataFrame},
         "flagged": {"congested": {(team, gw): [(comp, date), ...]},
                     "resting":   {(team, gw): [(comp, date), ...]}}}

    for the requested projection gameweeks. `effects` is fit once, over
    week categories (see player_effects()); `flagged` keeps both raw
    look-back/look-ahead dicts (not pre-categorized) so model.py can both
    resolve each upcoming row's category AND still cite the specific
    causing fixture(s) from either direction for the report. shrink_k is
    passed straight through to player_effects() -- see CONGESTION_SHRINK_K
    in config.py."""
    if ext_fixtures is None or ext_fixtures.empty:
        return None
    historical_gws = list(range(1, upto_gw))

    hist_congested = flag_congested(season, ext_fixtures, historical_gws)
    hist_resting = flag_resting(season, ext_fixtures, historical_gws)
    effects = player_effects(season, hist_congested, hist_resting, shrink_k=shrink_k)
    flagged = {
        "congested": flag_congested(season, ext_fixtures, list(gws)),
        "resting": flag_resting(season, ext_fixtures, list(gws)),
    }
    return {"effects": effects, "flagged": flagged}
