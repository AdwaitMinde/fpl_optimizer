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

Two independent effects, fit and applied the same way: "congested" is the
original look-back one (a cup/Europe match shortly BEFORE a PL game -- short
turnaround, fatigue); "resting" is the look-ahead one (a cup/Europe match
shortly AFTER a PL game -- a manager easing off ahead of the bigger tie).
Both can apply to the same PL game at once (congested leaving one cup game,
resting ahead of the next); they're combined multiplicatively and clipped
once at the end, in model.py.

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
    it) -- the only difference is which gameweeks are passed in. The list
    of causing fixtures (not just a bare flag) is for report.py's
    "Rotation risk this GW" section; player_effects() below only needs the
    dict's keys, which it gets via a plain `in` check -- no shape change
    needed there."""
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


def _clean_history(season):
    """Same injury/suspension-filtered history player_params() uses, so a
    player out injured during a cup-heavy patch isn't misread as rotated."""
    h = season.history
    if not len(h):
        return h
    return _drop_absences(h, season.players["status"].to_dict())


def player_effects(season, congested_team_weeks, min_congested_weeks=MIN_CONGESTED_WEEKS,
                    clip=MULT_CLIP):
    """DataFrame indexed by player id: mult (default 1.0), source
    ('player'/'team'/'none'), rate_congested, rate_normal. `congested_team_weeks`
    is a {(team, gw): ...} dict (or any collection supporting `(team, gw) in
    ...` -- only membership is used, so flag_congested()'s and
    flag_resting()'s richer per-fixture detail doesn't need unpacking here)."""
    players = season.players
    out = pd.DataFrame(
        {"mult": 1.0, "source": "none", "rate_congested": np.nan, "rate_normal": np.nan},
        index=players.index,
    )
    if not congested_team_weeks:
        return out

    h = _clean_history(season)
    if not len(h):
        return out

    h = h.copy()
    h["started"] = (h["starts"] > 0).astype(float)
    h["congested"] = [(t, r) in congested_team_weeks for t, r in zip(h["team"], h["round"])]

    player_rates = h.groupby(["element", "congested"])["started"].agg(["mean", "count"])
    team_rates = h.groupby(["team", "congested"])["started"].agg(["mean", "count"])

    def lookup(table, key):
        cong = table.loc[(key, True)] if (key, True) in table.index else None
        norm = table.loc[(key, False)] if (key, False) in table.index else None
        return cong, norm

    rows = {}
    for pid in players.index:
        team = players.at[pid, "team"]
        p_cong, p_norm = lookup(player_rates, pid)
        if p_cong is not None and p_norm is not None and p_cong["count"] >= min_congested_weeks \
                and p_norm["mean"] > 0:
            mult = float(np.clip(p_cong["mean"] / p_norm["mean"], *clip))
            rows[pid] = (mult, "player", p_cong["mean"], p_norm["mean"])
            continue
        t_cong, t_norm = lookup(team_rates, team)
        if t_cong is not None and t_norm is not None and t_cong["count"] >= min_congested_weeks \
                and t_norm["mean"] > 0:
            mult = float(np.clip(t_cong["mean"] / t_norm["mean"], *clip))
            rows[pid] = (mult, "team", t_cong["mean"], t_norm["mean"])
        # else: leave the default 1.0 / "none" -- not enough evidence either way

    if rows:
        upd = pd.DataFrame.from_dict(rows, orient="index",
                                      columns=["mult", "source", "rate_congested", "rate_normal"])
        out.update(upd)
    return out


def build(season, ext_fixtures, upto_gw, gws):
    """Top-level entry point. Returns None (pure no-op) if there's no
    external fixture data at all; otherwise:

        {"effects": {"congested": DataFrame, "resting": DataFrame},
         "flagged": {"congested": {(team, gw): [(comp, date), ...]},
                     "resting":   {(team, gw): [(comp, date), ...]}}}

    for the requested projection gameweeks. Each direction is fit
    independently (its own historical flags -> its own player_effects()),
    the same way the original look-back-only version worked -- model.py is
    what combines the two into one multiplier."""
    if ext_fixtures is None or ext_fixtures.empty:
        return None
    historical_gws = list(range(1, upto_gw))

    hist_congested = flag_congested(season, ext_fixtures, historical_gws)
    hist_resting = flag_resting(season, ext_fixtures, historical_gws)
    effects = {
        "congested": player_effects(season, hist_congested),
        "resting": player_effects(season, hist_resting),
    }
    flagged = {
        "congested": flag_congested(season, ext_fixtures, list(gws)),
        "resting": flag_resting(season, ext_fixtures, list(gws)),
    }
    return {"effects": effects, "flagged": flagged}
