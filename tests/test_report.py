import pandas as pd
import pytest

from fpl.report import _rotation_risk
from fpl.model import project


def _no_op_effects(season):
    return pd.DataFrame(
        {"mult": 1.0, "source": "none", "rate_congested": float("nan"), "rate_normal": float("nan")},
        index=season.players.index,
    )


def test_rotation_risk_flags_a_squad_player_below_threshold_with_cause(world):
    season, state, _ = world
    gw = season.next_gw
    pid = state.squad[0]
    team = season.players.at[pid, "team"]

    congested_effects = _no_op_effects(season)
    congested_effects.loc[pid] = [0.8, "player", 0.3, 0.9]
    congestion = {
        "effects": {"congested": congested_effects, "resting": _no_op_effects(season)},
        "flagged": {"congested": {(team, gw): [("FA Cup", pd.Timestamp("2026-10-01", tz="UTC"))]},
                    "resting": {}},
    }
    proj = project(season, [gw], congestion=congestion)

    risk = _rotation_risk(season, proj, state.squad)
    flagged_ids = {r["player"] for r in risk}
    assert pid in flagged_ids
    row = next(r for r in risk if r["player"] == pid)
    assert row["multiplier"] == pytest.approx(0.8)
    assert "FA Cup" in row["cause"]
    assert "2026-10-01" in row["cause"]


def test_rotation_risk_lists_causes_from_both_directions(world):
    season, state, _ = world
    gw = season.next_gw
    pid = state.squad[0]
    team = season.players.at[pid, "team"]

    congested_effects = _no_op_effects(season)
    congested_effects.loc[pid] = [0.85, "player", 0.3, 0.9]
    resting_effects = _no_op_effects(season)
    resting_effects.loc[pid] = [0.85, "player", 0.3, 0.9]
    congestion = {
        "effects": {"congested": congested_effects, "resting": resting_effects},
        "flagged": {"congested": {(team, gw): [("FA Cup", pd.Timestamp("2026-10-01", tz="UTC"))]},
                    "resting": {(team, gw): [("Europa League", pd.Timestamp("2026-10-05", tz="UTC"))]}},
    }
    proj = project(season, [gw], congestion=congestion)

    risk = _rotation_risk(season, proj, state.squad)
    row = next(r for r in risk if r["player"] == pid)
    assert "FA Cup" in row["cause"]
    assert "Europa League" in row["cause"]


def test_rotation_risk_empty_when_nothing_below_threshold(world):
    season, state, proj = world
    # world's own proj has congestion=None -> cong_combined_mult is 1.0
    # everywhere, nothing should ever be flagged
    assert _rotation_risk(season, proj, state.squad) == []


def test_rotation_risk_only_considers_squad_players(world):
    season, state, _ = world
    gw = season.next_gw
    non_squad = next(pid for pid in season.players.index if pid not in state.squad)
    team = season.players.at[non_squad, "team"]

    congested_effects = _no_op_effects(season)
    congested_effects.loc[non_squad] = [0.7, "player", 0.2, 0.9]
    congestion = {
        "effects": {"congested": congested_effects, "resting": _no_op_effects(season)},
        "flagged": {"congested": {(team, gw): [("FA Cup", pd.Timestamp("2026-10-01", tz="UTC"))]},
                    "resting": {}},
    }
    proj = project(season, [gw], congestion=congestion)
    risk = _rotation_risk(season, proj, state.squad)
    assert all(r["player"] != non_squad for r in risk)
