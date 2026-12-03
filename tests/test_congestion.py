import pandas as pd
import pytest

from fpl.congestion import build, flag_congested, player_effects
from fpl.model import project


def test_build_is_noop_on_empty_external_frame(world):
    season, _, _ = world
    empty = pd.DataFrame(columns=["team", "date", "competition"])
    assert build(season, empty, season.next_gw, [season.next_gw]) is None
    assert build(season, None, season.next_gw, [season.next_gw]) is None


def test_project_default_congestion_matches_current_behavior(world):
    season, _, proj = world
    gws = list(proj.xp.columns)
    baseline = project(season, gws, congestion=None)
    explicit_none = project(season, gws)
    pd.testing.assert_frame_equal(baseline.xp, explicit_none.xp)
    # cong_mult must be the literal no-op everywhere when congestion=None
    assert (baseline.rows["cong_mult"] == 1.0).all()
    assert not baseline.rows["congested"].any()


def test_player_level_effect_with_enough_sample():
    history = pd.DataFrame([
        # player 1, team 10: nailed normally, visibly rested in congested weeks
        {"element": 1, "team": 10, "round": r, "starts": s, "minutes": 90 if s else 0}
        for r, s in [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1),
                     (9, 0), (10, 0)]
    ])
    players = pd.DataFrame({"team": {1: 10}, "status": {1: "a"}}).rename_axis("id")

    class FakeSeason:
        pass

    season = FakeSeason()
    season.history = history
    season.players = players
    congested_weeks = {(10, 9), (10, 10)}
    eff = player_effects(season, congested_weeks)
    assert eff.loc[1, "source"] == "player"
    assert eff.loc[1, "mult"] < 1.0


def test_falls_back_to_team_level_below_sample_threshold():
    # player 1 only has ONE congested week (below MIN_CONGESTED_WEEKS=2), but
    # the team overall has two congested weeks to fall back on.
    rows = []
    for r in range(1, 9):
        rows.append({"element": 1, "team": 10, "round": r, "starts": 1, "minutes": 90})
    rows.append({"element": 1, "team": 10, "round": 9, "starts": 0, "minutes": 0})
    for p in (2, 3):
        for r in range(1, 9):
            rows.append({"element": p, "team": 10, "round": r, "starts": 1, "minutes": 90})
        rows.append({"element": p, "team": 10, "round": 9, "starts": 0, "minutes": 0})
        rows.append({"element": p, "team": 10, "round": 10, "starts": 0, "minutes": 0})
    history = pd.DataFrame(rows)
    players = pd.DataFrame({"team": {1: 10, 2: 10, 3: 10}, "status": {1: "a", 2: "a", 3: "a"}}).rename_axis("id")

    class FakeSeason:
        pass

    season = FakeSeason()
    season.history = history
    season.players = players
    congested_weeks = {(10, 9), (10, 10)}
    eff = player_effects(season, congested_weeks)
    assert eff.loc[1, "source"] == "team"
    assert eff.loc[1, "mult"] < 1.0


def test_project_applies_multiplier_only_on_flagged_player_and_gw(world):
    season, _, proj = world
    gws = list(proj.xp.columns)
    some_player = proj.xp.index[0]
    team = season.players.at[some_player, "team"]
    effects = pd.DataFrame(
        {"mult": 1.0, "source": "none", "rate_congested": float("nan"), "rate_normal": float("nan")},
        index=season.players.index,
    )
    effects.loc[some_player] = [0.3, "player", 0.2, 0.9]
    congestion = {"effects": effects, "flagged": {(team, gws[0])}}

    base = project(season, gws, congestion=None)
    cong = project(season, gws, congestion=congestion)

    # the flagged player's flagged GW should drop
    assert cong.xp.at[some_player, gws[0]] < base.xp.at[some_player, gws[0]]
    # the same player's OTHER gameweeks are untouched
    for g in gws[1:]:
        assert cong.xp.at[some_player, g] == pytest.approx(base.xp.at[some_player, g])
    # every other player, every gw, is untouched
    others = base.xp.drop(index=some_player)
    pd.testing.assert_frame_equal(others, cong.xp.drop(index=some_player))
