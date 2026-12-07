import pandas as pd
import pytest

from fpl.congestion import LOOKAHEAD_DAYS, build, flag_congested, flag_resting, player_effects
from fpl.model import project


def _no_op_effects(season):
    return pd.DataFrame(
        {"mult": 1.0, "source": "none", "rate_congested": float("nan"), "rate_normal": float("nan")},
        index=season.players.index,
    )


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
    congested_effects = _no_op_effects(season)
    congested_effects.loc[some_player] = [0.3, "player", 0.2, 0.9]
    congestion = {
        "effects": {"congested": congested_effects, "resting": _no_op_effects(season)},
        "flagged": {"congested": {(team, gws[0]): [("FA Cup", pd.Timestamp("2026-10-01", tz="UTC"))]},
                    "resting": {}},
    }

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


def test_resting_effect_applies_the_same_way_as_congested(world):
    """Same mechanism as the look-back effect, mirrored for the look-ahead
    (resting ahead of an upcoming European tie) direction."""
    season, _, proj = world
    gws = list(proj.xp.columns)
    some_player = proj.xp.index[0]
    team = season.players.at[some_player, "team"]
    resting_effects = _no_op_effects(season)
    resting_effects.loc[some_player] = [0.4, "player", 0.3, 0.9]
    congestion = {
        "effects": {"congested": _no_op_effects(season), "resting": resting_effects},
        "flagged": {"congested": {},
                    "resting": {(team, gws[0]): [("Europa League", pd.Timestamp("2026-10-05", tz="UTC"))]}},
    }

    base = project(season, gws, congestion=None)
    rest = project(season, gws, congestion=congestion)

    assert rest.xp.at[some_player, gws[0]] < base.xp.at[some_player, gws[0]]
    row = rest.rows[(rest.rows["player"] == some_player) & (rest.rows["gw"] == gws[0])].iloc[0]
    assert bool(row.resting) is True and bool(row.congested) is False
    assert row.rest_mult == pytest.approx(0.4)
    assert row.cong_mult == 1.0


def test_both_effects_combine_multiplicatively(world):
    season, _, proj = world
    gws = list(proj.xp.columns)
    some_player = proj.xp.index[0]
    team = season.players.at[some_player, "team"]
    congested_effects = _no_op_effects(season)
    congested_effects.loc[some_player] = [0.9, "player", 0.5, 0.6]
    resting_effects = _no_op_effects(season)
    resting_effects.loc[some_player] = [0.9, "player", 0.5, 0.6]
    congestion = {
        "effects": {"congested": congested_effects, "resting": resting_effects},
        "flagged": {"congested": {(team, gws[0]): [("FA Cup", pd.Timestamp("2026-10-01", tz="UTC"))]},
                    "resting": {(team, gws[0]): [("Europa League", pd.Timestamp("2026-10-05", tz="UTC"))]}},
    }
    cong = project(season, gws, congestion=congestion)
    row = cong.rows[(cong.rows["player"] == some_player) & (cong.rows["gw"] == gws[0])].iloc[0]
    assert row.cong_mult == pytest.approx(0.9)
    assert row.rest_mult == pytest.approx(0.9)
    assert row.cong_combined_mult == pytest.approx(0.81)  # 0.9 * 0.9, inside MULT_CLIP so unclipped


def test_combined_multiplier_is_clipped(world):
    """1.15 * 1.15 = 1.3225, above MULT_CLIP's upper bound of 1.15 -- the
    product must still get clipped even though each individual effect was
    already within range on its own."""
    season, _, proj = world
    gws = list(proj.xp.columns)
    some_player = proj.xp.index[0]
    team = season.players.at[some_player, "team"]
    congested_effects = _no_op_effects(season)
    congested_effects.loc[some_player] = [1.15, "player", 0.9, 0.5]
    resting_effects = _no_op_effects(season)
    resting_effects.loc[some_player] = [1.15, "player", 0.9, 0.5]
    congestion = {
        "effects": {"congested": congested_effects, "resting": resting_effects},
        "flagged": {"congested": {(team, gws[0]): [("FA Cup", pd.Timestamp("2026-10-01", tz="UTC"))]},
                    "resting": {(team, gws[0]): [("Europa League", pd.Timestamp("2026-10-05", tz="UTC"))]}},
    }
    cong = project(season, gws, congestion=congestion)
    row = cong.rows[(cong.rows["player"] == some_player) & (cong.rows["gw"] == gws[0])].iloc[0]
    assert 1.15 * 1.15 > 1.15
    assert row.cong_combined_mult == pytest.approx(1.15)


def _anchor_fixture(season):
    """A real PL fixture from the fake world, to build a synthetic external
    fixture a known number of days before/after."""
    fx = season.fixtures.dropna(subset=["event"])
    row = fx.iloc[0]
    return int(row["team_h"]), int(row["event"]), pd.to_datetime(row["kickoff_time"], utc=True)


def test_flag_resting_flags_a_cup_match_soon_after(world):
    season, _, _ = world
    team, gw, kickoff = _anchor_fixture(season)
    ext = pd.DataFrame([{"team": team, "date": kickoff + pd.Timedelta(days=2), "competition": "Europa League"}])
    flagged = flag_resting(season, ext, [gw])
    assert (team, gw) in flagged
    assert flagged[(team, gw)][0][0] == "Europa League"


def test_flag_resting_ignores_a_match_too_far_after(world):
    season, _, _ = world
    team, gw, kickoff = _anchor_fixture(season)
    ext = pd.DataFrame([{"team": team, "date": kickoff + pd.Timedelta(days=LOOKAHEAD_DAYS + 1),
                         "competition": "Europa League"}])
    assert flag_resting(season, ext, [gw]) == {}


def test_flag_resting_ignores_a_match_before_not_after(world):
    """A match shortly BEFORE the PL game is flag_congested()'s job, not
    flag_resting()'s."""
    season, _, _ = world
    team, gw, kickoff = _anchor_fixture(season)
    ext = pd.DataFrame([{"team": team, "date": kickoff - pd.Timedelta(days=1), "competition": "Europa League"}])
    assert flag_resting(season, ext, [gw]) == {}
    assert (team, gw) in flag_congested(season, ext, [gw])


def test_build_returns_nested_effects_and_flagged(world):
    season, _, proj = world
    gws = list(proj.xp.columns)
    team, _, kickoff = _anchor_fixture(season)
    ext = pd.DataFrame([{"team": team, "date": kickoff + pd.Timedelta(days=2), "competition": "Europa League"}])
    result = build(season, ext, season.next_gw, gws)
    assert set(result["effects"]) == {"congested", "resting"}
    assert set(result["flagged"]) == {"congested", "resting"}
