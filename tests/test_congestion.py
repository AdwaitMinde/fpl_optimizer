import pandas as pd
import pytest

from fpl.config import CONGESTION_SHRINK_K
from fpl.congestion import LOOKAHEAD_DAYS, build, categorize, flag_congested, flag_resting, player_effects
from fpl.model import project


def _no_op_effects(season):
    return pd.DataFrame(
        {"mult": 1.0, "source": "none", "rate_category": float("nan"), "rate_none": float("nan")},
        index=season.players.index,
    )


def _effects_dict(season, **overrides):
    """{"congested": df, "resting": df, "both": df}, no-op everywhere except
    whatever rows `overrides` (e.g. both={pid: [mult, source, rate_cat, rate_none]})
    sets on top."""
    out = {"congested": _no_op_effects(season), "resting": _no_op_effects(season), "both": _no_op_effects(season)}
    for cat, rows in overrides.items():
        for pid, values in rows.items():
            out[cat].loc[pid] = values
    return out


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
    assert (baseline.rows["cong_combined_mult"] == 1.0).all()
    assert not baseline.rows["congested"].any()
    assert not baseline.rows["resting"].any()
    assert (baseline.rows["cong_category"] == "none").all()


def test_categorize_splits_weeks_into_four_buckets():
    flagged_c = {(10, 1): [], (10, 3): []}
    flagged_r = {(10, 2): [], (10, 3): []}
    out = categorize(flagged_c, flagged_r, {(10, 1), (10, 2), (10, 3), (10, 4)})
    assert out[(10, 1)] == "congested"
    assert out[(10, 2)] == "resting"
    assert out[(10, 3)] == "both"
    assert out[(10, 4)] == "none"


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
    flagged_congested = {(10, 9): [], (10, 10): []}
    eff = player_effects(season, flagged_congested, {})
    assert eff["congested"].loc[1, "source"] == "player"
    assert eff["congested"].loc[1, "mult"] < 1.0
    # untouched categories stay no-op
    assert eff["resting"].loc[1, "mult"] == 1.0
    assert eff["both"].loc[1, "mult"] == 1.0


def test_shrinkage_pulls_multiplier_toward_one_by_sample_size():
    """Pre-registered formula (not tuned after seeing results -- see
    CLAUDE.md for the GW5-13 shrunk-vs-raw comparison this was decided
    from): mult_shrunk = 1 + (mult - 1) * n / (n + K), K = CONGESTION_SHRINK_K
    fixed in config.py, n = the category's own sample size (the same count
    min_congested_weeks is compared against). Reuses the exact fixture from
    test_player_level_effect_with_enough_sample: player 1 starts every one
    of 8 "none" weeks (rate 1.0) and neither of 2 "congested" weeks (rate
    0.0), so the unshrunk multiplier clips to MULT_CLIP's floor (0.5)."""
    assert CONGESTION_SHRINK_K == 5
    history = pd.DataFrame([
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
    flagged_congested = {(10, 9): [], (10, 10): []}

    raw = player_effects(season, flagged_congested, {}, shrink_k=None)
    shrunk = player_effects(season, flagged_congested, {}, shrink_k=CONGESTION_SHRINK_K)

    raw_mult = raw["congested"].loc[1, "mult"]
    n = 2  # the 2 congested weeks this was fit from
    expected = 1 + (raw_mult - 1) * n / (n + CONGESTION_SHRINK_K)
    assert raw_mult == pytest.approx(0.5)  # clipped to MULT_CLIP's floor
    assert shrunk["congested"].loc[1, "mult"] == pytest.approx(expected)
    assert shrunk["congested"].loc[1, "mult"] == pytest.approx(1 - 1 / 7)  # 1 + (0.5-1)*2/7
    # shrunk sits strictly between the raw multiplier and the 1.0 no-op
    assert raw_mult < shrunk["congested"].loc[1, "mult"] < 1.0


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
    flagged_congested = {(10, 9): [], (10, 10): []}
    eff = player_effects(season, flagged_congested, {})
    assert eff["congested"].loc[1, "source"] == "team"
    assert eff["congested"].loc[1, "mult"] < 1.0


def test_both_category_does_not_double_count_congested_and_resting(world):
    """The regression this whole redesign is for: a player whose start rate
    drops 20% ONLY in weeks flagged by BOTH directions at once -- staying
    completely normal in congested-only, resting-only and neither-flagged
    weeks -- must be fit and applied as a single ~0.8 multiplier for a
    "both" week, not as two independently-fit ~0.89 effects (each matching
    the drop on its own, since every "both" week they ever see IS a drop)
    that model.py would previously have multiplied into ~0.8 * ~0.8 = ~0.64."""
    season, state, _ = world
    pid = state.squad[0]
    team = int(season.players.at[pid, "team"])

    rows = []
    for r in range(1, 5):          # 4 "none" weeks: nailed
        rows.append({"element": pid, "team": team, "round": r, "starts": 1, "minutes": 90})
    for r in range(5, 7):          # 2 "congested"-only weeks: still nailed
        rows.append({"element": pid, "team": team, "round": r, "starts": 1, "minutes": 90})
    for r in range(7, 9):          # 2 "resting"-only weeks: still nailed
        rows.append({"element": pid, "team": team, "round": r, "starts": 1, "minutes": 90})
    for r, s in zip(range(9, 14), [1, 1, 1, 1, 0]):   # 5 "both" weeks: 4/5 starts = 0.8
        rows.append({"element": pid, "team": team, "round": r, "starts": s, "minutes": 90 if s else 0})
    history = pd.DataFrame(rows)

    class FakeSeason:
        pass

    fake_season = FakeSeason()
    fake_season.history = history
    fake_season.players = season.players

    flagged_congested = {(team, r): [] for r in list(range(5, 7)) + list(range(9, 14))}
    flagged_resting = {(team, r): [] for r in list(range(7, 9)) + list(range(9, 14))}
    eff = player_effects(fake_season, flagged_congested, flagged_resting)

    assert eff["both"].loc[pid, "mult"] == pytest.approx(0.8, abs=0.01)
    assert eff["congested"].loc[pid, "mult"] == pytest.approx(1.0, abs=0.01)
    assert eff["resting"].loc[pid, "mult"] == pytest.approx(1.0, abs=0.01)

    # and through the full projection pipeline, applied to an upcoming
    # "both" week: ~0.8 on the applied multiplier, nowhere near 0.64
    season_rt, _, proj = world
    gws = list(proj.xp.columns)
    gw0 = gws[0]
    congestion = {
        "effects": eff,
        "flagged": {"congested": {(team, gw0): [("FA Cup", pd.Timestamp("2026-10-01", tz="UTC"))]},
                    "resting": {(team, gw0): [("Europa League", pd.Timestamp("2026-10-05", tz="UTC"))]}},
    }
    applied = project(season_rt, gws, congestion=congestion)
    row = applied.rows[(applied.rows["player"] == pid) & (applied.rows["gw"] == gw0)].iloc[0]
    assert row.cong_category == "both"
    assert row.cong_combined_mult == pytest.approx(0.8, abs=0.01)
    assert row.cong_combined_mult > 0.7   # comfortably clear of the old (buggy) ~0.64


def test_project_applies_multiplier_only_on_flagged_player_and_gw(world):
    season, _, proj = world
    gws = list(proj.xp.columns)
    some_player = proj.xp.index[0]
    team = season.players.at[some_player, "team"]
    congestion = {
        "effects": _effects_dict(season, congested={some_player: [0.3, "player", 0.2, 0.9]}),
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


def test_resting_only_category_applies(world):
    """Same mechanism as the look-back effect, mirrored for the look-ahead
    (resting ahead of an upcoming European tie) direction."""
    season, _, proj = world
    gws = list(proj.xp.columns)
    some_player = proj.xp.index[0]
    team = season.players.at[some_player, "team"]
    congestion = {
        "effects": _effects_dict(season, resting={some_player: [0.4, "player", 0.3, 0.9]}),
        "flagged": {"congested": {},
                    "resting": {(team, gws[0]): [("Europa League", pd.Timestamp("2026-10-05", tz="UTC"))]}},
    }

    base = project(season, gws, congestion=None)
    rest = project(season, gws, congestion=congestion)

    assert rest.xp.at[some_player, gws[0]] < base.xp.at[some_player, gws[0]]
    row = rest.rows[(rest.rows["player"] == some_player) & (rest.rows["gw"] == gws[0])].iloc[0]
    assert bool(row.resting) is True and bool(row.congested) is False
    assert row.cong_category == "resting"
    assert row.cong_mult == pytest.approx(0.4)
    assert row.cong_combined_mult == pytest.approx(0.4)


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


def test_build_returns_three_category_effects_and_two_flagged_directions(world):
    season, _, proj = world
    gws = list(proj.xp.columns)
    team, _, kickoff = _anchor_fixture(season)
    ext = pd.DataFrame([{"team": team, "date": kickoff + pd.Timedelta(days=2), "competition": "Europa League"}])
    result = build(season, ext, season.next_gw, gws)
    assert set(result["effects"]) == {"congested", "resting", "both"}
    assert set(result["flagged"]) == {"congested", "resting"}
