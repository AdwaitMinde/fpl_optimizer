import numpy as np
import pandas as pd

from fpl import overrides as ov_mod
from fpl.captain import GOAL_CORR_SHAPE, blank_together, captain_table, fit_goal_corr_shape, simulate
from fpl import captain as captain_mod
from fpl.model import project


def test_sim_clean_sheet_uses_eff_ga(world):
    """captain.simulate() must draw conceded goals from eff_ga (ga * def_factor),
    the same quantity model.py uses for p_cs -- not the raw fixture ga.

    `sub` below has only one side of the fixture in it, so this exercises
    simulate()'s degenerate single-row fallback path (_independent_player_points)
    rather than the correlated two-team path -- that fallback is where eff_ga
    is still used; the correlated path deliberately drops def_factor (see its
    docstring) in favour of one shared conceded-goals draw per team-fixture.

    Isolate the clean-sheet term from everything else (bonus, goals, etc.) by
    running the sim twice with the same seed and only the DEF clean_sheet
    value changed: since every other term is identical draw-for-draw, the
    difference collapses to exactly full * (conceded == 0) per draw, whose
    mean is p60 * p_cs."""
    season, _, proj = world
    gw = season.next_gw
    rows = proj.rows[(proj.rows["gw"] == gw) & (proj.rows["pos"] == 2)]
    defs = rows[(rows["def_factor"] - 1.0).abs() > 0.03]
    assert len(defs), "fixture data should produce at least one defender with a non-trivial def_factor"
    r = defs.iloc[0]
    sub = rows[rows["player"] == r.player]

    base = dict(season.scoring)
    with_cs = {**base, "clean_sheet": {1: 0, 2: 1, 3: 0, 4: 0}}
    without_cs = {**base, "clean_sheet": {1: 0, 2: 0, 3: 0, 4: 0}}
    diff = simulate(sub, with_cs, n=100_000)[r.player] - simulate(sub, without_cs, n=100_000)[r.player]
    empirical = diff.mean()
    expected = r.p60 * r.p_cs
    assert abs(empirical - expected) < 0.01

    # the bug this guards against: using raw ga instead of eff_ga would give
    # p60 * exp(-r.ga), which differs once def_factor is away from 1.
    wrong = r.p60 * np.exp(-r.ga)
    assert abs(empirical - wrong) > abs(empirical - expected)


def _two_attackers_same_fixture(rows):
    """A (player, player) pair sharing a fixture and team, both with a real
    goal threat -- so their simulated points should move together once
    goals are drawn once per team and split by share, not independently."""
    for fixture, grp in rows.groupby("fixture"):
        for _, team_grp in grp.groupby("team"):
            cand = team_grp[team_grp["e_goals"] > 0.1]
            if len(cand) >= 2:
                return int(cand.iloc[0].player), int(cand.iloc[1].player)
    return None


def test_same_team_goals_are_correlated_not_independent(world):
    season, _, proj = world
    gw = season.next_gw
    rows = proj.rows[proj.rows["gw"] == gw]
    pair = _two_attackers_same_fixture(rows)
    assert pair, "expected at least one fixture with two real goal threats on the same side"
    a, b = pair
    fixture_a = rows[rows["player"] == a]["fixture"].iloc[0]

    # simulate() only takes the correlated path when BOTH sides of the
    # fixture are present -- pass the whole fixture, not just a and b.
    sims = simulate(rows[rows["fixture"] == fixture_a], season.scoring, n=40_000)
    same_team_corr = np.corrcoef(sims[a], sims[b])[0, 1]

    # a player from a totally different fixture: independent draws (a
    # separate rng.poisson call on an unrelated fixture), so the correlation
    # should sit at ~0 (noise only, ~1/sqrt(n) by CLT)
    other_fixture = rows[(rows["fixture"] != fixture_a) & (rows["e_goals"] > 0.1)]
    assert len(other_fixture)
    fixture_c = other_fixture["fixture"].iloc[0]
    c = int(other_fixture.iloc[0].player)
    sims_c = simulate(rows[rows["fixture"].isin([fixture_a, fixture_c])], season.scoring, n=40_000)
    cross_fixture_corr = np.corrcoef(sims_c[a], sims_c[c])[0, 1]

    assert same_team_corr > 0.03
    assert abs(cross_fixture_corr) < 0.05
    assert same_team_corr > abs(cross_fixture_corr) * 3


def test_blank_together_bounded_by_the_individual_blank_rates(world):
    season, state, proj = world
    gw = season.next_gw
    candidates = set(proj.xp[gw].nlargest(10).index)
    cap_df, safe, upside, pairs = captain_table(proj, season, gw, candidates, squad=state.squad)
    assert isinstance(pairs, dict)
    if not pairs:
        return  # fine if nobody in this fixture's squad shares the captain's club this GW

    sims = simulate(proj.rows[(proj.rows["gw"] == gw) & proj.rows["player"].isin(set(state.squad) | {safe})],
                     season.scoring)
    cap_blank = (sims[safe] <= 2).mean()
    for pid, joint in pairs.items():
        mate_blank = (sims[pid] <= 2).mean()
        assert 0.0 <= joint <= min(cap_blank, mate_blank) + 1e-9


def test_blank_together_matches_direct_call(world):
    season, state, proj = world
    gw = season.next_gw
    rows = proj.rows[proj.rows["gw"] == gw]
    pair = _two_attackers_same_fixture(rows)
    assert pair
    a, b = pair
    fixture_a = rows[rows["player"] == a]["fixture"].iloc[0]
    sims = simulate(rows[rows["fixture"] == fixture_a], season.scoring, n=40_000)
    out = blank_together(sims, season, a, [a, b])
    assert out == {b: float(((sims[a] <= 2) & (sims[b] <= 2)).mean())}


def test_captain_table_passes_whole_fixtures_to_simulate(world, monkeypatch):
    """Regression test: captain_table() used to select rows by the TEAM of
    each wanted player, which only pulls in the opponent's rows too when the
    opponent *also* happens to have a wanted player -- most fixtures ended
    up with one side, silently falling back to independent draws. It must
    select by fixture instead, so every fixture handed to simulate() has
    both sides."""
    season, state, proj = world
    gw = season.next_gw
    candidates = set(proj.xp[gw].nlargest(10).index)

    captured = {}
    real_simulate = captain_mod.simulate

    def spy(rows, scoring, *a, **kw):
        captured["rows"] = rows
        return real_simulate(rows, scoring, *a, **kw)

    monkeypatch.setattr(captain_mod, "simulate", spy)
    captain_table(proj, season, gw, candidates, squad=state.squad)

    assert "rows" in captured
    sides_per_fixture = captured["rows"].groupby("fixture")["team"].nunique()
    assert len(sides_per_fixture)
    assert (sides_per_fixture == 2).all()


def test_same_team_attackers_have_positive_blank_correlation(world):
    season, _, proj = world
    gw = season.next_gw
    rows = proj.rows[proj.rows["gw"] == gw]
    pair = _two_attackers_same_fixture(rows)
    assert pair
    a, b = pair
    fixture_a = rows[rows["player"] == a]["fixture"].iloc[0]
    sims = simulate(rows[rows["fixture"] == fixture_a], season.scoring, n=60_000)

    blank_a = sims[a] <= 2
    blank_b = sims[b] <= 2
    corr = np.corrcoef(blank_a.astype(float), blank_b.astype(float))[0, 1]
    assert corr > 0.05


def _isolate_component(rows, season, key, pos_value, n=200_000):
    """Mean of just one scoring component for every player in `rows`, via
    the same with/without-seed-matched differencing trick used above: zero
    every other scoring weight, run twice with `key` on vs off, and the
    difference collapses to exactly that component's contribution per draw."""
    base = {k: ({p: 0 for p in v} if isinstance(v, dict) else 0) for k, v in season.scoring.items()}
    on = dict(base)
    on[key] = pos_value if isinstance(pos_value, dict) else pos_value
    off = dict(base)
    off[key] = {p: 0 for p in pos_value} if isinstance(pos_value, dict) else 0
    with_it = simulate(rows, on, n=n)
    without_it = simulate(rows, off, n=n)
    return {pid: (with_it[pid] - without_it[pid]).mean() for pid in with_it}


def _clean_sheet_rate(rows, season, pid, n=100_000):
    """Isolate P(conceded == 0) for one player via the with/without
    clean_sheet-value differencing trick, then divide out p60 (full/full is
    independent of conceded in the sim) to get the conceded-only rate."""
    r = rows[rows["player"] == pid].iloc[0]
    base = {k: ({p: 0 for p in v} if isinstance(v, dict) else 0) for k, v in season.scoring.items()}
    with_cs = dict(base)
    with_cs["clean_sheet"] = {p: 1 for p in base["clean_sheet"]}
    diff = (simulate(rows, with_cs, n=n)[pid] - simulate(rows, base, n=n)[pid]).mean()
    return diff / r.p60, r


def test_clean_sheet_rate_matches_p_cs_for_both_def_factor_directions(world):
    """Regression test for the correlated path dropping def_factor entirely.
    Needs one player with def_factor > 1 and one with < 1, each matched
    against their own model.p_cs (which already bakes in their def_factor
    via eff_ga)."""
    season, _, proj = world
    gw = season.next_gw
    rows = proj.rows[proj.rows["gw"] == gw]

    above = rows[rows["def_factor"] > 1.03]
    below = rows[rows["def_factor"] < 0.97]
    assert len(above) and len(below), "fixture data should produce both directions of def_factor"

    for pool in (above.iloc[[0]], below.iloc[[0]]):
        pid = int(pool.iloc[0].player)
        fixture = int(pool.iloc[0].fixture)
        fx_rows = rows[rows["fixture"] == fixture]
        rate, r = _clean_sheet_rate(fx_rows, season, pid)
        assert abs(rate - r.p_cs) < 0.01, (pid, r.def_factor, rate, r.p_cs)


def test_sim_mean_goals_and_assists_match_e_goals_e_assists(world):
    """Regression test for the p_app double-count: _team_draws() divided by
    p_app once (restoring the "given appeared" rate the outer `* a` already
    expects), so the simulated mean should land on e_goals/e_assists, not
    p_app times them."""
    season, _, proj = world
    gw = season.next_gw
    rows = proj.rows[proj.rows["gw"] == gw]
    mid_app = rows[(rows["p_app"] > 0.4) & (rows["p_app"] < 0.9) & (rows["e_goals"] > 0.05)]
    assert len(mid_app) >= 2, "need at least one mid-p_app goal threat to test against"

    fixtures = set(mid_app["fixture"])
    sub = rows[rows["fixture"].isin(fixtures)]
    pos_goals = {p: 1 for p in sub["pos"].unique()}
    goal_means = _isolate_component(sub, season, "goals", pos_goals)
    assist_means = _isolate_component(sub, season, "assist", 1)

    for r in mid_app.itertuples():
        if r.fixture not in fixtures:
            continue
        got_g, want_g = goal_means[r.player], r.e_goals
        got_a, want_a = assist_means[r.player], r.e_assists
        if want_g > 0.02:
            assert abs(got_g - want_g) / want_g < 0.03, (r.player, got_g, want_g)
        if want_a > 0.02:
            assert abs(got_a - want_a) / want_a < 0.03, (r.player, got_a, want_a)


def test_penalty_goals_feed_into_the_sim(world, tmp_path):
    """e_pen_goals (model.py's penalty-goals component, from
    overrides.penalties) wasn't read by captain.py at all -- a named taker's
    sim should include it in their goals, same as e_goals."""
    season, _, proj = world
    gw = season.next_gw
    p = season.players
    cand = proj.params[(proj.params["pos"] != 1) & (proj.params["p_start"] > 0.4) & (proj.params["p_start"] < 0.95)]
    assert len(cand)
    pid = cand.index[0]
    name = p.at[pid, "web_name"]
    team_id = int(p.at[pid, "team"])
    team_short = season.team_names[team_id]

    path = tmp_path / "overrides.yaml"
    path.write_text(f"penalties:\n  {team_short}: [{name}]\n", encoding="utf-8")
    ov = ov_mod.load(season, path)
    rows = project(season, [gw], overrides=ov).rows
    rows = rows[rows["gw"] == gw]
    r = rows[rows["player"] == pid].iloc[0]
    assert r.e_pen_goals > 0, "expected a nonzero penalty estimate for the named taker"

    fx_rows = rows[rows["fixture"] == r.fixture]
    pos_goals = {p_: 1 for p_ in fx_rows["pos"].unique()}
    got = _isolate_component(fx_rows, season, "goals", pos_goals)[pid]
    want = r.e_goals + r.e_pen_goals
    assert abs(got - want) / want < 0.03, (got, want)


def test_fit_shape_raw_variance_matches_hand_computed_overdispersion(world):
    """The superseded (but still logged, for comparison) raw-variance fit."""
    season, _, _ = world
    fx = season.fixtures
    finished = fx[fx["finished"] & fx["team_h_score"].notna() & fx["team_a_score"].notna()]
    goals = pd.concat([finished["team_h_score"], finished["team_a_score"]]).astype(float)
    mean, var = goals.mean(), goals.var()
    assert var > mean, "fake fixture data should be over-dispersed relative to a plain Poisson"
    expected = mean ** 2 / (var - mean)

    got = captain_mod.fit_shape_raw_variance(season)
    assert abs(got - expected) < 1e-6
    assert got != GOAL_CORR_SHAPE  # a real fit, not silently falling back to the hardcoded default


def test_fit_goal_corr_shape_matches_hand_computed_residual_overdispersion(world):
    """fit_goal_corr_shape() should differ from the raw-variance method (it's
    fitting a different, narrower quantity -- genuine over-dispersion net of
    each fixture's own model-predicted lam, not overall goals variance which
    also reflects between-team strength gaps) and should match an
    independently hand-computed version of its own formula."""
    season, _, proj = world
    fx = season.fixtures
    finished = fx[fx["finished"] & fx["team_h_score"].notna() & fx["team_a_score"].notna()]
    assert len(finished) >= 20

    lam, g = [], []
    for gw, grp in finished.groupby("event"):
        strength = captain_mod.team_strength(season, int(gw))
        for f in grp.itertuples():
            lam += [strength.goals(f.team_h, f.team_a, True), strength.goals(f.team_a, f.team_h, False)]
            g += [f.team_h_score, f.team_a_score]
    lam, g = np.asarray(lam, dtype=float), np.asarray(g, dtype=float)
    denom = np.sum((g - lam) ** 2 - lam)
    assert denom > 0, "fake fixture data should be residually over-dispersed"
    expected = float(np.clip(np.sum(lam ** 2) / denom, 1.5, 30.0))

    got = fit_goal_corr_shape(season)
    assert abs(got - expected) < 1e-6
    assert got != captain_mod.fit_shape_raw_variance(season)  # genuinely a different number, not a coincidence


def test_fit_goal_corr_shape_falls_back_with_too_few_matches(world):
    season, _, _ = world

    class FewFixtures:
        fixtures = season.fixtures.iloc[:5]

    assert fit_goal_corr_shape(FewFixtures(), default=4.0, min_matches=20) == 4.0
    assert captain_mod.fit_shape_raw_variance(FewFixtures(), default=4.0, min_matches=20) == 4.0


def test_fit_goal_corr_shape_uses_clip_ceiling_when_residuals_not_overdispersed(world):
    """A 2-team synthetic season where one side always wins by the same
    score: team_strength() fits that near-perfectly, so the residuals
    (g - lam) are tiny while lam itself is not, making the method-of-moments
    denominator negative -- the fallback case fit_shape_raw_variance's
    simpler (fixtures-only) fake can't exercise, since fit_goal_corr_shape
    needs a real team_strength() fit, not just goals stats.

    There ARE enough matches here (40 >= min_matches), so this must NOT
    fall back to `default` -- that's reserved for too-few-matches. With no
    evidence of over-dispersion, the right answer is the clip's upper
    bound (as close to no extra correlation as this parameterisation
    allows), which is deliberately a different number from `default`."""
    import types

    n = 40
    fixtures = pd.DataFrame({
        "id": range(1, n + 1),
        "event": [(i % 13) + 1 for i in range(n)],
        "team_h": 1, "team_a": 2,
        "team_h_score": 2.0, "team_a_score": 0.0,
        "finished": True,
    })
    synthetic = types.SimpleNamespace(fixtures=fixtures, history=pd.DataFrame())
    got = fit_goal_corr_shape(synthetic, default=4.0, min_matches=20, clip=(1.5, 30.0))
    assert got == 30.0
    assert got != 4.0


def test_captain_table_fits_and_logs_and_uses_the_shape(world, monkeypatch, capsys):
    season, state, proj = world
    gw = season.next_gw
    candidates = set(proj.xp[gw].nlargest(10).index)

    captured = {}
    real_simulate = captain_mod.simulate

    def spy(rows, scoring, *a, **kw):
        captured["goal_corr_shape"] = kw.get("goal_corr_shape")
        return real_simulate(rows, scoring, *a, **kw)

    monkeypatch.setattr(captain_mod, "simulate", spy)
    captain_table(proj, season, gw, candidates, squad=state.squad)

    expected_shape = fit_goal_corr_shape(season)
    expected_old_shape = captain_mod.fit_shape_raw_variance(season)
    expected_n = int(captain_mod._finished_mask(season).sum())
    assert captured["goal_corr_shape"] == expected_shape
    err = capsys.readouterr().err
    assert f"GOAL_CORR_SHAPE={expected_shape:.2f}" in err
    assert f"{expected_old_shape:.2f}" in err
    assert f"over {expected_n} finished fixtures" in err


def test_safe_and_upside_are_restricted_to_the_planned_xi(world):
    """Safe/upside must be players you can actually captain. `candidates`
    deliberately includes the top-10 xP overall, not just your own XI, so
    without this restriction the "safe pick" could be someone benched or
    not even in your squad."""
    season, _, proj = world
    gw = season.next_gw
    top = proj.xp[gw].nlargest(5).index.tolist()
    best_overall = top[0]
    xi = [top[1]]  # pretend only the 2nd-best overall is actually in the XI
    candidates = set(top)

    cap_df, safe, upside, _ = captain_table(proj, season, gw, candidates, xi=xi)
    assert safe == top[1]
    assert safe != best_overall

    # the excluded top-overall player stays in the displayed table, just
    # correctly flagged as not being in the XI
    assert best_overall in set(cap_df["player"])
    assert bool(cap_df.loc[cap_df["player"] == best_overall, "in_xi"].iloc[0]) is False
    assert bool(cap_df.loc[cap_df["player"] == top[1], "in_xi"].iloc[0]) is True


def test_in_xi_column_matches_the_xi_argument(world):
    season, _, proj = world
    gw = season.next_gw
    top = proj.xp[gw].nlargest(6).index.tolist()
    xi = set(top[:3])
    candidates = set(top)

    cap_df, _, _, _ = captain_table(proj, season, gw, candidates, xi=xi)
    for _, row in cap_df.iterrows():
        assert bool(row["in_xi"]) == (row["player"] in xi)


def test_falls_back_to_full_table_when_xi_has_no_overlap(world):
    """If xi is given but none of it overlaps the displayed candidates (a
    degenerate case that shouldn't happen in real use, but shouldn't crash
    or return nothing either), safe/upside fall back to the old
    highest-xP-of-everything-shown behaviour."""
    season, _, proj = world
    gw = season.next_gw
    top = proj.xp[gw].nlargest(5).index.tolist()
    candidates = set(top)

    cap_df, safe, upside, _ = captain_table(proj, season, gw, candidates, xi=[999_999_999])
    assert safe == top[0]
    assert not cap_df["in_xi"].any()


def test_xi_not_given_matches_old_behaviour(world):
    season, _, proj = world
    gw = season.next_gw
    top = proj.xp[gw].nlargest(5).index.tolist()
    candidates = set(top)

    cap_df, safe, upside, _ = captain_table(proj, season, gw, candidates)
    assert safe == top[0]
    assert not cap_df["in_xi"].any()
