import numpy as np

from fpl.captain import simulate


def test_sim_clean_sheet_uses_eff_ga(world):
    """captain.simulate() must draw conceded goals from eff_ga (ga * def_factor),
    the same quantity model.py uses for p_cs -- not the raw fixture ga.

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
