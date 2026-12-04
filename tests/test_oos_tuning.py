from fpl import backtest
from fpl.model import PLAYER_HALF_LIFE, TEAM_FINISHING_WEIGHT, project


def test_run_accepts_half_life_and_finishing_weight(world):
    """Regression test: project() needs to actually thread these through to
    team_strength()/player_params(), not silently ignore them."""
    season, _, _ = world
    gw = season.next_gw
    default = project(season, [gw]).xp[gw]
    retuned = project(season, [gw], half_life=8.0, finishing_weight=0.5).xp[gw]
    assert not default.equals(retuned)

    # and explicitly passing the module's own defaults is a no-op
    same = project(season, [gw], half_life=PLAYER_HALF_LIFE, finishing_weight=TEAM_FINISHING_WEIGHT).xp[gw]
    assert default.equals(same)


def test_run_warn_flag_suppresses_the_tuning_overlap_warning(world, capsys):
    season, _, _ = world
    backtest.run(season, 6, 8, warn=False)
    assert capsys.readouterr().err == ""
    backtest.run(season, 6, 8, warn=True)
    assert "overlaps" in capsys.readouterr().err


def test_tune_picks_the_best_mae_in_the_grid(world):
    season, _, _ = world
    result = backtest.tune_out_of_sample(
        season, tune_start=6, tune_end=7, score_start=8, score_end=9,
        half_life_grid=(2.0, 6.0), finishing_weight_grid=(0.1, 0.4),
    )
    grid = result["grid"]
    assert len(grid) == 4
    best_row = grid.loc[grid["tune_mae"].idxmin()]
    assert result["best_half_life"] == best_row["half_life"]
    assert result["best_finishing_weight"] == best_row["finishing_weight"]
    assert result["tune_mae"] == grid["tune_mae"].min()

    for key in ("held_out_tuned", "held_out_default"):
        assert len(result[key])
        assert result[key]["gw"].min() == 8 and result[key]["gw"].max() == 9


def test_summarise_tuning_mentions_both_windows_and_both_maes(world):
    season, _, _ = world
    result = backtest.tune_out_of_sample(
        season, tune_start=6, tune_end=7, score_start=8, score_end=9,
        half_life_grid=(2.0, 6.0), finishing_weight_grid=(0.1,),
    )
    text = backtest.summarise_tuning(result)
    assert "GW6-7" in text
    assert "GW8-9" in text
    tuned_mae = result["held_out_tuned"]["mae_model"].mean()
    default_mae = result["held_out_default"]["mae_model"].mean()
    assert f"{tuned_mae:.3f}" in text
    assert f"{default_mae:.3f}" in text


def test_full_default_grid_runs_end_to_end(world):
    """One slower end-to-end check of the real default grid/windows (GW5-9
    tune, GW10-13 score) -- the smaller grids above cover the logic, this
    just confirms the actual default call works and returns something
    sane."""
    season, _, _ = world
    result = backtest.tune_out_of_sample(season)
    assert result["tune_window"] == (5, 9)
    assert result["score_window"] == (10, 13)
    assert len(result["grid"]) == 25
    text = backtest.summarise_tuning(result)
    assert "PLAYER_HALF_LIFE and TEAM_FINISHING_WEIGHT" in text
