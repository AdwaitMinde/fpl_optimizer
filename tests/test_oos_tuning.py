import pytest

from fpl import backtest
from fpl.model import PLAYER_HALF_LIFE, TEAM_FINISHING_WEIGHT, TUNING_WINDOW, project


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


def test_summarise_tuning_reports_form_and_top30_for_both_params(world):
    season, _, _ = world
    result = backtest.tune_out_of_sample(
        season, tune_start=6, tune_end=7, score_start=8, score_end=9,
        half_life_grid=(2.0, 6.0), finishing_weight_grid=(0.1,),
    )
    text = backtest.summarise_tuning(result)
    tuned, default = result["held_out_tuned"], result["held_out_default"]
    for df in (tuned, default):
        assert f"{df['mae_form'].mean():.3f}" in text
        assert f"{df['top30_actual_model'].mean():.2f}" in text
        assert f"{df['top30_actual_form'].mean():.2f}" in text


def test_summarise_tuning_notes_overlap_with_the_defaults_tuning_window(world):
    season, _, _ = world
    tw0, tw1 = TUNING_WINDOW

    overlapping = backtest.tune_out_of_sample(
        season, tune_start=6, tune_end=7, score_start=tw0, score_end=tw1,
        half_life_grid=(4.0,), finishing_weight_grid=(0.3,),
    )
    assert "overlaps" in backtest.summarise_tuning(overlapping)

    non_overlapping = backtest.tune_out_of_sample(
        season, tune_start=6, tune_end=7, score_start=1, score_end=max(1, tw0 - 1),
        half_life_grid=(4.0,), finishing_weight_grid=(0.3,),
    )
    assert "overlaps" not in backtest.summarise_tuning(non_overlapping)


def test_select_by_top30_can_pick_a_different_combo_than_mae(world):
    season, _, _ = world
    grid_hl, grid_fw = (2.0, 3.0, 4.0, 5.0, 6.0), (0.1, 0.2, 0.3, 0.4, 0.5)

    by_mae = backtest.tune_out_of_sample(season, tune_start=5, tune_end=9, score_start=10, score_end=13,
                                          half_life_grid=grid_hl, finishing_weight_grid=grid_fw, select_by="mae")
    by_top30 = backtest.tune_out_of_sample(season, tune_start=5, tune_end=9, score_start=10, score_end=13,
                                            half_life_grid=grid_hl, finishing_weight_grid=grid_fw,
                                            select_by="top30")

    # each criterion actually picked its own best row in its own grid column
    grid = by_mae["grid"]
    assert (by_mae["best_half_life"], by_mae["best_finishing_weight"]) == tuple(
        grid.loc[grid["tune_mae"].idxmin(), ["half_life", "finishing_weight"]])
    grid2 = by_top30["grid"]
    assert (by_top30["best_half_life"], by_top30["best_finishing_weight"]) == tuple(
        grid2.loc[grid2["tune_top30"].idxmax(), ["half_life", "finishing_weight"]])
    assert "top30" in backtest.summarise_tuning(by_top30)


def test_tune_out_of_sample_rejects_an_unknown_select_by(world):
    season, _, _ = world
    with pytest.raises(ValueError):
        backtest.tune_out_of_sample(season, select_by="nonsense")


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
