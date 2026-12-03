from fpl import backtest
from fpl.config import POS_NAME


def test_warns_when_tuning_window_overlaps_tested_gws(world, capsys):
    season, _, _ = world
    backtest.run(season)  # default range includes GW6-13, where PLAYER_HALF_LIFE was tuned
    assert "overlaps GW6-13" in capsys.readouterr().err


def test_holdout_from_avoids_the_warning_and_clamps_start(world, capsys):
    season, _, _ = world
    df = backtest.run(season, start_gw=5, holdout_from=14)
    assert df["gw"].min() >= 14
    assert "warning" not in capsys.readouterr().err


def test_per_position_breakdown(world):
    season, _, _ = world
    df = backtest.run(season, start_gw=10, end_gw=12)
    by_pos = df.attrs.get("by_position")
    assert by_pos is not None and len(by_pos)
    assert set(by_pos["pos"]) <= set(POS_NAME.values())

    text = backtest.summarise(df)
    assert "By position:" in text
    for pos in by_pos["pos"].unique():
        assert pos in text
