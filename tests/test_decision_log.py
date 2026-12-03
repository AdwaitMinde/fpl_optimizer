from pathlib import Path

import pandas as pd

from fpl import backtest
from fpl.api import FPL

DATA = Path("/tmp/fpl_pytest")
TEAM_ID = 1234567  # fake_api.TEAM_ID


def test_decision_log_compares_actual_vs_model_captain(world):
    season, _, _ = world
    api = FPL(DATA / "raw", offline=True)
    df = backtest.decision_log(api, season, TEAM_ID, 9, 12)

    assert len(df) == 4  # fake_api.py writes picks for GW9-12 (and 14)
    assert set(df.columns) >= {"gw", "actual_points", "actual_captain", "model_captain", "agreed",
                                "swing_if_model_captain"}
    # fake_api.py's history rows give every GW 55 actual points
    assert (df["actual_points"] == 55).all()
    # agreement is exactly when the swing is exactly zero -- same player
    agreed = df[df["agreed"]]
    assert (agreed["swing_if_model_captain"] == 0).all()
    assert (df["model_captain"].isin(season.players["web_name"])).all()


def test_decision_log_skips_gws_with_no_cached_picks(world):
    season, _, _ = world
    api = FPL(DATA / "raw", offline=True)
    # GW5-8 were never written by fake_api.py -- shouldn't raise, just skip
    df = backtest.decision_log(api, season, TEAM_ID, 5, 8)
    assert df.empty


def test_summarise_decisions_matches_the_dataframe(world):
    season, _, _ = world
    api = FPL(DATA / "raw", offline=True)
    df = backtest.decision_log(api, season, TEAM_ID, 9, 12)
    text = backtest.summarise_decisions(df)
    assert f"GWs compared: {len(df)}" in text
    assert f"agreed with the model {int(df['agreed'].sum())}/{len(df)}" in text


def test_summarise_decisions_empty():
    assert "No GWs" in backtest.summarise_decisions(pd.DataFrame())
