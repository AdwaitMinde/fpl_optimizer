import pandas as pd

from fpl import backtest
from fpl.config import POS_NAME


def _no_op_effects(season):
    return pd.DataFrame(
        {"mult": 1.0, "source": "none", "rate_category": float("nan"), "rate_none": float("nan")},
        index=season.players.index,
    )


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


def test_calibration_tables_by_decile_and_price_band(world):
    season, _, _ = world
    df = backtest.run(season, start_gw=10, end_gw=12)

    dec = df.attrs.get("calibration_decile")
    band = df.attrs.get("calibration_price")
    assert dec is not None and len(dec)
    assert band is not None and len(band)
    for t in (dec, band):
        assert {"n", "projected", "actual", "ratio"} <= set(t.columns)

    # every player-GW row lands in exactly one decile and exactly one price
    # band, so both groupings must total the same row count
    assert dec["n"].sum() == band["n"].sum()
    assert set(band["price_band"]) <= {"< £7m", "£7-10m", ">= £10m"}

    text = backtest.summarise(df)
    assert "Calibration by projected-xP decile" in text
    assert "Calibration by price band" in text
    assert ">= £10m" in text


def test_price_band_boundaries(world):
    season, _, _ = world
    calib = pd.DataFrame({
        "player": [1, 2, 3, 4],
        "model": [1.0, 2.0, 3.0, 4.0],
        "actual": [1.0, 2.0, 3.0, 4.0],
        "price": [6.9, 7.0, 9.9, 10.0],   # < 7 / exactly 7 / < 10 / exactly 10
    })
    band = backtest._price_band_calibration(calib)
    by_band = band.set_index("price_band")["n"]
    assert by_band.get("< £7m", 0) == 1       # 6.9 only
    assert by_band.get("£7-10m", 0) == 2      # 7.0 and 9.9
    assert by_band.get(">= £10m", 0) == 1     # 10.0 only


def test_no_ext_fixtures_means_no_congestion_and_no_european_breakdown(world):
    """Default behaviour (ext_fixtures=None) must stay an exact no-op --
    same contract as congestion=None in model.project()."""
    season, _, _ = world
    df = backtest.run(season, start_gw=10, end_gw=12)
    by_euro = df.attrs.get("by_european")
    assert by_euro is not None and by_euro.empty
    assert backtest.summarise_european(df) == ""
    assert "Europe" not in backtest.summarise(df)


def test_run_fits_congestion_walk_forward_once_per_tested_gw(world, monkeypatch):
    """The whole point of wiring congestion into the backtest: each tested
    GW g must refit effects from history strictly before g (upto_gw=g), not
    from the full fixture list's hindsight -- even though the fixture
    *schedule* passed in can span the whole range."""
    season, _, _ = world
    calls = []

    def fake_build(season_, ext, upto_gw, gws, shrink_k=None):
        calls.append((upto_gw, tuple(gws)))
        return None

    monkeypatch.setattr(backtest.congestion, "build", fake_build)
    ext = pd.DataFrame([{"team": 1, "date": pd.Timestamp("2026-01-01", tz="UTC"), "competition": "FA Cup"}])
    backtest.run(season, start_gw=10, end_gw=12, ext_fixtures=ext, warn=False)
    assert calls == [(10, (10,)), (11, (11,)), (12, (12,))]


def test_european_breakdown_excludes_domestic_cups(world, monkeypatch):
    """'Played in Europe that week' must mean Champions/Europa/Conference
    League specifically, not any cup congestion flag -- an FA Cup flag puts
    everyone in "other", a Europa League flag puts the flagged teams in
    "europe"."""
    season, _, _ = world
    gw = 10
    all_teams = set(int(t) for t in season.players["team"])

    def make_fake_build(competition):
        def fake_build(season_, ext, upto_gw, gws, shrink_k=None):
            g = gws[0]
            flagged = {(t, g): [(competition, pd.Timestamp("2026-01-01", tz="UTC"))] for t in all_teams}
            return {
                "effects": {cat: _no_op_effects(season_) for cat in ("congested", "resting", "both")},
                "flagged": {"congested": flagged, "resting": {}},
            }
        return fake_build

    ext = pd.DataFrame([{"team": 1, "date": pd.Timestamp("2026-01-01", tz="UTC"), "competition": "placeholder"}])

    monkeypatch.setattr(backtest.congestion, "build", make_fake_build("FA Cup"))
    df_domestic = backtest.run(season, start_gw=gw, end_gw=gw, ext_fixtures=ext, warn=False)
    groups_domestic = set(df_domestic.attrs["by_european"]["group"])
    assert groups_domestic == {"other"}

    monkeypatch.setattr(backtest.congestion, "build", make_fake_build("Europa League"))
    df_europe = backtest.run(season, start_gw=gw, end_gw=gw, ext_fixtures=ext, warn=False)
    groups_europe = set(df_europe.attrs["by_european"]["group"])
    assert groups_europe == {"europe"}

    text = backtest.summarise_european(df_europe)
    assert "Europe" in text
