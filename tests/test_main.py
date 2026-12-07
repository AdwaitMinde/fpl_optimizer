import pandas as pd

from fpl.__main__ import _dedupe_champions_league


def test_dedupes_same_team_same_day_cl_rows_across_labels():
    """espn.py's "Champions League" and external.py's "CL" can both report
    the same real fixture -- same team, same day, different label."""
    df = pd.DataFrame([
        {"team": 1, "date": pd.Timestamp("2026-10-21T20:00Z"), "competition": "Champions League"},
        {"team": 1, "date": pd.Timestamp("2026-10-21T20:00Z"), "competition": "CL"},
        {"team": 2, "date": pd.Timestamp("2026-10-21T20:00Z"), "competition": "Champions League"},
    ])
    out = _dedupe_champions_league(df)
    assert len(out) == 2
    assert set(out["team"]) == {1, 2}


def test_dedupes_even_with_slightly_different_kickoff_times_same_day():
    df = pd.DataFrame([
        {"team": 1, "date": pd.Timestamp("2026-10-21T19:45Z"), "competition": "Champions League"},
        {"team": 1, "date": pd.Timestamp("2026-10-21T20:00Z"), "competition": "CL"},
    ])
    out = _dedupe_champions_league(df)
    assert len(out) == 1


def test_leaves_non_cl_rows_and_distinct_days_untouched():
    df = pd.DataFrame([
        {"team": 1, "date": pd.Timestamp("2026-10-21T20:00Z"), "competition": "Champions League"},
        {"team": 1, "date": pd.Timestamp("2026-10-28T20:00Z"), "competition": "CL"},  # different day
        {"team": 1, "date": pd.Timestamp("2026-10-21T20:00Z"), "competition": "FA Cup"},
        {"team": 1, "date": pd.Timestamp("2026-10-21T20:00Z"), "competition": "Europa League"},
    ])
    out = _dedupe_champions_league(df)
    assert len(out) == 4  # two distinct CL days + FA Cup + Europa League, none of them duplicates


def test_empty_frame_is_a_noop():
    empty = pd.DataFrame(columns=["team", "date", "competition"])
    out = _dedupe_champions_league(empty)
    assert out.empty


def test_no_cl_rows_is_a_noop():
    df = pd.DataFrame([{"team": 1, "date": pd.Timestamp("2026-10-21T20:00Z"), "competition": "FA Cup"}])
    out = _dedupe_champions_league(df)
    pd.testing.assert_frame_equal(out, df)
