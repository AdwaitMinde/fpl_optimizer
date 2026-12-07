import json
import os
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
import requests

from fpl.external import (
    ExternalFixtures,
    TEAM_NAME_OVERRIDES,
    build_team_map,
    extra_fixtures_frame,
    normalize_team_name,
    warn_unmatched,
)


@pytest.mark.parametrize("raw,expected", [
    ("Arsenal FC", "arsenal"),
    ("Manchester City FC", TEAM_NAME_OVERRIDES["manchester city"]),
    ("Manchester United FC", TEAM_NAME_OVERRIDES["manchester united"]),
    ("Nottingham Forest FC", TEAM_NAME_OVERRIDES["nottingham forest"]),
    ("Tottenham Hotspur FC", TEAM_NAME_OVERRIDES["tottenham hotspur"]),
    ("Wolverhampton Wanderers FC", TEAM_NAME_OVERRIDES["wolverhampton wanderers"]),
    ("Leeds United FC", TEAM_NAME_OVERRIDES["leeds united"]),
    ("AFC Bournemouth", TEAM_NAME_OVERRIDES["afc bournemouth"]),  # "AFC" as a prefix, not a suffix
])
def test_normalize_team_name(raw, expected):
    assert normalize_team_name(raw) == expected


def test_build_team_map_matches_short_and_full_names():
    # "Nott'm Forest" mirrors how the real FPL API abbreviates this team;
    # football-data.org calls it "Nottingham Forest FC" -- both must resolve
    # to the same key via TEAM_NAME_OVERRIDES for a match to happen at all.
    teams = pd.DataFrame(
        [{"id": 1, "name": "Arsenal", "short_name": "ARS"},
         {"id": 2, "name": "Nott'm Forest", "short_name": "NFO"}]
    ).set_index("id", drop=False)

    class FakeSeason:
        pass

    season = FakeSeason()
    season.teams = teams
    tmap = build_team_map(season)
    assert tmap["arsenal"] == 1
    assert tmap["ars"] == 1
    assert tmap[normalize_team_name("Nottingham Forest FC")] == 2
    assert tmap["nfo"] == 2


class _FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


class _FakeSession:
    def __init__(self, response):
        self.headers = {}
        self._response = response
        self.calls = 0

    def mount(self, *a, **k):
        pass

    def get(self, *a, **k):
        self.calls += 1
        return self._response


def test_matches_degrades_on_403_without_raising(tmp_path, capsys):
    client = ExternalFixtures(tmp_path, api_key="x", offline=False)
    client.session = _FakeSession(_FakeResponse(403))

    assert client.matches("FAC") is None
    assert client.matches("FAC") is None  # second call: no duplicate warning
    err = capsys.readouterr().err
    assert err.count("FAC") == 1


def test_matches_returns_none_without_api_key(tmp_path):
    client = ExternalFixtures(tmp_path, api_key=None, offline=False)
    client.session = _FakeSession(_FakeResponse(200, {"matches": []}))
    assert client.matches("CL") is None
    assert client.session.calls == 0


def test_offline_missing_cache_degrades_to_none(tmp_path, capsys):
    # Unlike api.py's FPL client, a missing cache file here is expected
    # steady state (a competition that always 403s never gets cached), so it
    # must not abort the whole fetch -- just skip that one competition.
    client = ExternalFixtures(tmp_path, offline=True)
    assert client.matches("CL") is None
    assert client.matches("CL") is None  # second call: no duplicate warning
    err = capsys.readouterr().err
    assert err.count("CL") == 1


def test_offline_replays_cached_file(tmp_path):
    (tmp_path / "CL.json").write_text(json.dumps({"matches": [{"id": 1}]}))
    client = ExternalFixtures(tmp_path, offline=True)
    assert client.matches("CL") == {"matches": [{"id": 1}]}


def test_fresh_cache_is_reused_without_a_network_call(tmp_path):
    (tmp_path / "CL.json").write_text(json.dumps({"matches": [{"id": 1}]}))
    client = ExternalFixtures(tmp_path, api_key="x", offline=False, max_age_hours=96)
    client.session = _FakeSession(_FakeResponse(200, {"matches": [{"id": "should not be used"}]}))

    assert client.matches("CL") == {"matches": [{"id": 1}]}
    assert client.session.calls == 0  # fresh cache served without touching the network


def test_stale_cache_triggers_a_live_refetch(tmp_path):
    f = tmp_path / "CL.json"
    f.write_text(json.dumps({"matches": [{"id": "old"}]}))
    old = time.time() - 200 * 3600  # older than max_age_hours
    os.utime(f, (old, old))

    client = ExternalFixtures(tmp_path, api_key="x", offline=False, max_age_hours=96)
    client.session = _FakeSession(_FakeResponse(200, {"matches": [{"id": "fresh"}]}))

    assert client.matches("CL") == {"matches": [{"id": "fresh"}]}
    assert client.session.calls == 1
    assert json.loads(f.read_text()) == {"matches": [{"id": "fresh"}]}


def test_stale_cache_is_served_when_live_refetch_fails(tmp_path, capsys):
    f = tmp_path / "CL.json"
    f.write_text(json.dumps({"matches": [{"id": "old-but-good"}]}))
    old = time.time() - 200 * 3600
    os.utime(f, (old, old))

    client = ExternalFixtures(tmp_path, api_key="x", offline=False, max_age_hours=96)
    client.session = _FakeSession(_FakeResponse(429))

    assert client.matches("CL") == {"matches": [{"id": "old-but-good"}]}
    assert "stale cache" in capsys.readouterr().err.lower()


def test_403_is_remembered_across_separate_client_instances(tmp_path):
    # Each `python -m fpl run` is a fresh process/fresh client -- the
    # "don't retry a permanently-403ing competition every run" guarantee has
    # to survive that, not just repeat calls on the same object.
    client_a = ExternalFixtures(tmp_path, api_key="x", offline=False)
    client_a.session = _FakeSession(_FakeResponse(403))
    assert client_a.matches("FAC") is None
    assert client_a.session.calls == 1

    client_b = ExternalFixtures(tmp_path, api_key="x", offline=False)
    client_b.session = _FakeSession(_FakeResponse(403))
    assert client_b.matches("FAC") is None
    assert client_b.session.calls == 0  # served from the sentinel, no network hit


def test_429_is_not_remembered_across_instances(tmp_path):
    # Unlike 403/404, a rate-limit is transient and should be retried next run.
    client_a = ExternalFixtures(tmp_path, api_key="x", offline=False)
    client_a.session = _FakeSession(_FakeResponse(429))
    assert client_a.matches("CL") is None

    client_b = ExternalFixtures(tmp_path, api_key="x", offline=False)
    client_b.session = _FakeSession(_FakeResponse(200, {"matches": [{"id": 1}]}))
    assert client_b.matches("CL") == {"matches": [{"id": 1}]}
    assert client_b.session.calls == 1


def test_extra_fixtures_frame_drops_unmatched_without_raising(capsys):
    team_map = {"arsenal": 1}
    raw = {
        "CL": {
            "matches": [
                {
                    "utcDate": "2026-11-20T20:00:00Z",
                    "homeTeam": {"name": "Arsenal FC"},
                    "awayTeam": {"name": "Some Unmapped Club FC"},
                }
            ]
        }
    }
    frame = extra_fixtures_frame(raw, team_map)
    assert len(frame) == 1
    assert frame.iloc[0]["team"] == 1
    assert frame.iloc[0]["competition"] == "CL"
    # a clearly non-PL opponent (nothing close to "arsenal") is expected and
    # shouldn't spam the console -- see test_warn_unmatched.py-equivalent
    # coverage in test_external.py below for the near-miss case that SHOULD
    # still warn.
    assert capsys.readouterr().err == ""


def test_extra_fixtures_frame_warns_on_a_near_miss_name(capsys):
    team_map = {"arsenal": 1}
    raw = {
        "CL": {
            "matches": [
                {
                    "utcDate": "2026-11-20T20:00:00Z",
                    "homeTeam": {"name": "Arsenol FC"},  # a near-miss typo, not a real club
                    "awayTeam": {"name": "Real Madrid CF"},  # a real, clearly non-PL club
                }
            ]
        }
    }
    frame = extra_fixtures_frame(raw, team_map)
    assert frame.empty
    err = capsys.readouterr().err
    assert "Arsenol" in err
    assert "Real Madrid" not in err


def test_warn_unmatched_silent_for_clearly_non_pl_names():
    team_map = {"arsenal": 1, "liverpool": 2}
    logged = []
    unmatched = Counter({"Real Madrid CF": 2, "Milton Keynes Dons": 1, "FC Barcelona": 1})
    warn_unmatched(logged.append, unmatched, team_map)
    assert logged == []


def test_warn_unmatched_logs_only_the_near_miss_subset():
    team_map = {"arsenal": 1, "liverpool": 2}
    logged = []
    unmatched = Counter({"Arsenol": 2, "Real Madrid CF": 1})  # one near-miss, one clearly not
    warn_unmatched(logged.append, unmatched, team_map)
    assert len(logged) == 1
    assert "Arsenol" in logged[0]
    assert "Real Madrid" not in logged[0]


def test_warn_unmatched_noop_on_empty_input():
    logged = []
    warn_unmatched(logged.append, Counter(), {"arsenal": 1})
    assert logged == []
