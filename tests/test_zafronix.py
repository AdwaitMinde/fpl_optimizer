import json
import os
import time

import pandas as pd
import pytest

from fpl.zafronix import ZafronixFixtures, _extract_matches, _season_year, _team_name, extra_fixtures_frame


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


def test_season_year_inferred_from_earliest_kickoff():
    class FakeSeason:
        pass

    season = FakeSeason()
    season.fixtures = pd.DataFrame({"kickoff_time": ["2026-08-15T14:00:00Z"]})
    assert _season_year(season) == 2026


@pytest.mark.parametrize("data,expected_len", [
    ([{"id": 1}, {"id": 2}], 2),                       # bare list
    ({"matches": [{"id": 1}]}, 1),                     # {"matches": [...]}
    ({"data": [{"id": 1}, {"id": 2}, {"id": 3}]}, 3),  # {"data": [...]}
    ({"response": []}, 0),
    ({"somethingElse": "nope"}, 0),
])
def test_extract_matches_tolerates_several_shapes(data, expected_len):
    assert len(_extract_matches(data)) == expected_len


@pytest.mark.parametrize("value,expected", [
    ("Arsenal", "Arsenal"),
    ({"name": "Arsenal"}, "Arsenal"),
    ({}, ""),
    (None, ""),
])
def test_team_name_tolerates_string_or_object(value, expected):
    assert _team_name(value) == expected


def test_extra_fixtures_frame_parses_flat_string_teams():
    team_map = {"arsenal": 1}
    raw = {"FA Cup": [{"date": "2027-01-04", "homeTeam": "Arsenal", "awayTeam": "Some Non-League Club"}]}
    frame = extra_fixtures_frame(raw, team_map)
    assert len(frame) == 1
    assert frame.iloc[0]["team"] == 1
    assert frame.iloc[0]["competition"] == "FA Cup"


def test_extra_fixtures_frame_parses_nested_object_teams():
    team_map = {"arsenal": 1}
    raw = {"FA Cup": {"matches": [{"date": "2027-01-04", "home": {"name": "Arsenal"}, "away": {"name": "X"}}]}}
    frame = extra_fixtures_frame(raw, team_map)
    assert len(frame) == 1
    assert frame.iloc[0]["team"] == 1


def test_fresh_cache_is_reused_without_a_network_call(tmp_path):
    (tmp_path / "zafronix_england_facup.json").write_text(json.dumps([{"id": 1}]))
    client = ZafronixFixtures(tmp_path, api_key="x", offline=False, max_age_hours=96)
    client.session = _FakeSession(_FakeResponse(200, [{"id": "should not be used"}]))

    assert client.matches("england/facup", 2026) == [{"id": 1}]
    assert client.session.calls == 0


def test_403_is_remembered_across_separate_client_instances(tmp_path):
    client_a = ZafronixFixtures(tmp_path, api_key="x", offline=False)
    client_a.session = _FakeSession(_FakeResponse(403))
    assert client_a.matches("england/carabaocup", 2026) is None
    assert client_a.session.calls == 1

    client_b = ZafronixFixtures(tmp_path, api_key="x", offline=False)
    client_b.session = _FakeSession(_FakeResponse(403))
    assert client_b.matches("england/carabaocup", 2026) is None
    assert client_b.session.calls == 0  # served from the sentinel, no network hit


def test_429_falls_back_to_stale_cache(tmp_path, capsys):
    f = tmp_path / "zafronix_england_facup.json"
    f.write_text(json.dumps([{"id": "old"}]))
    old = time.time() - 200 * 3600
    os.utime(f, (old, old))

    client = ZafronixFixtures(tmp_path, api_key="x", offline=False, max_age_hours=96)
    client.session = _FakeSession(_FakeResponse(429))

    assert client.matches("england/facup", 2026) == [{"id": "old"}]
    assert "stale cache" in capsys.readouterr().err.lower()


def test_offline_missing_cache_degrades_to_none(tmp_path):
    client = ZafronixFixtures(tmp_path, offline=True)
    assert client.matches("england/facup", 2026) is None


def test_fetch_all_skips_without_a_season_year(tmp_path):
    class FakeSeason:
        pass

    season = FakeSeason()
    season.fixtures = pd.DataFrame({"kickoff_time": []})
    client = ZafronixFixtures(tmp_path, api_key="x", offline=False)
    client.session = _FakeSession(_FakeResponse(200, []))
    assert client.fetch_all(season) == {}
    assert client.session.calls == 0


def test_request_sends_both_season_and_year_params(tmp_path):
    # Their own docs disagreed on the param name across pages -- the client
    # hedges by sending both, so this locks in that it actually does.
    captured = {}

    class _CapturingSession(_FakeSession):
        def get(self, *a, **kw):
            captured.update(kw.get("params") or {})
            return super().get(*a, **kw)

    client = ZafronixFixtures(tmp_path, api_key="x", offline=False)
    client.session = _CapturingSession(_FakeResponse(200, []))
    client.matches("england/facup", 2026)
    assert captured == {"season": 2026, "year": 2026}
