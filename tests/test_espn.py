import json
import os
import time

import pandas as pd
import pytest

from fpl.espn import COMPETITIONS, EspnFixtures, _season_years, extra_fixtures_frame


def test_competitions_include_the_uefa_slugs():
    slugs = {c["slug"]: c["name"] for c in COMPETITIONS}
    assert slugs["uefa.champions"] == "Champions League"
    assert slugs["uefa.europa"] == "Europa League"
    assert slugs["uefa.europa.conf"] == "Conference League"


class _FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


class _FakeSession:
    def __init__(self, responses):
        self.headers = {}
        self._responses = list(responses)
        self.calls = 0

    def mount(self, *a, **k):
        pass

    def get(self, *a, **k):
        self.calls += 1
        return self._responses[min(self.calls - 1, len(self._responses) - 1)]


def test_season_years_inferred_from_earliest_kickoff():
    class FakeSeason:
        pass

    season = FakeSeason()
    season.fixtures = pd.DataFrame({"kickoff_time": ["2026-08-15T14:00:00Z"]})
    assert _season_years(season) == (2026, 2027)


def test_season_years_none_without_usable_dates():
    class FakeSeason:
        pass

    season = FakeSeason()
    season.fixtures = pd.DataFrame({"kickoff_time": []})
    assert _season_years(season) == (None, None)


def test_extra_fixtures_frame_parses_espn_shape():
    team_map = {"arsenal": 1}
    raw = {
        "FA Cup": {
            "events": [
                {
                    "date": "2027-01-09T19:30Z",
                    "competitions": [{
                        "competitors": [
                            {"homeAway": "home", "team": {"displayName": "Arsenal"}},
                            {"homeAway": "away", "team": {"displayName": "Some Non-League Club"}},
                        ]
                    }],
                }
            ]
        }
    }
    frame = extra_fixtures_frame(raw, team_map)
    assert len(frame) == 1
    assert frame.iloc[0]["team"] == 1
    assert frame.iloc[0]["competition"] == "FA Cup"


def test_fetches_both_season_years_and_merges_events(tmp_path):
    client = EspnFixtures(tmp_path, offline=False, max_age_hours=96)
    client.session = _FakeSession([
        _FakeResponse(200, {"events": [{"id": "y1"}]}),
        _FakeResponse(200, {"events": [{"id": "y2"}]}),
    ])

    data = client.matches("eng.fa", (2026, 2027))
    assert client.session.calls == 2
    assert data == {"events": [{"id": "y1"}, {"id": "y2"}]}


def test_fresh_cache_is_reused_without_a_network_call(tmp_path):
    (tmp_path / "espn_eng_fa.json").write_text(json.dumps({"events": [{"id": 1}]}))
    client = EspnFixtures(tmp_path, offline=False, max_age_hours=96)
    client.session = _FakeSession([_FakeResponse(200, {"events": [{"id": "should not be used"}]})])

    assert client.matches("eng.fa", (2026, 2027)) == {"events": [{"id": 1}]}
    assert client.session.calls == 0


def test_403_is_remembered_across_separate_client_instances(tmp_path):
    client_a = EspnFixtures(tmp_path, offline=False)
    client_a.session = _FakeSession([_FakeResponse(403)])
    assert client_a.matches("eng.league_cup", (2026, 2027)) is None
    assert client_a.session.calls == 1

    client_b = EspnFixtures(tmp_path, offline=False)
    client_b.session = _FakeSession([_FakeResponse(403)])
    assert client_b.matches("eng.league_cup", (2026, 2027)) is None
    assert client_b.session.calls == 0  # served from the sentinel, no network hit


def test_429_falls_back_to_stale_cache(tmp_path, capsys):
    f = tmp_path / "espn_eng_fa.json"
    f.write_text(json.dumps({"events": [{"id": "old"}]}))
    old = time.time() - 200 * 3600
    os.utime(f, (old, old))

    client = EspnFixtures(tmp_path, offline=False, max_age_hours=96)
    client.session = _FakeSession([_FakeResponse(429)])

    assert client.matches("eng.fa", (2026, 2027)) == {"events": [{"id": "old"}]}
    assert "stale cache" in capsys.readouterr().err.lower()


def test_offline_missing_cache_degrades_to_none(tmp_path):
    client = EspnFixtures(tmp_path, offline=True)
    assert client.matches("eng.fa", (2026, 2027)) is None


def test_fetch_all_skips_without_season_years(tmp_path):
    class FakeSeason:
        pass

    season = FakeSeason()
    season.fixtures = pd.DataFrame({"kickoff_time": []})
    client = EspnFixtures(tmp_path, offline=False)
    client.session = _FakeSession([_FakeResponse(200, {"events": []})])
    assert client.fetch_all(season) == {}
    assert client.session.calls == 0
