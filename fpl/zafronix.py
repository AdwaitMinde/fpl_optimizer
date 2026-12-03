"""Domestic cup fixtures (FA Cup, EFL Cup) from Zafronix Sports APIs.

Neither football-data.org nor api-sports' API-Football panned out as a free
option for FA Cup/EFL Cup (the former doesn't offer them at all on any
plan; the latter's direct dashboard turned out to require payment despite
earlier claims of a free tier). Zafronix is free (email signup, no card,
50 req/day shared across their APIs) and explicitly lists both competitions
-- FA Cup at /england/facup, EFL Cup at /england/carabaocup, same shared
auth/response conventions across both.

Caveat, in case this needs correcting later the way the other two did:
Zafronix has no independent review presence found anywhere, and their own
docs were internally inconsistent about the matches query parameter name
(?season=YYYY on one page, ?year=YYYY on another) and their own API catalog
listing didn't include FA Cup at all despite advertising it elsewhere. So
this client is written defensively -- it sends both possible parameter
names, and parses several plausible response/field-name shapes -- rather
than assuming the documentation is exactly right. Confirm against a real
key and fix whatever's actually wrong, same as happened twice already.

Same cache/TTL/negative-caching/graceful-degradation contract as
external.py (see its matches() docstring), and reuses its team-name
normalizer so every provider bridges to the same FPL team ids.
"""
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .external import CACHE_MAX_AGE_HOURS, build_team_map, normalize_team_name

BASE_URL = "https://api.zafronix.com"

COMPETITIONS = [
    {"slug": "england/facup", "name": "FA Cup"},
    {"slug": "england/carabaocup", "name": "EFL Cup"},
]


def log(msg):
    import sys
    print(f"[zafronix] {msg}", file=sys.stderr, flush=True)


def _season_year(season):
    """The season's starting year (e.g. 2026 for 2026/27), inferred from the
    earliest known PL kickoff: before July counts as the previous year's
    season. None if there's nothing to infer from."""
    fx = season.fixtures
    if "kickoff_time" not in fx.columns:
        return None
    dates = pd.to_datetime(fx["kickoff_time"], errors="coerce", utc=True).dropna()
    if dates.empty:
        return None
    first = dates.min()
    return first.year if first.month >= 7 else first.year - 1


def _extract_matches(data):
    """Tolerant of either a bare list or a {"matches"/"data"/"response":
    [...]}-wrapped body -- the docs weren't consistent enough to assume
    one shape confidently."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("matches", "data", "response", "results"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def _team_name(value):
    """A team field might be a plain string ("Arsenal") or a {"name": ...}
    object, depending on which shape this endpoint actually uses."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("name") or ""
    return ""


class ZafronixFixtures:
    """Same cache/TTL/negative-cache/degrade contract as
    external.ExternalFixtures -- see that class's matches() docstring."""

    def __init__(self, cache_dir, api_key=None, offline=False, max_age_hours=CACHE_MAX_AGE_HOURS):
        self.cache_dir = Path(cache_dir)
        self.api_key = api_key
        self.offline = offline
        self.max_age_hours = max_age_hours
        self.session = requests.Session()
        retry = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        self.session.headers["User-Agent"] = "Mozilla/5.0 (fpl-optimizer)"
        self._warned = set()

    def _cache_file(self, slug):
        return self.cache_dir / f"zafronix_{slug.replace('/', '_')}.json"

    def _cache_age_hours(self, f):
        return (time.time() - f.stat().st_mtime) / 3600

    @staticmethod
    def _read_cache(f):
        data = json.loads(f.read_text())
        return None if isinstance(data, dict) and data.get("_unavailable") else data

    def _write_unavailable(self, f):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"_unavailable": True}))

    def matches(self, slug, season_year):
        f = self._cache_file(slug)

        if self.offline:
            if not f.exists():
                if slug not in self._warned:
                    log(f"{slug} has no cached data (never fetched, or unavailable) -- skipping. "
                        f"Run once without --offline to (re)try fetching it.")
                    self._warned.add(slug)
                return None
            return self._read_cache(f)

        if f.exists() and self._cache_age_hours(f) < self.max_age_hours:
            return self._read_cache(f)

        if not self.api_key or season_year is None:
            return self._read_cache(f) if f.exists() else None

        try:
            r = self.session.get(
                f"{BASE_URL}/{slug}/v1/matches",
                # Their own docs disagreed on the parameter name across
                # pages -- send both, the unused one should just be ignored.
                params={"season": season_year, "year": season_year},
                headers={"X-API-Key": self.api_key},
                timeout=30,
            )
            if r.status_code in (403, 404):
                if slug not in self._warned:
                    tail = "using the stale cache instead." if f.exists() else \
                           "remembering that for a while so this doesn't retry every run."
                    log(f"{slug} returned HTTP {r.status_code} -- {tail}")
                    self._warned.add(slug)
                if f.exists():
                    return self._read_cache(f)
                self._write_unavailable(f)
                return None
            if r.status_code == 429:
                if slug not in self._warned:
                    log(f"{slug} returned HTTP 429 (rate-limited / daily quota used up) -- using "
                        f"the stale cache if there is one, will retry live next run.")
                    self._warned.add(slug)
                return self._read_cache(f) if f.exists() else None
            r.raise_for_status()
        except requests.RequestException as e:
            if slug not in self._warned:
                log(f"{slug} request failed ({e}) -- using the stale cache if there is one.")
                self._warned.add(slug)
            return self._read_cache(f) if f.exists() else None

        data = r.json()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data))
        return data

    def fetch_all(self, season, competitions=None):
        competitions = competitions or COMPETITIONS
        year = _season_year(season)
        return {c["name"]: m for c in competitions if (m := self.matches(c["slug"], year)) is not None}


def extra_fixtures_frame(raw_by_competition, team_map):
    """Same output shape as external.extra_fixtures_frame():
    DataFrame[team, date, competition]."""
    rows = []
    unmatched = Counter()
    for competition, data in raw_by_competition.items():
        for item in _extract_matches(data):
            dt = item.get("date") or item.get("kickoff") or item.get("datetime")
            if not dt:
                continue
            date = pd.Timestamp(dt)
            home_raw = _team_name(item.get("homeTeam", item.get("home")))
            away_raw = _team_name(item.get("awayTeam", item.get("away")))
            for raw_name in (home_raw, away_raw):
                if not raw_name:
                    continue
                key = normalize_team_name(raw_name)
                tid = team_map.get(key)
                if tid is None:
                    unmatched[raw_name] += 1
                    continue
                rows.append({"team": tid, "date": date, "competition": competition})

    if unmatched:
        log(f"{sum(unmatched.values())} fixture-sides had unmatched team names "
            f"({dict(unmatched)}); add them to TEAM_NAME_OVERRIDES if they recur.")

    return pd.DataFrame(rows, columns=["team", "date", "competition"])


def load(season, cache_dir, api_key=None, offline=False, competitions=None):
    """Convenience entry point mirroring external.load()."""
    client = ZafronixFixtures(cache_dir, api_key=api_key, offline=offline)
    raw = client.fetch_all(season, competitions)
    if not raw:
        return pd.DataFrame(columns=["team", "date", "competition"])
    return extra_fixtures_frame(raw, build_team_map(season))
