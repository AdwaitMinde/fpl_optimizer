"""Domestic cup fixtures (FA Cup, EFL Cup) from ESPN's public scoreboard API.

Every other free option either doesn't cover these competitions
(football-data.org), requires payment (api-sports direct), or turned out
unreliable/too limited (Zafronix had repeated outages; TheSportsDB's free
tier caps season-events at 15 results, nowhere near enough). This one was
verified live end-to-end before writing any code: no key, no signup, no
rate limit hit across a dozen test requests, real current-season FA Cup
and EFL Cup fixtures with Premier League teams' names matching the exact
pattern football-data.org used (so TEAM_NAME_OVERRIDES in external.py
needed zero changes).

Caveat: this is ESPN's own internal API powering their site/app, not an
officially published or supported third-party product -- there's no public
contract, so it could change or get rate-limited without notice. The data
itself is trustworthy (ESPN/Disney's own production data); the risk is
entirely about the endpoint's stability, not the data's accuracy. Accepted
as the best available tradeoff after four other sources didn't pan out.

No API key is needed at all, so unlike external.py/zafronix.py this source
is always attempted (subject to the normal --offline/TTL/negative-cache
rules below, same contract as external.py's matches() docstring) -- there's
nothing to configure, so nothing to gate behind an env var.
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

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/"

COMPETITIONS = [
    {"slug": "eng.fa", "name": "FA Cup"},
    {"slug": "eng.league_cup", "name": "EFL Cup"},
    # Verified live (2026-12-06): all three return 200 with real 2026/27
    # fixtures and the expected PL clubs on each (uefa.champions: Arsenal,
    # Liverpool, Man City, Man Utd, Chelsea, Newcastle, Spurs, Villa;
    # uefa.europa: Villa, Sunderland, Forest, Crystal Palace, Bournemouth
    # -- some clubs drop from the CL league phase into the EL knockout
    # playoff under the current UEFA format, so appearing in both is
    # expected, not a mismatch; uefa.europa.conf: Crystal Palace, Brighton).
    # "Champions League" here can duplicate external.py's "CL" competition
    # (football-data.org) when both are in play -- see
    # __main__._dedupe_champions_league().
    {"slug": "uefa.champions", "name": "Champions League"},
    {"slug": "uefa.europa", "name": "Europa League"},
    {"slug": "uefa.europa.conf", "name": "Conference League"},
]


def log(msg):
    import sys
    print(f"[espn] {msg}", file=sys.stderr, flush=True)


def _season_years(season):
    """The two calendar years a season spans (e.g. (2026, 2027) for
    2026/27) -- ESPN's `dates` param filters by calendar year, and a season
    straddles two, so both get queried and merged. (None, None) if there's
    nothing to infer the season from."""
    fx = season.fixtures
    if "kickoff_time" not in fx.columns:
        return (None, None)
    dates = pd.to_datetime(fx["kickoff_time"], errors="coerce", utc=True).dropna()
    if dates.empty:
        return (None, None)
    first = dates.min()
    start = first.year if first.month >= 7 else first.year - 1
    return (start, start + 1)


class EspnFixtures:
    """Same cache/TTL/negative-cache/degrade contract as
    external.ExternalFixtures -- see that class's matches() docstring."""

    def __init__(self, cache_dir, offline=False, max_age_hours=CACHE_MAX_AGE_HOURS):
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        self.max_age_hours = max_age_hours
        self.session = requests.Session()
        retry = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        self.session.headers["User-Agent"] = "Mozilla/5.0 (fpl-optimizer)"
        self._warned = set()

    def _cache_file(self, slug):
        return self.cache_dir / f"espn_{slug.replace('.', '_')}.json"

    def _cache_age_hours(self, f):
        return (time.time() - f.stat().st_mtime) / 3600

    @staticmethod
    def _read_cache(f):
        data = json.loads(f.read_text())
        return None if isinstance(data, dict) and data.get("_unavailable") else data

    def _write_unavailable(self, f):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"_unavailable": True}))

    def matches(self, slug, years):
        """years: the (up to two) calendar years to merge events from.
        Returns {"events": [...]} or None."""
        f = self._cache_file(slug)

        if self.offline:
            if not f.exists():
                if slug not in self._warned:
                    log(f"{slug} has no cached data -- skipping. Run once without --offline to "
                        f"(re)try fetching it.")
                    self._warned.add(slug)
                return None
            return self._read_cache(f)

        if f.exists() and self._cache_age_hours(f) < self.max_age_hours:
            return self._read_cache(f)

        years = [y for y in years if y is not None]
        if not years:
            return self._read_cache(f) if f.exists() else None

        events = []
        for year in years:
            try:
                r = self.session.get(f"{BASE_URL}{slug}/scoreboard",
                                      params={"dates": year, "limit": 1000}, timeout=30)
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
                        log(f"{slug} returned HTTP 429 (rate-limited) -- using the stale cache if "
                            f"there is one, will retry live next run.")
                        self._warned.add(slug)
                    return self._read_cache(f) if f.exists() else None
                r.raise_for_status()
            except requests.RequestException as e:
                if slug not in self._warned:
                    log(f"{slug} request failed ({e}) -- using the stale cache if there is one.")
                    self._warned.add(slug)
                return self._read_cache(f) if f.exists() else None
            events.extend(r.json().get("events", []))

        data = {"events": events}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data))
        return data

    def fetch_all(self, season, competitions=None):
        competitions = competitions or COMPETITIONS
        years = _season_years(season)
        return {c["name"]: m for c in competitions if (m := self.matches(c["slug"], years)) is not None}


def extra_fixtures_frame(raw_by_competition, team_map):
    """Same output shape as external.extra_fixtures_frame():
    DataFrame[team, date, competition]."""
    rows = []
    unmatched = Counter()
    for competition, data in raw_by_competition.items():
        for event in (data or {}).get("events", []):
            dt = event.get("date")
            if not dt:
                continue
            date = pd.Timestamp(dt)
            comps = event.get("competitions") or []
            if not comps:
                continue
            for c in comps[0].get("competitors", []):
                raw_name = (c.get("team") or {}).get("displayName") or ""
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


def load(season, cache_dir, offline=False, competitions=None):
    """Convenience entry point mirroring external.load() -- no api_key
    param, since this source doesn't need one."""
    client = EspnFixtures(cache_dir, offline=offline)
    raw = client.fetch_all(season, competitions)
    if not raw:
        return pd.DataFrame(columns=["team", "date", "competition"])
    return extra_fixtures_frame(raw, build_team_map(season))
