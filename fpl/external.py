"""European competition (and, on a paid plan, FA Cup) fixtures, from
football-data.org.

The FPL API only knows about Premier League fixtures, so a team's midweek
Champions League leg is otherwise invisible to the model. This client
fetches those fixtures so congestion.py can check whether a team was
unusually busy before a PL match.

Verified against a real free-tier key: only Champions League (CL) actually
resolves. Europa League and FA Cup are valid codes but need a paid plan
(HTTP 403). Conference League and the EFL Cup/League Cup aren't available
from football-data.org at all, on any plan, as far as could be tested --
see the COMPETITIONS comment below. So with a free-tier key this signal is
Champions-League-only; it's still real, it's just narrower than "all cup
and European fixtures" originally hoped for.

Same cache-to-disk / offline-replay contract as api.py's FPL client, so
--offline runs keep working without hitting the network. A competition the
caller's API plan doesn't include degrades to a logged-once warning and an
empty result rather than raising -- this must never take down a run just
because one competition 403s.
"""
import difflib
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://api.football-data.org/v4/"

# Fixtures don't change hour to hour, and `run`/`ask` get invoked many times
# between deadlines (re-checking news, trying `ask` questions, etc.) -- there
# is no reason for most of those to hit football-data.org at all. A cached
# competition younger than this is reused as-is even outside --offline mode;
# only once it goes stale does the next *live* run re-fetch it. Tune to taste
# -- "once or twice a week" maps to roughly 3-4 days.
CACHE_MAX_AGE_HOURS = 96

# Verified against a real football-data.org free-tier key (2026-12-03):
#   CL  Champions League -- OK, works on the free tier.
#   EL  Europa League    -- HTTP 403, exists but needs a paid plan.
#   FAC FA Cup           -- HTTP 403, exists but needs a paid plan.
#   ECL                  -- HTTP 404, not a real competition code at all;
#                           football-data.org doesn't cover the Conference
#                           League under any plan as far as could be tested.
# "ELC" was dropped entirely: it does NOT mean EFL Cup here -- it's
# football-data.org's code for the Championship (confirmed by a 552-match
# response, exactly a 24-team double round-robin). There is no English
# domestic cup (FA Cup aside) or EFL Cup code on this API at all, on any
# plan, as far as could be verified -- the congestion signal is Europe-only
# unless/until you're on a paid plan that also unlocks EL and FAC.
COMPETITIONS = [
    {"code": "CL", "name": "Champions League"},
    {"code": "EL", "name": "Europa League"},
    {"code": "FAC", "name": "FA Cup"},
]

# Normalized football-data.org team name -> normalized FPL team name, for the
# cases the generic suffix-stripping in normalize_team_name() doesn't cover.
# Extend as real mismatches turn up.
TEAM_NAME_OVERRIDES = {
    "nottingham forest": "nottm forest",
    "tottenham hotspur": "spurs",
    "wolverhampton wanderers": "wolves",
    "brighton & hove albion": "brighton",
    "west bromwich albion": "west brom",
    "newcastle united": "newcastle",
    "leicester city": "leicester",
    "leeds united": "leeds",
    "manchester city": "man city",
    "manchester united": "man utd",
    # "AFC" as a PREFIX, not a suffix -- the generic suffix-stripping above
    "afc bournemouth": "bournemouth",
}


def log(msg):
    import sys
    print(f"[external] {msg}", file=sys.stderr, flush=True)


def normalize_team_name(name):
    # FPL's own names use apostrophes/abbreviations ("Nott'm Forest") that
    # football-data.org's full names ("Nottingham Forest FC") don't share, so
    # strip those before suffix-stripping -- both sides must converge on the
    # same key for TEAM_NAME_OVERRIDES to actually bridge them.
    n = (name or "").lower().strip().replace("'", "")
    for suf in (" fc", " afc", " cf"):
        if n.endswith(suf):
            n = n[: -len(suf)]
    n = " ".join(n.split())
    return TEAM_NAME_OVERRIDES.get(n, n)


def build_team_map(season):
    """normalized football-data-style name -> FPL team id, built from
    season.teams so it works whatever this season's team list is."""
    out = {}
    for tid, row in season.teams.iterrows():
        for col in ("name", "short_name"):
            val = row.get(col)
            if val:
                out[normalize_team_name(val)] = tid
    return out


# How close (0-1, difflib.SequenceMatcher ratio) a normalized name needs to
# be to one of the 20 current PL teams' own normalized names before it's
# worth a console warning. A lower-league cup minnow or foreign European
# club was never going to match team_map and isn't actionable -- only a
# near-miss (a spelling/abbreviation TEAM_NAME_OVERRIDES doesn't cover yet)
# is. Picked by hand-checking it against a real unmatched-name dump: it
# silences every genuine non-PL name tried while still catching deliberate
# near-misses ("Nottm. Forest", "West Hamm", "Bornemouth", "Crystal Palce").
# Tune if a real near-miss starts slipping through, or a real non-PL name
# starts tripping it.
NEAR_MISS_CUTOFF = 0.75


def warn_unmatched(log_fn, unmatched, team_map, cutoff=NEAR_MISS_CUTOFF):
    """Logs via `log_fn` only the subset of `unmatched` (a {raw_name: count}
    Counter/dict) that's a close spelling match to one of `team_map`'s
    normalized PL names -- i.e. plausibly a missing/wrong
    TEAM_NAME_OVERRIDES entry, not an expected non-PL opponent. Silently
    drops the rest; does nothing at all if nothing is close."""
    if not unmatched:
        return
    pl_names = set(team_map.keys())
    near_miss = {name: n for name, n in unmatched.items()
                 if difflib.get_close_matches(normalize_team_name(name), pl_names, n=1, cutoff=cutoff)}
    if not near_miss:
        return
    other = sum(unmatched.values()) - sum(near_miss.values())
    log_fn(f"{sum(near_miss.values())} fixture-sides had unmatched names close to a PL team "
           f"({near_miss}); add them to TEAM_NAME_OVERRIDES."
           + (f" ({other} other unmatched name(s) looked like expected non-PL opponents and were left alone.)"
              if other else ""))


class ExternalFixtures:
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

    def _cache_file(self, code):
        return self.cache_dir / f"{code}.json"

    def _cache_age_hours(self, f):
        return (time.time() - f.stat().st_mtime) / 3600

    @staticmethod
    def _read_cache(f):
        """None for a genuinely unavailable competition's sentinel marker,
        else the cached matches JSON."""
        data = json.loads(f.read_text())
        if isinstance(data, dict) and data.get("_unavailable"):
            return None
        return data

    def _write_unavailable(self, f):
        # Remembers "this competition isn't on your plan" for max_age_hours,
        # same as a successful fetch would be remembered -- otherwise a
        # permanently-403ing competition (e.g. Europa League on a free key)
        # retries on every single live run forever, which is exactly the
        # per-run network chatter this cache exists to avoid.
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"_unavailable": True}))

    def matches(self, code):
        """Raw matches JSON for one competition, or None if unavailable.

        Unlike api.py's FPL client (where every endpoint is mandatory, so a
        missing cache file in offline mode is a hard error), this data is an
        optional add-on and competitions routinely never get cached at all --
        e.g. a free-tier key permanently 403s on some of them. So a missing
        cache file degrades the same way a live 403 does (logged once,
        skipped), rather than raising and losing every OTHER competition's
        cached data along with it.

        A cache file younger than `max_age_hours` is reused even when not in
        --offline mode, so repeated `run`/`ask` invocations between deadlines
        don't hit the network every time -- only a stale (or missing) cache
        triggers a live fetch. A durable "not on your plan" response (403 or
        404) is itself cached as an unavailable-marker, so that doesn't retry
        every run either; a transient failure (429, a network error) is NOT
        cached that way, since it should just be retried next time. If a live
        fetch fails, a stale cache of real data is served anyway (better than
        nothing) -- only a cold cache actually returns None."""
        f = self._cache_file(code)

        if self.offline:
            if not f.exists():
                if code not in self._warned:
                    log(f"{code} has no cached data (never fetched, or unavailable on your plan) "
                        f"-- skipping. Run once without --offline to (re)try fetching it.")
                    self._warned.add(code)
                return None
            return self._read_cache(f)

        if f.exists() and self._cache_age_hours(f) < self.max_age_hours:
            return self._read_cache(f)

        if not self.api_key:
            # Can't refresh without a key -- a stale cache still beats nothing.
            return self._read_cache(f) if f.exists() else None

        try:
            r = self.session.get(f"{BASE_URL}competitions/{code}/matches",
                                  headers={"X-Auth-Token": self.api_key}, timeout=30)
            if r.status_code in (403, 404):
                if code not in self._warned:
                    tail = "using the stale cache instead." if f.exists() else \
                           "remembering that for a while so this doesn't retry every run."
                    log(f"{code} returned HTTP {r.status_code} (not on your plan, or doesn't exist) -- {tail}")
                    self._warned.add(code)
                if f.exists():
                    return self._read_cache(f)
                self._write_unavailable(f)
                return None
            if r.status_code == 429:
                if code not in self._warned:
                    log(f"{code} returned HTTP 429 (rate-limited) -- using the stale cache if there is "
                        f"one, will retry live next run.")
                    self._warned.add(code)
                return self._read_cache(f) if f.exists() else None
            r.raise_for_status()
        except requests.RequestException as e:
            if code not in self._warned:
                log(f"{code} request failed ({e}) -- using the stale cache if there is one.")
                self._warned.add(code)
            return self._read_cache(f) if f.exists() else None

        data = r.json()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data))
        return data

    def fetch_all(self, codes=None):
        codes = codes or [c["code"] for c in COMPETITIONS]
        return {c: m for c in codes if (m := self.matches(c)) is not None}


def extra_fixtures_frame(raw_by_code, team_map):
    """Flattens {code: raw_json} into one DataFrame[team, date, competition],
    one row per team per match (so a fixture contributes two rows). Unmatched
    team names are dropped and logged once with a count, never raised."""
    rows = []
    unmatched = Counter()
    for code, data in raw_by_code.items():
        for m in (data or {}).get("matches", []):
            dt = m.get("utcDate")
            if not dt:
                continue
            date = pd.Timestamp(dt)
            for side in ("homeTeam", "awayTeam"):
                side_info = m.get(side) or {}
                raw_name = side_info.get("name") or side_info.get("shortName") or ""
                key = normalize_team_name(raw_name)
                tid = team_map.get(key)
                if tid is None:
                    unmatched[raw_name] += 1
                    continue
                rows.append({"team": tid, "date": date, "competition": code})

    warn_unmatched(log, unmatched, team_map)

    return pd.DataFrame(rows, columns=["team", "date", "competition"])


def load(season, cache_dir, api_key=None, offline=False, codes=None):
    """Convenience entry point: fetch everything and return the flat frame
    __main__.py needs. Returns an empty frame (not an error) if there's no
    key, no cached data, or nothing matched -- every caller downstream treats
    an empty frame as "no signal"."""
    client = ExternalFixtures(cache_dir, api_key=api_key, offline=offline)
    raw = client.fetch_all(codes)
    if not raw:
        return pd.DataFrame(columns=["team", "date", "competition"])
    return extra_fixtures_frame(raw, build_team_map(season))
