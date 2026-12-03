import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://fantasy.premierleague.com/api/"


class FPL:
    """Thin client over the public FPL endpoints.

    Every response is written to cache_dir using the endpoint path, so a later
    run with offline=True replays exactly what was fetched.
    """

    def __init__(self, cache_dir, offline=False):
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        self.session = requests.Session()
        retry = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
        self.session.headers["User-Agent"] = "Mozilla/5.0 (fpl-optimizer)"

    def _cache_file(self, path):
        return self.cache_dir / (path.strip("/") + ".json")

    def get(self, path):
        f = self._cache_file(path)
        if self.offline:
            if not f.exists():
                raise FileNotFoundError(f"{f} is not cached. Run once without --offline.")
            return json.loads(f.read_text())

        r = self.session.get(BASE_URL + path, timeout=30)
        r.raise_for_status()
        data = r.json()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data))
        return data

    def bootstrap(self):
        return self.get("bootstrap-static/")

    def fixtures(self):
        return self.get("fixtures/")

    def player(self, pid):
        return self.get(f"element-summary/{pid}/")

    def players(self, ids, workers=6):
        with ThreadPoolExecutor(workers) as pool:
            return dict(zip(ids, pool.map(self.player, ids)))

    def entry(self, team_id):
        return self.get(f"entry/{team_id}/")

    def entry_history(self, team_id):
        return self.get(f"entry/{team_id}/history/")

    def entry_transfers(self, team_id):
        return self.get(f"entry/{team_id}/transfers/")

    def picks(self, team_id, gw):
        return self.get(f"entry/{team_id}/event/{gw}/picks/")
