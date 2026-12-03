import os
import sys
from pathlib import Path

import pytest

DATA = Path("/tmp/fpl_pytest")
os.environ["FPL_DATA_DIR"] = str(DATA)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_api  # noqa: E402
from fpl.api import FPL  # noqa: E402
from fpl.data import load_season  # noqa: E402
from fpl.model import project  # noqa: E402
from fpl.squad import load_entry  # noqa: E402


@pytest.fixture(scope="module")
def world():
    if not (DATA / "raw" / "bootstrap-static.json").exists():
        fake_api.main(DATA)
    api = FPL(DATA / "raw", offline=True)
    season = load_season(api)
    state = load_entry(api, season, fake_api.TEAM_ID)
    proj = project(season, range(season.next_gw, season.next_gw + 4))
    return season, state, proj
