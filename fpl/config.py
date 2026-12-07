import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path):
    """Minimal .env loader so API keys (FOOTBALL_DATA_API_KEY, etc.) don't
    have to be retyped into the shell every run. Doesn't override a value
    already set in the real environment. No new dependency -- just
    KEY=value lines, '#' comments, optional quotes."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.environ.get("FPL_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
REPORT_DIR = Path(os.environ.get("FPL_REPORT_DIR", ROOT / "reports"))
OVERRIDES_PATH = Path(os.environ.get("FPL_OVERRIDES_PATH", ROOT / "overrides.yaml"))

POS_NAME = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

SQUAD_COUNT = {1: 2, 2: 5, 3: 5, 4: 3}
XI_MIN = {1: 1, 2: 3, 3: 2, 4: 1}
XI_MAX = {1: 1, 2: 5, 3: 5, 4: 3}
MAX_PER_CLUB = 3
MAX_FT = 5
HIT_COST = 4

# Guards against a thin sample producing a degenerate congestion/resting
# multiplier (congestion.py). Lives here rather than in congestion.py
# itself because model.py also needs it (to clip the combined look-back x
# look-ahead multiplier) and congestion.py already imports from model.py --
# importing congestion.py back from model.py would be circular.
MULT_CLIP = (0.5, 1.15)

# Shrinks a congestion/resting multiplier toward 1.0 by how many category
# weeks it was actually fit from: mult_shrunk = 1 + (mult - 1) * n / (n + K).
# Pre-registered at K=5 for the one-shot GW5-13 shrunk-vs-raw backtest
# comparison in congestion.py/CLAUDE.md -- not tuned after seeing results.
CONGESTION_SHRINK_K = 5

# Automatic-ban cut-offs: (gameweek cut-off, cumulative league yellow cards
# that trigger a ban if reached by then). These shift occasionally -- this
# season's figures haven't been independently confirmed, so check them
# against the current FA/PL disciplinary rules before trusting the "one
# booking from a ban" flag.
YELLOW_BAN_THRESHOLDS = [(19, 5), (32, 10)]
# How much to discount a player's availability for the GW after a likely
# booking, when --suspension-risk is passed (off by default -- see
# model.project()). 0.9 = a modest 10% cut, not a hard zero-out, since a
# yellow this close to a threshold is a real possibility, not a certainty.
SUSPENSION_RISK_CUT = 0.9

# Penalty estimate used for overrides.penalties (model.py). The FPL API has
# no field for penalties awarded/scored per team -- only penalties_missed
# and penalties_saved per player -- so there's no history to fit a
# team-specific rate from; PENS_PER_MATCH is a flat league-wide prior
# instead. ~0.27 is the commonly-cited recent-seasons EPL figure, but that's
# penalties awarded per FIXTURE (both teams combined), not per team --
# model.py applies this per team (PENS_PER_MATCH * that team's own
# att_mult), so using 0.27 directly here would imply ~0.54 penalties per
# fixture once both teams' att_mult average out to ~1, roughly double the
# real rate. Halved to get the per-team figure; confirm/adjust for this
# season if either number has drifted. PEN_CONVERSION is goals scored per
# penalty taken (penalty conversion rate), also a league-wide figure.
PENS_PER_MATCH = 0.135
PEN_CONVERSION = 0.78
# How much of the forward penalty estimate to assume is *already* baked into
# a named taker's historical xg90, and so should be backed out of it before
# adding the explicit penalty component (see model.py project()). Used to be
# biased low (0.25) as a blunt hedge against guessing wrong on a brand-new
# taker with ~0 real penalty history to back out -- but `overrides.pen_since`
# now handles that directly (it scales the correction by how much of the
# player's own weighted history actually falls after `since`, so a
# just-named taker gets correspondingly little backed out on its own). With
# that in place, 1.0 -- backing out the full forward estimate -- is the
# right default for an *established* taker (since=None): it nets close to
# zero against the forward estimate for a typical high-minutes player on a
# roughly neutral fixture, rather than leaving a deliberate, undiscounted
# double-count sitting there on purpose.
PEN_HISTORY_DISCOUNT = 1.0

# Fallbacks only. The real values are read from bootstrap-static game_config
# whenever the API provides them.
DEFAULT_SCORING = {
    "short_play": 1,
    "long_play": 2,
    "goals": {1: 10, 2: 6, 3: 5, 4: 4},
    "assist": 3,
    "clean_sheet": {1: 4, 2: 4, 3: 1, 4: 0},
    "conceded_per_2": {1: -1, 2: -1, 3: 0, 4: 0},
    "saves_per_3": 1,
    "yellow": -1,
    "red": -3,
    "dc_points": {1: 0, 2: 2, 3: 2, 4: 2},
    "dc_threshold": {1: 999, 2: 10, 3: 12, 4: 12},
}

# chip windows if bootstrap doesn't list them (2025/26 onwards: one set per half)
DEFAULT_CHIPS = [
    {"name": n, "start_event": s, "stop_event": e}
    for s, e in [(1, 19), (20, 38)]
    for n in ("wildcard", "freehit", "bboost", "3xc")
]

CHIP_LABEL = {
    "wildcard": "Wildcard",
    "freehit": "Free Hit",
    "bboost": "Bench Boost",
    "3xc": "Triple Captain",
}
