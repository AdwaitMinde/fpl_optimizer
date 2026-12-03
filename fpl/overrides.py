"""Manual overrides, typed in by hand from press conferences and team news.

Deliberately not automated news fetching (see CLAUDE.md) -- this is just a
structured place to write down what you already know, so it feeds the model
instead of only living in your head. `--no-overrides` ignores the file
entirely; a missing file is also a no-op, not an error.
"""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .names import resolve_players


@dataclass
class Overrides:
    availability: dict = field(default_factory=dict)   # player id -> {gw or "next": chance 0-100}
    start_prob: dict = field(default_factory=dict)      # player id -> probability 0-1
    penalties: dict = field(default_factory=dict)       # team id -> ordered list of player ids
    ban: tuple = ()
    lock: tuple = ()
    applied: list = field(default_factory=list)         # human-readable lines for the report


def _resolve_team(season, name):
    n = str(name).strip().lower()
    for tid, row in season.teams.iterrows():
        if n in (str(row.get("name", "")).lower(), str(row.get("short_name", "")).lower()):
            return tid
    raise SystemExit(f"Overrides: couldn't find team '{name}'. Use the FPL short name (e.g. 'ARS').")


def load(season, path=None, enabled=True):
    path = Path(path) if path else None
    if not enabled or path is None or not path.exists():
        return Overrides()

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    name = lambda pid: season.players.at[pid, "web_name"]  # noqa: E731
    applied = []

    availability = {}
    for player, val in (raw.get("availability") or {}).items():
        pid = resolve_players(season, [player])[0]
        if isinstance(val, dict):
            per_gw = {("next" if str(g).lower() == "next" else int(g)): float(c) for g, c in val.items()}
            availability[pid] = per_gw
            applied.append(f"{name(pid)}: availability override {per_gw}")
        else:
            availability[pid] = {"next": float(val)}
            applied.append(f"{name(pid)}: availability override {float(val):.0f}% next GW")

    start_prob = {}
    for player, val in (raw.get("start_prob") or {}).items():
        pid = resolve_players(season, [player])[0]
        start_prob[pid] = float(val)
        applied.append(f"{name(pid)}: start probability override {float(val):.0%}")

    penalties = {}
    for team, takers in (raw.get("penalties") or {}).items():
        tid = _resolve_team(season, team)
        ids = list(resolve_players(season, takers))
        penalties[tid] = ids
        label = season.team_names.get(tid, str(team))
        applied.append(f"{label} penalties: " + " > ".join(name(p) for p in ids))

    ban = resolve_players(season, raw.get("ban") or [])
    lock = resolve_players(season, raw.get("lock") or [])
    if ban:
        applied.append("Banned: " + ", ".join(name(p) for p in ban))
    if lock:
        applied.append("Locked: " + ", ".join(name(p) for p in lock))

    return Overrides(availability, start_prob, penalties, ban, lock, applied)
