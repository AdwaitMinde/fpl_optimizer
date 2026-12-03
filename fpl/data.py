from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import DEFAULT_CHIPS, DEFAULT_SCORING

HISTORY_NUMERIC = [
    "minutes", "goals_scored", "assists", "clean_sheets", "goals_conceded",
    "saves", "bonus", "bps", "yellow_cards", "red_cards", "starts",
    "expected_goals", "expected_assists", "expected_goals_conceded",
    "defensive_contribution", "total_points", "value", "round",
]

POS_KEYS = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4, "1": 1, "2": 2, "3": 3, "4": 4}


@dataclass
class Season:
    players: pd.DataFrame
    teams: pd.DataFrame
    events: pd.DataFrame
    fixtures: pd.DataFrame
    history: pd.DataFrame
    scoring: dict
    chips: list
    total_players: int
    next_gw: int | None
    current_gw: int
    has_dc_data: bool = False
    team_names: dict = field(default_factory=dict)

    def name(self, pid):
        return self.players.at[pid, "web_name"]


def _by_pos(value, default):
    if isinstance(value, dict):
        out = dict(default)
        for k, v in value.items():
            if str(k) in POS_KEYS:
                out[POS_KEYS[str(k)]] = v
        return out
    if isinstance(value, (int, float)):
        return {p: value for p in default}
    return dict(default)


def parse_scoring(game_config):
    s = (game_config or {}).get("scoring", {}) or {}
    d = DEFAULT_SCORING
    out = {
        "short_play": s.get("short_play", d["short_play"]),
        "long_play": s.get("long_play", d["long_play"]),
        "goals": _by_pos(s.get("goals_scored"), d["goals"]),
        "assist": s.get("assists", d["assist"]),
        "clean_sheet": _by_pos(s.get("clean_sheets"), d["clean_sheet"]),
        "conceded_per_2": _by_pos(s.get("goals_conceded"), d["conceded_per_2"]),
        "saves_per_3": s.get("saves", d["saves_per_3"]),
        "yellow": s.get("yellow_cards", d["yellow"]),
        "red": s.get("red_cards", d["red"]),
        "dc_points": _by_pos(s.get("defensive_contribution"), d["dc_points"]),
        "dc_threshold": dict(d["dc_threshold"]),
    }
    # assists sometimes comes through as a per-position dict
    if isinstance(out["assist"], dict):
        out["assist"] = _by_pos(out["assist"], {1: 3, 2: 3, 3: 3, 4: 3})[3]
    return out


def _players_frame(elements):
    df = pd.DataFrame(elements)
    keep = [
        "id", "web_name", "first_name", "second_name", "team", "element_type",
        "now_cost", "status", "chance_of_playing_next_round", "selected_by_percent",
        "transfers_in_event", "transfers_out_event", "cost_change_event",
        "cost_change_start", "news", "form", "ep_next", "total_points", "minutes",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()
    df["now_cost"] = df["now_cost"] / 10
    for c in ["selected_by_percent", "form", "ep_next"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["chance_of_playing_next_round"] = pd.to_numeric(
        df.get("chance_of_playing_next_round"), errors="coerce"
    )
    df["news"] = df.get("news", "").fillna("")
    return df.set_index("id", drop=False)


def _history_frame(summaries, fixtures):
    rows = []
    for pid, s in summaries.items():
        for r in s.get("history", []):
            r = dict(r)
            r["element"] = pid
            rows.append(r)
    if not rows:
        return pd.DataFrame(columns=["element", "fixture", "round", "team"] + HISTORY_NUMERIC)

    h = pd.DataFrame(rows)
    for c in HISTORY_NUMERIC:
        if c in h:
            h[c] = pd.to_numeric(h[c], errors="coerce").fillna(0.0)
        else:
            h[c] = np.nan if c == "defensive_contribution" else 0.0

    if "starts" not in rows[0]:
        h["starts"] = (h["minutes"] >= 60).astype(float)

    fx = fixtures.set_index("id")[["team_h", "team_a"]]
    h = h.join(fx, on="fixture")
    h["team"] = np.where(h["was_home"].astype(bool), h["team_h"], h["team_a"])
    h["round"] = h["round"].astype(int)
    return h.drop(columns=["team_h", "team_a"])


def load_season(api, with_history=True):
    bs = api.bootstrap()
    players = _players_frame(bs["elements"])
    teams = pd.DataFrame(bs["teams"]).set_index("id", drop=False)
    events = pd.DataFrame(bs["events"])

    fixtures = pd.DataFrame(api.fixtures())
    fixtures["event"] = pd.to_numeric(fixtures["event"], errors="coerce")
    fixtures["finished"] = fixtures["finished"].fillna(False).astype(bool)

    history = pd.DataFrame()
    if with_history:
        summaries = api.players(players["id"].tolist())
        history = _history_frame(summaries, fixtures)

    nxt = events.loc[events["is_next"].fillna(False), "id"]
    next_gw = int(nxt.iloc[0]) if len(nxt) else None
    cur = events.loc[events["is_current"].fillna(False), "id"]
    current_gw = int(cur.iloc[0]) if len(cur) else (next_gw - 1 if next_gw else 38)

    chips = bs.get("chips") or DEFAULT_CHIPS
    chips = [
        {"name": c["name"], "start_event": c.get("start_event", 1), "stop_event": c.get("stop_event", 38)}
        for c in chips
        if c.get("name") in ("wildcard", "freehit", "bboost", "3xc")
    ] or DEFAULT_CHIPS

    has_dc = bool(len(history)) and history["defensive_contribution"].notna().any()

    return Season(
        players=players,
        teams=teams,
        events=events,
        fixtures=fixtures,
        history=history,
        scoring=parse_scoring(bs.get("game_config")),
        chips=chips,
        total_players=int(bs.get("total_players", 10_000_000)),
        next_gw=next_gw,
        current_gw=current_gw,
        has_dc_data=has_dc,
        team_names=teams["short_name"].to_dict() if "short_name" in teams else {},
    )
