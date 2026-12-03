"""Transfer trends and price pressure.

Price changes are driven by net transfers relative to ownership. FPL doesn't
publish the thresholds, so this ranks players by pressure instead of
predicting exact changes. Every run saves a snapshot, which lets later runs
measure net transfers since the previous one.
"""
from datetime import datetime, timezone

import pandas as pd

COLS = ["id", "now_cost", "selected_by_percent", "transfers_in_event", "transfers_out_event", "cost_change_event"]


def save_snapshot(players, snapshot_dir, gw):
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc)
    df = players[COLS].copy()
    df["ts"] = ts
    df["gw"] = gw
    path = snapshot_dir / f"{ts:%Y%m%d_%H%M}.parquet"
    df.to_parquet(path, index=False)
    return path


def _previous(snapshot_dir, exclude=None):
    files = sorted(f for f in snapshot_dir.glob("*.parquet") if f != exclude)
    return pd.read_parquet(files[-1]) if files else None


def trends(season, snapshot_dir, current_snapshot=None):
    p = season.players.copy()
    owners = (p["selected_by_percent"] / 100 * season.total_players).clip(lower=1000)
    p["net_event"] = p["transfers_in_event"] - p["transfers_out_event"]
    p["pressure"] = p["net_event"] / owners

    prev = _previous(snapshot_dir, exclude=current_snapshot)
    if prev is not None:
        prev = prev.set_index("id")
        same_gw = "gw" in prev and prev["gw"].iloc[0] == season.next_gw
        prev_net = prev["transfers_in_event"] - prev["transfers_out_event"]
        # the event counters reset at each deadline
        base = p.index.map(prev_net).fillna(0) if same_gw else 0
        p["net_since_last"] = p["net_event"] - base
    else:
        p["net_since_last"] = float("nan")

    cols = ["web_name", "team", "element_type", "now_cost", "selected_by_percent",
            "net_event", "pressure", "net_since_last", "cost_change_event"]
    return p[cols]


def summary(tr):
    return {
        "risers": tr.sort_values("pressure", ascending=False),
        "fallers": tr.sort_values("pressure"),
        "in": tr.sort_values("net_event", ascending=False),
        "out": tr.sort_values("net_event"),
    }
