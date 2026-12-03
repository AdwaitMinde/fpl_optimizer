from dataclasses import dataclass, field

from .config import MAX_FT


@dataclass
class EntryState:
    team_id: int
    name: str
    squad: list
    bank: float
    ft: int
    ft_source: str
    sell_price: dict
    chips_used: list = field(default_factory=list)
    overall_rank: int | None = None
    total_points: int | None = None
    value: float | None = None


def _sell_price(buy, now):
    # selling price: half the profit, rounded down to 0.1m
    buy_t, now_t = round(buy * 10), round(now * 10)
    if now_t <= buy_t:
        return now
    return (buy_t + (now_t - buy_t) // 2) / 10


def free_transfers(history_rows, started_event, chips_by_event):
    ft = 1
    for row in sorted(history_rows, key=lambda r: r["event"]):
        ev = row["event"]
        if ev <= started_event:
            ft = 1
            continue
        if chips_by_event.get(ev) in ("wildcard", "freehit"):
            continue  # transfers are kept when these are played
        used = row.get("event_transfers", 0)
        ft = min(MAX_FT, max(ft - used, 0) + 1)
    return ft


def load_entry(api, season, team_id, ft=None, bank=None):
    entry = api.entry(team_id)
    hist = api.entry_history(team_id)
    transfers = api.entry_transfers(team_id)

    gw = season.current_gw
    picks = api.picks(team_id, gw)
    if picks.get("active_chip") == "freehit" and gw > 1:
        picks = api.picks(team_id, gw - 1)  # squad reverts after a free hit
    squad = [p["element"] for p in picks["picks"]]

    chips_used = [(c["name"], c["event"]) for c in hist.get("chips", [])]
    chips_by_event = {e: n for n, e in chips_used}
    rows = hist.get("current", [])
    started = entry.get("started_event", 1)

    if ft is None:
        ft_val, ft_src = free_transfers(rows, started, chips_by_event), "computed"
    else:
        ft_val, ft_src = ft, "manual"

    last = max(rows, key=lambda r: r["event"]) if rows else {}
    bank_val = bank if bank is not None else last.get("bank", 0) / 10

    fh_events = {e for n, e in chips_used if n == "freehit"}
    bought = {}
    for t in sorted(transfers, key=lambda t: (t["event"], t.get("time", ""))):
        if t["event"] in fh_events:
            continue
        bought[t["element_in"]] = t["element_in_cost"] / 10

    h = season.history
    start_price = {}
    if len(h):
        first = h[h["round"] == started]
        start_price = (first.groupby("element")["value"].first() / 10).to_dict()

    sell = {}
    for pid in squad:
        now = season.players.at[pid, "now_cost"]
        buy = bought.get(pid, start_price.get(pid, now))
        sell[pid] = _sell_price(buy, now)

    return EntryState(
        team_id=team_id,
        name=entry.get("name", str(team_id)),
        squad=squad,
        bank=bank_val,
        ft=ft_val,
        ft_source=ft_src,
        sell_price=sell,
        chips_used=chips_used,
        overall_rank=entry.get("summary_overall_rank"),
        total_points=entry.get("summary_overall_points"),
        value=last.get("value", 0) / 10 if last else None,
    )
