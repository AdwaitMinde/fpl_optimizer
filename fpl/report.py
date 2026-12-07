import json

import pandas as pd

from .config import CHIP_LABEL, POS_NAME
from .model import yellow_card_risk


class Fmt:
    def __init__(self, season):
        self.p = season.players
        self.teams = season.team_names

    def name(self, pid):
        return self.p.at[pid, "web_name"]

    def full(self, pid):
        r = self.p.loc[pid]
        return f"{r.web_name} ({self.teams.get(r.team, r.team)} {POS_NAME[r.element_type]} £{r.now_cost:.1f})"

    def team(self, pid):
        return self.teams.get(self.p.at[pid, "team"], "")


def _table(df, floatfmt=".2f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


def _reasons_for(season, proj, pid, yellow_risk=None):
    """The 'check before the deadline' reasons for one player: status/news
    flags, general rotation risk, suspension risk, and (when present) the
    fixture-congestion signal from congestion.py. Shared with ask.py so both
    surfaces explain a player the same way."""
    p = season.players
    gw = season.next_gw
    r = p.loc[pid]
    pstart = proj.params.at[pid, "p_start"]
    reasons = []
    if r.status != "a":
        chance = r.chance_of_playing_next_round
        reasons.append(f"status '{r.status}'" + (f", {int(chance)}% to play" if chance == chance else ""))
    if r.news:
        reasons.append(f"news: {r.news}")
    yellow_risk = yellow_card_risk(season) if yellow_risk is None else yellow_risk
    if pid in yellow_risk:
        n, threshold = yellow_risk[pid]
        reasons.append(f"one booking from a ban ({n}/{threshold} league yellows)")
    if pstart < 0.6 and proj.xp.at[pid, gw] > 0:
        reasons.append(f"rotation risk, starts {pstart:.0%} of games")
    row = proj.rows[(proj.rows["player"] == pid) & (proj.rows["gw"] == gw)]
    if len(row):
        rr = row.iloc[0]
        if rr.cong_category != "none" and abs(rr.cong_mult - 1.0) > 0.05:
            team = season.team_names.get(r.team, r.team)
            when = {"congested": "before", "resting": "after", "both": "before and after"}[rr.cong_category]
            reasons.append(
                f"fixture congestion ({team} has a cup/Europe match {when} GW{gw}): "
                f"starts {rr.cong_rate_congested:.0%} of '{rr.cong_category}' weeks vs {rr.cong_rate_normal:.0%} "
                f"normally (x{rr.cong_mult:.2f}, {rr.cong_source}-level evidence)"
            )
    return reasons


def _flags(season, proj, pids):
    out = []
    yellow_risk = yellow_card_risk(season)
    for pid in pids:
        reasons = _reasons_for(season, proj, pid, yellow_risk)
        if reasons:
            out.append(f"- **{season.players.at[pid, 'web_name']}**: " + "; ".join(reasons))
    return out


def _rotation_risk(season, proj, squad, cong=None, threshold=0.95):
    """Squad players whose combined congestion/resting multiplier (see
    congestion.py's module docstring) is below `threshold` this GW, with
    the specific fixture(s) -- competition and date -- that caused it. A
    player can be flagged by the look-back effect, the look-ahead one, or
    both at once; every contributing fixture is listed.

    `cong` defaults to proj.congestion -- the dict actually applied to the
    projection. Pass it explicitly to show this as info even when
    congestion wasn't applied (proj.congestion is None, e.g. --congestion
    wasn't passed to `run`/`ask`): the multiplier shown is then what WOULD
    have applied, computed straight from `cong`, not read off proj.rows
    (which stays the untouched no-op in that case)."""
    gw = season.next_gw
    cong = proj.congestion if cong is None else cong
    flagged = (cong or {}).get("flagged", {})
    effects = (cong or {}).get("effects", {})
    out = []
    for pid in squad:
        team = season.players.at[pid, "team"]
        is_c = (team, gw) in flagged.get("congested", {})
        is_r = (team, gw) in flagged.get("resting", {})
        if not is_c and not is_r:
            continue
        category = "both" if (is_c and is_r) else "congested" if is_c else "resting"
        cat_eff = effects.get(category)
        mult = float(cat_eff.at[pid, "mult"]) if cat_eff is not None and pid in cat_eff.index else 1.0
        if mult >= threshold:
            continue
        causes = []
        for direction in ("congested", "resting"):
            for comp, date in flagged.get(direction, {}).get((team, gw), []):
                causes.append(f"{comp} ({pd.Timestamp(date).date()})")
        out.append({"player": pid, "multiplier": mult, "cause": ", ".join(dict.fromkeys(causes)) or "unknown"})
    return out


def build(season, state, proj, plan, baseline, chip_recs, chip_grid, captains, trend, settings, backtest_text=None,
          overrides_applied=None, congestion=None, congestion_applied=False):
    f = Fmt(season)
    gw = season.next_gw
    gws = list(proj.xp.columns)
    deadline = season.events.loc[season.events["id"] == gw, "deadline_time"].iloc[0]
    w0 = plan.weeks[0]
    L = []

    L.append(f"# GW{gw} plan: {state.name}")
    L.append("")
    L.append(f"Deadline {deadline} | Overall rank {state.overall_rank or '-'} | Points {state.total_points or '-'} | "
             f"Bank £{state.bank:.1f} | Free transfers {state.ft} ({state.ft_source}) | Horizon GW{gws[0]}-{gws[-1]}")
    L.append("")

    if overrides_applied:
        L.append("## Overrides in effect")
        L.append("")
        L.extend(f"- {line}" for line in overrides_applied)
        L.append("")

    # this week
    L.append(f"## This week (GW{gw})")
    L.append("")
    if w0.chip:
        L.append(f"**Chip: {CHIP_LABEL[w0.chip]}**")
        L.append("")
    if w0.buys:
        for out_id, in_id in zip(sorted(w0.sells, key=lambda p: season.players.at[p, "element_type"]),
                                 sorted(w0.buys, key=lambda p: season.players.at[p, "element_type"])):
            L.append(f"- OUT {f.full(out_id)} (sells £{state.sell_price.get(out_id, season.players.at[out_id, 'now_cost']):.1f})"
                     f"  ->  IN {f.full(in_id)}")
        if w0.hits:
            L.append(f"- Hit: -{4 * w0.hits}")
    else:
        L.append(f"- No transfer. Roll it (you'll have {plan.weeks[1].ft_before if len(plan.weeks) > 1 else '?'} FT next week).")
    gain = sum(w.xp for w in plan.weeks) - sum(w.xp for w in baseline.weeks)
    L.append(f"- This plan vs making no transfers for {len(gws)} GWs: **{gain:+.1f} xP** (net of hits)")
    L.append(f"- Projected GW{gw} points: **{w0.xp:.1f}**")
    L.append("")
    L.append(f"**Captain:** {f.name(w0.captain)} ({proj.xp.at[w0.captain, gw]:.2f} xP)  |  **Vice:** {f.name(w0.vice)}")
    L.append("")

    xi = pd.DataFrame([{
        "pos": POS_NAME[season.players.at[p, "element_type"]], "player": f.name(p), "team": f.team(p),
        "xP": proj.xp.at[p, gw], "start%": proj.params.at[p, "p_start"] * 100,
    } for p in w0.lineup])
    L.append("Starting XI")
    L.append("")
    L.append(_table(xi, ".1f"))
    L.append("")
    L.append("Bench (in order): " + ", ".join(f"{f.name(p)} ({proj.xp.at[p, gw]:.1f})" for p in w0.bench))
    L.append("")

    flags = _flags(season, proj, list(dict.fromkeys(w0.lineup + w0.bench[:2] + w0.buys)))
    L.append("## Check before the deadline")
    L.append("")
    L.extend(flags or ["- Nothing flagged. Still check press conferences for late injury news."])
    L.append("")

    risk = _rotation_risk(season, proj, state.squad, cong=congestion)
    L.append("## Rotation risk this GW")
    L.append("")
    if not congestion_applied:
        L.append("_Info only -- not applied to the projections above (pass `--congestion` to enable; "
                 "see CLAUDE.md for why it's off by default)._")
        L.append("")
    if risk:
        risk_df = pd.DataFrame([{
            "player": f.name(r["player"]), "team": f.team(r["player"]),
            "multiplier": r["multiplier"], "cause": r["cause"],
        } for r in risk]).sort_values("multiplier")
        L.append(_table(risk_df, ".2f"))
    else:
        L.append("- Nothing flagged this GW.")
    L.append("")

    # horizon
    L.append("## Transfer plan across the horizon")
    L.append("")
    rows = []
    for w in plan.weeks:
        rows.append({
            "GW": w.gw,
            "chip": CHIP_LABEL.get(w.chip, "") if w.chip else "",
            "FT": w.ft_before,
            "out": ", ".join(f.name(p) for p in w.sells) or "-",
            "in": ", ".join(f.name(p) for p in w.buys) or "-",
            "hits": -4 * w.hits if w.hits else 0,
            "bank": w.bank_after,
            "captain": f.name(w.captain),
            "xP": w.xp,
        })
    L.append(_table(pd.DataFrame(rows), ".1f"))
    L.append("")
    L.append("Only this week's moves are a commitment. The rest re-plans every run as news and prices change.")
    L.append("")

    # chips
    L.append("## Chips")
    L.append("")
    if chip_recs:
        recs = pd.DataFrame([{
            "chip": CHIP_LABEL[r["chip"]], "window": f"GW{r['start']}-{r['window_end']}",
            "call": r["action"], "reason": r["why"],
        } for r in chip_recs])
        L.append(_table(recs))
        L.append("")
    else:
        L.append("No chips left.")
        L.append("")
    if chip_grid is not None and len(chip_grid):
        g = chip_grid.assign(label=[f"{CHIP_LABEL[c]} (GW{s}-{e})" for c, s, e in
                                    zip(chip_grid["chip"], chip_grid["start"], chip_grid["window_end"])])
        grid = g.pivot_table(index="label", columns="gw", values="gain")
        grid = grid.map(lambda v: "" if v != v else f"{v:+.1f}")
        grid.columns = [f"GW{c}" for c in grid.columns]
        L.append("xP gain vs no chip, by GW played (horizon only, net of hits):")
        L.append("")
        L.append(grid.reset_index(names="chip").to_markdown(index=False))
        L.append("")
    outlook = trend.get("outlook") if isinstance(trend, dict) else None
    if outlook:
        L.append("Blank and double gameweeks on the current fixture list:")
        L.append("")
        for o in outlook:
            parts = []
            if o["double"]:
                parts.append("DGW: " + ", ".join(map(str, o["double"])))
            if o["blank"]:
                parts.append("blank: " + ", ".join(map(str, o["blank"])))
            L.append(f"- GW{o['gw']}: " + " | ".join(parts))
        L.append("")

    # captaincy
    cap_df, safe, upside, blank_pairs = captains
    L.append(f"## Captaincy (GW{gw})")
    L.append("")
    if len(cap_df):
        show = cap_df.assign(haul=cap_df["haul"] * 100, blank=cap_df["blank"] * 100,
                             in_xi=["yes" if v else "" for v in cap_df["in_xi"]])
        show = show[["name", "team", "xp", "haul", "blank", "p90", "owned", "in_xi"]]
        show.columns = ["player", "team", "xP", "P(10+) %", "P(<=2) %", "90th pct", "owned %", "in XI"]
        L.append(_table(show, ".1f"))
        L.append("")
        L.append(f"- Safe pick (highest xP): **{f.name(safe)}**")
        if upside != safe:
            L.append(f"- Upside pick (within 1 xP, best haul odds): **{f.name(upside)}**. "
                     "Worth it if you're chasing rank and they're lower owned.")
        for pid, pct in sorted(blank_pairs.items(), key=lambda kv: -kv[1]):
            L.append(f"- {f.name(safe)} + {f.name(pid)} (same team) both blank together: {pct:.0%} of simulations.")
        L.append("")

    # trends
    horizon_xp = proj.xp.sum(axis=1)
    relevant = set(horizon_xp.nlargest(150).index) | set(state.squad) | set(w0.buys)
    t = {k: v[v.index.isin(relevant)] for k, v in trend["summary"].items()}
    L.append("## Transfer trends")
    L.append("")
    planned_in, planned_out = set(w0.buys), set(w0.sells)
    risers = t["risers"]
    warn_in = [p for p in planned_in if p in set(risers.head(15).index)]
    warn_out = [p for p in planned_out if p in set(t["fallers"].head(15).index)]
    for p in warn_in:
        L.append(f"- {f.name(p)} is near the top of price-rise pressure. Buying before the deadline night is fine, earlier is safer.")
    for p in warn_out:
        L.append(f"- {f.name(p)} is under price-drop pressure. Sell early to protect value.")

    def tr_table(df):
        out = df.assign(team=df["team"].map(season.team_names), pos=df["element_type"].map(POS_NAME))
        out = out.assign(pressure=out["pressure"] * 100, xp=out.index.map(horizon_xp),
                         yours=["yes" if p in state.squad else "" for p in out.index])
        out = out[["web_name", "team", "pos", "now_cost", "selected_by_percent", "net_event", "pressure", "xp", "yours"]]
        out.columns = ["player", "team", "pos", "£", "owned %", "net transfers (GW)", "pressure %", "xP horizon", "owned by you"]
        return _table(out, ".1f")

    L.append("")
    L.append("Pressure = net transfers this GW / current owners. Only players in the top 150 by horizon xP or in your squad.")
    L.append("")
    L.append("Most likely to rise")
    L.append("")
    L.append(tr_table(risers.head(8)))
    L.append("")
    L.append("Most likely to fall")
    L.append("")
    L.append(tr_table(t["fallers"].head(8)))
    L.append("")

    # fixtures
    st = proj.strength
    fx = proj.rows.drop_duplicates(["team", "fixture"]).groupby("team").agg(gf=("gf", "sum"), ga=("ga", "sum"), n=("fixture", "count"))
    fx["team"] = fx.index.map(season.team_names)
    fx = fx.sort_values("gf", ascending=False)
    L.append(f"## Fixture outlook GW{gws[0]}-{gws[-1]} (model goals for / against, summed)")
    L.append("")
    L.append(_table(fx[["team", "n", "gf", "ga"]].rename(columns={"n": "games", "gf": "xG for", "ga": "xG against"})))
    L.append("")

    # squad xp
    squad = pd.DataFrame([{"player": f.name(p), "pos": POS_NAME[season.players.at[p, "element_type"]],
                           **{f"GW{g}": proj.xp.at[p, g] for g in gws}, "total": proj.xp.loc[p].sum()}
                          for p in state.squad]).sort_values("total", ascending=False)
    L.append("## Your squad, projected")
    L.append("")
    L.append(_table(squad, ".1f"))
    L.append("")

    top = proj.xp.sum(axis=1).nlargest(25)
    best = pd.DataFrame([{"player": f.name(p), "team": f.team(p), "pos": POS_NAME[season.players.at[p, "element_type"]],
                          "£": season.players.at[p, "now_cost"], "xP horizon": v,
                          "xP/£m": v / season.players.at[p, "now_cost"]} for p, v in top.items()])
    L.append("## Top 25 players by horizon xP")
    L.append("")
    L.append(_table(best, ".1f"))
    L.append("")

    if backtest_text:
        L.append("## Model accuracy (walk-forward backtest)")
        L.append("")
        L.append("```")
        L.append(backtest_text)
        L.append("```")
        L.append("")

    L.append("## Review this with Claude")
    L.append("")
    L.append("Paste this report and ask: *\"Check this plan against the latest press conferences and injury news. "
             "Is anything in the XI, the transfers or the captain pick wrong because of something the model can't see?\"*")
    L.append("")
    L.append(f"<sub>Settings: decay {settings.decay}, FT value {settings.ft_value}, transfer penalty "
             f"{settings.transfer_penalty}, max hits/GW {settings.max_hits}. Model: home adv {st.home:.2f}, "
             f"league avg {st.mu:.2f} goals per team per match.</sub>")
    return "\n".join(L) + "\n"


def plan_json(season, state, plan, proj):
    f = Fmt(season)
    weeks = []
    for w in plan.weeks:
        weeks.append({
            "gw": w.gw, "chip": w.chip, "hits": w.hits, "ft_before": w.ft_before, "bank_after": w.bank_after,
            "out": [f.name(p) for p in w.sells], "in": [f.name(p) for p in w.buys],
            "captain": f.name(w.captain), "vice": f.name(w.vice),
            "xi": [f.name(p) for p in w.lineup], "bench": [f.name(p) for p in w.bench], "xp": round(w.xp, 2),
        })
    return json.dumps({"team": state.name, "next_gw": season.next_gw, "ft": state.ft, "bank": state.bank,
                       "weeks": weeks}, indent=2)
