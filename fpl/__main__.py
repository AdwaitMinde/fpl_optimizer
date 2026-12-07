import argparse
import os
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import pandas as pd

from . import ask, backtest, chips, congestion, espn, external, overrides, report, trends, zafronix
from .api import FPL
from .captain import captain_table
from .config import DATA_DIR, OVERRIDES_PATH, RAW_DIR, REPORT_DIR, SNAPSHOT_DIR
from .data import load_season
from .model import project
from .names import resolve_players
from .optimizer import Settings, optimize
from .squad import load_entry


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def hours_to_deadline(season):
    dl = season.events.loc[season.events["id"] == season.next_gw, "deadline_time"].iloc[0]
    dl = datetime.fromisoformat(dl.replace("Z", "+00:00"))
    return (dl - datetime.now(timezone.utc)).total_seconds() / 3600


@dataclass
class Context:
    """Everything a plan-reading command (run, ask) needs, built once."""
    api: object
    season: object
    state: object
    proj: object
    plan: object
    hold: object
    grid: object
    recs: list
    caps: tuple
    snap: object
    settings: object
    gws: list
    gw: int
    overrides: object
    congestion: object
    congestion_applied: bool


CHAMPIONS_LEAGUE_LABELS = {"CL", "Champions League"}


def _dedupe_champions_league(df):
    """espn.py's "uefa.champions" (always on) and external.py's "CL"
    (football-data.org, only when a key is set) can both report the same
    real Champions League fixtures under different competition labels --
    collapse same-team-same-day duplicates rather than double-counting a
    team's European fixture for congestion purposes."""
    if df.empty:
        return df
    is_cl = df["competition"].isin(CHAMPIONS_LEAGUE_LABELS)
    if not is_cl.any():
        return df
    cl = df[is_cl].copy()
    cl["day"] = pd.to_datetime(cl["date"], errors="coerce", utc=True).dt.normalize()
    cl = cl.drop_duplicates(subset=["team", "day"]).drop(columns="day")
    return pd.concat([df[~is_cl], cl], ignore_index=True)


def _load_ext_fixtures(season, args):
    """Fixture-congestion raw signal, merged from every provider that has
    something to contribute: ESPN (FA Cup, EFL Cup, Champions/Europa/
    Conference League -- no key needed, always attempted), plus
    football-data.org and Zafronix if their keys are set (Champions/Europa
    League, FA Cup on a paid plan; FA Cup/EFL Cup). Missing keys or an
    unavailable provider just contribute an empty frame to the concat --
    never a reason to abort the others. Just the merged/deduped fixture
    frame -- congestion.build() still needs an upto_gw/gws pair on top of
    this, which differs between a single live projection and a backtest's
    per-GW walk-forward refit."""
    frames = [espn.load(season, DATA_DIR / "external", offline=args.offline)]
    fd_key = os.environ.get("FOOTBALL_DATA_API_KEY")
    if fd_key:
        frames.append(external.load(season, DATA_DIR / "external", api_key=fd_key, offline=args.offline))
    zf_key = os.environ.get("ZAFRONIX_API_KEY")
    if zf_key:
        frames.append(zafronix.load(season, DATA_DIR / "external", api_key=zf_key, offline=args.offline))
    non_empty = [f for f in frames if len(f)]
    ext_fixtures = pd.concat(non_empty, ignore_index=True) if non_empty else frames[0]
    return _dedupe_champions_league(ext_fixtures)


def _load_congestion(season, args, gws):
    """congestion.build() for the live projection: effects fit on all history
    before season.next_gw, applied to `gws` (the horizon being projected)."""
    ext_fixtures = _load_ext_fixtures(season, args)
    return congestion.build(season, ext_fixtures, season.next_gw, gws)


def build_context(args):
    """Loads data, projects, optimises transfers and chips, and picks a
    captain -- the shared first half of `run` and `ask`. Returns None (having
    already logged why) if there's nothing to plan: season over, or (for
    `run` only) the deadline isn't close enough yet per --within-hours."""
    api = FPL(RAW_DIR, offline=args.offline)
    log("Loading FPL data (first run fetches ~800 endpoints, give it a few minutes)...")
    season = load_season(api)
    if season.next_gw is None:
        log("Season is over.")
        return None

    snap = trends.save_snapshot(season.players, SNAPSHOT_DIR, season.next_gw)
    within_hours = getattr(args, "within_hours", None)
    if within_hours is not None:
        h = hours_to_deadline(season)
        if h > within_hours:
            log(f"GW{season.next_gw} deadline is {h:.0f}h away. Snapshot saved, skipping the plan.")
            return None

    team_id = args.team_id or os.environ.get("FPL_TEAM_ID")
    if not team_id:
        raise SystemExit("Pass --team-id or set FPL_TEAM_ID.")
    state = load_entry(api, season, int(team_id), ft=args.ft, bank=args.bank)

    ov = overrides.load(season, OVERRIDES_PATH, enabled=not args.no_overrides)

    gws = list(range(season.next_gw, min(38, season.next_gw + args.horizon - 1) + 1))
    log(f"Projecting GW{gws[0]}-{gws[-1]}...")
    # Always fetched -- the "Rotation risk this GW" report section lists
    # flagged fixtures for the squad either way (info-only when --congestion
    # isn't passed). Only *applying* it to the projection is opt-in: the
    # GW5-13 backtest found it makes MAE slightly worse overall and for
    # European-club players specifically -- see CLAUDE.md.
    cong = _load_congestion(season, args, gws)
    proj = project(season, gws, congestion=(cong if args.congestion else None), overrides=ov,
                   suspension_risk=args.suspension_risk)

    locked = tuple(dict.fromkeys(resolve_players(season, args.lock) + ov.lock))
    banned = tuple(dict.fromkeys(resolve_players(season, args.ban) + ov.ban))
    settings = Settings(
        decay=args.decay, max_hits=args.max_hits, time_limit=args.time_limit,
        locked=locked, banned=banned,
    )
    log("Optimising transfers...")
    hold = optimize(proj.xp, season.players, state, {}, replace(settings, freeze=True))
    plan = optimize(proj.xp, season.players, state, {}, settings)
    if not plan.weeks:
        raise SystemExit(f"Solver failed: {plan.status}")

    grid, recs = None, []
    if not args.no_chips:
        log("Testing chip scenarios...")
        grid = chips.evaluate(proj.xp, season.players, state, season, settings, plan)
        recs = chips.recommend(grid, season, state)
        now = [r for r in recs if r["action"] == "Play now"]
        if now:
            best = max(now, key=lambda r: r["gain"])
            pick = grid[(grid["chip"] == best["chip"]) & (grid["start"] == best["start"]) & (grid["gw"] == best["gw"])]
            plan = pick["plan"].iloc[0]

    gw = season.next_gw
    candidates = set(plan.weeks[0].lineup) | set(proj.xp[gw].nlargest(10).index)
    caps = captain_table(proj, season, gw, candidates, squad=state.squad, xi=plan.weeks[0].lineup)

    return Context(api, season, state, proj, plan, hold, grid, recs, caps, snap, settings, gws, gw, ov,
                   cong, args.congestion)


def cmd_run(args):
    ctx = build_context(args)
    if ctx is None:
        return

    tr = trends.trends(ctx.season, SNAPSHOT_DIR, current_snapshot=ctx.snap)
    trend_info = {"summary": trends.summary(tr), "outlook": chips.season_outlook(ctx.season)}

    bt_text = None
    if args.backtest:
        log("Backtesting...")
        bt_text = backtest.summarise(backtest.run(ctx.season, start_gw=max(5, ctx.season.current_gw - 5)))

    md = report.build(ctx.season, ctx.state, ctx.proj, ctx.plan, ctx.hold, ctx.recs, ctx.grid, ctx.caps,
                       trend_info, ctx.settings, bt_text, ctx.overrides.applied,
                       congestion=ctx.congestion, congestion_applied=ctx.congestion_applied)
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / f"gw{ctx.gw}.md").write_text(md, encoding="utf-8")
    (REPORT_DIR / "latest.md").write_text(md, encoding="utf-8")
    (REPORT_DIR / f"gw{ctx.gw}_plan.json").write_text(report.plan_json(ctx.season, ctx.state, ctx.plan, ctx.proj),
                                                       encoding="utf-8")

    out = ctx.proj.xp.copy()
    out.columns = [f"gw{c}" for c in out.columns]
    out.insert(0, "total", out.sum(axis=1))
    meta = ctx.season.players[["web_name", "team", "element_type", "now_cost", "status", "selected_by_percent"]]
    meta.join(out).sort_values("total", ascending=False).round(2).to_csv(REPORT_DIR / f"projections_gw{ctx.gw}.csv")

    w = ctx.plan.weeks[0]
    name = ctx.season.players["web_name"]
    log("")
    print(f"GW{ctx.gw}: " + (f"{', '.join(name[p] for p in w.sells)} -> {', '.join(name[p] for p in w.buys)}"
                             if w.buys else "roll the transfer")
          + (f" ({-4 * w.hits})" if w.hits else "")
          + f" | C {name[w.captain]} | VC {name[w.vice]}"
          + (f" | chip {w.chip}" if w.chip else "")
          + f" | {w.xp:.1f} xP")
    print(f"Report: {REPORT_DIR / f'gw{ctx.gw}.md'}")


def cmd_ask(args):
    ctx = build_context(args)
    if ctx is None:
        return
    print(f"FPL ask — GW{ctx.gw}, {ctx.state.name}. Type 'help' for example questions, 'quit' to leave.")
    while True:
        try:
            q = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        q = q.strip()
        if not q:
            continue
        if q.lower() in ("quit", "exit"):
            break
        print(ask.answer(q, ctx))


def cmd_backtest(args):
    if args.no_congestion:
        log("--no-congestion is deprecated and now a no-op: congestion is off by default, pass --congestion "
            "to enable it.")
    api = FPL(RAW_DIR, offline=args.offline)
    season = load_season(api)
    ext_fixtures = _load_ext_fixtures(season, args) if args.congestion else None
    df = backtest.run(season, args.start, args.end, holdout_from=args.holdout_from, ext_fixtures=ext_fixtures)
    pd.set_option("display.width", 160)
    print(df.round(3).to_string(index=False))
    print()
    print(backtest.summarise(df))

    if args.tune_oos:
        print()
        log(f"Grid-searching PLAYER_HALF_LIFE/TEAM_FINISHING_WEIGHT on GW5-9 (by {args.tune_oos_by}), "
            f"scoring held-out GW10-13...")
        print(backtest.summarise_tuning(backtest.tune_out_of_sample(season, select_by=args.tune_oos_by)))

    team_id = args.team_id or os.environ.get("FPL_TEAM_ID")
    if team_id:
        start_gw = args.start or (int(df["gw"].min()) if len(df) else season.current_gw)
        end_gw = args.end or season.current_gw
        log("")
        log(f"Decision log ({team_id}, GW{start_gw}-{end_gw})...")
        dec = backtest.decision_log(api, season, int(team_id), start_gw, end_gw)
        if len(dec):
            print(dec.to_string(index=False))
            print()
        print(backtest.summarise_decisions(dec))


def cmd_fetch(args):
    api = FPL(RAW_DIR)
    season = load_season(api)
    trends.save_snapshot(season.players, SNAPSHOT_DIR, season.next_gw)
    if args.team_id:
        load_entry(api, season, args.team_id)
    print(f"Fetched {len(season.players)} players, {len(season.history)} history rows. Next GW: {season.next_gw}")


def _add_plan_args(p):
    p.add_argument("--team-id", type=int)
    p.add_argument("--horizon", type=int, default=6)
    p.add_argument("--offline", action="store_true", help="reuse the last fetched data")
    p.add_argument("--no-chips", action="store_true")
    p.add_argument("--ft", type=int, help="override free transfers")
    p.add_argument("--bank", type=float, help="override money in the bank (£m)")
    p.add_argument("--lock", nargs="*", help="players to keep (name or id)")
    p.add_argument("--ban", nargs="*", help="players never to buy (name or id)")
    p.add_argument("--max-hits", type=int, default=2)
    p.add_argument("--decay", type=float, default=0.85)
    p.add_argument("--time-limit", type=int, default=90)
    p.add_argument("--no-overrides", action="store_true", help="ignore overrides.yaml")
    p.add_argument("--suspension-risk", action="store_true",
                   help="cut availability a little the GW after a likely booking (off by default)")
    p.add_argument("--congestion", action="store_true",
                   help="apply fixture-congestion rotation-risk to projections (off by default -- the "
                        "GW5-13 backtest found it makes MAE slightly worse overall and for European-club "
                        "players specifically; see CLAUDE.md. The 'Rotation risk this GW' report section "
                        "still lists flagged fixtures either way, labelled info-only when this is off)")


def main(argv=None):
    # Windows consoles default to cp1252 and choke on names like Muharemović.
    # stdin needs it too so `ask` can read a typed name like "Groß" back.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(prog="python -m fpl")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="fetch, project, optimise, write the report")
    _add_plan_args(r)
    r.add_argument("--backtest", action="store_true", help="add a model accuracy section")
    r.add_argument("--within-hours", type=float, help="only plan if the deadline is this close")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("ask", help="interactive Q&A over this week's plan (offline, no LLM)")
    _add_plan_args(a)
    a.set_defaults(func=cmd_ask)

    b = sub.add_parser("backtest", help="walk-forward accuracy check")
    b.add_argument("--offline", action="store_true")
    b.add_argument("--start", type=int)
    b.add_argument("--end", type=int)
    b.add_argument("--holdout-from", type=int, help="only score GWs from this one on (out-of-sample check)")
    b.add_argument("--congestion", action="store_true",
                   help="apply fixture-congestion rotation-risk adjustment (off by default, matching "
                        "run/ask -- see CLAUDE.md for why)")
    b.add_argument("--no-congestion", action="store_true",
                   help="deprecated, no-op: congestion is off by default now, pass --congestion to enable it")
    b.add_argument("--team-id", type=int, help="add a decision log: your actual captain/points vs the model's")
    b.add_argument("--tune-oos", action="store_true",
                   help="also show a genuinely out-of-sample check: tune on GW5-9, score held-out GW10-13")
    b.add_argument("--tune-oos-by", choices=["mae", "top30"], default="mae",
                   help="grid-search criterion for --tune-oos (default: mae)")
    b.set_defaults(func=cmd_backtest)

    f = sub.add_parser("fetch", help="download data only")
    f.add_argument("--team-id", type=int)
    f.set_defaults(func=cmd_fetch)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
