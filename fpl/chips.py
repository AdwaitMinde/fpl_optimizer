"""Chip timing.

Inside the planning horizon every chip/GW pair is solved as its own scenario
and compared with the no-chip plan. Chips about to expire are then assigned to
distinct gameweeks so the total gain is as high as possible (one chip per GW).
Beyond the horizon we only look at the fixture list for blanks and doubles.
"""
import itertools
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pandas as pd

from .config import CHIP_LABEL
from .optimizer import optimize

# rough xP gain a chip should beat before it's worth burning
PLAY_THRESHOLD = {"3xc": 5.0, "bboost": 7.0, "freehit": 8.0, "wildcard": 12.0}


def available(season, state):
    used = list(state.chips_used)
    out = []
    for c in season.chips:
        hit = next((u for u in used if u[0] == c["name"] and c["start_event"] <= u[1] <= c["stop_event"]), None)
        if hit:
            used.remove(hit)
            continue
        if c["stop_event"] >= (season.next_gw or 39):
            out.append(c)
    return out


def fixture_counts(season, from_gw):
    fx = season.fixtures
    fx = fx[fx["event"] >= from_gw].dropna(subset=["event"])
    sides = pd.concat([fx[["event", "team_h"]].set_axis(["gw", "team"], axis=1),
                       fx[["event", "team_a"]].set_axis(["gw", "team"], axis=1)])
    counts = sides.groupby(["gw", "team"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=season.teams.index, fill_value=0)
    return counts.astype(int)


def season_outlook(season):
    counts = fixture_counts(season, season.next_gw)
    rows = []
    for gw, row in counts.iterrows():
        blanks = [season.team_names.get(t, t) for t, n in row.items() if n == 0]
        doubles = [season.team_names.get(t, t) for t, n in row.items() if n >= 2]
        if blanks or doubles:
            rows.append({"gw": int(gw), "blank": blanks, "double": doubles})
    return rows


def total_xp(plan):
    # undiscounted points net of hits; discounting would bias every chip towards this week
    return sum(w.xp for w in plan.weeks)


def _solve(args):
    xp, players, state, chip, gw, settings = args
    return optimize(xp, players, state, {gw: chip}, settings)


def evaluate(xp, players, state, season, settings, baseline, workers=None):
    workers = workers or min(4, os.cpu_count() or 1)
    quick = replace(settings, time_limit=min(settings.time_limit, 40), gap=0.01,
                    threads=1 if workers > 1 else settings.threads)
    jobs, meta = [], []
    for c in available(season, state):
        for gw in xp.columns:
            if c["start_event"] <= gw <= c["stop_event"]:
                jobs.append((xp, players, state, c["name"], gw, quick))
                meta.append((c, gw))
    if not jobs:
        return pd.DataFrame(columns=["chip", "start", "gw", "window_end", "gain", "plan"])

    if workers > 1:
        # spawn, not fork: the parent has solver threads running already
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            plans = list(pool.map(_solve, jobs))
    else:
        plans = [_solve(j) for j in jobs]

    base = total_xp(baseline)
    rows = []
    for (c, gw), plan in zip(meta, plans):
        if plan.weeks:
            rows.append({"chip": c["name"], "start": c["start_event"], "gw": gw,
                         "window_end": c["stop_event"], "gain": total_xp(plan) - base, "plan": plan})
    return pd.DataFrame(rows)


def recommend(results, season, state):
    nxt = season.next_gw
    special = {o["gw"]: o for o in season_outlook(season)}
    horizon_end = int(results["gw"].max()) if len(results) else nxt
    chips = available(season, state)
    gains = {}
    for c in chips:
        key = (c["name"], c["start_event"])
        if len(results):
            sub = results[(results["chip"] == c["name"]) & (results["start"] == c["start_event"])]
            gains[key] = dict(zip(sub["gw"], sub["gain"]))
        else:
            gains[key] = {}

    # expiring chips must be used: pick distinct GWs that maximise the total gain
    expiring = [c for c in chips if c["stop_event"] <= horizon_end and gains[(c["name"], c["start_event"])]]
    best_combo, best_total = {}, float("-inf")
    options = [list(gains[(c["name"], c["start_event"])]) for c in expiring]
    for combo in itertools.product(*options):
        if len(set(combo)) < len(combo):
            continue
        total = sum(gains[(c["name"], c["start_event"])][gw] for c, gw in zip(expiring, combo))
        if total > best_total:
            best_total, best_combo = total, {(c["name"], c["start_event"]): gw for c, gw in zip(expiring, combo)}

    taken = set(best_combo.values())
    recs = []
    for c in chips:
        key = (c["name"], c["start_event"])
        label = CHIP_LABEL[c["name"]]
        rec = {"chip": c["name"], "start": c["start_event"], "window_end": c["stop_event"], "gw": None, "gain": None}
        g = gains[key]

        if key in best_combo:
            gw = best_combo[key]
            solo = max(g, key=g.get)
            rec.update(gw=gw, gain=g[gw])
            rec["action"] = "Play now" if gw == nxt else f"Play GW{gw}"
            note = "" if gw == solo else f" GW{solo} alone is better but goes to another chip."
            rec["why"] = f"Expires after GW{c['stop_event']}, +{g[gw]:.1f} xP.{note}"
        elif not g:
            rec["action"] = "Hold"
            rec["why"] = f"Can't be played inside the horizon (window GW{c['start_event']}-{c['stop_event']})."
        else:
            free = {gw: v for gw, v in g.items() if gw not in taken}
            later = [gw for gw, o in special.items() if gw > horizon_end and c["start_event"] <= gw <= c["stop_event"]
                     and (o["double"] if c["name"] in ("bboost", "3xc") else True)]
            if not free:
                rec["action"], rec["why"] = "Hold", "Every slot in the horizon goes to another chip."
                recs.append(rec)
                continue
            gw = max(free, key=free.get)
            rec.update(gw=gw, gain=g[gw])
            if later and gw != nxt:
                rec["action"] = "Hold"
                kind = "double" if special[later[0]]["double"] else "blank"
                rec["why"] = f"GW{later[0]} is a {kind} inside this chip's window. Plan around that."
            elif g[gw] >= PLAY_THRESHOLD[c["name"]]:
                rec["action"] = "Play now" if gw == nxt else f"Target GW{gw}"
                rec["why"] = f"Strongest free slot in the horizon, +{g[gw]:.1f} xP."
                taken.add(gw)
            else:
                rec["action"] = "Hold"
                rec["why"] = f"Best slot is only +{g[gw]:.1f} xP (GW{gw}). Save the {label} for a blank or double."
        recs.append(rec)

    now = [r for r in recs if r["action"] == "Play now"]
    if len(now) > 1:  # never two chips in one week
        keep = max(now, key=lambda r: r["gain"])
        for r in now:
            if r is not keep:
                r["action"], r["why"] = "Hold", f"{CHIP_LABEL[keep['chip']]} is worth more this week."
    return recs
