"""Writes a fake but realistic FPL API dump into <dir>/raw so the whole
pipeline can run offline. Same endpoint paths and field names as the real API.

    python tests/fake_api.py /tmp/fpl_test
    FPL_DATA_DIR=/tmp/fpl_test python -m fpl run --team-id 1234567 --offline
"""
import json
import sys
from pathlib import Path

import numpy as np

rng = np.random.default_rng(42)
N_TEAMS, LAST_DONE, NEXT = 20, 14, 15
TEAM_ID = 1234567
SHORT = ["ARS", "AVL", "BOU", "BRE", "BHA", "BUR", "CHE", "CRY", "EVE", "FUL",
         "LEE", "LIV", "MCI", "MUN", "NEW", "NFO", "SUN", "TOT", "WHU", "WOL"]


def round_robin(n):
    teams = list(range(1, n + 1))
    rounds = []
    for r in range(n - 1):
        pairs = [(teams[i], teams[n - 1 - i]) for i in range(n // 2)]
        rounds.append([(a, b) if r % 2 else (b, a) for a, b in pairs])
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return rounds + [[(b, a) for a, b in rd] for rd in rounds]


def main(out):
    raw = Path(out) / "raw"
    (raw / "element-summary").mkdir(parents=True, exist_ok=True)

    att = np.exp(rng.normal(0, 0.25, N_TEAMS))
    dfn = np.exp(rng.normal(0, 0.2, N_TEAMS))
    att /= att.mean(); dfn /= dfn.mean()

    rounds = round_robin(N_TEAMS)
    fixtures, fid = [], 1
    for gw, rd in enumerate(rounds, start=1):
        for h, a in rd:
            fixtures.append({"id": fid, "event": gw, "team_h": h, "team_a": a})
            fid += 1
    # a double in GW18 and GW26, blanks where those games came from
    to18 = [f for f in fixtures if f["event"] == 33][:2]
    to26 = [f for f in fixtures if f["event"] == 30][:3]
    for f in to18:
        f["event"] = 18
    for f in to26:
        f["event"] = 26

    for f in fixtures:
        done = f["event"] <= LAST_DONE
        lam_h = 1.4 * att[f["team_h"] - 1] * dfn[f["team_a"] - 1] * 1.1
        lam_a = 1.4 * att[f["team_a"] - 1] * dfn[f["team_h"] - 1] / 1.1
        f.update({
            "finished": done, "kickoff_time": f"2026-{8 + f['event'] // 5:02d}-01T15:00:00Z",
            "team_h_score": int(rng.poisson(lam_h)) if done else None,
            "team_a_score": int(rng.poisson(lam_a)) if done else None,
            "lam_h": lam_h, "lam_a": lam_a,
        })

    # players: 3 GK, 8 DEF, 9 MID, 5 FWD per team
    layout = [(1, 3), (2, 8), (3, 9), (4, 5)]
    players, pid = [], 1
    for t in range(1, N_TEAMS + 1):
        for pos, n in layout:
            starters = {1: 1, 2: 4, 3: 5, 4: 2}[pos]
            for j in range(n):
                p_start = (0.95 if j < starters - (pos == 3) else 0.6 if j < starters + 1 else 0.12)
                share = {1: 0.0, 2: 0.04, 3: 0.12, 4: 0.28}[pos] * rng.lognormal(0, 0.45) * (1.3 if j == 0 else 1)
                if j >= starters + 1:
                    share *= 0.5
                quality = share * att[t - 1] * 1.4 + (0.1 if pos <= 2 else 0) * (2 - dfn[t - 1])
                base = {1: 4.0, 2: 4.0, 3: 4.5, 4: 4.5}[pos]
                price = round(base + quality * {1: 8, 2: 12, 3: 18, 4: 16}[pos] * p_start, 1)
                players.append({"id": pid, "team": t, "pos": pos, "p_start": p_start, "share": share,
                                "assist_share": share * 0.8 + (0.03 if pos == 2 else 0), "price": min(price, 15.0),
                                "dc_rate": {1: 0, 2: 9, 3: 7 if j % 3 else 11, 4: 4}[pos]})
                pid += 1

    by_team = {}
    for p in players:
        by_team.setdefault(p["team"], []).append(p)

    def pts(pos, m, g, a, cs, gc, sv, b, yc, dc):
        if m == 0:
            return 0
        s = (2 if m >= 60 else 1) + g * {1: 10, 2: 6, 3: 5, 4: 4}[pos] + 3 * a
        s += cs * {1: 4, 2: 4, 3: 1, 4: 0}[pos] * (m >= 60)
        s -= (gc // 2) if pos <= 2 else 0
        s += sv // 3 + b - yc
        s += 2 if (pos == 2 and dc >= 10 or pos >= 3 and dc >= 12) and m >= 60 else 0
        return s

    history = {p["id"]: [] for p in players}
    for f in fixtures:
        if not f["finished"]:
            continue
        for side, team, opp, lam, conc in (("h", f["team_h"], f["team_a"], f["lam_h"], f["team_a_score"]),
                                           ("a", f["team_a"], f["team_h"], f["lam_a"], f["team_h_score"])):
            for p in by_team[team]:
                start = rng.random() < p["p_start"]
                if start:
                    m = 90 if rng.random() < 0.72 else int(rng.integers(55, 90))
                elif p["pos"] > 1 and rng.random() < 0.35:
                    m = int(rng.integers(5, 35))
                else:
                    m = 0
                xg = p["share"] * lam * m / 90
                xa = p["assist_share"] * lam * m / 90
                g = int(rng.poisson(xg)); a = int(rng.poisson(xa))
                cs = int(conc == 0 and m >= 60)
                gc = conc if m > 0 else 0
                sv = int(rng.poisson(2.8 * att[opp - 1])) if p["pos"] == 1 and m else 0
                dc = int(rng.poisson(p["dc_rate"] * m / 90)) if m else 0
                yc = int(rng.random() < 0.08 * m / 90)
                b = int(min(3, rng.poisson(0.15 + 0.8 * (g + a) + 0.3 * cs))) if m else 0
                history[p["id"]].append({
                    "element": p["id"], "fixture": f["id"], "opponent_team": opp, "was_home": side == "h",
                    "round": f["event"], "minutes": m, "goals_scored": g, "assists": a, "clean_sheets": cs,
                    "goals_conceded": gc, "own_goals": 0, "penalties_saved": 0, "penalties_missed": 0,
                    "yellow_cards": yc, "red_cards": 0, "saves": sv, "bonus": b, "bps": 10 * b + m // 10,
                    "starts": int(start), "expected_goals": f"{xg:.2f}", "expected_assists": f"{xa:.2f}",
                    "expected_goal_involvements": f"{xg + xa:.2f}", "expected_goals_conceded": f"{(f['lam_a'] if side == 'h' else f['lam_h']) * m / 90:.2f}",
                    "defensive_contribution": dc, "total_points": pts(p["pos"], m, g, a, cs, gc, sv, b, yc, dc),
                    "value": int(p["price"] * 10), "transfers_balance": 0, "selected": 0,
                    "kickoff_time": f["kickoff_time"], "team_h_score": f["team_h_score"], "team_a_score": f["team_a_score"],
                })

    for p in players:
        upcoming = [{"id": f["id"], "event": f["event"], "team_h": f["team_h"], "team_a": f["team_a"]}
                    for f in fixtures if not f["finished"] and p["team"] in (f["team_h"], f["team_a"])]
        (raw / "element-summary" / f"{p['id']}.json").write_text(json.dumps({"history": history[p["id"]], "fixtures": upcoming}))

    elements = []
    for p in players:
        h = history[p["id"]]
        tot = sum(r["total_points"] for r in h)
        status, chance, news = "a", None, ""
        roll = rng.random()
        if roll < 0.04:
            status, chance, news = "i", 0, "Hamstring injury - Expected back in 3 weeks"
        elif roll < 0.08:
            status, chance, news = "d", 50, "Knock - 50% chance of playing"
        own = max(0.1, min(60.0, (tot / 8) ** 1.3 * rng.lognormal(0, 0.5)))
        net = int(rng.normal(0, 15000) + (tot - 30) * 900)
        elements.append({
            "id": p["id"], "web_name": f"{SHORT[p['team'] - 1].title()}{['GK', 'D', 'M', 'F'][p['pos'] - 1]}{p['id']}",
            "first_name": "Test", "second_name": f"Player{p['id']}", "team": p["team"], "element_type": p["pos"],
            "now_cost": int(p["price"] * 10), "status": status, "chance_of_playing_next_round": chance,
            "selected_by_percent": f"{own:.1f}", "transfers_in_event": max(net, 0) + 2000,
            "transfers_out_event": max(-net, 0) + 2000, "cost_change_event": 0, "cost_change_start": 0,
            "news": news, "form": f"{sum(r['total_points'] for r in h[-4:]) / 4:.1f}", "ep_next": "3.0",
            "total_points": tot, "minutes": sum(r["minutes"] for r in h),
        })

    events = [{"id": gw, "name": f"Gameweek {gw}",
               "deadline_time": f"2026-{(7 + gw // 4) % 12 + 1:02d}-0{1 + gw % 7}T11:00:00Z" if gw != NEXT else "2026-12-05T11:00:00Z",
               "finished": gw <= LAST_DONE, "is_current": gw == LAST_DONE, "is_next": gw == NEXT} for gw in range(1, 39)]
    chips = [{"id": i, "name": n, "start_event": s, "stop_event": e, "chip_type": "transfer"}
             for i, (n, s, e) in enumerate([(n, s, e) for s, e in [(1, 19), (20, 38)]
                                            for n in ("wildcard", "freehit", "bboost", "3xc")], start=1)]
    game_config = {"scoring": {
        "long_play": 2, "short_play": 1, "assists": 3, "saves": 1, "yellow_cards": -1, "red_cards": -3,
        "goals_scored": {"GKP": 10, "DEF": 6, "MID": 5, "FWD": 4},
        "clean_sheets": {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0},
        "goals_conceded": {"GKP": -1, "DEF": -1, "MID": 0, "FWD": 0},
        "defensive_contribution": {"GKP": 0, "DEF": 2, "MID": 2, "FWD": 2},
    }}
    teams = [{"id": i + 1, "name": s, "short_name": s} for i, s in enumerate(SHORT)]
    bs = {"elements": elements, "teams": teams, "events": events, "chips": chips,
          "game_config": game_config, "total_players": 12_000_000}
    (raw / "bootstrap-static.json").write_text(json.dumps(bs))
    clean_fx = [{k: v for k, v in f.items() if not k.startswith("lam")} for f in fixtures]
    (raw / "fixtures.json").write_text(json.dumps(clean_fx))

    # a plausible squad: decent but not optimal
    squad, club = [], {}
    need = {1: 2, 2: 5, 3: 5, 4: 3}
    ranked = sorted(elements, key=lambda e: -e["total_points"] * rng.uniform(0.5, 1.0))
    budget = 99.5
    for e in ranked:
        if need[e["element_type"]] and club.get(e["team"], 0) < 3 and e["now_cost"] / 10 <= budget - 4.6 * (sum(need.values()) - 1):
            squad.append(e); need[e["element_type"]] -= 1; club[e["team"]] = club.get(e["team"], 0) + 1
            budget -= e["now_cost"] / 10
        if not any(need.values()):
            break
    assert len(squad) == 15, f"fake squad only has {len(squad)} players"

    entry = raw / "entry" / str(TEAM_ID)
    (entry / "event" / str(LAST_DONE)).mkdir(parents=True, exist_ok=True)
    (raw / "entry" / f"{TEAM_ID}.json").write_text(json.dumps({
        "id": TEAM_ID, "name": "Test XI", "started_event": 1,
        "summary_overall_rank": 185432, "summary_overall_points": 812}))
    rows = [{"event": gw, "points": 55, "total_points": 58 * gw, "rank": 0, "overall_rank": 200000,
             "bank": int(budget * 10), "value": 1000, "event_transfers": t, "event_transfers_cost": 0}
            for gw, t in zip(range(1, LAST_DONE + 1), [0, 1, 0, 2, 1, 0, 0, 11, 1, 0, 0, 1, 0, 1])]
    (entry / "history.json").write_text(json.dumps({"current": rows, "chips": [{"name": "wildcard", "event": 8}], "past": []}))
    (entry / "transfers.json").write_text(json.dumps([
        {"element_in": squad[3]["id"], "element_in_cost": squad[3]["now_cost"] - 3, "element_out": 1,
         "element_out_cost": 45, "event": 12, "time": "2026-11-20T10:00:00Z"}]))
    picks = [{"element": e["id"], "position": i + 1, "multiplier": 2 if i == 0 else 1,
              "is_captain": i == 0, "is_vice_captain": i == 1} for i, e in enumerate(squad)]
    # Same squad/captain reused across a few earlier GWs too (simplification --
    # the real squad obviously wasn't literally identical back then) so
    # backtest.decision_log() has more than one GW of picks history to compare.
    for gw in (9, 10, 11, 12, LAST_DONE):
        d = entry / "event" / str(gw)
        d.mkdir(parents=True, exist_ok=True)
        (d / "picks.json").write_text(json.dumps({"active_chip": None, "picks": picks}))
    print(f"wrote fake API to {raw} ({len(elements)} players, squad cost {99.5 - budget:.1f})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fpl_test")
