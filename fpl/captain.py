import numpy as np
import pandas as pd

N_SIMS = 20_000


def simulate(rows, scoring, n=N_SIMS, seed=7):
    """Monte Carlo points for each player-fixture row; returns sims summed per player."""
    rng = np.random.default_rng(seed)
    out = {}
    for player, grp in rows.groupby("player"):
        total = np.zeros(n)
        for r in grp.itertuples():
            if r.p_app <= 0:
                continue
            app = rng.random(n) < r.p_app
            full = app & (rng.random(n) < min(1.0, r.p60 / r.p_app))
            pts = app * scoring["short_play"] + full * (scoring["long_play"] - scoring["short_play"])
            pts += rng.poisson(r.e_goals / r.p_app, n) * app * scoring["goals"][r.pos]
            pts += rng.poisson(r.e_assists / r.p_app, n) * app * scoring["assist"]
            conceded = rng.poisson(r.eff_ga, n)
            pts += full * (conceded == 0) * scoring["clean_sheet"][r.pos]
            pts += full * (conceded // 2) * scoring["conceded_per_2"][r.pos]
            pts += np.minimum(rng.poisson(r.e_bonus / r.p_app, n), 3) * app
            pts += full * (rng.random(n) < r.p_dc) * scoring["dc_points"][r.pos]
            if r.pos == 1:
                pts += (rng.poisson(r.e_saves / r.p_app, n) // 3) * app * scoring["saves_per_3"]
            total += pts
        out[player] = total
    return out


def captain_table(proj, season, gw, candidates, top=8):
    rows = proj.rows[(proj.rows["gw"] == gw) & (proj.rows["player"].isin(candidates))]
    sims = simulate(rows, season.scoring)
    p = season.players
    data = []
    for pid, s in sims.items():
        data.append({
            "player": pid,
            "name": p.at[pid, "web_name"],
            "team": season.team_names.get(p.at[pid, "team"], ""),
            "xp": proj.xp.at[pid, gw],
            "haul": (s >= 10).mean(),
            "blank": (s <= 2).mean(),
            "p90": np.percentile(s, 90),
            "owned": p.at[pid, "selected_by_percent"],
        })
    df = pd.DataFrame(data)
    if df.empty:
        return df, None, None
    df = df.sort_values("xp", ascending=False).head(top).reset_index(drop=True)
    safe = df.iloc[0]
    # upside pick: within a point of the best xP, highest haul chance
    close = df[df["xp"] >= safe["xp"] - 1.0]
    upside = close.loc[close["haul"].idxmax()]
    return df, int(safe["player"]), int(upside["player"])
