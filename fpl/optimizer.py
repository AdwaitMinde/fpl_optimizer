"""Multi-gameweek transfer planner (MILP, solved with CBC through PuLP).

Decides, for every GW in the horizon: who to buy and sell, the starting XI,
captain, how many free transfers to bank, and whether a hit is worth it.
Chips are passed in as a fixed {gw: chip} plan so they can be compared as
scenarios (see chips.py).
"""
from dataclasses import dataclass, field

import pulp

from .config import HIT_COST, MAX_FT, MAX_PER_CLUB, SQUAD_COUNT, XI_MAX, XI_MIN


@dataclass
class Settings:
    decay: float = 0.85             # later GWs count for less: projections get worse
    bench_weight: dict = field(default_factory=lambda: {1: 0.03, 2: 0.12, 3: 0.12, 4: 0.12})
    ft_value: float = 1.5           # value of each FT still banked after the horizon
    transfer_penalty: float = 0.3   # stops marginal sideways moves
    max_hits: int = 2               # per GW, so -8 at most
    pool: dict = field(default_factory=lambda: {1: 10, 2: 35, 3: 40, 4: 25})
    time_limit: int = 90
    gap: float = 0.005
    threads: int | None = None
    locked: tuple = ()
    banned: tuple = ()
    freeze: bool = False            # no transfers at all, used as a baseline


@dataclass
class Week:
    gw: int
    chip: str | None
    buys: list
    sells: list
    hits: int
    ft_before: int
    bank_after: float
    lineup: list
    bench: list
    captain: int
    vice: int
    xp: float


@dataclass
class Plan:
    status: str
    objective: float
    weeks: list


def solver(time_limit, gap, threads=None):
    try:
        import highspy  # noqa: F401  (HiGHS is much faster than CBC on this model)
        return pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=gap, threads=threads)
    except ImportError:
        return pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=gap, threads=threads)


def _pool(xp, players, state, s):
    total = xp.sum(axis=1)
    keep = set(state.squad) | set(s.locked)
    ok = players.index.difference(list(s.banned))
    for pos, n in s.pool.items():
        ids = players.loc[ok][players.loc[ok, "element_type"] == pos].index
        keep |= set(total.loc[ids].nlargest(n).index)
    return sorted(keep)


def optimize(xp, players, state, chips=None, settings=None):
    s = settings or Settings()
    chips = chips or {}
    gws = list(xp.columns)
    P = _pool(xp, players, state, s)
    pos = players["element_type"].to_dict()
    club = players["team"].to_dict()
    cost = players["now_cost"].to_dict()
    sellv = {p: state.sell_price.get(p, cost[p]) for p in P}
    owned = {p: int(p in state.squad) for p in P}
    clubs = sorted({club[p] for p in P})

    prob = pulp.LpProblem("fpl", pulp.LpMaximize)
    B = pulp.LpBinary
    squad = pulp.LpVariable.dicts("squad", (P, gws), cat=B)
    xi = pulp.LpVariable.dicts("xi", (P, gws), cat=B)
    cap = pulp.LpVariable.dicts("cap", (P, gws), cat=B)
    buy = pulp.LpVariable.dicts("buy", (P, gws), cat=B)
    sell = pulp.LpVariable.dicts("sell", (P, gws), cat=B)
    itb = pulp.LpVariable.dicts("itb", gws, lowBound=0)
    hits = pulp.LpVariable.dicts("hits", gws, lowBound=0, upBound=s.max_hits, cat="Integer")
    hflag = pulp.LpVariable.dicts("hflag", gws, cat=B)
    ft = pulp.LpVariable.dicts("ft", range(len(gws) + 1), lowBound=0, upBound=MAX_FT, cat="Integer")
    fh = {}

    prob += ft[0] == state.ft
    obj = []

    for i, t in enumerate(gws):
        chip = chips.get(t)
        prev = (lambda p: owned[p]) if i == 0 else (lambda p, tp=gws[i - 1]: squad[p][tp])
        prev_itb = state.bank if i == 0 else itb[gws[i - 1]]
        n = pulp.lpSum(buy[p][t] for p in P)

        for p in P:
            prob += squad[p][t] == prev(p) + buy[p][t] - sell[p][t]
            prob += buy[p][t] + sell[p][t] <= 1
            if p in s.banned:
                prob += buy[p][t] == 0
            if p in s.locked:
                prob += squad[p][t] == 1

        prob += itb[t] == prev_itb + pulp.lpSum(sellv[p] * sell[p][t] - cost[p] * buy[p][t] for p in P)

        for k, c in SQUAD_COUNT.items():
            prob += pulp.lpSum(squad[p][t] for p in P if pos[p] == k) == c
        for c in clubs:
            prob += pulp.lpSum(squad[p][t] for p in P if club[p] == c) <= MAX_PER_CLUB

        if chip == "freehit":
            fh = pulp.LpVariable.dicts("fh", P, cat=B)
            for k, c in SQUAD_COUNT.items():
                prob += pulp.lpSum(fh[p] for p in P if pos[p] == k) == c
            for c in clubs:
                prob += pulp.lpSum(fh[p] for p in P if club[p] == c) <= MAX_PER_CLUB
            prob += pulp.lpSum(cost[p] * fh[p] for p in P) <= itb[t] + pulp.lpSum(sellv[p] * squad[p][t] for p in P)
            active = {p: fh[p] for p in P}
        else:
            active = {p: squad[p][t] for p in P}

        prob += pulp.lpSum(xi[p][t] for p in P) == 11
        for k in XI_MIN:
            n_pos = pulp.lpSum(xi[p][t] for p in P if pos[p] == k)
            prob += n_pos >= XI_MIN[k]
            prob += n_pos <= XI_MAX[k]
        for p in P:
            prob += xi[p][t] <= active[p]
            prob += cap[p][t] <= xi[p][t]
        prob += pulp.lpSum(cap[p][t] for p in P) == 1

        # free transfers and hits
        if s.freeze or chip == "freehit":
            prob += n == 0
        if chip in ("wildcard", "freehit"):
            prob += hits[t] == 0
            prob += ft[i + 1] == ft[i]
        else:
            prob += n - hits[t] <= ft[i]
            prob += n - hits[t] >= ft[i] - 15 * (1 - hflag[t])  # a hit means every FT was used
            prob += hits[t] <= s.max_hits * hflag[t]
            prob += ft[i + 1] <= ft[i] - n + hits[t] + 1
            prob += ft[i + 1] >= 1

        mult = 3 if chip == "3xc" else 2
        if chip == "bboost":
            # everyone scores, but still pick a proper XI (small tie-break) in case the chip gets pulled
            pts = pulp.lpSum(xp.at[p, t] * (active[p] + cap[p][t] + 0.01 * xi[p][t]) for p in P)
        else:
            pts = pulp.lpSum(
                xp.at[p, t] * (xi[p][t] + (mult - 1) * cap[p][t] + s.bench_weight[pos[p]] * (active[p] - xi[p][t]))
                for p in P
            )
        penalty = 0 if chip == "wildcard" else s.transfer_penalty * n
        obj.append((s.decay ** i) * (pts - HIT_COST * hits[t] - penalty))

    obj.append(s.ft_value * ft[len(gws)])
    prob += pulp.lpSum(obj)

    prob.solve(solver(s.time_limit, s.gap, s.threads))
    status = pulp.LpStatus[prob.status]
    if status not in ("Optimal", "Not Solved") or prob.objective is None or pulp.value(prob.objective) is None:
        return Plan(status, float("nan"), [])

    on = lambda v: v.varValue is not None and v.varValue > 0.5
    weeks = []
    for i, t in enumerate(gws):
        chip = chips.get(t)
        lineup = [p for p in P if on(xi[p][t])]
        active = [p for p in P if on(fh[p])] if chip == "freehit" else [p for p in P if on(squad[p][t])]
        bench = [p for p in active if p not in lineup]
        bench.sort(key=lambda p: (pos[p] != 1, -xp.at[p, t]))
        lineup.sort(key=lambda p: (pos[p], -xp.at[p, t]))
        c = next(p for p in lineup if on(cap[p][t]))
        vice = max((p for p in lineup if p != c), key=lambda p: xp.at[p, t])
        h = int(round(hits[t].varValue or 0))
        mult = 3 if chip == "3xc" else 2
        pts = sum(xp.at[p, t] for p in lineup) + (mult - 1) * xp.at[c, t]
        if chip == "bboost":
            pts += sum(xp.at[p, t] for p in bench)
        weeks.append(Week(
            gw=t,
            chip=chip,
            buys=[p for p in P if on(buy[p][t])],
            sells=[p for p in P if on(sell[p][t])],
            hits=h,
            ft_before=int(round(ft[i].varValue)),
            bank_after=round(itb[t].varValue, 1),
            lineup=lineup,
            bench=bench,
            captain=c,
            vice=vice,
            xp=pts - HIT_COST * h,
        ))
    return Plan(status, pulp.value(prob.objective), weeks)
