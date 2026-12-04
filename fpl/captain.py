import sys

import numpy as np
import pandas as pd

from .model import team_strength

N_SIMS = 20_000

# Shared per-team-fixture multiplier on top of each player's own Poisson
# goal/assist rate: Gamma(shape, 1/shape) has mean 1, so marginal means are
# unchanged, but draws >1 ("the team's clicking today") lift every one of
# that team's players together, and draws <1 pull them all down together --
# a standard mixed-Poisson way to get within-team correlation without
# touching the marginal rates. Lower shape = more spread = more
# correlation. A plain shared Poisson *total* split by multinomial share
# (the first thing tried here) turns out to give teammates exactly zero
# correlation, not some-but-less: conditional on a Poisson total, a
# multinomial split's parts are themselves independent Poissons (the
# thinning theorem, in reverse) -- the within-total negative correlation
# and the shared-total positive correlation cancel exactly.
#
# Default/fallback only -- fit_goal_corr_shape() below fits the real value
# from this season's own results, and that's what captain_table() actually
# uses.
GOAL_CORR_SHAPE = 4.0


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def _finished_mask(season):
    fx = season.fixtures
    return fx["finished"] & fx["team_h_score"].notna() & fx["team_a_score"].notna()


def _finished_fixtures(season, min_matches):
    finished = season.fixtures[_finished_mask(season)]
    return finished if len(finished) >= min_matches else None


def fit_shape_raw_variance(season, default=GOAL_CORR_SHAPE, min_matches=20, clip=(1.5, 30.0)):
    """Superseded by fit_goal_corr_shape() below -- kept only so
    captain_table() can log it alongside the residual-based fit, for
    visibility into how much the difference actually matters. Fits shape
    from the RAW variance of team goals per match (every finished fixture
    contributes two data points, one per side): a Poisson mixed with a
    Gamma(shape, 1/shape) multiplier is a Negative Binomial with Var = mean
    + mean^2/shape, so shape = mean^2 / (Var - mean). Problem: this measures
    one overall mean/variance across every team, so it conflates genuine
    game-to-game over-dispersion with the fact that different teams simply
    score at different average rates -- a league with a few very strong and
    very weak sides would look "over-dispersed" by this measure even with
    zero actual match-to-match randomness beyond Poisson. Falls back to
    `default` with too few finished matches, or if goals aren't actually
    over-dispersed relative to a plain Poisson (Var <= mean)."""
    finished = _finished_fixtures(season, min_matches)
    if finished is None:
        return default
    goals = pd.concat([finished["team_h_score"], finished["team_a_score"]]).astype(float)
    mean, var = goals.mean(), goals.var()
    if var <= mean:
        return default
    return float(np.clip(mean ** 2 / (var - mean), *clip))


def fit_goal_corr_shape(season, default=GOAL_CORR_SHAPE, min_matches=20, clip=(1.5, 30.0)):
    """Gamma shape for _team_mult(), fit from RESIDUAL over-dispersion
    instead of raw variance -- see fit_shape_raw_variance()'s docstring for
    why raw variance conflates genuine game-to-game randomness with
    between-team strength differences the sim already models through gf.

    For each finished fixture, lam is the model's own pre-match expected
    goals for that side: team_strength() as of that fixture's own GW
    (upto_gw), the same walk-forward discipline used everywhere else in
    this codebase -- not the final, end-of-season fit applied retroactively
    to early-season games it couldn't have seen. For a Poisson(lam * mult)
    with mult ~ Gamma(shape, 1/shape): Var(g | lam) = lam + lam^2/shape, so
    E[(g - lam)^2 - lam] = lam^2/shape -- summed over every side of every
    finished fixture (method of moments), giving:

        shape = sum(lam^2) / sum((g - lam)^2 - lam)

    Falls back to `default` only when there are too few finished matches to
    measure reliably at all. With enough matches but no residual
    over-dispersion (denominator <= 0 -- goals are at least as tight as a
    plain Poisson predicts, i.e. no evidence of the shared-multiplier
    effect this is trying to measure), returns clip's upper bound instead
    of `default`: that's "as close to independent, no-correlation draws as
    this parameterisation allows," the right answer for that case, not an
    arbitrary unrelated constant."""
    finished = _finished_fixtures(season, min_matches)
    if finished is None:
        return default

    lam, g = [], []
    for gw, grp in finished.groupby("event"):
        strength = team_strength(season, int(gw))
        for f in grp.itertuples():
            lam.append(strength.goals(f.team_h, f.team_a, True))
            g.append(f.team_h_score)
            lam.append(strength.goals(f.team_a, f.team_h, False))
            g.append(f.team_a_score)

    lam = np.asarray(lam, dtype=float)
    g = np.asarray(g, dtype=float)
    denom = np.sum((g - lam) ** 2 - lam)
    if denom <= 0:
        return clip[1]
    return float(np.clip(np.sum(lam ** 2) / denom, *clip))


def _team_mult(rng, n, shape=GOAL_CORR_SHAPE):
    return rng.gamma(shape, 1.0 / shape, n)


def _team_draws(team_rows, mult, rng, n):
    """Appearance/full-match draws (independent per player, as before) plus
    goals and assists, both scaled by the team's single shared `mult` draw
    this fixture -- see GOAL_CORR_SHAPE's comment for why a multiplier
    beats trying to split one shared total."""
    app, full, goals, assists = {}, {}, {}, {}
    for r in team_rows.itertuples():
        if r.p_app <= 0:
            app[r.player] = np.zeros(n, dtype=bool)
            full[r.player] = np.zeros(n, dtype=bool)
            goals[r.player] = np.zeros(n, dtype=int)
            assists[r.player] = np.zeros(n, dtype=int)
            continue
        a = rng.random(n) < r.p_app
        app[r.player] = a
        full[r.player] = a & (rng.random(n) < min(1.0, r.p60 / r.p_app))
        # goals/assists are "given appeared" rates here -- the outer loop in
        # simulate() multiplies by `a` once, same as the old independent
        # code did. Drawing from e_goals*mult directly (without dividing by
        # p_app first) double-counts appearance: the mean would come out at
        # p_app * e_goals instead of e_goals. Penalty goals (model.py's
        # e_pen_goals, 0 unless overrides.penalties names this player) are
        # folded into the same draw -- a sum of independent Poissons is
        # itself Poisson with the summed rate, so this is exactly the same
        # distribution as drawing them separately and adding the results.
        pen = max(getattr(r, "e_pen_goals", 0.0), 0.0)
        goals[r.player] = rng.poisson((max(r.e_goals, 0.0) + pen) / r.p_app * mult, n)
        assists[r.player] = rng.poisson(max(r.e_assists, 0.0) / r.p_app * mult, n)
    return app, full, goals, assists


def _personal_conceded(rng, shared, lam, def_factor, n):
    """`shared`: the realized goals this team actually conceded this draw --
    the SAME array for every one of its players, which is what gives them
    the same clean-sheet/conceded outcome. `def_factor` nudges that
    personally for just this one player, the way model.py's eff_ga does,
    without disturbing the shared value everyone else still uses: >1 adds
    independent extra conceded goals on top (scaled off the same lambda the
    shared draw used); <1 thins the shared count down via a binomial.
    `lam` is a plain scalar (the opponent's gf rating, no multiplier) --
    see simulate()'s docstring for why the conceded side doesn't use
    GOAL_CORR_SHAPE's mixing. Both branches are then exactly Poisson(lam *
    def_factor) = Poisson(eff_ga) (a sum of independent Poissons; Poisson
    thinning), so P(==0) lands on exp(-eff_ga) = p_cs exactly, not just
    approximately."""
    if def_factor > 1.0:
        extra = rng.poisson((def_factor - 1.0) * lam, n)
        return shared + extra
    if def_factor < 1.0:
        return rng.binomial(shared, max(0.0, min(1.0, def_factor)))
    return shared


def _independent_player_points(r, scoring, rng, n):
    """A player with no fixture-sharing opponent row in `rows` (shouldn't
    normally happen -- every fixture has two sides -- but keeps this
    degrading to the old independent behaviour instead of crashing if it
    ever does, e.g. a bench/blank-GW edge case)."""
    if r.p_app <= 0:
        return np.zeros(n)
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
    return pts


def simulate(rows, scoring, n=N_SIMS, seed=7, goal_corr_shape=GOAL_CORR_SHAPE):
    """Monte Carlo points for each player-fixture row, correlated within a
    fixture: each side gets one shared attacking multiplier this draw
    (GOAL_CORR_SHAPE), scaling every one of that team's players' goals and
    assists together. The *conceded* side deliberately does NOT use that
    multiplier: a plain shared `rng.poisson(gf, n)` already gives every
    one of this team's players the same clean-sheet/conceded outcome (the
    correlation here comes from reusing one literal value, not from a
    multinomial split that needs extra variance to avoid being degenerate --
    see _team_draws()'s comment for that other case). Mixing in the
    multiplier here too would still correlate clean sheets across
    teammates, but would also inflate P(conceded == 0) well above
    exp(-ga) -- a Poisson-Gamma mixture concentrates more mass at 0 than a
    plain Poisson with the same mean (checked: ~4-6 points higher at
    GOAL_CORR_SHAPE=4 for a typical 1-2 goal mean) -- breaking the match to
    model.py's p_cs for every player, not just ones with def_factor != 1.
    def_factor is then applied per player on top of the shared value via
    _personal_conceded(), so the per-player nudge model.py's eff_ga makes
    survives into the sim exactly, not just on average.

    Appearance, bonus, saves, cards and defensive contribution stay
    independent per player (not asked for, and the correlation case for
    them is weaker).
    """
    rng = np.random.default_rng(seed)
    out = {pid: np.zeros(n) for pid in rows["player"].unique()}

    for fixture, fx_rows in rows.groupby("fixture"):
        sides = list(fx_rows.groupby("team"))
        if len(sides) != 2:
            for r in fx_rows.itertuples():
                out[r.player] += _independent_player_points(r, scoring, rng, n)
            continue

        (_, rows_a), (_, rows_b) = sides
        mult_a, mult_b = _team_mult(rng, n, goal_corr_shape), _team_mult(rng, n, goal_corr_shape)
        lam_a, lam_b = rows_a["gf"].iloc[0], rows_b["gf"].iloc[0]
        conceded_a = rng.poisson(lam_a, n)  # = team A's goals, reused as B's "conceded"
        conceded_b = rng.poisson(lam_b, n)

        for team_rows, mult, conceded_shared, lam_shared in (
            (rows_a, mult_a, conceded_b, lam_b),
            (rows_b, mult_b, conceded_a, lam_a),
        ):
            app, full, goals, assists = _team_draws(team_rows, mult, rng, n)
            for r in team_rows.itertuples():
                if r.p_app <= 0:
                    continue
                a, f = app[r.player], full[r.player]
                conceded = _personal_conceded(rng, conceded_shared, lam_shared, r.def_factor, n)
                pts = a * scoring["short_play"] + f * (scoring["long_play"] - scoring["short_play"])
                pts += goals[r.player] * a * scoring["goals"][r.pos]
                pts += assists[r.player] * a * scoring["assist"]
                pts += f * (conceded == 0) * scoring["clean_sheet"][r.pos]
                pts += f * (conceded // 2) * scoring["conceded_per_2"][r.pos]
                pts += np.minimum(rng.poisson(r.e_bonus / r.p_app, n), 3) * a
                pts += f * (rng.random(n) < r.p_dc) * scoring["dc_points"][r.pos]
                if r.pos == 1:
                    pts += (rng.poisson(r.e_saves / r.p_app, n) // 3) * a * scoring["saves_per_3"]
                out[r.player] += pts
    return out


def blank_together(sims, season, captain, squad):
    """{player id: chance captain and this same-team squad player both
    blank (<=2 pts) in the same draw}, for every other squad player sharing
    the captain's club who was included in `sims`. Only meaningful because
    simulate() now draws a team's players from shared, correlated fixture
    outcomes instead of independent ones."""
    if captain not in sims:
        return {}
    p = season.players
    cap_team = p.at[captain, "team"]
    cap_blank = sims[captain] <= 2
    out = {}
    for pid in squad:
        if pid == captain or pid not in sims or p.at[pid, "team"] != cap_team:
            continue
        out[pid] = float((cap_blank & (sims[pid] <= 2)).mean())
    return out


def captain_table(proj, season, gw, candidates, squad=None, xi=None, top=8):
    squad = squad or []
    xi_set = set(xi) if xi else set()
    wanted = set(candidates) | set(squad)
    fixtures = set(proj.rows.loc[(proj.rows["gw"] == gw) & proj.rows["player"].isin(wanted), "fixture"])
    rows = proj.rows[(proj.rows["gw"] == gw) & proj.rows["fixture"].isin(fixtures)]
    shape = fit_goal_corr_shape(season)
    old_shape = fit_shape_raw_variance(season)
    n_finished = int(_finished_mask(season).sum())
    log(f"captain sim: fitted GOAL_CORR_SHAPE={shape:.2f} from residual over-dispersion "
        f"over {n_finished} finished fixtures (raw-variance method gave {old_shape:.2f})")
    sims = simulate(rows, season.scoring, goal_corr_shape=shape)
    p = season.players
    data = []
    for pid in wanted:
        if pid not in sims:
            continue
        s = sims[pid]
        data.append({
            "player": pid,
            "name": p.at[pid, "web_name"],
            "team": season.team_names.get(p.at[pid, "team"], ""),
            "xp": proj.xp.at[pid, gw],
            "haul": (s >= 10).mean(),
            "blank": (s <= 2).mean(),
            "p90": np.percentile(s, 90),
            "owned": p.at[pid, "selected_by_percent"],
            "in_xi": pid in xi_set,
        })
    df = pd.DataFrame(data)
    if df.empty:
        return df, None, None, {}
    df = df[df["player"].isin(candidates)].sort_values("xp", ascending=False).head(top).reset_index(drop=True)

    # Safe/upside must be players you can actually captain -- restricting
    # to the planned XI avoids recommending someone from outside your squad
    # (or benched) who only showed up in the table as a wider comparison
    # (candidates includes the top-10 xP overall, not just your own XI).
    # Falls back to the full table if, for some reason, nothing in it is
    # flagged as being in the XI (e.g. xi=None, same as the old behaviour).
    eligible = df[df["in_xi"]] if xi_set and df["in_xi"].any() else df
    safe = eligible.iloc[0]
    # upside pick: within a point of the best xP, highest haul chance
    close = eligible[eligible["xp"] >= safe["xp"] - 1.0]
    upside = close.loc[close["haul"].idxmax()]
    pairs = blank_together(sims, season, int(safe["player"]), squad)
    return df, int(safe["player"]), int(upside["player"]), pairs
