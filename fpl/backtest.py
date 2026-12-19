"""Walk-forward check of the projections.

For each finished GW g the model only sees data from before g, projects g,
and gets compared with what actually happened. The baseline is a simple
form-style projection (average points over the previous 4 GWs), which is
roughly what most managers go on.
"""
import sys

import numpy as np
import pandas as pd

from . import congestion
from .config import POS_NAME
from .model import PLAYER_HALF_LIFE, TEAM_FINISHING_WEIGHT, TUNING_WINDOW, project

EUROPEAN_COMPETITIONS = {"Champions League", "Europa League", "Conference League", "CL", "EL"}
PRICE_BAND_LABELS = ["< £7m", "£7-10m", ">= £10m"]


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def _played_in_europe(flagged, team, gw):
    """True if any fixture flagging (team, gw) -- from either the look-back
    ("congested") or look-ahead ("resting") direction -- is specifically a
    European competition, as opposed to a domestic cup (FA Cup/EFL Cup)."""
    for direction in ("congested", "resting"):
        for comp, _ in flagged[direction].get((team, gw), []):
            if comp in EUROPEAN_COMPETITIONS:
                return True
    return False


def _form(history, gw, window=4):
    h = history[(history["round"] < gw) & (history["round"] >= gw - window)]
    return h.groupby("element")["total_points"].sum() / window


def _calibration(calib, by):
    """Sum of projected vs actual points per group of `by` (a Series aligned
    with calib's index -- a decile number or a price-band label), pooled
    across every player-GW row in the backtest range (not averaged per-GW):
    a systematic bias in one group would otherwise wash out against the
    others every week rather than accumulate into something visible."""
    agg = calib.groupby(by, observed=True).agg(n=("model", "size"), projected=("model", "sum"),
                                                actual=("actual", "sum"))
    agg["ratio"] = agg["actual"] / agg["projected"].replace(0, np.nan)
    return agg.reset_index()


def _decile_calibration(calib, n_deciles=10):
    decile = pd.qcut(calib["model"], n_deciles, labels=False, duplicates="drop")
    return _calibration(calib, decile.rename("decile"))


def _price_band_calibration(calib):
    band = pd.cut(calib["price"], bins=[-np.inf, 7, 10, np.inf], labels=PRICE_BAND_LABELS, right=False)
    return _calibration(calib, band.rename("price_band"))


def _warn_if_overlaps_tuning(start_gw, end_gw):
    t0, t1 = TUNING_WINDOW
    if start_gw <= t1 and end_gw >= t0:
        log(f"[backtest] warning: GW{start_gw}-{end_gw} overlaps GW{t0}-{t1}, the window "
            f"PLAYER_HALF_LIFE was tuned on -- these results are partly in-sample. Pass "
            f"--holdout-from {t1 + 1} for a clean out-of-sample score.")


def run(season, start_gw=None, end_gw=None, top_n=30, holdout_from=None, half_life=None, finishing_weight=None,
        warn=True, ext_fixtures=None, shrink_k=None, minutes_sized_prior=False):
    """ext_fixtures, if given (a non-empty external-fixtures frame, same
    shape _load_congestion() builds in __main__.py), turns on congestion for
    every tested GW g: effects are refit each time from congestion.build(),
    using only history from GWs < g (walk-forward, same rule as the model
    itself) -- never from the full fixture list's hindsight. The fixture
    *schedule* passed in can span the whole backtest range up front, since
    those dates are known in advance; only the *fitted effects* are walk-
    forward restricted. When a non-None, non-empty ext_fixtures is passed,
    df.attrs["by_european"] also breaks MAE/top-N down by whether the
    player's team was flagged (either direction) for a European competition
    that week, vs. not -- domestic cups don't count for that split.
    shrink_k is passed straight through to congestion.build().
    minutes_sized_prior is passed straight through to project()/
    player_params() -- see model._trust()."""
    h = season.history
    finished = sorted(season.fixtures.loc[season.fixtures["finished"], "event"].dropna().unique().astype(int))
    if not finished:
        return pd.DataFrame()
    start_gw = start_gw or max(5, finished[0] + 4)
    if holdout_from is not None:
        start_gw = max(start_gw, holdout_from)
    end_gw = end_gw or finished[-1]
    if warn:
        _warn_if_overlaps_tuning(start_gw, end_gw)

    use_congestion = ext_fixtures is not None and len(ext_fixtures)
    rows, pos_rows, euro_rows, calib_rows = [], [], [], []
    pos_of = season.players["element_type"]
    team_of = season.players["team"]
    for gw in range(start_gw, end_gw + 1):
        actual = h[h["round"] == gw].groupby("element")["total_points"].sum()
        if actual.empty:
            continue
        cong = congestion.build(season, ext_fixtures, gw, [gw], shrink_k=shrink_k) if use_congestion else None
        proj = project(season, [gw], upto_gw=gw, use_status=False, congestion=cong,
                       half_life=half_life, finishing_weight=finishing_weight,
                       minutes_sized_prior=minutes_sized_prior).xp[gw]
        form = _form(h, gw).reindex(actual.index).fillna(0)
        model = proj.reindex(actual.index).fillna(0)

        def top_avg(pred, idx=None):
            universe = actual if idx is None else actual.loc[idx]
            pool = pred if idx is None else pred.loc[idx]
            n = min(top_n, len(pool))
            return universe.loc[pool.nlargest(n).index].mean() if n else float("nan")

        rows.append({
            "gw": gw,
            "players": len(actual),
            "mae_model": (model - actual).abs().mean(),
            "mae_form": (form - actual).abs().mean(),
            "rank_corr_model": model.corr(actual, method="spearman"),
            "rank_corr_form": form.corr(actual, method="spearman"),
            f"top{top_n}_actual_model": top_avg(model),
            f"top{top_n}_actual_form": top_avg(form),
            "xp_total": model.sum(),
            "actual_total": actual.sum(),
        })

        for pos, label in POS_NAME.items():
            idx = pos_of[pos_of == pos].index.intersection(actual.index)
            if len(idx) < 5:
                continue
            a, f, m = actual.loc[idx], form.reindex(idx).fillna(0), model.reindex(idx).fillna(0)
            pos_rows.append({
                "gw": gw, "pos": label, "n": len(idx),
                "mae_model": (m - a).abs().mean(), "mae_form": (f - a).abs().mean(),
                "rank_corr_model": m.corr(a, method="spearman"), "rank_corr_form": f.corr(a, method="spearman"),
            })

        if cong is not None:
            flagged = cong["flagged"]
            in_europe = pd.Series(
                [_played_in_europe(flagged, team_of.get(pid), gw) for pid in actual.index],
                index=actual.index,
            )
            for grp, idx in (("europe", actual.index[in_europe]), ("other", actual.index[~in_europe])):
                if len(idx) < 5:
                    continue
                a, f_g, m_g = actual.loc[idx], form.reindex(idx).fillna(0), model.reindex(idx).fillna(0)
                euro_rows.append({
                    "gw": gw, "group": grp, "n": len(idx),
                    "mae_model": (m_g - a).abs().mean(), "mae_form": (f_g - a).abs().mean(),
                    "top_actual_model": top_avg(model, idx), "top_actual_form": top_avg(form, idx),
                })

        calib_rows.append(pd.DataFrame({"player": actual.index, "actual": actual.values, "model": model.values}))

    df = pd.DataFrame(rows)
    df.attrs["by_position"] = pd.DataFrame(pos_rows)
    df.attrs["by_european"] = pd.DataFrame(euro_rows)

    calib = pd.concat(calib_rows, ignore_index=True) if calib_rows else pd.DataFrame(columns=["player", "actual", "model"])
    if len(calib):
        calib["price"] = calib["player"].map(season.players["now_cost"])
        df.attrs["calibration_decile"] = _decile_calibration(calib)
        df.attrs["calibration_price"] = _price_band_calibration(calib)
    else:
        df.attrs["calibration_decile"] = pd.DataFrame()
        df.attrs["calibration_price"] = pd.DataFrame()
    return df


def decision_log(api, season, team_id, start_gw, end_gw):
    """Your actual captain pick and GW points vs. what the model would have
    projected as best, for each finished GW in range -- same walk-forward
    rule as run() above (upto_gw=gw, so the model only sees data from
    before that GW). Needs each GW's picks cached (or live) via api.picks();
    a GW that was never fetched just gets skipped rather than failing the
    whole log, since picks history isn't guaranteed to exist for GWs before
    you started using this tool.

    Scoped to captaincy only, not the transfer moves themselves: comparing
    what the optimizer would have bought/sold needs your bank/FT/squad
    reconstructed as of every past deadline and a full MILP re-solve per
    GW, which is a materially bigger job than this -- not attempted here."""
    hist = api.entry_history(team_id)
    rows_by_gw = {r["event"]: r for r in hist.get("current", [])}
    real_pts = season.history.set_index(["round", "element"])["total_points"] if len(season.history) else pd.Series()

    out = []
    for gw in range(start_gw, end_gw + 1):
        if gw not in rows_by_gw:
            continue
        try:
            picks = api.picks(team_id, gw)
        except FileNotFoundError:
            continue
        lineup = [pk["element"] for pk in picks["picks"] if pk.get("position", 99) <= 11]
        actual_cap = next((pk["element"] for pk in picks["picks"] if pk.get("is_captain")), None)
        if not lineup or actual_cap is None:
            continue

        proj_xp = project(season, [gw], upto_gw=gw, use_status=False).xp[gw]
        in_lineup = proj_xp.reindex(lineup).dropna()
        model_cap = int(in_lineup.idxmax()) if len(in_lineup) else None

        def real(pid):
            return real_pts.get((gw, pid), 0.0)

        out.append({
            "gw": gw,
            "actual_points": rows_by_gw[gw]["points"],
            "actual_captain": season.players.at[actual_cap, "web_name"],
            "model_captain": season.players.at[model_cap, "web_name"] if model_cap is not None else None,
            "agreed": model_cap == actual_cap,
            "swing_if_model_captain": (real(model_cap) - real(actual_cap)) if model_cap is not None else None,
        })
    return pd.DataFrame(out)


def summarise_decisions(df):
    if df.empty:
        return "No GWs with cached picks history to compare."
    n = len(df)
    agreed = int(df["agreed"].sum())
    swing_all = df["swing_if_model_captain"].dropna()
    swing_disagreed = df.loc[~df["agreed"], "swing_if_model_captain"].dropna()
    lines = [
        f"GWs compared: {n} (captain agreed with the model {agreed}/{n})",
        f"Actual points per GW: {df['actual_points'].mean():.1f}",
    ]
    if len(swing_disagreed):
        lines.append(f"Had you captained the model's pick on the {len(swing_disagreed)} GW(s) it disagreed with: "
                      f"{swing_all.sum():+.0f} pts total, {swing_disagreed.mean():+.1f}/GW on average "
                      f"over just those GWs")
    return "\n".join(lines)


def tune_out_of_sample(season, tune_start=5, tune_end=9, score_start=10, score_end=13,
                        half_life_grid=(2.0, 3.0, 4.0, 5.0, 6.0),
                        finishing_weight_grid=(0.1, 0.2, 0.3, 0.4, 0.5),
                        select_by="mae"):
    """Genuinely out-of-sample, unlike the default backtest table above --
    per TUNING_WINDOW's warning, that one partly scores the same window
    PLAYER_HALF_LIFE was hand-tuned on. Grid-searches PLAYER_HALF_LIFE and
    TEAM_FINISHING_WEIGHT on [tune_start, tune_end] only, then scores the
    winning combo on [score_start, score_end] -- a window the tuning step
    never saw -- next to the hardcoded module defaults scored on that same
    held-out window.

    select_by picks the grid-search criterion on the tuning window: "mae"
    (default, minimise mean MAE) or "top30" (maximise mean actual points of
    the model's top-30 picks -- a ranking-flavoured criterion that can
    disagree with MAE about which combo is "best")."""
    if select_by not in ("mae", "top30"):
        raise ValueError(f"select_by must be 'mae' or 'top30', got {select_by!r}")

    best = None
    grid = []
    for hl in half_life_grid:
        for fw in finishing_weight_grid:
            df = run(season, tune_start, tune_end, half_life=hl, finishing_weight=fw, warn=False)
            mae = df["mae_model"].mean() if len(df) else float("inf")
            top30 = df["top30_actual_model"].mean() if len(df) else float("-inf")
            grid.append({"half_life": hl, "finishing_weight": fw, "tune_mae": mae, "tune_top30": top30})
            score = mae if select_by == "mae" else -top30  # always minimise internally
            if best is None or score < best[0]:
                best = (score, hl, fw, mae, top30)
    _, best_hl, best_fw, tune_mae, tune_top30 = best

    return {
        "tune_window": (tune_start, tune_end),
        "score_window": (score_start, score_end),
        "select_by": select_by,
        "best_half_life": best_hl,
        "best_finishing_weight": best_fw,
        "tune_mae": tune_mae,
        "tune_top30": tune_top30,
        "held_out_tuned": run(season, score_start, score_end, half_life=best_hl, finishing_weight=best_fw, warn=False),
        "held_out_default": run(season, score_start, score_end, warn=False),
        "grid": pd.DataFrame(grid),
    }


def summarise_tuning(result):
    hl, fw = result["best_half_life"], result["best_finishing_weight"]
    t0, t1 = result["tune_window"]
    s0, s1 = result["score_window"]
    select_by = result.get("select_by", "mae")
    tuned, default = result["held_out_tuned"], result["held_out_default"]
    lines = [
        f"Out-of-sample tuning: PLAYER_HALF_LIFE and TEAM_FINISHING_WEIGHT grid-searched on GW{t0}-{t1} only, "
        f"selecting by {select_by}",
        f"  best: half_life={hl}, finishing_weight={fw} "
        f"(tune-window MAE {result['tune_mae']:.3f}, top30 {result['tune_top30']:.2f})",
        f"Scored on held-out GW{s0}-{s1}:",
    ]

    tw0, tw1 = TUNING_WINDOW
    if s0 <= tw1 and s1 >= tw0:
        lines.append(f"  note: GW{s0}-{s1} overlaps GW{tw0}-{tw1}, the window the hardcoded module defaults "
                     f"(PLAYER_HALF_LIFE={PLAYER_HALF_LIFE}) were themselves originally tuned on -- this window "
                     f"is genuinely out-of-sample for the GW{t0}-{t1}-tuned params below, but NOT for the "
                     f"defaults, which have already seen it. The comparison favours the defaults.")

    def row(label, df, extra=""):
        if not len(df):
            return f"  {label}: (no finished GWs in the score window)"
        return (f"  {label:<16} MAE {df['mae_model'].mean():.3f}  top30 {df['top30_actual_model'].mean():.2f}"
                f"  |  form MAE {df['mae_form'].mean():.3f}  top30 {df['top30_actual_form'].mean():.2f}{extra}")

    lines.append(row(f"GW{t0}-{t1}-tuned", tuned))
    lines.append(row("module defaults", default,
                      f"  (PLAYER_HALF_LIFE={PLAYER_HALF_LIFE}, TEAM_FINISHING_WEIGHT={TEAM_FINISHING_WEIGHT})"))
    return "\n".join(lines)


def summarise(df):
    if df.empty:
        return "Not enough finished gameweeks to backtest."
    top = [c for c in df.columns if c.startswith("top")]
    mean = df.mean(numeric_only=True)
    lines = [
        f"GWs tested: {int(df['gw'].min())} to {int(df['gw'].max())}",
        f"MAE           model {mean['mae_model']:.2f}   form {mean['mae_form']:.2f}",
        f"Rank corr     model {mean['rank_corr_model']:.3f}  form {mean['rank_corr_form']:.3f}",
        f"Top picks avg model {mean[top[0]]:.2f}   form {mean[top[1]]:.2f}   (actual pts of each method's top {top[0][3:].split('_')[0]})",
        f"Calibration   projected {mean['xp_total']:.0f} vs actual {mean['actual_total']:.0f} pts per GW across all players",
    ]

    by_pos = df.attrs.get("by_position")
    if by_pos is not None and len(by_pos):
        agg = by_pos.groupby("pos")[["mae_model", "mae_form", "rank_corr_model", "rank_corr_form"]].mean()
        agg = agg.reindex([p for p in POS_NAME.values() if p in agg.index])
        lines.append("")
        lines.append("By position:")
        for pos, row in agg.iterrows():
            lines.append(f"  {pos:<4} MAE model {row['mae_model']:.2f} form {row['mae_form']:.2f}   "
                          f"rank corr model {row['rank_corr_model']:.3f} form {row['rank_corr_form']:.3f}")

    euro = summarise_european(df)
    if euro:
        lines.append("")
        lines.append(euro)

    calib = summarise_calibration(df)
    if calib:
        lines.append("")
        lines.append(calib)
    return "\n".join(lines)


def summarise_calibration(df):
    """Sum of projected vs actual points, pooled across the whole backtest
    range, by projected-xP decile and by price band -- a systematic bias
    hiding in one slice (e.g. the model under-projecting the priciest
    attackers even while looking fine on average) wouldn't show up in the
    headline MAE/calibration numbers above, which average over everyone."""
    dec = df.attrs.get("calibration_decile")
    band = df.attrs.get("calibration_price")
    if dec is None or not len(dec):
        return ""
    lines = ["Calibration by projected-xP decile (0 = lowest-projected):"]
    for _, row in dec.iterrows():
        lines.append(f"  decile {int(row['decile']):>2}  n={int(row['n']):6d}  projected {row['projected']:9.1f}  "
                      f"actual {row['actual']:9.1f}  actual/projected {row['ratio']:.3f}")
    lines.append("")
    lines.append("Calibration by price band:")
    for _, row in band.iterrows():
        lines.append(f"  {str(row['price_band']):<9} n={int(row['n']):6d}  projected {row['projected']:9.1f}  "
                      f"actual {row['actual']:9.1f}  actual/projected {row['ratio']:.3f}")
    return "\n".join(lines)


def summarise_european(df):
    """Breaks the model/form MAE and top-N avg down by whether the player's
    team was flagged (either direction) for a European competition that
    week, vs. not -- only meaningful when congestion was actually wired into
    this run() call (ext_fixtures was passed); returns "" otherwise so
    summarise() can skip the section cleanly."""
    by_euro = df.attrs.get("by_european")
    if by_euro is None or not len(by_euro):
        return ""
    agg = by_euro.groupby("group")[["mae_model", "mae_form", "top_actual_model", "top_actual_form"]].mean()
    n = by_euro.groupby("group")["n"].mean()
    lines = ["By whether the team played in Europe (Champions/Europa/Conference League) that week:"]
    for grp, label in (("europe", "Europe"), ("other", "other")):
        if grp not in agg.index:
            continue
        row = agg.loc[grp]
        lines.append(f"  {label:<6} (~{n[grp]:.0f} players/GW)  MAE model {row['mae_model']:.3f} form "
                      f"{row['mae_form']:.3f}   top picks avg model {row['top_actual_model']:.2f} form "
                      f"{row['top_actual_form']:.2f}")
    return "\n".join(lines)
