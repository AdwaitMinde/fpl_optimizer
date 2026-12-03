"""Walk-forward check of the projections.

For each finished GW g the model only sees data from before g, projects g,
and gets compared with what actually happened. The baseline is a simple
form-style projection (average points over the previous 4 GWs), which is
roughly what most managers go on.
"""
import sys

import pandas as pd

from .config import POS_NAME
from .model import TUNING_WINDOW, project


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def _form(history, gw, window=4):
    h = history[(history["round"] < gw) & (history["round"] >= gw - window)]
    return h.groupby("element")["total_points"].sum() / window


def _warn_if_overlaps_tuning(start_gw, end_gw):
    t0, t1 = TUNING_WINDOW
    if start_gw <= t1 and end_gw >= t0:
        log(f"[backtest] warning: GW{start_gw}-{end_gw} overlaps GW{t0}-{t1}, the window "
            f"PLAYER_HALF_LIFE was tuned on -- these results are partly in-sample. Pass "
            f"--holdout-from {t1 + 1} for a clean out-of-sample score.")


def run(season, start_gw=None, end_gw=None, top_n=30, holdout_from=None):
    h = season.history
    finished = sorted(season.fixtures.loc[season.fixtures["finished"], "event"].dropna().unique().astype(int))
    if not finished:
        return pd.DataFrame()
    start_gw = start_gw or max(5, finished[0] + 4)
    if holdout_from is not None:
        start_gw = max(start_gw, holdout_from)
    end_gw = end_gw or finished[-1]
    _warn_if_overlaps_tuning(start_gw, end_gw)

    rows, pos_rows = [], []
    pos_of = season.players["element_type"]
    for gw in range(start_gw, end_gw + 1):
        actual = h[h["round"] == gw].groupby("element")["total_points"].sum()
        if actual.empty:
            continue
        proj = project(season, [gw], upto_gw=gw, use_status=False).xp[gw]
        form = _form(h, gw).reindex(actual.index).fillna(0)
        model = proj.reindex(actual.index).fillna(0)

        def top_avg(pred):
            return actual.loc[pred.nlargest(top_n).index].mean()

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

    df = pd.DataFrame(rows)
    df.attrs["by_position"] = pd.DataFrame(pos_rows)
    return df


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
    return "\n".join(lines)
