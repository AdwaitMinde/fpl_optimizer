"""Walk-forward check of the projections.

For each finished GW g the model only sees data from before g, projects g,
and gets compared with what actually happened. The baseline is a simple
form-style projection (average points over the previous 4 GWs), which is
roughly what most managers go on.
"""
import pandas as pd

from .model import project


def _form(history, gw, window=4):
    h = history[(history["round"] < gw) & (history["round"] >= gw - window)]
    return h.groupby("element")["total_points"].sum() / window


def run(season, start_gw=None, end_gw=None, top_n=30):
    h = season.history
    finished = sorted(season.fixtures.loc[season.fixtures["finished"], "event"].dropna().unique().astype(int))
    if not finished:
        return pd.DataFrame()
    start_gw = start_gw or max(5, finished[0] + 4)
    end_gw = end_gw or finished[-1]

    rows = []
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
    return pd.DataFrame(rows)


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
    return "\n".join(lines)
