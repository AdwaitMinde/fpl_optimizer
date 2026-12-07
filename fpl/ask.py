"""Interactive, offline Q&A over a built plan.

No LLM, no network call: every answer is composed from the same numbers
`report.py` already turned into markdown (Projection.rows, the chip grid,
the captain table) -- see __main__.build_context() for how a Context is
assembled. Intent matching is deliberately simple keyword/regex matching,
not NLP; anything unrecognised returns HELP_TEXT rather than guessing.
"""
import re

from . import report
from .config import CHIP_LABEL, POS_NAME, XI_MAX
from .names import resolve_player

HELP_TEXT = """Try questions like:
  why captain <name>            why not captain <name>
  why sell <name>                why buy <name>
  why <name> for <name>          (compares two players)
  why wildcard / why hold wildcard / why bench boost / why triple captain
  why bench <name>                why not <name> in the xi
  explain <name>                  breakdown <name>
quit / exit to leave."""

_CHIP_ALIASES = [
    ("triple captain", "3xc"), ("triplecaptain", "3xc"), ("3xc", "3xc"),
    ("bench boost", "bboost"), ("benchboost", "bboost"), ("bboost", "bboost"),
    ("free hit", "freehit"), ("freehit", "freehit"),
    ("wildcard", "wildcard"),
]

_CAPTAIN_STOPWORDS = {"why", "not", "should", "i", "captain", "cap", "the", "my"}
_BENCH_STOPWORDS = {"why", "not", "is", "on", "in", "the", "a", "my", "bench", "benched", "xi", "team", "squad"}
_FILLER = {"this", "week", "gw", "please", "now", "the", "a", "my", "team", "squad", "?"}


def _clean_name(s):
    s = re.sub(r"[?.!]+$", "", s.strip())
    tokens = [t for t in s.split() if t.lower() not in _FILLER]
    return " ".join(tokens)


def _extract_name(ql, stopwords):
    tokens = [t for t in re.split(r"\s+", ql.strip()) if t.lower() not in stopwords]
    return " ".join(tokens).strip()


def answer(question, ctx):
    ql = question.strip().lower()
    if not ql:
        return HELP_TEXT
    try:
        for alias, key in _CHIP_ALIASES:
            if alias in ql:
                return _answer_chip(key, ctx)

        m = re.search(r"\bwhy\s+(sell|buy)\s+(.+)", ql)
        if m:
            return _answer_sell_buy(m.group(1), m.group(2), ctx)

        m = re.search(r"\bwhy\s+(.+?)\s+for\s+(.+)", ql)
        if m and "captain" not in ql and "bench" not in ql:
            return _answer_compare(m.group(1), m.group(2), ctx)

        if re.search(r"\bcaptain\b|\bcap\b", ql):
            return _answer_captain(ql, ctx)

        if "bench" in ql or re.search(r"\bin the (xi|team|squad)\b", ql):
            return _answer_bench(ql, ctx)

        m = re.search(r"\b(?:explain|breakdown)\s+(.+)", ql)
        if m:
            return _answer_explain(m.group(1), ctx)
    except SystemExit as e:
        # resolve_player() raises this when it can't pin down a name --
        # that message is already a good, friendly answer on its own.
        return str(e)

    return HELP_TEXT


def _answer_captain(ql, ctx):
    name = _extract_name(ql, _CAPTAIN_STOPWORDS)
    cap_df, safe, upside, _blank_pairs = ctx.caps
    p = ctx.season.players
    cur = ctx.plan.weeks[0].captain
    cur_name = p.at[cur, "web_name"]
    lines = [f"Current captain: {cur_name} ({ctx.proj.xp.at[cur, ctx.gw]:.2f} xP this GW)."]

    if not name:
        if upside != cur:
            lines.append(f"Upside alternative: {p.at[upside, 'web_name']} (within 1 xP, better haul odds).")
        else:
            lines.append("No close alternative beat it on haul odds.")
        return "\n".join(lines)

    pid = resolve_player(ctx.season, name)
    pname = p.at[pid, "web_name"]
    if pid == cur:
        return f"{pname} IS the captain pick this week ({ctx.proj.xp.at[pid, ctx.gw]:.2f} xP)."

    row = cap_df[cap_df["player"] == pid]
    if len(row):
        r = row.iloc[0]
        lines.append(f"{pname}: {r.xp:.2f} xP, {r.haul:.0%} chance of a 10+ haul, {r.blank:.0%} chance of <=2.")
    else:
        lines.append(f"{pname}: {ctx.proj.xp.at[pid, ctx.gw]:.2f} xP this GW -- not among the top "
                     f"{len(cap_df)} captain candidates this week.")
    lines.append(f"{cur_name} was picked for the highest raw xP" +
                 (f"; {p.at[upside, 'web_name']} is the upside alternative (within 1 xP, better haul odds)."
                  if upside != cur else "."))
    return "\n".join(lines)


def _answer_chip(key, ctx):
    rec = next((r for r in ctx.recs if r["chip"] == key), None)
    if rec is None:
        return f"{CHIP_LABEL[key]} isn't part of this plan (no chips left, or --no-chips was used)."
    lines = [f"{CHIP_LABEL[key]}: {rec['action']}. {rec['why']}"]
    if ctx.grid is not None and len(ctx.grid):
        sub = ctx.grid[(ctx.grid["chip"] == key) & (ctx.grid["start"] == rec["start"])]
        if len(sub):
            per_gw = ", ".join(f"GW{int(g)} {v:+.1f}" for g, v in sorted(zip(sub["gw"], sub["gain"])))
            lines.append(f"xP gain by gameweek if played: {per_gw}")
    return "\n".join(lines)


def _answer_sell_buy(action, raw_name, ctx):
    pid = resolve_player(ctx.season, _clean_name(raw_name))
    p = ctx.season.players
    pname = p.at[pid, "web_name"]
    w0 = ctx.plan.weeks[0]
    horizon_xp = ctx.proj.xp.loc[pid].sum()
    lines = [f"{pname}: {horizon_xp:.1f} xP over the horizon, £{p.at[pid, 'now_cost']:.1f}m, "
             f"starts {ctx.proj.params.at[pid, 'p_start']:.0%} of games."]

    if action == "sell":
        if pid in w0.sells:
            lines.append(f"Yes -- {pname} is sold this week.")
        elif pid in ctx.state.squad:
            lines.append(f"{pname} is kept -- projected points and price trend didn't justify selling.")
        else:
            lines.append(f"{pname} isn't in your squad.")
    else:
        if pid in w0.buys:
            lines.append(f"Yes -- {pname} is bought this week.")
        else:
            lines.append(f"{pname} isn't bought this week -- something else scored higher net of price and "
                         f"transfer cost.")

    reasons = report._reasons_for(ctx.season, ctx.proj, pid)
    if reasons:
        lines.append("Flags: " + "; ".join(reasons))
    return "\n".join(lines)


def _answer_compare(raw_a, raw_b, ctx):
    a = resolve_player(ctx.season, _clean_name(raw_a))
    b = resolve_player(ctx.season, _clean_name(raw_b))
    p = ctx.season.players

    def line(pid):
        return (f"{p.at[pid, 'web_name']}: {ctx.proj.xp.loc[pid].sum():.1f} xP horizon, "
                f"£{p.at[pid, 'now_cost']:.1f}m, starts {ctx.proj.params.at[pid, 'p_start']:.0%}")

    return line(a) + "\n" + line(b)


def _answer_bench(ql, ctx):
    name = _extract_name(ql, _BENCH_STOPWORDS)
    if not name:
        return HELP_TEXT
    pid = resolve_player(ctx.season, name)
    w0 = ctx.plan.weeks[0]
    p = ctx.season.players
    pos = p.at[pid, "element_type"]
    pname = p.at[pid, "web_name"]

    if pid in w0.lineup:
        return f"{pname} IS in the starting XI this week ({ctx.proj.xp.at[pid, ctx.gw]:.1f} xP)."
    if pid not in w0.bench:
        return f"{pname} isn't in your squad this week."

    same_pos_xi = [q for q in w0.lineup if p.at[q, "element_type"] == pos]
    weakest = min(same_pos_xi, key=lambda q: ctx.proj.xp.at[q, ctx.gw]) if same_pos_xi else None
    lines = [f"{pname} is on the bench ({ctx.proj.xp.at[pid, ctx.gw]:.1f} xP this GW)."]
    if weakest is not None:
        w_xp, p_xp = ctx.proj.xp.at[weakest, ctx.gw], ctx.proj.xp.at[pid, ctx.gw]
        lines.append(f"Weakest {POS_NAME[pos]} in the XI: {p.at[weakest, 'web_name']} ({w_xp:.1f} xP).")
        if p_xp > w_xp and len(same_pos_xi) >= XI_MAX.get(pos, 5):
            lines.append(f"Formation is already at the {POS_NAME[pos]} cap ({XI_MAX[pos]}) -- it's not a pure "
                         f"quality call, another position would have to make room too.")
        elif p_xp <= w_xp:
            lines.append("Lower projected points than every same-position starter this week.")
    return "\n".join(lines)


def _answer_explain(raw_name, ctx):
    pid = resolve_player(ctx.season, _clean_name(raw_name))
    rows = ctx.proj.rows
    row = rows[(rows["player"] == pid) & (rows["gw"] == ctx.gw)]
    p = ctx.season.players
    pname = p.at[pid, "web_name"]
    if not len(row):
        return f"No fixture projected for {pname} in GW{ctx.gw}."

    r = row.iloc[0]
    lines = [
        f"{pname} GW{ctx.gw} ({r.xp:.2f} xP):",
        f"  appearance {r.p_app:.0%}, 60+ mins {r.p60:.0%}",
        f"  goals {r.e_goals:.2f}, assists {r.e_assists:.2f}, clean sheet {r.p_cs:.0%}",
        f"  bonus {r.e_bonus:.2f}, defensive contribution {r.p_dc:.0%}",
    ]
    if r.e_pen_goals > 0.001:
        lines.append(f"  penalty goals {r.e_pen_goals:.2f} (overrides.yaml penalty order)")
    if r.pos == 1:
        lines.append(f"  saves {r.e_saves:.2f}")
    if r.cong_category != "none" and abs(r.cong_mult - 1.0) > 0.05:
        team = ctx.season.team_names.get(p.at[pid, "team"], p.at[pid, "team"])
        when = {"congested": "before", "resting": "after", "both": "before and after"}[r.cong_category]
        lines.append(f"  fixture congestion: {team} plays a cup/Europe match {when} this GW -- starts "
                     f"{r.cong_rate_congested:.0%} of '{r.cong_category}' weeks vs {r.cong_rate_normal:.0%} normally "
                     f"(x{r.cong_mult:.2f}, {r.cong_source}-level evidence)")
    return "\n".join(lines)
