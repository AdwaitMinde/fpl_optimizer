from dataclasses import replace

import pandas as pd
import pytest

from fpl import ask
from fpl.captain import captain_table
from fpl.optimizer import Settings, optimize


@pytest.fixture(scope="module")
def ctx(world):
    """A minimal but structurally real Context for exercising ask.py's text
    generation. The chip grid/recs are hand-built (not chips.evaluate()'s
    full per-chip MILP re-solve, which is both slow and -- at a tight test
    time limit -- prone to the solver returning an incomplete solution; that
    solve path already isn't under test here, only how ask.py reads its
    output shape)."""
    season, state, proj = world
    gw = season.next_gw
    settings = Settings(time_limit=30)
    hold = optimize(proj.xp, season.players, state, {}, replace(settings, freeze=True))
    plan = optimize(proj.xp, season.players, state, {}, settings)

    recs = [
        {"chip": "wildcard", "start": gw, "window_end": gw + 5, "gw": gw, "gain": 12.3,
         "action": "Play now", "why": "Expires after GW%d, +12.3 xP." % (gw + 5)},
        {"chip": "freehit", "start": gw, "window_end": gw + 5, "gw": None, "gain": None,
         "action": "Hold", "why": "Best slot is only +2.0 xP."},
    ]
    grid = pd.DataFrame([
        {"chip": "wildcard", "start": gw, "gw": gw, "window_end": gw + 5, "gain": 12.3, "plan": plan},
        {"chip": "wildcard", "start": gw, "gw": gw + 1, "window_end": gw + 5, "gain": 8.1, "plan": plan},
    ])
    candidates = set(plan.weeks[0].lineup) | set(proj.xp[gw].nlargest(10).index)
    caps = captain_table(proj, season, gw, candidates, xi=plan.weeks[0].lineup)

    class C:
        pass

    c = C()
    c.season, c.state, c.proj = season, state, proj
    c.plan, c.hold, c.grid, c.recs, c.caps = plan, hold, grid, recs, caps
    c.gw, c.gws = gw, list(proj.xp.columns)
    return c


def _web_name(ctx_obj, pid):
    return ctx_obj.season.players.at[pid, "web_name"]


def test_canned_questions_do_not_crash(ctx):
    squad_player = _web_name(ctx, ctx.state.squad[0])
    questions = [
        "why captain",
        f"why sell {squad_player}",
        "why wildcard",
        f"explain {squad_player}",
        "why bench boost",
        f"why bench {squad_player}",
        "asdlkjasd nonsense question",
    ]
    for q in questions:
        out = ask.answer(q, ctx)
        assert isinstance(out, str) and out.strip()


def test_unresolvable_player_name_is_friendly_not_fatal():
    class C:
        pass

    c = C()
    import pandas as pd
    c.season = type("S", (), {"players": pd.DataFrame({"web_name": pd.Series([], dtype="object")})})()
    out = ask.answer("why sell Zzzznotaplayer", c)
    assert isinstance(out, str)
    assert "zzzznotaplayer" in out.lower() or "couldn't pin down" in out.lower()


def test_fallback_on_unrecognized_question(ctx):
    assert ask.answer("this means absolutely nothing at all", ctx) == ask.HELP_TEXT
    assert ask.answer("", ctx) == ask.HELP_TEXT
