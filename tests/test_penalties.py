from fpl import overrides as ov_mod
from fpl.config import PEN_CONVERSION, PENS_PER_MATCH
from fpl.model import project


def _override_path(tmp_path, team_short, takers):
    path = tmp_path / "overrides.yaml"
    names = ", ".join(takers)
    path.write_text(f"penalties:\n  {team_short}: [{names}]\n", encoding="utf-8")
    return path


def test_no_penalties_override_is_a_noop(world):
    season, _, proj = world
    gw = season.next_gw
    rows = proj.rows[proj.rows["gw"] == gw]
    assert "e_pen_goals" in rows.columns
    assert (rows["e_pen_goals"] == 0).all()


def test_first_choice_taker_gains_xp_roughly_per_the_raw_formula(world, tmp_path):
    season, _, proj = world
    gw = season.next_gw
    p = season.players

    # an outfield player with a real goal rate and decent minutes (a
    # goalkeeper would have xg90 == 0 and nothing to discount against)
    cand = proj.params[(proj.params["pos"] != 1) & (proj.params["xg90"] > 0.2) & (proj.params["p_start"] > 0.6)]
    assert len(cand)
    pid = cand.index[0]
    name = p.at[pid, "web_name"]
    team_id = int(p.at[pid, "team"])
    team_short = season.team_names[team_id]

    path = _override_path(tmp_path, team_short, [name])
    ov = ov_mod.load(season, path)
    after = project(season, [gw], overrides=ov)

    before_xp = proj.xp.at[pid, gw]
    after_xp = after.xp.at[pid, gw]
    row = after.rows[(after.rows["player"] == pid) & (after.rows["gw"] == gw)].iloc[0]
    goal_pts = season.scoring["goals"][p.at[pid, "element_type"]]
    raw = PENS_PER_MATCH * PEN_CONVERSION * goal_pts * row.p_app

    delta = after_xp - before_xp
    assert row.e_pen_goals > 0
    # The double-counting guard (PEN_HISTORY_DISCOUNT) deliberately backs
    # out only part of the raw estimate -- see its comment in config.py --
    # so the net uplift lands somewhere under the raw formula, not at 0 and
    # not at the full amount either.
    assert 0 < delta < raw


def test_penalty_share_cascades_to_second_choice_taker(world, tmp_path):
    season, _, proj = world
    gw = season.next_gw
    p = season.players

    # a first-choice taker who isn't a 100%-minutes lock, so there's a
    # genuine leftover share for the second name to pick up
    cand = proj.params[(proj.params["pos"] != 1) & (proj.params["p_start"] > 0.4) & (proj.params["p_start"] < 0.9)]
    assert len(cand)
    pid1 = cand.index[0]
    team_id = int(p.at[pid1, "team"])
    mate = p[(p["team"] == team_id) & (p.index != pid1) & (p["element_type"] != 1)].index[0]
    n1, n2 = p.at[pid1, "web_name"], p.at[mate, "web_name"]
    team_short = season.team_names[team_id]

    path = _override_path(tmp_path, team_short, [n1, n2])
    ov = ov_mod.load(season, path)
    rows = project(season, [gw], overrides=ov).rows
    rows = rows[rows["gw"] == gw]
    row1 = rows[rows["player"] == pid1].iloc[0]
    row2 = rows[rows["player"] == mate].iloc[0]

    assert row1.e_pen_goals > 0
    assert row2.e_pen_goals > 0  # leftover share from taker 1's incomplete minutes
    assert row1.e_pen_goals > row2.e_pen_goals
