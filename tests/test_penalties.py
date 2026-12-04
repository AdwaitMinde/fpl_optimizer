from fpl import overrides as ov_mod
from fpl.config import PEN_CONVERSION, PEN_HISTORY_DISCOUNT, PENS_PER_MATCH
from fpl.model import player_params, project


def _override_path(tmp_path, team_short, takers):
    path = tmp_path / "overrides.yaml"
    names = ", ".join(takers)
    path.write_text(f"penalties:\n  {team_short}: [{names}]\n", encoding="utf-8")
    return path


def _override_path_since(tmp_path, team_short, first_name, since, backups=()):
    path = tmp_path / "overrides.yaml"
    items = [f"{{{first_name}: {since}}}"] + list(backups)
    path.write_text(f"penalties:\n  {team_short}: [{', '.join(items)}]\n", encoding="utf-8")
    return path


def test_no_penalties_override_is_a_noop(world):
    season, _, proj = world
    gw = season.next_gw
    rows = proj.rows[proj.rows["gw"] == gw]
    assert "e_pen_goals" in rows.columns
    assert (rows["e_pen_goals"] == 0).all()


def test_brand_new_taker_gains_xp_roughly_per_the_raw_formula(world, tmp_path):
    """A taker named with `since` right before upto_gw has ~0 real history
    to back out (frac is small), regardless of PEN_HISTORY_DISCOUNT -- so
    the net uplift should still land under the raw formula, not at 0 and
    not at the full amount either. (An *established* taker, since=None, is
    a different case now -- see test_established_taker_nets_out_near_zero.)"""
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

    path = _override_path_since(tmp_path, team_short, name, gw - 1)
    ov = ov_mod.load(season, path)
    after = project(season, [gw], overrides=ov)

    before_xp = proj.xp.at[pid, gw]
    after_xp = after.xp.at[pid, gw]
    row = after.rows[(after.rows["player"] == pid) & (after.rows["gw"] == gw)].iloc[0]
    goal_pts = season.scoring["goals"][p.at[pid, "element_type"]]
    raw = PENS_PER_MATCH * PEN_CONVERSION * goal_pts * row.p_app

    delta = after_xp - before_xp
    assert row.e_pen_goals > 0
    assert 0 < delta < raw


def test_established_taker_nets_out_near_zero(world, tmp_path):
    """With PEN_HISTORY_DISCOUNT=1.0 and since=None (frac=1.0), an
    established taker's forward penalty estimate and the backed-out
    historical estimate should roughly cancel on a close-to-neutral
    fixture: net change in (e_goals + e_pen_goals) is PENS_PER_MATCH *
    PEN_CONVERSION * att_mult * (on_pitch_fraction - 1), which is small for
    a high-minutes player since on_pitch_fraction is then close to 1."""
    season, _, proj = world
    gw = season.next_gw
    p = season.players

    # high p_start -> on_pitch fraction close to 1 -> small residual
    cand = proj.params[(proj.params["pos"] != 1) & (proj.params["xg90"] > 0.1) & (proj.params["p_start"] > 0.85)]
    assert len(cand)
    pid = cand.index[0]
    name = p.at[pid, "web_name"]
    team_id = int(p.at[pid, "team"])
    team_short = season.team_names[team_id]

    ov = ov_mod.load(season, _override_path(tmp_path, team_short, [name]))
    after = project(season, [gw], overrides=ov)
    row = after.rows[(after.rows["player"] == pid) & (after.rows["gw"] == gw)].iloc[0]
    before_row = proj.rows[(proj.rows["player"] == pid) & (proj.rows["gw"] == gw)].iloc[0]

    net = (row.e_goals + row.e_pen_goals) - before_row.e_goals
    assert abs(net) < 0.02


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


def _first_choice_candidate(proj):
    cand = proj.params[(proj.params["pos"] != 1) & (proj.params["xg90"] > 0.2) & (proj.params["p_start"] > 0.6)]
    assert len(cand)
    return cand.index[0]


def test_since_close_to_upto_gw_backs_out_less_than_whole_season(world, tmp_path):
    """A taker named with `since` right before upto_gw has almost no real
    overlap to back out, so the net uplift should land closer to the raw
    (undiscounted) formula than the whole-season (since=None) default."""
    season, _, proj = world
    gw = season.next_gw
    p = season.players
    pid = _first_choice_candidate(proj)
    name = p.at[pid, "web_name"]
    team_id = int(p.at[pid, "team"])
    team_short = season.team_names[team_id]

    whole_season = ov_mod.load(season, _override_path(tmp_path, team_short, [name]))
    recent_only = ov_mod.load(season, _override_path_since(tmp_path, team_short, name, gw - 1))

    delta_whole = project(season, [gw], overrides=whole_season).xp.at[pid, gw] - proj.xp.at[pid, gw]
    delta_recent = project(season, [gw], overrides=recent_only).xp.at[pid, gw] - proj.xp.at[pid, gw]
    assert delta_recent > delta_whole


def test_backup_taker_history_is_never_touched(world, tmp_path):
    """Only the first-choice taker's xg90 gets a discount backed out --
    backups cascade some forward xP but aren't assumed to have a real
    penalty-scoring history worth correcting."""
    season, _, proj = world
    gw = season.next_gw
    p = season.players
    pid1 = _first_choice_candidate(proj)
    team_id = int(p.at[pid1, "team"])
    mate = p[(p["team"] == team_id) & (p.index != pid1) & (p["element_type"] != 1)].index[0]
    n1, n2 = p.at[pid1, "web_name"], p.at[mate, "web_name"]
    team_short = season.team_names[team_id]

    ov = ov_mod.load(season, _override_path(tmp_path, team_short, [n1, n2]))
    after = project(season, [gw], overrides=ov)
    assert after.params.at[mate, "xg90"] == proj.params.at[mate, "xg90"]
    assert after.params.at[pid1, "xg90"] < proj.params.at[pid1, "xg90"]


def test_discount_matches_the_per90_converted_formula(world, tmp_path):
    """Direct numeric check of the xg90 reduction: PEN_HISTORY_DISCOUNT *
    frac * PENS_PER_MATCH * PEN_CONVERSION, converted from a per-match to a
    per-90 figure by dividing by the player's own on-pitch fraction --
    not left as a per-match number subtracted straight from a per-90 rate."""
    season, _, proj = world
    gw = season.next_gw
    p = season.players
    pid = _first_choice_candidate(proj)
    name = p.at[pid, "web_name"]
    team_id = int(p.at[pid, "team"])
    team_short = season.team_names[team_id]

    ov = ov_mod.load(season, _override_path(tmp_path, team_short, [name]))  # since=None -> frac=1.0
    after_params = player_params(season, gw)  # baseline, pre-override
    on_pitch = (after_params.at[pid, "p_start"] * after_params.at[pid, "mins_start"]
                + after_params.at[pid, "p_sub"] * after_params.at[pid, "mins_sub"]) / 90
    expected_cut = PEN_HISTORY_DISCOUNT * 1.0 * PENS_PER_MATCH * PEN_CONVERSION / on_pitch

    projected = project(season, [gw], overrides=ov)
    actual_cut = proj.params.at[pid, "xg90"] - projected.params.at[pid, "xg90"]
    assert abs(actual_cut - expected_cut) < 1e-9
