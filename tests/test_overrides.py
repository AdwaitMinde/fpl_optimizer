import pytest

from fpl import overrides
from fpl.model import project


def _write(tmp_path, text):
    p = tmp_path / "overrides.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_missing_file_is_a_noop(world, tmp_path):
    season, _, _ = world
    ov = overrides.load(season, tmp_path / "nope.yaml")
    assert ov.availability == {} and ov.start_prob == {} and ov.penalties == {}
    assert ov.ban == () and ov.lock == () and ov.applied == []


def test_missing_file_logs_to_stderr(world, tmp_path, capsys):
    season, _, _ = world
    path = tmp_path / "nope.yaml"
    overrides.load(season, path)
    assert f"no overrides.yaml found at {path}" in capsys.readouterr().err


def test_no_overrides_flag_disables_even_an_existing_file(world, tmp_path):
    season, _, _ = world
    pid = season.players.index[0]
    name = season.players.at[pid, "web_name"]
    path = _write(tmp_path, f"availability:\n  {name}: 0\n")
    ov = overrides.load(season, path, enabled=False)
    assert ov.availability == {}


def test_disabled_logs_nothing(world, tmp_path, capsys):
    season, _, _ = world
    pid = season.players.index[0]
    name = season.players.at[pid, "web_name"]
    path = _write(tmp_path, f"availability:\n  {name}: 0\n")
    overrides.load(season, path, enabled=False)
    assert capsys.readouterr().err == ""


def test_parses_and_resolves_every_section(world, tmp_path):
    season, _, _ = world
    p = season.players
    pid = p.index[0]
    name = p.at[pid, "web_name"]
    team_id = int(p.at[pid, "team"])
    team_short = season.team_names[team_id]
    # a second player on the same team, for the penalty-order list
    mate = p[(p["team"] == team_id) & (p.index != pid)].index[0]
    mate_name = p.at[mate, "web_name"]

    path = _write(tmp_path, f"""
availability:
  {name}: 60
start_prob:
  {mate_name}: 0.9
penalties:
  {team_short}: [{name}, {mate_name}]
ban: [{mate_name}]
lock: [{name}]
""")
    ov = overrides.load(season, path)
    assert ov.availability[pid] == {"next": 60.0}
    assert ov.start_prob[mate] == 0.9
    assert ov.penalties[team_id] == [pid, mate]
    assert ov.ban == (mate,)
    assert ov.lock == (pid,)
    assert len(ov.applied) == 5  # one line per entry, for the report


def test_applied_count_logged_to_stderr(world, tmp_path, capsys):
    season, _, _ = world
    pid = season.players.index[0]
    name = season.players.at[pid, "web_name"]
    path = _write(tmp_path, f"availability:\n  {name}: 60\n")
    overrides.load(season, path)
    assert f"overrides: 1 entries applied from {path}" in capsys.readouterr().err


def test_unmatched_name_fails_loudly(world, tmp_path):
    season, _, _ = world
    path = _write(tmp_path, "availability:\n  Definitely Not A Real Player Name: 50\n")
    with pytest.raises(SystemExit):
        overrides.load(season, path)


def test_availability_override_feeds_into_projection(world, tmp_path):
    season, _, proj = world
    gw = season.next_gw
    # pick a player currently projected to score something next GW
    pid = proj.xp[gw][proj.xp[gw] > 0.5].index[0]
    name = season.players.at[pid, "web_name"]
    path = _write(tmp_path, f"availability:\n  {name}: 0\n")
    ov = overrides.load(season, path)
    overridden = project(season, [gw], overrides=ov).xp.at[pid, gw]
    assert overridden == 0.0


def test_start_prob_override_feeds_into_projection(world, tmp_path):
    season, _, proj = world
    gw = season.next_gw
    # a fringe player the model currently rates as unlikely to start
    pid = proj.params[proj.params["p_start"] < 0.3].index[0]
    name = season.players.at[pid, "web_name"]
    before = proj.xp.at[pid, gw]
    path = _write(tmp_path, f"start_prob:\n  {name}: 0.95\n")
    ov = overrides.load(season, path)
    after = project(season, [gw], overrides=ov).xp.at[pid, gw]
    assert after > before
