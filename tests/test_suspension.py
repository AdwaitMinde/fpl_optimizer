from fpl import report
from fpl.model import project, yellow_card_risk


def test_identifies_players_one_booking_from_a_ban(world):
    season, _, _ = world
    risk = yellow_card_risk(season)
    h = season.history[season.history["round"] <= season.current_gw]
    cum = h.groupby("element")["yellow_cards"].sum()

    assert season.next_gw <= 19  # the fake fixture list hasn't reached the second cut-off
    on_the_edge = cum[cum == 4].index
    assert len(on_the_edge), "expected at least one player on 4 league yellows in the fixture data"
    for pid in on_the_edge:
        assert risk[int(pid)] == (4, 5)

    safe = cum[cum == 0].index
    assert len(safe)
    assert int(safe[0]) not in risk


def test_flagged_in_check_before_the_deadline(world):
    season, _, proj = world
    risk = yellow_card_risk(season)
    assert risk, "need at least one at-risk player for this test to mean anything"
    pid = next(iter(risk))
    reasons = report._reasons_for(season, proj, pid)
    assert any("one booking from a ban" in r for r in reasons)


def test_suspension_risk_off_by_default(world):
    season, state, proj = world
    gw = season.next_gw
    default = project(season, [gw, gw + 1])
    explicit_off = project(season, [gw, gw + 1], suspension_risk=False)
    pd_testing_ok = (default.xp == explicit_off.xp).all().all()
    assert pd_testing_ok
    # and the world fixture itself (built without the flag) matches too
    assert (proj.xp[[gw, gw + 1]] == default.xp).all().all()


def test_suspension_risk_cuts_availability_the_gw_after_next(world):
    season, _, _ = world
    gw = season.next_gw
    risk = yellow_card_risk(season)
    assert risk

    off = project(season, [gw, gw + 1], suspension_risk=False)
    on = project(season, [gw, gw + 1], suspension_risk=True)
    # pick whichever at-risk player actually has something to lose, so the
    # assertion isn't accidentally comparing 0 to 0
    pid = max(risk, key=lambda p: off.xp.at[p, gw + 1])
    assert off.xp.at[pid, gw + 1] > 0

    assert on.xp.at[pid, gw] == off.xp.at[pid, gw]           # next GW itself: untouched
    assert on.xp.at[pid, gw + 1] < off.xp.at[pid, gw + 1]    # the GW after: cut
