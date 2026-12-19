from collections import Counter

import pytest  # noqa: F401

from fpl import model
from fpl.config import MAX_PER_CLUB, SQUAD_COUNT
from fpl.model import RATE_PRIOR, _trust, player_params, team_strength
from fpl.optimizer import Settings, optimize
from fpl.squad import _sell_price, free_transfers


def test_sell_price():
    assert _sell_price(5.0, 5.3) == 5.1
    assert _sell_price(5.0, 5.4) == 5.2
    assert _sell_price(5.0, 4.8) == 4.8
    assert _sell_price(7.5, 7.5) == 7.5


def test_free_transfers_banking():
    rows = [{"event": e, "event_transfers": t} for e, t in [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0)]]
    assert free_transfers(rows, 1, {}) == 5          # capped at 5
    rows = [{"event": 1, "event_transfers": 0}, {"event": 2, "event_transfers": 0}, {"event": 3, "event_transfers": 3}]
    assert free_transfers(rows, 1, {}) == 1          # hit taken, back to 1
    rows = [{"event": 1, "event_transfers": 0}, {"event": 2, "event_transfers": 0}, {"event": 3, "event_transfers": 12}]
    assert free_transfers(rows, 1, {3: "wildcard"}) == 2  # wildcard keeps them


def test_projections_sane(world):
    season, _, proj = world
    gw = season.next_gw
    xp = proj.xp[gw]
    assert xp.min() >= 0
    assert 3 < xp.max() < 15
    injured = season.players[(season.players["status"] == "i") & (season.players["chance_of_playing_next_round"] == 0)]
    assert (xp.loc[injured.index] == 0).all()


def test_p_start_not_capped_for_ever_present_player(world):
    season, _, proj = world
    gw = season.next_gw
    params = proj.params
    everpresent = params[(params["games"] >= 10) & (params["p_start"] > 0.9)]
    assert len(everpresent), "expected at least one nailed starter by this many games"
    assert everpresent["p_start"].max() > 0.97

    # early season (few games played): shrinkage toward the prior should
    # still dominate for a player who's started only 1 of 2 appearances
    early = player_params(season, upto_gw=3)
    thin = early[(early["games"] <= 2) & (early["games"] > 0)]
    one_of_two = thin[(thin["p_start"] > 0.3) & (thin["p_start"] < 0.7)]
    assert len(one_of_two), "expected a thin-evidence player with a mixed start record"
    assert one_of_two["p_start"].max() < 0.97


def test_trust_minutes_sized_prior_vanishes_for_high_evidence():
    """Pre-registered formula: with minutes_sized_prior, the prior weight
    itself shrinks as evidence accumulates (prior_weight / (1 + evidence /
    prior_weight)) instead of staying a flat pseudo-count, so a
    well-evidenced player (here, a full ever-present PL season's worth of
    m90) is left barely shrunk at all, vs. the default flat-prior scheme
    which still leaves a real pull toward the prior even then."""
    evidence = 38.0  # m90 units for an ever-present full season
    flat = _trust(evidence, RATE_PRIOR)
    sized = _trust(evidence, RATE_PRIOR, size_prior_by_evidence=True)
    assert flat == pytest.approx(evidence / (evidence + RATE_PRIOR))
    assert sized > flat
    assert sized > 0.95   # "barely shrunk"
    assert flat < 0.9     # the default's persistent pull this test exists to fix

    # thin evidence: both schemes should agree almost exactly (the prior
    # weight has barely had a chance to shrink yet)
    assert _trust(0.5, RATE_PRIOR, size_prior_by_evidence=True) == pytest.approx(_trust(0.5, RATE_PRIOR), abs=0.02)
    # zero evidence: both reduce to fully-prior regardless of the flag
    assert _trust(0.0, RATE_PRIOR) == 0.0
    assert _trust(0.0, RATE_PRIOR, size_prior_by_evidence=True) == 0.0


def test_minutes_sized_prior_changes_only_well_evidenced_players(world):
    season, _, _ = world
    gw = season.next_gw
    default = player_params(season, upto_gw=gw)
    sized = player_params(season, upto_gw=gw, minutes_sized_prior=True)

    no_evidence = default.index[default["games"] == 0]
    if len(no_evidence):
        assert (default.loc[no_evidence, "xg90"] == sized.loc[no_evidence, "xg90"]).all()

    # at least one well-evidenced player's rate should move -- not
    # necessarily the single most-evidenced one, who might be a goalkeeper
    # with a zero rate matching a zero positional prior either way
    rate_cols = ["xg90", "xa90", "bonus90", "saves90", "yc90", "rc90"]
    well_evidenced = default.index[default["games"] >= 5]
    assert len(well_evidenced)
    moved = (default.loc[well_evidenced, rate_cols] - sized.loc[well_evidenced, rate_cols]).abs().max(axis=1)
    assert moved.max() > 1e-6, "expected minutes_sized_prior to move at least one well-evidenced player's rate"


def test_team_finishing_weight_is_wired_in(world, monkeypatch):
    """TEAM_FINISHING_WEIGHT must actually control the xG/goals blend in
    team_strength(), not just exist as an unused name next to a hardcoded
    0.7/0.3 split."""
    season, _, _ = world
    gw = season.next_gw

    monkeypatch.setattr(model, "TEAM_FINISHING_WEIGHT", 0.0)
    pure_xg = team_strength(season, gw)
    monkeypatch.setattr(model, "TEAM_FINISHING_WEIGHT", 1.0)
    pure_goals = team_strength(season, gw)

    assert pure_xg.att != pure_goals.att  # the fake data's xG and real goals aren't identical


def _check_week(week, season, state, chip=None):
    p = season.players
    squad = week.lineup + week.bench
    assert len(squad) == 15 and len(week.lineup) == 11
    assert Counter(p.loc[squad, "element_type"]) == Counter(SQUAD_COUNT)
    assert max(Counter(p.loc[squad, "team"]).values()) <= MAX_PER_CLUB
    xi = Counter(p.loc[week.lineup, "element_type"])
    assert xi[1] == 1 and 3 <= xi[2] <= 5 and 2 <= xi[3] <= 5 and 1 <= xi[4] <= 3
    assert week.captain in week.lineup and week.vice in week.lineup and week.captain != week.vice
    assert week.bank_after >= -1e-6


@pytest.mark.parametrize("chip", [None, "wildcard", "freehit", "bboost", "3xc"])
def test_plans_are_legal(world, chip):
    season, state, proj = world
    gw = season.next_gw
    chips = {gw + 1: chip} if chip else {}
    plan = optimize(proj.xp, season.players, state, chips, Settings(time_limit=60))
    assert plan.weeks, plan.status
    squad = set(state.squad)
    ft = state.ft
    for w in plan.weeks:
        _check_week(w, season, state)
        assert w.ft_before == ft
        if w.chip == "freehit":
            assert not w.buys
        else:
            assert set(w.sells) <= squad
            squad = (squad - set(w.sells)) | set(w.buys)
            assert squad == set(w.lineup + w.bench)
        if w.chip in ("wildcard", "freehit"):
            assert w.hits == 0
        else:
            assert w.hits == max(0, len(w.buys) - ft)
            ft = min(5, max(ft - len(w.buys), 0) + 1)
    # for a free hit the loop above already checks the squad reverts: the week
    # after must equal the pre-FH squad plus that week's transfers


def test_frozen_plan_makes_no_moves(world):
    season, state, proj = world
    plan = optimize(proj.xp, season.players, state, {}, Settings(freeze=True))
    assert all(not w.buys and not w.hits for w in plan.weeks)


def test_budget_respected(world):
    season, state, proj = world
    poor = type(state)(**{**state.__dict__, "bank": 0.0})
    plan = optimize(proj.xp, season.players, poor, {}, Settings(time_limit=60))
    p = season.players
    bank = 0.0
    for w in plan.weeks:
        bank += sum(poor.sell_price.get(x, p.at[x, "now_cost"]) for x in w.sells)
        bank -= sum(p.at[x, "now_cost"] for x in w.buys)
        assert bank >= -1e-6
