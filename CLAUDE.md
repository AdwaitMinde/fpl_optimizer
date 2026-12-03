# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Pulls live Fantasy Premier League data, projects expected points (xP) for every player over the next N gameweeks, and solves for the best transfer plan, lineup, captain and chip timing for one FPL team. Output is a markdown report (`reports/gwNN.md` / `reports/latest.md`), a JSON plan, and a projections CSV. No UI — run the CLI or let GitHub Actions run it.

## Commands

```bash
pip install -r requirements.txt

python -m fpl run --team-id 1234567          # fetch, project, optimise, write the report
python -m fpl run --team-id 1234567 --offline   # reuse last fetch, for tweaking settings fast
python -m fpl ask --team-id 1234567          # interactive offline Q&A over this week's plan (no LLM)
python -m fpl fetch                          # just download/cache data
python -m fpl backtest                       # walk-forward accuracy table, all finished GWs

pip install pytest
python -m pytest tests -q                    # full suite
python -m pytest tests/test_core.py::test_sell_price -q   # single test
```

Useful `run`/`ask` flags: `--ft`/`--bank` (override computed values), `--lock`/`--ban` (player names or ids), `--horizon` (default 6), `--max-hits` (default 2), `--no-chips`, `--backtest` (adds accuracy section to the report), `--within-hours` (skip planning unless the deadline is this close — used by the scheduled job).

First run fetches ~800 endpoints (one per player) and takes a few minutes; the solve takes about a minute after that.

Team id comes from `--team-id` or the `FPL_TEAM_ID` env var. A `.env` file at the repo root is auto-loaded (`config.py`); existing shell env vars always win. Relevant vars: `FPL_TEAM_ID`, `FOOTBALL_DATA_API_KEY`, `ZAFRONIX_API_KEY` (both optional — gate the congestion providers below), `FPL_DATA_DIR`, `FPL_REPORT_DIR`.

## Architecture

### Pipeline (see `__main__.build_context()` for the wiring)

```
api.py (FPL client, cache-to-disk)
  -> data.py load_season()      -> Season   (players/teams/events/fixtures/history, scoring rules)
  -> squad.py load_entry()      -> EntryState (squad, bank, free transfers, sell prices)
  -> congestion.py build()      -> optional rotation-risk signal (needs espn/external/zafronix fixtures)
  -> model.py project()         -> Projection (xp per player per GW, with component rows)
  -> optimizer.py optimize()    -> Plan (one MILP solve over the whole horizon: squad/XI/buys/sells/captain/hits)
  -> chips.py evaluate()/recommend() -> each chip x GW solved as its own optimizer scenario, compared to baseline
  -> captain.py captain_table() -> Monte Carlo sim (20k draws) for haul/blank odds, safe vs upside captain
  -> report.py build()          -> the markdown report
```

`cmd_run` and `cmd_ask` both start from the same `build_context()` → `Context` dataclass, so `ask.py`'s offline Q&A reuses exactly the numbers already in the report instead of recomputing anything.

### Projections (`model.py`)

Two independently fitted layers, both recency-weighted (`TEAM_HALF_LIFE`, `PLAYER_HALF_LIFE`) and shrunk toward a prior when evidence is thin:
- **Team strength**: iterative attack/defence ratings fitted on team xG blended with real goals (`FINISHING_WEIGHT`), with a home-advantage multiplier.
- **Player params**: start/sub probability and minutes, then per-90 rates (xG, xA, bonus, saves, cards, defensive-contribution hits), each shrunk toward the positional average sized by evidence (`RATE_PRIOR`/`BONUS_PRIOR`).
- `_drop_absences()` strips zero-minute runs that sit between two starts (injury/suspension, not rotation) before fitting minutes — reused by `congestion.py` so a genuinely injured player isn't misread as "rotated for a cup game."
- `availability()` scales projections down from FPL's own `status`/`chance_of_playing_next_round` fields — this is the only injury/news signal the model has; it does not read external news sources (see "Check before the deadline" below).
- Scoring rules are *read from the FPL API's `game_config`* at runtime (`data.parse_scoring`), not hardcoded, so a mid-season rule change applies automatically; `config.DEFAULT_SCORING` is only a fallback.
- `congestion=None` must stay a true no-op in `project()` — there's a test for this, since the congestion signal depends on optional external fixture data that may not exist.

### Optimizer (`optimizer.py`)

One MILP (PuLP, HiGHS if installed else CBC) over every GW in the horizon at once: squad composition, starting XI, captain/vice, buys/sells, free-transfer banking (capped at `MAX_FT`), hits, real selling prices (half the profit, `squad._sell_price`), the 3-per-club limit and formation rules. Chips are passed in as a fixed `{gw: chip_name}` dict rather than decided by the solver — `chips.py` is what searches over which chip goes in which GW, by solving one scenario per chip/GW pair and comparing total xP against a no-transfers baseline (`freeze=True`). Later GWs are discounted (`Settings.decay`); `Settings.transfer_penalty` discourages sideways moves that barely gain anything.

### External data providers (`espn.py`, `external.py`, `zafronix.py`)

All three fetch non-PL fixtures (FA Cup/EFL Cup/European competitions) purely to feed `congestion.py`'s rotation-risk signal — none of them touch injury data. They share one contract (documented in each file's docstring, originated in `external.py`): cache to disk, replay in `--offline` mode, a durable 403/404 is cached as a `_unavailable` sentinel so it doesn't retry every run, a transient failure falls back to a stale cache, and a missing/unavailable provider degrades to an empty DataFrame — **never** raises and never aborts the other providers. `espn.py` needs no key and is always attempted; `external.py` (football-data.org) and `zafronix.py` need an API key via env var and are skipped entirely without one.

### Injury/news handling — already deliberate, don't rebuild

The model's only injury signal is FPL's own `status`/`news`/`chance_of_playing_next_round` fields (`data.py`, used in `model.availability()` and `report._reasons_for()`, surfaced as "Check before the deadline"). The report's own closing section explicitly tells the user to paste it into Claude and ask about press conferences/injury news rather than trusting the model alone — that hand-off is intentional, not a gap to automate. General web/news search is unreliable for this (old articles get re-indexed with current-looking dates — e.g. a season-old "ruled out for the year" story resurfacing as if it were this week's news) and needs human judgment to cross-check dates against actual recent lineups, so it stays a manual per-report check rather than a pipeline step.

### Tests

`tests/fake_api.py` generates a complete, realistic fake FPL API dump (20 teams, a full fixture round-robin with a double/blank gameweek built in) so the whole pipeline runs offline with no network access. `tests/conftest.py`'s module-scoped `world` fixture builds it once (`FPL_DATA_DIR` pointed at `/tmp/fpl_pytest`) and returns `(season, state, proj)` — reuse this fixture for anything needing live-shaped data rather than constructing fixtures by hand. Tests assert the *legality* of every plan (budget, positions, club limits, formation, FT/hit accounting, Free Hit reverting) and that projections stay sane (non-negative, injured-with-0%-chance players projected at 0).

### Scheduled runs

`.github/workflows/gameweek.yml` runs every 6 hours, always saving a price snapshot (`trends.save_snapshot`), and only writes a fresh report when the next deadline is within 30 hours (`--within-hours 30`). A manual `workflow_dispatch` run skips that gate. The commit step is a no-op if nothing changed (`git diff --cached --quiet`).
