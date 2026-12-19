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
python -m fpl backtest --holdout-from 20      # only score GWs from 20 on (out-of-sample)
python -m fpl backtest --team-id 1234567      # + a decision log: your actual captain/points vs the model's

pip install pytest
python -m pytest tests -q                    # full suite
python -m pytest tests/test_core.py::test_sell_price -q   # single test
```

Useful `run`/`ask` flags: `--ft`/`--bank` (override computed values), `--lock`/`--ban` (player names or ids), `--horizon` (default 6), `--max-hits` (default 2), `--no-chips`, `--backtest` (adds accuracy section to the report), `--within-hours` (skip planning unless the deadline is this close — used by the scheduled job), `--no-overrides` (ignore `overrides.yaml`), `--suspension-risk` (off by default — see "Suspension risk" below), `--congestion` (off by default — see "Fixture congestion / rotation risk" below; it currently backtests worse, not better).

`python -m fpl backtest` also defaults congestion off, matching `run`/`ask` -- pass `--congestion` to it too. `--no-congestion` on `backtest` is a deprecated no-op left for old scripts (off was already the default before it did anything).

First run fetches ~800 endpoints (one per player) and takes a few minutes; the solve takes about a minute after that.

Team id comes from `--team-id` or the `FPL_TEAM_ID` env var. A `.env` file at the repo root is auto-loaded (`config.py`); existing shell env vars always win. Relevant vars: `FPL_TEAM_ID`, `FOOTBALL_DATA_API_KEY`, `ZAFRONIX_API_KEY` (both optional — gate the congestion providers below), `FPL_DATA_DIR`, `FPL_REPORT_DIR`.

## Architecture

### Pipeline (see `__main__.build_context()` for the wiring)

```
api.py (FPL client, cache-to-disk)
  -> data.py load_season()      -> Season   (players/teams/events/fixtures/history, scoring rules)
  -> squad.py load_entry()      -> EntryState (squad, bank, free transfers, sell prices)
  -> overrides.py load()        -> Overrides (manual availability/start_prob/penalties/ban/lock from overrides.yaml)
  -> congestion.py build()      -> optional rotation-risk signal (needs espn/external/zafronix fixtures)
  -> model.py project()         -> Projection (xp per player per GW, with component rows)
  -> optimizer.py optimize()    -> Plan (one MILP solve over the whole horizon: squad/XI/buys/sells/captain/hits)
  -> chips.py evaluate()/recommend() -> each chip x GW solved as its own optimizer scenario, compared to baseline
  -> captain.py captain_table() -> correlated Monte Carlo sim (20k draws) for haul/blank odds, safe vs upside captain
  -> report.py build()          -> the markdown report
```

`cmd_run` and `cmd_ask` both start from the same `build_context()` → `Context` dataclass, so `ask.py`'s offline Q&A reuses exactly the numbers already in the report instead of recomputing anything.

### Projections (`model.py`)

Two independently fitted layers, both recency-weighted (`TEAM_HALF_LIFE`, `PLAYER_HALF_LIFE`) and shrunk toward a prior when evidence is thin:
- **Team strength**: iterative attack/defence ratings fitted on team xG blended with real goals (`TEAM_FINISHING_WEIGHT`), with a home-advantage multiplier. Backtested against 0.2 (the player-level `FINISHING_WEIGHT`) and kept at 0.3, the original hardcoded value — slightly better on calibration/top-picks, not just left alone by default; see item 3's commit for the numbers. The two layers are allowed to differ; nothing forces them to match.
- **Player params**: start/sub probability and minutes, then per-90 rates (xG, xA, bonus, saves, cards, defensive-contribution hits), each shrunk toward the positional average sized by evidence (`RATE_PRIOR`/`BONUS_PRIOR`). `p_start`/`p_sub` are shrunk the same two-step way (`START_PRIOR`): the *rate* is recency-weighted, but the *trust in that rate* is sized on unweighted games played, not on the recency-weighted sum — that sum asymptotes to a fixed ceiling regardless of how long a player's been ever-present, which used to cap every nailed starter's `p_start` around 0.94 no matter what.
- `player_params(..., minutes_sized_prior=True)` / `project(..., minutes_sized_prior=True)` (`model._trust()`) is an **opt-in, not adopted** alternative per-90 shrinkage: instead of a flat `RATE_PRIOR`/`BONUS_PRIOR` pseudo-count, the prior weight itself shrinks as evidence (`m90`) accumulates, so a well-evidenced player is barely shrunk at all rather than keeping a persistent ~15-20% pull toward the positional mean even with a near-full season of minutes. Motivated by checking `backtest.summarise_calibration()`'s price-band table for under-projected elite attackers: the `>= £10m` band looked perfectly calibrated (ratio ~0.99) but that's only 2 players (Haaland, B.Fernandes) whose opposite errors cancel — Haaland alone was under-projected by +25%, Fernandes over-projected by -34%. Widening to every player `>= £7.5m` (17 players) showed a net *slightly over-projected* group (ratio 0.951), not under-projected. Backtested `minutes_sized_prior=True` on GW5-13 anyway: it raised nearly every elite attacker's projection (their recency-weighted rate runs above the positional mean), which improved Haaland's under-projection (ratio 1.252 → 1.171) but worsened several others' existing over-projection (Fernandes 0.658 → 0.631, Saka 0.184 → 0.173, Mbeumo 0.808 → 0.765) — net group ratio *0.951 → 0.918*, and overall top-30 actual points slightly down (4.43 → 4.39) with MAE/rank-corr unchanged. Not adopted: a fix aimed at one outlier made the group's calibration worse, not better.
- `_drop_absences()` strips zero-minute runs that sit between two starts (injury/suspension, not rotation) before fitting minutes — reused by `congestion.py` so a genuinely injured player isn't misread as "rotated for a cup game."
- `availability()` scales projections down from FPL's own `status`/`chance_of_playing_next_round` fields — this is the only *automatic* injury/news signal the model has; it does not read external news sources (see "Injury/news handling" below). `overrides.yaml` availability entries replace this per player/GW; an optional `--suspension-risk` nudge (off by default) also lands here, applied *before* overrides so a manual entry always has the final say.
- Penalty goals (`e_pen_goals`, its own column on the projection rows) are modelled only for players named in `overrides.yaml`'s `penalties:` list — see "Manual overrides" below; nothing changes for a team with no entry there.
- Scoring rules are *read from the FPL API's `game_config`* at runtime (`data.parse_scoring`), not hardcoded, so a mid-season rule change applies automatically; `config.DEFAULT_SCORING` is only a fallback.
- `congestion=None` and `overrides=None` must stay true no-ops in `project()` — there are tests for this, since both signals depend on optional data (external fixtures; a file on disk) that may not exist.

### Optimizer (`optimizer.py`)

One MILP (PuLP, HiGHS if installed else CBC) over every GW in the horizon at once: squad composition, starting XI, captain/vice, buys/sells, free-transfer banking (capped at `MAX_FT`), hits, real selling prices (half the profit, `squad._sell_price`), the 3-per-club limit and formation rules. Chips are passed in as a fixed `{gw: chip_name}` dict rather than decided by the solver — `chips.py` is what searches over which chip goes in which GW, by solving one scenario per chip/GW pair and comparing total xP against a no-transfers baseline (`freeze=True`). Later GWs are discounted (`Settings.decay`); `Settings.transfer_penalty` discourages sideways moves that barely gain anything.

### External data providers (`espn.py`, `external.py`, `zafronix.py`)

All three fetch non-PL fixtures (FA Cup/EFL Cup/European competitions) purely to feed `congestion.py`'s rotation-risk signal — none of them touch injury data. They share one contract (documented in each file's docstring, originated in `external.py`): cache to disk, replay in `--offline` mode, a durable 403/404 is cached as a `_unavailable` sentinel so it doesn't retry every run, a transient failure falls back to a stale cache, and a missing/unavailable provider degrades to an empty DataFrame — **never** raises and never aborts the other providers. `espn.py` needs no key and is always attempted; `external.py` (football-data.org) and `zafronix.py` need an API key via env var and are skipped entirely without one.

### Fixture congestion / rotation risk (`congestion.py`) — opt-in, off by default

Fits a per-player (falling back to per-team) start-rate multiplier for weeks flagged by a nearby cup/European fixture — see `model.py`'s doc above for the four-category design (none/congested/resting/both) that avoids double-counting a week flagged both ways. **Off by default in `run`/`ask`**: pass `--congestion` to actually apply it to projections. Backtested on GW5-13 of the real cached data and found to make things *worse*, not better:

| | MAE, all players | MAE, European-flagged players | MAE, non-Europe |
|---|---|---|---|
| no congestion | 1.1721 | 1.1942 | 1.1672 |
| raw (unshrunk) congestion | 1.1746 (+0.0025) | 1.2049 (+0.0107) | 1.1678 (+0.0006) |

It's not just a wash — it's specifically worse for the European-club players it's meant to help, more than for everyone else. Of the 1307 player-GWs where it actually changed a projection, it improved accuracy more often by count (737 vs 570) but the misses were larger, so the net MAE moved the wrong way. Tried shrinking each category's multiplier toward 1.0 by its own sample size — `mult_shrunk = 1 + (mult - 1) * n / (n + CONGESTION_SHRINK_K)`, `CONGESTION_SHRINK_K = 5` in `config.py`, pre-registered and not tuned after seeing results (`player_effects(..., shrink_k=...)`, `congestion.build(..., shrink_k=...)`) — which narrowed the gap a lot but didn't close it:

| | MAE, all players | MAE, European-flagged players |
|---|---|---|
| no congestion | 1.1721 | 1.1942 |
| shrunk (K=5) congestion | 1.1731 (+0.0009) | 1.1970 (+0.0028) |

Still worse than no congestion on both, so shrinkage wasn't adopted either — `--congestion` still applies the unshrunk fit (`player_effects()`'s own `shrink_k` default stays `None`). **TODO: re-test (plain and shrunk) once there's roughly double the per-team/per-player sample this was fit on — after GW25 or so** — the effect may simply be too thin on early-season data to fit reliably in either form.

Even with `--congestion` off, the report's "Rotation risk this GW" section still lists any squad player whose team has a flagged cup/Europe fixture close to this GW, labelled "info only" — `report._rotation_risk(season, proj, squad, cong=...)` takes the fetched (but not necessarily applied) congestion dict separately from `proj.congestion`, so the listing doesn't depend on whether the multiplier actually touched the projection. `build_context()` always fetches it (cheap; the report needs it either way) and only gates the `project(..., congestion=...)` call itself on `args.congestion`.

### Injury/news handling — already deliberate, don't rebuild

The model's only *automatic* injury signal is FPL's own `status`/`news`/`chance_of_playing_next_round` fields (`data.py`, used in `model.availability()` and `report._reasons_for()`, surfaced as "Check before the deadline"). The sanctioned way to feed in what you've learned from press conferences — beyond what FPL's own fields capture — is `overrides.yaml` (below), not automated news fetching. General web/news search is unreliable for this (old articles get re-indexed with current-looking dates — e.g. a season-old "ruled out for the year" story resurfacing as if it were this week's news) and needs human judgment to cross-check dates against actual recent lineups, so a manual, typed-in override stays the mechanism — don't add a scraper or search call into the pipeline. The report's closing section still also suggests pasting it into Claude for a one-off press-conference check; that's a separate, complementary habit, not a substitute for writing a correction into the file when you know it'll matter for more than one run.

### Manual overrides (`overrides.py`, `overrides.yaml`)

An optional YAML file at the repo root (gitignored; `overrides.example.yaml` documents the format and is committed), loaded in `build_context()` and applied inside `model.project()`. Player/team fields accept an FPL web name or numeric id, resolved via `names.resolve_players()` — an unmatched or ambiguous name fails the run loudly, same as a bad `--lock`/`--ban`. `--no-overrides` ignores the file for one run; a missing file is a silent no-op (checked by tests). Every applied entry is listed in the report's "Overrides in effect" section, near the top, so an old override doesn't go unnoticed.

- `availability`: player -> chance 0-100 for next GW (or a `{gw: chance}` map for specific future GWs). Directly replaces `r["avail"]` for that player/GW in `project()` — it does not go through FPL's `status`/`chance_of_playing` at all for that entry.
- `start_prob`: player -> probability of starting (0-1), for rotation calls the recent-minutes history can't see yet. Applied to `player_params()`'s output (`params.at[pid, "p_start"]`) before it's merged into the per-fixture rows, so it affects the whole projection horizon, not just one GW.
- `penalties`: team (FPL short name) -> ordered taker list, first choice first. Feeds the penalty-goals estimate (below); parsed and reported even before item 6 wired it into points.
- `ban`/`lock`: same as the CLI flags, merged (union, not replacing) with whatever `--ban`/`--lock` is passed.

### Penalty takers (`overrides.penalties`, `config.PENS_PER_MATCH`/`PEN_CONVERSION`/`PEN_HISTORY_DISCOUNT`)

The FPL API has no penalties-awarded or penalties-scored field at all (checked both `bootstrap-static` and `element-summary` — only `penalties_missed` and `penalties_saved` exist, both one-sided), so there's no per-team history to fit a penalty rate from. `PENS_PER_MATCH` is a flat league-wide prior instead, scaled per fixture by the same `att_mult` already used for xG. The named first-choice taker gets `PENS_PER_MATCH * PEN_CONVERSION` (goals per penalty) times their on-pitch fraction of the match (`e_min/90`); whatever's left over cascades to the next name in the override's list (`model._taker_shares()`), and so on.

Double-counting guard: a named taker's historical `xg90` may already include whatever penalties they've actually scored, with no field to strip that back out cleanly. `PEN_HISTORY_DISCOUNT` (0.25) backs out a flat per-90 estimate instead — deliberately a *partial* correction, not a full one. A subtraction sized to exactly cancel the new forward estimate turns out to cancel it *exactly* regardless of the weighting scheme used (the same on-pitch-fraction term appears on both sides of the arithmetic — see the comment above the subtraction in `project()`), which would make the whole feature a no-op for its actual purpose: a brand-new taker (the motivating case — a new taker only showing up in the data after they've scored a few) has ~0 penalties in their real history to subtract, so a "correct" full-cancelling guard would also cancel their uplift. Biasing the discount low trades a small double-count risk for an already-established taker against actually showing the uplift for a new one.

### Suspension risk (`model.yellow_card_risk()`, `config.YELLOW_BAN_THRESHOLDS`/`SUSPENSION_RISK_CUT`)

Counts cumulative league yellow cards from `season.history` and compares against whichever cut-off in `YELLOW_BAN_THRESHOLDS` (5 by GW19, 10 by GW32 — **not independently confirmed for this season, check current FA/PL disciplinary rules before trusting it**) applies to `season.next_gw`. A player one booking away shows up in "Check before the deadline". `--suspension-risk` (off by default) additionally cuts availability a little (`SUSPENSION_RISK_CUT`, a 10% discount, not a hard zero) for the GW *after* next — not next GW itself, they're still expected to play that one — applied before `overrides.yaml`'s availability entries, so a manual override still wins.

### Captain simulation (`captain.py`)

`captain_table()`'s Monte Carlo sim (`captain.simulate()`, 20k draws, `N_SIMS`) is correlated within a fixture, not independent per player: each side draws one shared per-team-fixture attacking multiplier (`GOAL_CORR_SHAPE`, a mean-1 Gamma) scaling every one of that team's players' goals and assists together, and the SAME realised-goals draw is reused as "goals conceded" for every one of the opponent's players — so two teammates' hauls move together, and a striker's blank lines up with his own defence's clean sheet. (A simpler first attempt — one shared Poisson team-goals total split by multinomial share — measured as giving teammates *exactly zero* correlation: conditional on a Poisson total, a multinomial split's parts are themselves independent Poissons, the thinning theorem running in reverse. The comment above `GOAL_CORR_SHAPE` has the detail; don't reach for that approach again, it's a dead end here.) The per-player `def_factor` nudge to clean-sheet odds (model.py's `eff_ga`) isn't applied in the correlated path — there's one shared conceded-goals outcome per team-fixture now, with no room for a per-player adjustment without undoing the correlation. `eff_ga` is still used in `simulate()`'s degenerate single-row fallback (`_independent_player_points`, for a fixture missing its other side).

`captain_table(..., squad=...)` now needs the full squad passed in (not just the top-8 xP candidates it displays), so `blank_together()` has same-club squadmates to pair the chosen captain against, and pulls in full team rosters (not just candidates/squad) so goal/assist shares split across a realistic squad. The captaincy table itself still only *shows* the top candidates; the report's new "X + Y (same team) both blank together: N%" line is the pairing output.

### Backtest (`backtest.py`)

Walk-forward: for each finished GW, the model only sees data from before it. `model.TUNING_WINDOW` (GW6-13, where `PLAYER_HALF_LIFE` was tuned) is checked against whatever range gets scored — `backtest.run()` warns on stderr if they overlap, since that's partly an in-sample result. `--holdout-from GW` clamps the test range to start there for a genuinely out-of-sample score; the real cached data doesn't have finished GWs past the tuning window yet this season, so that flag currently only has something to bite on against the test fixture, not real data. `summarise()` also breaks MAE/rank-corr down by position (`by_position`, stashed on the returned DataFrame's `.attrs` rather than changing its columns) — useful because the headline numbers can hide a lot: on the real cached data the form baseline currently beats the model on GK rank correlation despite the model winning narrowly overall.

`summarise_calibration()` (folded into `summarise()`'s output) pools every player-GW row across the whole tested range into a sum-of-projected-vs-actual table by projected-xP decile (`calibration_decile` on `.attrs`) and by price band (`calibration_price`: `< £7m` / `£7-10m` / `>= £10m`, using each player's *current* price throughout, not their price at the time — a simplification, same as `by_position` treating position as static). Added to check for a systematic under-projection of elite attackers; see the `minutes_sized_prior` note under "Projections" above for what that check actually found and why the candidate fix wasn't adopted.

`python -m fpl backtest --congestion` fetches external fixtures and refits congestion per tested GW from only that GW's prior history (`congestion.build(season, ext_fixtures, g, [g])` inside the walk-forward loop — same rule the model itself follows); off by default, matching `run`/`ask`. `--no-congestion` is a deprecated no-op (off was already the default before it did anything). `summarise()` adds a "by whether the team played in Europe" breakdown (`by_european` on `.attrs`, Champions/Europa/Conference League specifically — a flagged domestic cup alone doesn't count) when congestion was active for that run. See the congestion section above for the actual numbers this produced.

`backtest.decision_log()` (wired to `python -m fpl backtest --team-id <id>`) compares your actual captain pick and GW points (from the FPL API's own picks/entry-history) against the captain the model would have projected as best from your *actual* lineup that week, GW by GW. Scoped to captaincy only — comparing what the optimizer would have bought/sold needs your bank/FT/squad reconstructed as of every past deadline plus a full MILP re-solve per GW, a materially bigger job that wasn't attempted. A GW with no cached picks history is skipped, not an error (most historical GWs won't have been fetched unless `run`/`ask` happened to run that week).

### Tests

`tests/fake_api.py` generates a complete, realistic fake FPL API dump (20 teams, a full fixture round-robin with a double/blank gameweek built in, picks/captain data for GW9-12 and GW14) so the whole pipeline runs offline with no network access. `tests/conftest.py`'s module-scoped `world` fixture builds it once (`FPL_DATA_DIR` pointed at `/tmp/fpl_pytest` — on Windows this resolves to `C:\tmp\fpl_pytest`, *not* whatever POSIX `/tmp` a bash shell sees, so clear the cache via Python/`shutil.rmtree`, not `rm -rf`, if `fake_api.py` itself changes) and returns `(season, state, proj)` — reuse this fixture for anything needing live-shaped data rather than constructing fixtures by hand. Tests assert the *legality* of every plan (budget, positions, club limits, formation, FT/hit accounting, Free Hit reverting) and that projections stay sane (non-negative, injured-with-0%-chance players projected at 0).

### Scheduled runs

`.github/workflows/gameweek.yml` runs every 6 hours, always saving a price snapshot (`trends.save_snapshot`), and only writes a fresh report when the next deadline is within 30 hours (`--within-hours 30`). A manual `workflow_dispatch` run skips that gate. The commit step is a no-op if nothing changed (`git diff --cached --quiet`).
