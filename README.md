# fpl-optimizer

Pulls live Fantasy Premier League data, projects expected points (xP) for every player over the next 6 gameweeks, and solves for the best transfer plan, lineup, captain and chip timing for your team. The output is a markdown report per gameweek.

No UI. You run one command (or let GitHub Actions run it) and read `reports/latest.md`.

## What you get each gameweek

- **Transfers**: exact moves for this GW, with hits only when they pay off, plus the planned moves for the following 5 GWs (banking free transfers when that's better)
- **XI, bench order, captain and vice**
- **Chips**: every remaining chip tested in every GW of the horizon, chips about to expire assigned to separate GWs, and blanks/doubles flagged for later
- **Captaincy**: xP, chance of 10+ points, chance of a blank, ownership, with a safe pick and an upside pick
- **Transfer trends**: price rise/fall pressure, with warnings when a planned buy is about to rise or a sell is about to drop
- **Fixture outlook** and squad projections
- **Model accuracy**: a walk-forward backtest against a form-based baseline

## Setup

Python 3.10+.

```bash
git clone <your repo url> fpl-optimizer
cd fpl-optimizer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Your team ID is the number in your points page URL: `fantasy.premierleague.com/entry/1234567/event/14`.

## Run it

```bash
python -m fpl run --team-id 1234567
```

The first run fetches about 800 endpoints (one per player) and takes a few minutes. The solve takes about a minute after that. Output:

```
reports/gw15.md              the report
reports/latest.md            same thing, always the newest
reports/gw15_plan.json       the plan in JSON
reports/projections_gw15.csv xP for every player, every GW in the horizon
```

Useful options:

| flag | what it does |
|---|---|
| `--offline` | reuse the data from the last fetch (fast, for tweaking settings) |
| `--ft 2` / `--bank 1.5` | override free transfers or bank if the computed value is wrong |
| `--lock Saka Haaland` | keep these players |
| `--ban Salah` | never buy these players |
| `--horizon 8` | plan further ahead (default 6) |
| `--max-hits 0` | never take hits |
| `--no-chips` | skip chip analysis (faster) |
| `--backtest` | add the model accuracy section |
| `--within-hours 30` | only plan if the deadline is that close (used by the scheduled job) |

Other commands:

```bash
python -m fpl backtest            # full walk-forward accuracy table
python -m fpl fetch               # just download data
```

## Run it automatically (GitHub Actions)

1. Push this repo to GitHub.
2. Settings > Secrets and variables > Actions > New repository secret: `FPL_TEAM_ID` = your team ID.
3. The workflow in `.github/workflows/gameweek.yml` runs every 6 hours. Each run saves a price snapshot. When the deadline is within 30 hours it also writes a new report and commits it, so you get several updates before each deadline as news comes in.
4. To run it on demand: Actions > gameweek plan > Run workflow.

Then just open `reports/latest.md` on GitHub (works on your phone).

## How it works

**Projections** (`fpl/model.py`)
- Team strength: attack and defence ratings fitted on team xG (70%) and actual goals (30%), with recent games weighted more heavily and a pull towards average early in the season.
- Minutes: start and sub-appearance probabilities from recent games. Long runs of zero minutes are treated as injury absences, not as being dropped. Injury and doubt flags from FPL scale down the next few GWs.
- Rates per 90 for xG, xA, bonus, saves, cards and defensive contribution hits, each shrunk towards the positional average so a player with two good games isn't treated as elite.
- Scoring rules are read from the FPL API, so this season's rules (defensive contributions included) are always the ones applied.

**Optimizer** (`fpl/optimizer.py`)
- One mixed-integer program over the whole horizon: squad, XI, captain, buys, sells, free-transfer banking (up to 5), hits, real selling prices (half the profit), the 3-per-club limit and formation rules.
- Later GWs are discounted (`decay`, default 0.85) because projections get less reliable.
- A small penalty per transfer stops sideways moves that gain almost nothing.
- Solved with HiGHS (CBC as a fallback).

**Chips** (`fpl/chips.py`): each chip/GW combination is solved as a separate scenario. Chips expiring soon (the first set must be used by the GW19 deadline) are assigned to the GWs that give the biggest combined gain.

## Using it with Claude

The model only sees numbers. Paste `reports/latest.md` into Claude and ask it to check the plan against press conferences, injury news and rotation risk. The report ends with a ready-made prompt for that.

## Limits worth knowing

- xP is an average. Rank comes from variance too: the captaincy section's haul odds and ownership help when you're chasing.
- Price trends are a pressure ranking, not exact price predictions (FPL doesn't publish its thresholds).
- Free transfers are computed from your transfer history, assuming transfers are kept (not gained) in Wildcard and Free Hit weeks. The report says whether the number was computed or set by you, so check it once against the app and use `--ft` if it's off.
- A player who changed clubs mid-season is projected with his new team, using his old team's data for the games before the move.

## Tests

```bash
pip install pytest
python -m pytest tests -q
```

The tests run on a fake API dump (`tests/fake_api.py`) and check that every plan is legal: budget, positions, club limits, formation, free-transfer and hit accounting, Free Hit reverting.
