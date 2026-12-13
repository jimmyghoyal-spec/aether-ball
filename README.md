# mlb-env-bot

How much does the air a baseball game is played in change what happens on the field?
That means temperature, pressure, humidity, wind, altitude and sun. And does knowing it
give a better price on a game than the betting market already has?

The system runs entirely on one machine, with no cloud, no accounts and no managed
services. Its data comes from three free public sources: the MLB Stats API, Baseball
Savant and Open-Meteo. A public archive of closing lines is used for the market tests.
It holds every regular season from 2015, the first year of Statcast, through 2026:
27,622 games and 8,127,029 pitches.

## The short version

- **The air is real and measurable.** Carry, a physics-derived index of how far a
  standard fly ball would travel in the game's air, improves an out-of-sample home run
  model. The gain concentrates 7:1 in unusual air, which is what a mechanism looks like
  and what a correlated covariate does not. Before games were played, the flags it
  raised separated home runs by 0.64 per game (z 11.5, 2018-2026).
- **The market already knows.** Against real closing lines for 2015-2021, the system
  shows no strength under a rule fixed before the lines were fetched. Its win model
  loses to the closing moneyline in every one of seven seasons (pooled z -6.0). The
  market looks slightly slow to price carry into totals (z 2.3), but betting on that
  makes no money at closing prices.
- **So the product reports and never recommends.** It prints a fair price for each
  upcoming game beside the market's, with the forecast air. It treats a gap as a
  difference of opinion, because the evidence says the market is the better forecaster.

## Does it beat the market?

No. Every test was pre-registered in [docs/MARKET_TEST_2021.md](docs/MARKET_TEST_2021.md)
before any line was fetched: first for 2021 alone, then as a replication across
2015-2021. The rule was also fixed in advance: a strength is claimed only if a pooled
test reaches z >= 2 in the stated direction **and** shows a profit at closing prices.

| Test | Seasons | n | Result | z | Profit at close |
|---|---|---|---|---|---|
| T1: bet over/under on carry flags | 2018-21 | 1,372 bets | won 718, priced 686.5 | +1.70 | -0.2% |
| T2: runs over the closing total, on forecast carry | 2018-21 | 6,822 games | +0.031 runs per carry point | +2.26 | (via T1) |
| T3: win model vs closing moneyline, log loss | 2015-21 | 15,134 games | 0.6771 vs 0.6713 | -6.01 | |
| T3: bet where model and close differ by 4+ points | 2015-21 | 7,130 bets | won 3,111, priced 3,094.1 | +0.41 | -1.6% |

T1 and T2 start in 2018 because Open-Meteo's historical forecast holds values only
from then. Using observed weather would leak the outcome into a pre-game test.

T2 is the one place the market looks slow. All four seasons have a positive slope, and
a ten-point carry swing is worth about a third of a run the total did not include. But
a third of a run moves the chance of the over by a few points, about what the margin
takes back, and T1 shows exactly that. Eight pooled statistics were reported, so one
reaching z 2.26 is weaker evidence than it looks on its own. Per-season figures and the
join checks are in the market test document.

## What the air does

Environmental effects enter only through four component models: home run, called
strike, contact and field out. Each is fitted as a **ladder**: a baseline, then one
rung per added input, all scored walk-forward on the same rows. Validation runs from
July 2019 to September 2026.

**Home run probability on a batted ball** (1,355,239 balls, 4.8% home runs):

| Rung added | Log-loss gain, all balls | Gain, contested balls |
|---|---|---|
| park | +0.00344 | +0.03049 |
| carry index | +0.00083 | +0.00723 |
| directional carry (wind against the ball's own spray angle) | +0.00052 | +0.00463 |
| raw weather on top | +0.00010 | |

"Contested" means the baseline gives a probability between 0.01 and 0.99: 89,507
balls. Pooled scores on a rare outcome mostly measure the 83% of balls that are
obviously not home runs.

The test that separates a mechanism from a covariate is whether the gain
**concentrates where physics says it should**. Carry's gain is 0.00171 on balls hit in
unusual air, more than four index points from normal (z 12.7, n 345,470), against
0.00024 in ordinary air (z 4.2): about 7:1. A feature that merely correlated with home
runs would help evenly.

**Called strike, contact and field out** show what a null looks like. A pitch is in
flight for 0.4 seconds and a fly ball for about 4, so the air should matter little to
the first two. It doesn't:

- Weather rungs score -0.00016 on called strike and -0.00012 on contact. A feature
  carrying only noise scores slightly negative, because the model spends splits on it.
- Carry adds -0.000006 to field out. Park (+0.00095) and fielder alignment (+0.00470)
  carry that model instead.

**Pre-game flags.** A game is flagged when its forecast carry sits in the top or bottom
tenth of that park's own earlier games. Across 2018-2026, 4,339 of 18,982 eligible
games were flagged. "Carries" games produced 0.31 more home runs than their park's
average and "holds up" games 0.32 fewer: a 0.64 home-run difference per game, z 11.5.
That is a real effect, and T1 shows it is already in the price.

**Backtest.** The forecast backtest rolls June to September 2026 forward. Every model,
pool and baseline is rebuilt fortnightly from earlier games only, and every prediction
uses the forecast air. It was last completed in September, on the 2026 store:

- **Home runs:** the models beat a park baseline by 0.069 per game in mean absolute error
  (z 5.7). Adding the forecast air over neutral air changes the error by 0.001 (z 0.1).
  That null was guaranteed before the run: for an adjustment this size, the best
  achievable reduction is 0.038 against a smallest detectable difference of 0.092. The
  tail-against-tail flag comparison above is the design that can see the effect.
- **Runs:** no method beats the league average.

Rerunning it on the twelve-season store exposed a leak in the runs simulation:
batters were rated on priors from later in the season. It is fixed, and the home-run
comparison never read those priors. The rerun was then stopped at 23 June: it had slowed to half
an hour per simulated day with the machine deep in swap, much of it from a dashboard
query since fixed. Run alone it managed 20 seconds to 1.5 minutes a day, so a full rerun
is a few hours. `envbot backtest run --start 2026-06-01 --end 2026-09-27` reproduces it.

## What it produces

`envbot odds slate` covers each game not yet played. For each one it gives:

- **Fair moneyline** from the win model: a logistic on six home-minus-away
  differences, refit fortnightly, walk-forward. The inputs are lineup on-base and
  slugging, starter strikeout-minus-walk and contact allowed, and team record and run
  differential. Over 27,318 games it scores log loss 0.6783 against 0.6911 for the home
  rate alone, and 56.7% correct against 53.3%.
- **Run distribution** from the Monte Carlo simulator: mean runs for each side, and
  the 10th, 50th and 90th percentile of the total.
- **Forecast air**: the carry index, flagged if it sits in the park's top or bottom
  tenth. At a retractable roof the flag is marked conditional, because the roof
  decision is made on the day.
- **The market beside it**, when `ENVBOT_ODDS_API_KEY` is set in `.env`: a consensus
  devigged price across books and the best price on each side. Books that disagree
  with the consensus by more than 12 points, or quote beyond -450/+350, are dropped.
- **Caveats** on anything assumed, such as a projected lineup or an unannounced
  starter.

It never recommends a bet, stakes, or connects to a betting account. The local
dashboard (`make dashboard`) opens on the same slate, the win model's record and every
market test.

## How it is validated

- **Walk-forward only.** Every model trains on dates strictly before the ones it
  predicts. Nothing in the codebase uses a shuffled split or random K-fold.
- **Every feature takes `as_of`** and reads only data timestamped before it.
  `tests/test_leakage.py` enforces this for every registered feature.
- **Ladders against explicit baselines**, with the contested subset reported beside
  the pooled score, as above.
- **Placebos and controls.** Foul territory and playing surface cannot affect carry,
  so a carry model that responds to either is picking up something else. Closed-roof
  games are the control group.
- **Reconciliation of the two pitch sources.** `envbot parse verify` runs 53 checks
  per season, and all 53 pass on every season. The sharpest: on every pitch joined
  across the two sources (714,483 in 2026 alone), MLB's call code and Baseball Savant's
  description agree, with no cross-contamination.
- **Pre-registration and sealed predictions.** Market tests are written down and
  committed before the data is fetched. Pre-game predictions are hash-chained and
  sealed before first pitch (`envbot sealed verify`), and the scorer has no filter
  option.
- **Negative results are reported.** An environmental rung that does not help stays in
  the ladder as a finding.

## Running it

```
make install                                        # uv sync; Python 3.12
make check                                          # ruff, mypy (strict on physics/), pytest
envbot ingest backfill --first 2015 --last 2026     # every source, every season
envbot parse all && envbot parse verify             # raw -> bronze -> silver, then reconcile
envbot features build                               # silver -> gold feature store
envbot profile build                                # pitch-type and location profiles
envbot model train all                              # the four component ladders
envbot odds train                                   # the win model, walk-forward
envbot odds replicate                               # the market tests, 2015-2021
envbot odds slate                                   # fair odds for upcoming games
make dashboard                                      # http://127.0.0.1:8787
```

A fresh clone has no data; `data/` is not committed. The test suite runs on committed
fixtures. Tests that read the built store skip with a stated reason when it is absent.

On a 16 GB Apple-silicon laptop, the full build took:

- **Backfill:** 20-40 minutes per source per season at the providers' rate limits. Run
  one source after another, that is about an hour per season.
- **Rebuild:** parse 21 minutes, feature store 39 CPU-minutes, profiles 7 minutes,
  component models about 2 hours.
- **Win model:** 11 seconds.
- **Disk and memory:** the raw archive is 4.9 GB, and peak memory was about 6 GB.

Run long steps under `caffeinate -i`. An idle-sleeping Mac turned a 39-minute build
into a 12-hour one.

`envbot run daily` is the scheduled pipeline: ingest, parse, verify, then train and
publish, with verification gating the expensive half. `envbot run install-schedule`
prints a launchd job and installs nothing unless given `--write`.

## Layout

```
src/mlb_env_bot/
  physics/    L0  air density, ball flight, wind, sun: pure, mypy --strict
  models/     L1  calibrated component probabilities, and the win model
  sim/        L2  Monte Carlo game simulator composing L1
  anomaly/    L3  pre-game condition flags, post-game residual attribution
  betting/        fair odds, the market beside them, the closing-line tests
  sealed/         hash-chained predictions sealed before first pitch
  backtest/       drives L1 and L2 forward through a season
  ingest/ parse/ features/ storage.py   the medallion pipeline (raw, bronze, silver, gold)
  automation/ dashboard/ narrative/ cli.py
reference/        the stadium table: hand-curated, committed, with provenance
docs/             the market tests, the statistic catalog, two features in depth, history
```

A layer may import downward and never upward; `tests/test_architecture.py` enforces
this. Environmental effects enter through the L1 models, never as a game-level
multiplier.

## Coverage and known gaps

- **Observed weather** covers 96.7-100% of games each season. **Forecast weather**
  covers 0% for 2015-2017 and 97-99.9% from 2018. Seasons 2015-2017 train the
  batted-ball models and cannot back a pre-game test.
- **Missing values are left null rather than invented.** Every gap below carries a
  `todo_verify` entry in [reference/stadiums.csv](reference/stadiums.csv):
  - Turner Field (Atlanta, 2015-16, 161 games): MLB publishes no coordinates.
  - Sahlen Field (Toronto's 2020-21 home, 49 games): MLB publishes no bearing or
    elevation, so weather was fetched but carry cannot be computed.
  - London Stadium and Bristol: MLB's coordinates point at Trafalgar Square and southern
    Georgia, so they were withheld.
  - Monterrey and Fort Bragg: no coordinates.
  - Most one-off neutral sites: no bearing.
- **Closing lines** are joined to MLB games by date, teams and final score. Every
  season joined with under 0.3% of games disagreeing on score. Those games were
  excluded and counted; they are suspended or rain-shortened games the archive scored
  differently.

## Limitations a reviewer should know

1. **The simulator has hand-set constants.** These are not fitted:
   - +0.012 called-strike probability for the home pitcher;
   - the times-through-order contact and home-run bumps;
   - a starter leash of about 84 pitches;
   - a closer entering from the ninth when leading by 0-3;
   - a tie still unresolved after six extra innings scored to the home side.

   They shape run totals, not the carry comparison, which holds them fixed.
2. **ABS-era effects are untestable so far.** 2026 is the only season with the
   challenge system, and walk-forward validation never trains on it. The era and
   challenge rungs of the called-strike ladder therefore score exactly zero. That is a
   gap in the evidence, not a finding.
3. **Field out deploys its baseline rung, not the best one.** Defence alignment adds
   +0.0047 log loss, but the simulator scores historical batted balls under another
   game's base-out state and alignment, so the alignment feature would be wrong there.
   This is a fixed choice, not a measured one.
4. **The flight engine's absolute distances run long.** Re-flying 600 home runs gives a
   mean error of +16 ft and a median absolute error of 21 ft, mostly unpublished
   backspin. Only the carry index, which is a ratio, is reported. Sweeping the
   unmeasured drag assumption moves it by at most 0.3 points.
5. **The extra-innings challenge rule is inferred from data.** "A club with none gets
   one each extra inning" fits all 10,557 challenges of 2026. So does "both clubs get
   one more each extra inning", and the season cannot separate them.
6. **The win model is small by design.** It has six inputs, leak-tested and refit
   fortnightly. Its lineup terms carry almost nothing: per standard deviation, +0.013
   for on-base and -0.015 for slugging, against +0.185 for run differential. Lineup
   quality tracks runs across clubs, but within a club a better-rated lineup did not
   score more. The mechanism is not established.
7. **The backtest knows who played.** It uses the batters and pitchers who appeared
   in each game and rates them only on earlier games. What it measures is the value of
   the forecast air given the lineup, not a pre-game forecast of the lineup.
8. **The sealed log holds one slate.** Fifteen predictions from 16 September 2026, of
   which 11 were sealed before first pitch; the other four are marked late and
   excluded. Eleven games are far too few to read anything into.
9. **The daily run is not incremental.** Bronze tables are written whole, so a daily
   run reparses every season from raw: about 80 CPU-minutes.
10. **The model manifests record `git_dirty: true`.** At training time the working tree
    differed from the recorded commit only in documentation.

## Where to look

- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): what the system can do and how each part
  works, in plain language. Start here if you are new to it.
- [CLAUDE.md](CLAUDE.md): the design rules, every data-source quirk found, and the
  current state.
- [docs/MARKET_TEST_2021.md](docs/MARKET_TEST_2021.md): the pre-registered market tests,
  with full results.
- [docs/STATISTICS.md](docs/STATISTICS.md): every tracked statistic and condition,
  with its stated prior and null policy. Generated from `features/catalog.py`.
- [docs/PHASE20_DIRECTIONAL_CARRY.md](docs/PHASE20_DIRECTIONAL_CARRY.md) and
  [docs/PITCH_PROFILE.md](docs/PITCH_PROFILE.md): two features in depth.
- [docs/HISTORY.md](docs/HISTORY.md): how the project got here, phase by phase. Its
  figures come from the 2026 season alone; this README supersedes them.
- [reference/README.md](reference/README.md): provenance of the stadium table.
