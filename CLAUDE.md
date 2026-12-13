# CLAUDE.md

Project context for Claude Code. Read this before doing anything.

## What this is

`mlb-env-bot` — a local system that models how physical and contextual conditions affect MLB
outcomes, and flags where reality diverges from expectation.

Runs entirely on one machine. No cloud, no managed services.

## Non-negotiable rules

### 1. Never fabricate a data value
If you don't have a sourced value for a stadium bearing, wall height, elevation, or any
reference datum: emit `null` and add the field to that record's `todo_verify` list. A
plausible-looking wrong number is far worse than an explicit gap, because it will never be
caught and it will corrupt every downstream feature silently.

### 2. Walk-forward validation only
This is time-series data. Never `train_test_split(shuffle=True)`. Never a random K-fold.
Train through date T, validate on T+1 forward, roll. If you find shuffled splitting anywhere
in the codebase, fix it and flag it to me.

### 3. Every feature function takes `as_of`
Feature computation uses only data timestamped strictly before `as_of`. No exceptions. The
leakage test suite in `tests/test_leakage.py` enforces this — if you add a feature, add it to
the leakage test too.

### 4. `physics/` is pure
No file I/O, no network, no config reads, no global state. Every function takes explicit
arguments and returns values. `mypy --strict` must pass on this package.

### 5. Report negative results
If an environmental feature doesn't improve a model, say so clearly in the phase summary.
Don't quietly drop it and move on. A null result is a finding.

### 6. Raw data is immutable
Everything in `data/raw/` is an exact API response, gzipped, never modified, never deleted.
Reprocessing pipelines read from raw. When a parser bug surfaces in month four we reprocess
rather than re-scrape.

## Architecture

Four layers, strictly ordered. Don't shortcut across them.

```
src/mlb_env_bot/
  physics/    L0  deterministic environment engine, no ML, pure
  models/     L1  calibrated component probabilities (xHR, called strike, contact, field out)
  sim/        L2  Monte Carlo game simulator composing L1
  anomaly/    L3  pre-game condition flags + post-game residual attribution

  betting/        fair odds, the live market beside them, the slate of games not yet played
                  (no staking, no accounts; the package name is historical)
  sealed/         append-only hash-chained predictions, sealed before first pitch
  automation/     the scheduled daily run: ingest, parse, verify, train, publish
  narrative/      the system's findings, in sentences
  backtest/       harness that drives L1 and L2 forward through a season
  ingest/         source adapters, write to data/raw/ only
  features/       feature registry, statistic catalog, gold table contracts,
                  attack zones and pitch-type/location profiles
  dashboard/      local read-only FastAPI app over data/gold/
  config.py       the only module that reads the environment
  schemas.py      pydantic records that cross layer boundaries
  storage.py      DuckDB + Parquet over the medallion layout
  cli.py          typer entry point (`envbot`)
```

Environment effects enter through L1 component models. They are never applied as a bolt-on
multiplier at the game level. That separation is the whole design.

Layer order is enforced by `tests/test_architecture.py` — a layer may import downward, never
upward. `physics/` additionally imports nothing first-party outside itself, so it cannot
reach `config.py` and become impure by transitivity.

## Data layout

```
data/raw/       exact API responses, gzipped, immutable   (~470 MB per season)
data/bronze/    parsed to Parquet, 1:1 with raw
data/silver/    cleaned, typed, joined, IDs normalized   (one file per season)
data/gold/      feature store                             (pitch grain: one file per season)
data/models/    artifacts + training manifests, run records, published flags

reference/      hand-curated, human-verified, committed to git
docs/           reference documents; HISTORY.md is the phase-by-phase record
```

**The store holds every season from 2015.** Statcast begins in 2015, and the pipeline
joins every pitch to it, so nothing earlier can be built. Silver, the pitch-grain gold
tables, the pitch profiles and the pitch-level reconciliations are all built one season at
a time; career priors are computed once across seasons from a seven-column slice. That is
what keeps peak memory near one season's worth rather than growing with the archive --
two seasons built together took 5.8 GB, twelve would not have fitted in 16. Readers combine
the per-season files by column name (`union_by_name`), because a column that is all null in
one season types differently from the same column in another.

`reference/stadiums.csv` is ground truth: the 30 current parks from Phase 1, plus the
former home parks and neutral sites earlier seasons played in, added append-only by
`envbot reference extend --season Y`. See `reference/README.md` for provenance and the
remaining gaps. `envbot reference build` regenerates a candidate from the archived
response; it is a dry run unless you pass `--write`, and it asks before replacing a
populated table.

## Data sources and their quirks

**MLB Stats API** (`statsapi.mlb.com`) — free, keyless, undocumented. Rate limit 2 req/s.
Completed games are immutable, cache forever. `/api/v1.1/game/{pk}/feed/live` is GUMBO.
Weather strings like `"8 mph, L To R"` need parsing — log unparseable formats, never default.

`/api/v1/venues?sportId=1&hydrate=location,fieldInfo,timezone` is the stadium table's
source, and it is much richer than it looks. **Without the `hydrate` parameter it returns
names and ids only** — the bearing, elevation, coordinates, timezone and dimensions all
arrive through hydration. It publishes `location.azimuthAngle`, which is the home-plate-to-
center-field bearing, for all 30 parks. Elevation is in **feet**, not meters. The endpoint
also returns spring-training and historical venues, so filter to venues a club actually
plays in via `/api/v1/teams`.

**Baseball Savant** — 30,000 row cap per query, so chunk by single day. Dtypes are
inconsistent across seasons; always specify an explicit schema. Rate limit 1 req/s.

`statcast_search/csv?all=true&type=details&game_date_gt=D&game_date_lt=D` returns 109
usable columns per pitch, about 5,000 rows for a full slate — comfortably inside the cap,
but a response that approaches it is silently truncated with no error, so the adapter
refuses to archive one. Ten columns are still emitted and never populated, `umpire` and
`sv_id` among them; both look useful and neither carries a value.

Savant's real addition over GUMBO is what GUMBO does not model: expected stats, barrel
classification, fielding alignment, run and win expectancy, bat tracking, and rest days.
It also publishes `n_thruorder_pitcher`, which agrees with our own derivation on 100% of
pitches — a free independent check.

**The two sources join on a realigned pitch number, never Savant's own.** See Learned
quirks. Two independent checks reconcile them in `envbot parse verify`. The sharper one is
categorical: every GUMBO call code names exactly one Savant description, and across the
season all 660,373 joined pitches agree with no cross-contamination. Speed is the weaker
check — two adjacent fastballs can be a tenth of a mile per hour apart, so a mis-join
between them would slip under any sane tolerance, while one being a ball and the other a
called strike never does.

**Open-Meteo** — archive and forecast share a schema. Use forecast data when backtesting
pre-game predictions, not observations. Historical weather is immutable, cache forever.

Two endpoints: `archive-api.open-meteo.com/v1/archive` for what happened, and
`historical-forecast-api.open-meteo.com/v1/forecast` for what was predicted. They really do
differ — 2.09°F mean gap across the season — so the distinction is not bookkeeping. Both
are fetched and both are kept, prefixed `obs_` and `fc_`, and they are never merged.

**`surface_pressure` is station pressure. `pressure_msl` is not.** At Coors Field the two
differ by 160 hPa. Substituting the sea-level figure overstates air density by about 19%
and produces a perfectly reasonable-looking number that has erased the elevation effect.
Both are fetched so the mistake is visible rather than possible.

One request covers a park's whole season, so a full backfill is about 70 requests. A
season fetched while it is still being played ends on the day it was fetched; later runs
add a top-up piece under its own key (`park-season-start-to-end`) rather than rewriting the
first, and the parser keeps one reading per hour, preferring the more complete.

**The historical forecast starts in 2018.** The endpoint accepts dates from 2016 and
returns nothing but nulls before 2018-01-01; before 2016 it refuses the request. Seasons
2015-2017 therefore carry observations only: they train the batted-ball models and cannot
back a pre-game flag or a forecast-carry backtest.

**Stadium table** — hand-curated, human-verified. Treat as ground truth. Do not modify
without telling me. MLB's venue records are not always right: it places "Bristol Motor
Speedway" in southern Georgia and "London Stadium" at Trafalgar Square, so those
coordinates were withheld rather than used, and it publishes none at all for Turner Field,
Fort Bragg or Monterrey. Atlanta's 2015-16 home games therefore have no weather.

## 2026 season context

The ABS challenge system is live league-wide. Two challenges per team, only batter/pitcher/
catcher may challenge, successful challenges are retained, two failures exhaust them. The ABS
zone is a 17-inch-wide rectangle at the plate midpoint, top at 53.5% and bottom at 27% of
batter height.

**Correction, found in the 2026 data, twice:** in extra innings a club that has run out
is given one challenge at the start of each extra inning. The first reading (Phase 2,
part-season) was "both clubs get a third from the tenth", from 34 club-games with three
failures, all past the ninth. The complete season has a club with four (game 824624:
failures in the 3rd, 9th, 10th and 12th), which that reading cannot produce. Replaying
all 10,557 challenges: the old reading leaves one challenge made from nothing; "a club
with none gets one each extra inning" and "both clubs get one more every extra inning"
both leave none. The code encodes the first, the narrower; the season cannot separate
them. `parse/gumbo.py::ChallengeLedger` holds the rule. The feed's `remaining` field is
`max(0, 2 - failures)` and reflects neither.

Implications for modeling:
- Umpire miss-rate tails are truncated versus pre-2026
- Catcher framing value is compressed on edge pitches
- Challenges remaining is a game state variable
- Train umpire and framing models on 2026+ separately, or use a regime indicator --
  `pitch_event.abs_era` is that indicator, and the called-strike ladder carries a rung
  that adds it

## Conventions

- Python 3.12, `uv` for deps
- DuckDB + Parquet, no server database
- Units in every column name: `temp_f`, `wind_speed_mph`, `distance_ft`, `elevation_m`
- SI internally, convert at boundaries
- Timestamps UTC in storage, local for display, IANA timezones from the stadium table
- `typer` for CLI, `structlog` for logging, `pydantic` for validation
- Type hints everywhere, `mypy --strict` on `physics/`
- Tests use committed fixtures — no network calls in the test suite

## Commands

```
make install      uv sync --all-groups
make test         pytest with coverage
make lint         ruff + mypy (strict on physics/)
make format       ruff format
make leakage      run only the as_of leakage suite
make dashboard    serve the dashboard at http://127.0.0.1:8787
make check        lint + test, the pre-commit gate
```

```
envbot status                  medallion layout, catalog size, which tables exist
envbot dashboard               serve the dashboard
envbot catalog list            every tracked statistic and condition
envbot catalog show <key>      full detail on one statistic or condition
envbot catalog splits          split policies and the multiple-comparison budget
envbot catalog export-doc      regenerate docs/STATISTICS.md
envbot leakage                 every registered feature and its as_of status
envbot data tables             expected gold tables and whether they exist
envbot reference list          every park, with the fields that drive features
envbot reference show <park>   one park in full, gaps included
envbot reference validate      check the stadium table
envbot reference build         rebuild a candidate (dry run without --write)
envbot reference extend --season Y   append the venues a past season used (append-only)
envbot sun <park>              where the sun sits over a park, hour by hour
envbot carry                   fly the reference batted ball under stated conditions
envbot wind-transfer           how much forecast wind reaches each field

envbot features build          silver -> gold feature store
envbot features list           every registered feature and what it reads
envbot features splits         a statistic across the bins of a condition

envbot model list              every component model and whether it is trained
envbot model train <name|all>  fit a component and print its baseline ladder
envbot model calibration <name>  reliability, by decile and by fixed band
envbot model manifest <name>   what produced the current artifacts

envbot sim game <park>         simulate one matchup under one set of conditions
envbot sim sweep <park>        simulate across the observed range of carry

envbot anomaly flags           pre-game flags, and whether they predicted anything
envbot anomaly residuals       games that diverged, with the false-flag budget
envbot anomaly game <pk>       decompose one game

envbot backtest run            roll the season forward and score what it said
envbot backtest score          rescore the persisted backtest

envbot run daily               ingest, parse, verify, then train and publish
envbot run status              what the scheduled job has been doing
envbot run install-schedule    generate the launchd job (prints; --write to save)

envbot say season              what the system currently believes, with evidence
envbot say preview <pk>        what to expect from the air, before a game
envbot say recap <pk>          what a game did, against what was expected

envbot sealed write            seal predictions before first pitch
envbot sealed verify           check every hash and every link
envbot sealed score            score every resolved prediction, no filters

envbot odds train              fit the win model walk-forward, score it, deploy it
envbot odds slate              fair odds for games not yet played, market beside them
envbot odds market-test        score the system against archived closing lines
envbot odds replicate          the same tests on every season 2015-2021, then pooled
envbot odds price <p>          a probability against a moneyline, devigged
envbot ingest odds --season    archive one season of closing lines (2010-2021)

envbot profile build           aggregate every pitch-type and location slice
envbot profile show <name>     one player by pitch type and by location

envbot app install             build the macOS app bundle (~/Applications)
envbot app open                start the dashboard if needed, then show it
envbot app status              whether it is up, and where the log is
envbot app stop                stop the dashboard server
envbot site build --out site   a static copy of the dashboard, for GitHub Pages

envbot ingest backfill --first 2015 --last 2026   every source for a range of seasons
envbot ingest schedule         a season's index, one request
envbot ingest games            backfill GUMBO feeds (cached finals cost nothing)
envbot ingest statcast         backfill Baseball Savant, one day per request
envbot ingest weather          backfill Open-Meteo, one request per park-season
envbot ingest status           what is in the raw archive
envbot parse bronze            raw -> bronze, no requests
envbot parse statcast          Savant archive -> bronze, explicit schema
envbot parse weather           Open-Meteo archive -> bronze
envbot parse silver            bronze -> silver
envbot parse all               both, in order
envbot parse verify            reconcile every parsed season against the feed
```

## The statistic catalog

`src/mlb_env_bot/features/catalog.py` is the single source of truth for what is tracked and
what it is tracked under. Three consumers read it: the generated document, the dashboard's
filters, and the split-policy tests.

- **Edit the catalog, then run `envbot catalog export-doc`.** `docs/STATISTICS.md` is
  generated. Hand-editing it makes the doc lie about what the code tracks.
- Every condition carries a **stated prior** — the expected direction, written down before
  fitting so a result can contradict it. A prior is never a measured finding.
- Every condition carries a **null policy**. "Assume a default" is not one.
- Every split carries a **baseline**. The baseline matters more than the split: compare a
  hot-weather home run rate to the league average and you have measured summer, the parks
  that are warm in summer, and the rosters that play in them. `entity_park_season` is the
  default for environmental splits because it differences out talent and geometry.
- `CATALOG.split_count()` is a **multiple-comparison budget**, not a menu.

Two conditions are deliberate **placebos**: foul territory and playing surface cannot affect
carry. A carry model that responds to either is picking up something other than carry.
Closed-roof games are the **control group** — no wind, stable air, so environmental features
should carry near-zero weight there. If they do not, the pipeline is leaking.

## Dashboard

Local, read-only, loopback-only, no auth, no cloud. `make dashboard`, or the
**Aether-Ball** app in `~/Applications` (`envbot app install`).

The public site is a static copy (`dashboard/snapshot.py`). GitHub Pages serves files, not
queries, so the builder runs every request the copy answers through the real app and
writes each payload to a file, keyed by path and sorted parameters. The page, finding the
snapshot marker, reads files instead of the API: every fixed view, every split at its
default filters, a pitch profile for each regular, every pairing of the busiest hitters.
Anything else -- free search, another filter, another pair -- is a key it does not hold,
and it says that query runs locally. The page and the builder must agree on the key;
`tests/test_snapshot.py` pins it, including which parameters are ignored.

The app is a real macOS bundle rather than a shell alias, so the Dock, Spotlight and
Launchpad treat it as an application. Clicking it starts the server if it is not already
up, waits until the server actually ANSWERS rather than merely having bound a port, and
opens a browser. Clicking it twice focuses the same dashboard instead of binding a second
one.

Three things it has to get right, each of which failed once while it was being built:

- **The interpreter must be the project's virtual environment.** `sys.executable` under
  `uv run` is uv's own managed Python, which has no project packages, so a bundle built
  from it launches and dies on import with no window. The install verifies its choice by
  importing the package and refuses rather than shipping something that fails later.
- **The venv symlink must not be resolved.** `.venv/bin/python` points at an interpreter
  elsewhere; following the link lands on the bare interpreter, which cannot see the
  environment's site-packages.
- **`python -m mlb_env_bot.cli` needs a main guard.** Without it the module imported, did
  nothing, and exited zero -- a silent success indistinguishable from a silent failure,
  which is exactly how it first shipped.

Starting at login is offered as an instruction, never performed: a login item is a
persistent change to someone's machine.

Eight views:

- **Odds** — the last slate with fair prices beside the market's, the win model's
  walk-forward record, and every market test. The page opens here.
- **What to look at** — games flagged before they were played, and games that surprised
  the model, each as a sentence rather than a row, each with its honesty note attached.
- **Look up stats** — search by team, season and name, with stacked min/max filters on any
  tracked statistic. Columns carry readable names resolved through the catalog.
- **Under conditions** — any statistic cut by any condition, each player measured against
  their own overall figure rather than the league, plus the corrected screen for players
  who genuinely differ.
- **Compare players** — two players side by side by pitch type, zone, pitcher, count or
  opponent, optionally restricted to shared pitchers or opponents, and each one's rolling form.
- **Pitch type & location** — how a player fares by what was thrown and where it crossed,
  against the league on the same pitch. See `docs/PITCH_PROFILE.md`.
- **Can I trust it?** — the model ladders, calibration, residual diagnostics and backtest.
- **Reference** — parks, the statistic catalog, and feature-store status.

The rule the dashboard is built around: **absent is not zero.** A table that has not been
built yet is reported as not built, with the phase that builds it. It is never rendered as
an empty chart, because an empty chart reads as a finding.

## Model requirements

Every model ships with:
- Walk-forward CV results
- Calibration: reliability diagram by predicted-probability decile
- Comparison against an explicit baseline, with the delta stated
- A training manifest: git SHA, feature list, date range, hyperparams, metrics
- SHAP values persisted per prediction for downstream attribution

Use monotonic constraints where physics demands them. P(HR) must be non-decreasing in exit
velocity and in carry index — enforce it in the model config.

## Expectations about effect sizes

Individual baseball games are extremely noisy. The environmental effects here are real but
small — a few percentage points on home run probability, not dramatic swings. If a model
shows a large effect, the first hypothesis is a bug or a leak, not a discovery. Be suspicious
of good news.

## Current status

As of 2026-12-11, in the off-season. The figures below are the multi-season ones; anything
in `docs/HISTORY.md` describes the 2026 season alone and is superseded.

**Store.** Every regular season 2015-2026: 27,622 games, 8,127,029 pitches. `envbot parse
verify` passes 53/53 on every season. Observed weather covers 96.7-100% of games per season,
and forecast weather covers 0% before 2018 and 97-99.9% from it. The gaps are the parks
declared in `reference/stadiums.csv`'s `todo_verify`: Turner Field, Sahlen Field, and the
one-off neutral sites.

**Component models.** Trained 2026-12-11 at 254048d; walk-forward validation runs
2019-07 to 2026-09.
- xHR deploys `contact_park_directional`. Carry adds +0.00083 pooled and +0.0072 on
  contested balls, and the gain concentrates 7:1 in unusual air (z 12.7 against 4.2).
- Called strike deploys `location_count_shape`. Its era and challenge rungs are exactly
  zero because no training window contains 2026, so they are untestable until 2027 is in
  one.
- Contact deploys `pitch_zone_batter`.
- Field out deploys `contact` by fixed choice: defence adds +0.0047, but the simulator
  scores pooled balls under another game's alignment.
- Weather placebos land at -0.00016 (called strike) and -0.00012 (contact).

**Win model.** A logistic on six home-minus-away differences, refit fortnightly. Over
27,318 walk-forward games it scores log loss 0.6783 against 0.6911 for the home rate
alone. On the same 1,932 games of 2026, the multi-season model scores 0.6856 against the
2026-only model's 0.6880: an improvement of 0.0024, z +0.72, not resolved.

**Market.** No strength demonstrated, under the rule registered in
`docs/MARKET_TEST_2021.md`. Pooled 2015-2021:
- T3: the close beats the model in all seven seasons (z -6.01).
- Disagreement bets: -1.6%.
- T1 carry flags: z +1.70, -0.2%.
- T2: the market underreacts to carry in totals (+0.031 runs per point, z +2.26), but
  that is not profitable at the close.

The product therefore reports a fair price beside the market's and recommends nothing.

**Pre-game flags 2018-2026.** 4,339 of 18,982 eligible games were flagged. They separate
home runs by 0.64 per game against the park average (z 11.49), and the market prices it.

**Backtest.** Last completed 15 Sep 2026 on the 2026 store. Home-run models beat a park
baseline by 0.069 per game (z 5.73). Forecast over neutral air is +0.0012 (z 0.14), with
power ratio 0.41, so that null was guaranteed. Runs are not predicted by anything. On the
twelve-season store the runs simulation was found to rate batters on end-of-season priors
(fixed in ecec2d1; the home-run target never reads them). The rerun was stopped at
23 June, at thirty minutes a simulated day, with the machine deep in swap. Much of that
swap was the dashboard tests' 29 GB footprint running beside it, since fixed. Uncontested
it ran at 20 seconds to 1.5 minutes a day, so a rerun is a few hours. It has not been
completed on the multi-season store.

**Sealed log.** One slate (16 Sep 2026), chain intact, 11 of 15 sealed before first pitch.
Too few to score.

**Open, and decided by the user rather than here:**
- The daily job is generated, not installed. `envbot run install-schedule --write`, then
  `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.mlb-env-bot.daily.plist`.
- Live market prices need `ENVBOT_ODDS_API_KEY` in `.env`.

**Remote.** `origin` is the public GitHub repo `jimmyghoyal-spec/aether-ball`. It was
published as a single commit with no parent, by the user's choice, so nothing the cleanup
removed is on GitHub. Work on `main`, which tracks `origin/main`. The full history lives
only on this machine, in `rebuild/odds-analyzer` and `snapshot/2026-12-10`; never push
either, because that publishes the removed betting code and retracted reports.

**Published site.** https://jimmyghoyal-spec.github.io/aether-ball/ is GitHub Pages
serving the `gh-pages` branch, which holds only the output of `envbot site build`: the
dashboard page plus a snapshot of its data. To republish, build into `site/` (gitignored),
then commit that folder alone as an orphan `gh-pages` and force-push it; the branch keeps
one commit, so old snapshots do not pile up.

**Known costs and gaps:**
- The daily run reparses every season from raw, about 80 CPU-minutes, because bronze
  tables are written whole. Partitioning bronze by season would make it incremental.
- Sahlen Field's bearing and elevation, and Turner Field's coordinates, need a sourced
  value before their games can carry an index.

## Learned quirks

**`.last()` over a whole table reads the future.** The backtest took each batter's prior
as the last row of the batted-ball table, so on a store holding the rest of the season a
June game was simulated with September's figure. Nothing failed and every number looked
reasonable. A lookup that picks "the latest" row needs an `as_of`, or it means "the latest
in the store".

**A per-call read is invisible until the table grows.** Reading two whole tables once per
game cost seconds on one season. On twelve it pushed the backtest into swap at thirty
minutes a simulated day. Load once and pass the frame in; project only the columns used.

**A filter applied after the read is not a filter.** The dashboard's search read a whole
table into pandas and then filtered it to 200 rows. On one season that was invisible; on
twelve, a search of silver pitches took a 29 GB footprint on a 16 GB machine and dragged
everything else into swap. Filters, sort and limit now go to DuckDB as SQL with bound
parameters. Measure a page's peak memory on the full store, not on a fixture.

**A refresh is an overwrite.** Keeping an in-progress season's schedule current replaced
the raw response every morning, which deletes the earlier one. The replaced body now
moves to `raw/<source>/_superseded/`, outside every dataset folder, so no reader globs it.

**A gap has to be declared to be found.** Four venues had null coordinates and no
`todo_verify` entry. Null was correct, but nothing named the gap, and the validator
only warned. It is now an error for a null coordinate, elevation or bearing to go
undeclared.

**"Cached" is only true of what was complete when it was cached.** A season fetched while it
was being played was archived up to that day, and every later run found the key present and
fetched nothing. The 2026 weather stopped on 14 September and the schedule froze with
September's statuses, so the last two weeks of the season were never requested. Nothing
failed. Cache a finished thing forever; cache an unfinished one by the range it covers, and
top it up.

**A rate limit can be counted in something other than requests.** Open-Meteo weighs a call
by its variables and days: a park-season is about 18.6 calls. Pacing at one request a second
was far under the request count and hit the per-minute cap inside a minute. Read how the
provider counts before choosing a pace.

**An endpoint that accepts a date is not an endpoint that has data for it.** The historical
forecast takes 2016 and 2017 and returns a well-formed response of nulls. Only 2015 is
refused. Measure where the values start; do not infer it from where the errors stop.

**An official record can be confidently wrong.** MLB's venue table places Bristol Motor
Speedway in southern Georgia and London Stadium at Trafalgar Square. Both look like real
coordinates and would have fetched real weather, from the wrong place. Check a coordinate
against the place it names before using it; withhold it when the two disagree.

**A long-running process keeps the code it started with.** A backfill launched before a
schema change was still validating against the old one hours later, and it rejected the new
table when it re-read it. After changing code a running job depends on, restart the job.

**Memory scales with what a step holds at once, not with the archive.** Two seasons built
together took 5.8 GB; built a season at a time, with career priors from a seven-column
slice, the same two took 3.6 GB, and the twelve-season build peaked at 6.0 GB, in the bronze parse (silver 4.3 GB, the
feature store 4.3 GB, verify 4.6 GB).
Partition every step by season before adding the next season, not after the machine runs
out.

**A check calibrated on one season encodes that season.** Five verify checks written
against 2026 failed on 2015-2025, every one in the check rather than the data: the feed's
pitch speed sits a constant 0.6 mph under Savant's in 2015-16 (two definitions of speed);
thrown intentional balls stopped existing in 2017; MLB flags some evening games "day";
a spread pooled across seasons measured the league's year-to-year level; and a batter's
club is stable within a season, not across a career. Before loosening a failing check,
find which of the two it is: the data, or the season the check was written in.

**A wall-clock time on a laptop includes the night.** The twelve-season feature build
"took" 703 minutes; it used 39 minutes of CPU and slept through the rest. Report CPU time
beside wall time, and run long jobs under `caffeinate -i`.

**A cache key must carry everything that makes the answer different.** Keying a live
forecast by park and season -- the convention every other weather fetch follows -- made every
date in a multi-day slate collide on the first one fetched. The response was valid, the
parse succeeded, and day two was simply the wrong day's weather. Ask what varies that the
key does not name; for anything forecast, that includes when it was fetched.

**Match a controlled vocabulary exactly, against its own definition.** Testing a roof for
`"dome"` when the table says `fixed_dome` fed the league's one fixed roof an outdoor wind,
silently. If a field is a Literal somewhere, compare against that Literal and let a test
pin the pair.

**A UTC timestamp crosses midnight before a local one does.** A 7pm Pacific first pitch is
02:00 the following day in UTC, so any window built from local game dates loses the late
West Coast slate. Extend by a day at the boundary rather than reasoning about it per park.

**Refuse a near-miss rather than reaching for the closest available value.** The nearest
forecast hour to a game two days outside the fetched range is still a number, and a game
played in it looks entirely normal in the output. A hard limit -- 90 minutes here -- turns a
silent corruption into a visible skip.

**A prospective log is only worth what its scorer cannot exclude.** Sealing five
variants and reporting the best is a cherry-pick wearing a hash chain. Score every
record, make the counts add up, and provide no filter.

**Mark a late record, do not refuse it.** A prediction written after first pitch that
says so is worth more than one silently dropped: the reader sees it happened and the
scorer can exclude it. Refusing the write leaves no trace that anything was attempted.

**A chain catches what a checksum does not.** A tamperer who edits a record and
recomputes its hash is caught by the NEXT record, which still points at the old value.
Per-record integrity is not tamper-evidence.

**A function of one float that integrates a trajectory must be memoised.** `standard_carry_ft`
was 78% of the directional build's runtime -- 5,991 calls for about thirty distinct
elevations, because callers ask per row. Caching it cut 6,000 balls from over 120 s to 11 s
and speeds up every feature rebuild.

**Pick a discretisation by measuring its error, not by feel.** The flight cache rounds
density to 0.005 and wind to 0.5 mph, which costs mean 0.10 and p95 0.24 index points
against an index sd of about 4. Finer was available and pointless; coarser doubled the error
for another halving of the work.

**A concentration test inherits the pooling problem.** Directional carry's gain is +0.0029
on 8,008 contested rows and +0.0002 pooled over 69,210 at z = 0.48 -- not a refutation, just
dilution below its own standard error. Run the mechanism test on the same subset the ladder
reports, or 83% obviously-not-home-runs will bury a real effect.

**Verify an edit landed; a passing linter is not proof.** A replacement whose anchor did not
match left the code unchanged, ruff and mypy both passed, and the retrain silently produced
the old answer. Grep for the new text before trusting the run.

**Settle a sign convention from a case where it cannot be ambiguous.** Which side of the
plate is "inside" is easy to reason about backwards. Hit-by-pitch settles it in one query:
the ball is where the batter stands. A mirrored chart is the worst kind of bug, because
every number in it is still right.

**Name wedges by what they span, not by their midpoint.** With boundaries on the axes, no
wedge is centred on a diagonal, so labelling by the dominant direction gives two wedges the
same name and silently merges them in a reader's head.

**Band a rectangle with a rectangular metric.** The strike zone is not a circle, so the
distance that decides which band a pitch is in is the larger of the two normalized axes,
not the hypotenuse. Euclidean banding calls a pitch a foot off the plate at belt height
closer to the middle than one that clipped the top.

**Normalize a location by the batter's own zone, not by a nominal one.** Absolute-inch
bands mis-classify the tails of the height distribution, and the error is largest exactly
where a real platoon or approach difference would appear.

**A plate-appearance stat and a batted-ball stat are not interchangeable even when the
column is the same.** Expected wOBA is populated on strikeouts and walks, so out of the
zone it measures walks rather than contact. Carry both readings or the number invites the
opposite conclusion.

**Test a documented convention change before coding around it.** "2026 locations moved to
mid-plate" is checkable: a deeper plane can only push every pitch DOWN. Four-seamers went
up. Store the flag anyway, assert nothing.

**A nullable dtype turns one missing value into a failed aggregation.** `NA` propagates
through `&` and then refuses to cast to int, so a single null anywhere kills the whole
build. Force every mask to a plain bool at the boundary.

**Vectorise before the grain gets large, not after.** A nested groupby calling into pandas
fifteen times per slice is the obvious way to write an aggregation and it was ten-plus
minutes over 660,000 pitches. Summing counters once and dividing at the end is 6 seconds
and is the same arithmetic.

**Measure whether a model has any skill before building a tool that acts on it.** A
moneyline pricer is straightforward to write and produces confident, plausible output
whether or not the model behind it can pick a winner. Asked for the tool, build the
measurement first; here it came back at 54.6% against a 58.9% naive baseline and the
correct product was one that refuses.

**Monte Carlo error is the wrong uncertainty for a betting interval.** It measures how
precisely the simulator reproduces its own answer, not how close that answer is to
reality. At two thousand simulations it is about one percentage point, which would make
almost every game look playable — including every game from a model with no skill at all.
Size the interval from the model's demonstrated out-of-sample error instead.

**Compare against the devigged price, never the raw implied one.** At -110 both ways the
two sides imply 104.8%. Treating either 52.4% as the market's real view hands you about
two and a half points of edge that are actually the bookmaker's margin.

**A break-even rate at a fixed price is a floor, not the bar.** Nobody can take every pick
at -110; a home favourite is priced nearer -160, and the market has already priced what
the naive baseline knows. Clearing the floor does not demonstrate an edge over the market.
Failing it does demonstrate the absence of one.

**Serialise a record from its dataclass, not from a hand-written field list.** The list
version dropped every field added after it was written, silently: the file stayed valid
JSON, the loader returned a dict, and the only symptom was a blank space in the UI. Pin it
with a test that compares the loaded keys against the dataclass's fields.

**An aggregate delta cannot tell a mechanism from a covariate.** Adding carry improves the
model, and so would any feature correlated with the outcome. The test that separates them is
whether the gain CONCENTRATES where the mechanism should operate: 7:1 in unusual air here,
against a flat gain for a benchmark that wins on modelling quality alone.

**Fit to an unbiased mean when the scatter comes from an input you lack.** RMSE will happily
keep improving as a coefficient absorbs variance that belongs to something unmeasured --
here, per-ball backspin. The coefficient then describes the missing data rather than the
physics.

**Check selection by strengthening it, not by arguing about it.** Home runs are selected on
distance. Refitting on only the longest ones -- which clear every fence, so selection stops
operating -- shows whether the fit moves. It did not.

**A caveat can outlive the evidence for it.** "The engine is long by 15 to 20 feet" was
honest when written and was an artefact of comparing one reference ball against an
aggregate. Per-ball comparison put it within a foot. Recheck the measurements a caveat rests
on before treating it as permanent.
*Reversed again in Phase 20:* the "within a foot" came from a fit that absorbed the Magnus
bug, and against the corrected engine the bias is about 19 ft. A retraction can outlive
its evidence too.

**Rename a flag when its behaviour changes.** `clamped` meant the boundary value had been
substituted. Once the curve was extended instead, the name described something that no
longer happened, and every reader of that field would have been misled.

**A normalisation can leak the future even when it carries no outcome data.** Dividing by a
park's seasonal mean is not a model of anything, and it still put August weather into a June
feature. Ask of every denominator: could this have been computed before the season started?

**Replacing a leaky quantity is the test of whether it was load-bearing.** The carry effect
was +0.00769 log loss with the leak and +0.00773 without it. Had it moved, the finding would
have been an artefact of the normalisation — which is exactly what you want to learn, and
you only learn it by doing the swap.

**A pooled correlation can fall while the physical relationship strengthens.** Carry versus
air density read −0.21 pooled under the old index and −0.10 under the new one, which looks
like a regression. On calm games it is −0.42. Wind dominates the pooled figure and is
unrelated to density, so pooling dilutes rather than measures.

**Check invariants that are true by construction, and notice when they stop being.** "Every
park averages 100" was a real check under a denominator that guaranteed it and a meaningless
one afterwards. When a design changes, ask which checks were tautologies.

**Prose is where careful numbers become overconfident claims.** A system can hedge in every
layer and undo all of it in the last sentence anyone reads. Make the wording a function of
the evidence, define it in one place, and test it.

**Keep "how sure" and "how much" on separate scales.** They are independent, and collapsing
them is how "highly significant" comes to mean "large". A tiny effect can be certain and a
huge one can be unevidenced.

**A banned-word list needs to run against real output, not fixtures.** The synthetic tests
passed; the real season's caveat contained "guaranteed". Lint what the system actually says,
including its most extreme cases.

**Report magnitudes more coarsely than you compute them.** "0.37 home runs" is exactly right
across a thousand games and implies a precision that does not exist on one. Say "a third of
a home run or so".

**launchd runs with a minimal PATH.** A plist with `uv` rather than `/opt/homebrew/bin/uv`
fails every morning and writes nothing anyone looks at. Always an absolute interpreter path,
and always capture both streams.

**Gate the expensive half, not the cheap half.** Verification must run after parsing and
before training. Gating the parse means a failed check leaves the store stale, and tomorrow's
run verifies the same stale store and fails identically -- the pipeline can never recover on
its own.

**A pipeline step must not raise into the scheduler.** Record the failure, stop the steps
that depend on it, exit non-zero. A traceback in a cron log nobody reads is not a report.

**Keep the automated retrain cadence equal to the backtested one.** Refitting nightly when
the backtest scored a fortnightly cadence means the measured result no longer describes the
running system, and nobody would notice.

**A join that reports full coverage can still be wrong.** Taking a player's team from the
posted lineup covered 84.5% of batter-games, and the other 15.5% silently fell through to
the opposing team — so `team_abbr` was non-null everywhere and 89% of batters appeared on
more than one team. Coverage is not correctness. Check a derived identity against something
it should be nearly constant within.

**Derive from the event, not from a roster.** A batter in the top of an inning is on the
away side by the rules of the game. There is no join to miss and no lookup to be absent
from, which is why pinch hitters break the roster route and not this one.

**Cache on the data version, never on a clock.** A time-to-live is stale immediately after
a rebuild and cold for no reason during an afternoon of reading. The newest mtime under the
data directories is exactly right in both directions.

**Resolve watched paths from settings, not by joining names onto a root.** Joining `"gold"`
onto the project root produced a path that does not exist, `data_version` returned 0.0 for
everything, and the cache would never have invalidated — silently, while appearing to work.

**A dashboard that grows a tab per phase is a build log.** Eight tabs each made sense when
added and together answered nothing. Group by the question a reader arrives with, and give
the default view the one they arrive with most often.

**Report the power before the result.** A backtest that says "the forecast adds nothing"
is worthless without the companion number saying what it could have detected. Here the
achievable error reduction is 0.038 home runs and the smallest resolvable difference is
0.092, so the null was guaranteed before the run started. Without that, a reader concludes
the weather does not matter.

**Mean absolute error is a weak instrument for a small signal.** The achievable reduction
goes as the square of signal over spread, so an adjustment worth 0.36 home runs against a
1.70 spread buys only 0.04 of error. A tail-versus-tail comparison of the same effect
reaches z above three. Choose the design to match the effect size, or a real finding
disappears into a null.

**Pair every comparison.** The same games are predicted by every method and game noise is
common to all of them, so differencing within a game removes almost all of it. An unpaired
comparison of two means buries a real effect under variance that cancels.

**An undefined test statistic must not fall through to the confident branch.** A NaN z
sailed past `< 1.5` and `< 2.5` and came out as "resolved" -- the strongest claim in the
vocabulary, on no evidence at all. Check for finiteness first.

**An anomaly detector must publish its own false-flag budget.** Across 1,358 games, 36 come
back beyond 2.5 sigma and about 27 of those are chance. Reporting the first number without
the second turns noise into findings, and the tail of a season fills up on its own whatever
the model does.

**Compute that budget from the residuals' observed spread, not the nominal one.** Batted
balls in a game share a park, an atmosphere and a pitcher, so the Poisson-binomial
understates the variance -- z runs at sd 1.07. Assuming 1.00 understates the false flags by
a third, in the direction that cries wolf.

**A collapsed variance inflates z on a single ball.** When the model is near-certain about
one ball, sum p(1-p) is tiny and one swing produces z above four. That is a real anomaly and
a different one from a strange night; carry the share of variance riding on the largest ball
so the two can be told apart.

**Measure the residual against the prediction, never against the counterfactual.** Using the
neutral-air baseline as the expectation folds the environmental effect into the residual,
and then invites explaining the residual with the environment -- the same quantity counted
twice.

**Score the counterfactual inside the fold that made the prediction.** Recomputing it later
means refitting, and a refit model is not the model whose prediction is being explained. It
costs almost nothing to score the validation rows a second time with the feature overridden.

**A pre-game flag at a retractable park cannot be unconditional.** The roof is shut on the
day, by people, for reasons no forecast contains. Mark the flag conditional and count how
many were voided -- 40 of 277 here -- rather than suppressing them or pretending they were
certain.

**pandas category codes are not stable across frames.** A model fitted with 34 parks and
then asked about one row re-derives the codes from that single value, so every park becomes
code 0 and the model answers about whichever park sorted first at training time. Nothing
raises. Pin the training dtype and reapply it at inference, or park effects are silently
scrambled on every prediction that is not a slice of the training frame.

**Feed each model the population it was fitted on.** A called-strike model fitted on taken
pitches is not valid on a pitch that would have been swung at. In a simulator the ordering
decides this: draw the pitch first and the models see the wrong population; decide the
swing first and draw from the matching pool and they see the right one. The wrong order
cost 8 percentage points of strikeout rate.

**Pooling parks attenuates a within-park effect badly.** The home run response to carry
looks like a ratio of 1.27 across all games and 3.70 inside Wrigley. Park identity carries
a far larger effect than the weather does, and high-carry games are not evenly spread
between parks, so an across-park marginal is close to meaningless as a validation target.
Compare each park to itself.

**Resample rather than fit, when the thing being measured is small.** A generative model of
exit velocity and launch angle would carry more error than the few percentage points the
environment is worth. Drawing a real batted ball has none, preserves the joint distribution
exactly, and gives the counterfactual -- same ball, different air -- for free.

**Key the resampling pool by the situation.** What a pitcher throws on 0-2 is not what he
throws on 3-0. If the swing rate is count-specific and the pitch draw is not, the joint
distribution is inconsistent and plate appearances end in the count instead of in play.

**A placebo that comes back slightly negative is a placebo that passed.** A feature
carrying nothing but noise does not score zero, it scores marginally worse, because the
model spends splits on it. Both the called-strike and contact weather rungs landed at
−0.00042 log loss. Expect the small negative; treat an exact zero as suspicious.

**Excluding the outcome a feature drives can erase the feature.** Carry decides whether a
deep fly ball clears the fence. Remove home runs from the grain and you have removed the
population carry acts on — and worse, the exclusion is conditioned on carry itself, so the
fly balls remaining in high-carry conditions are systematically weaker. The effect does
not shrink, it cancels.

**Raw group variation is not conditional group variation.** Park BABIP varies by 5.6
percentage points and Coors Field is the extreme, which looks like a strong park effect.
Conditional on exit velocity, launch angle and spray angle it is worth nothing: the parks
differ in which balls get hit there, not in how a given ball is converted.

**A pitch is in flight for four tenths of a second; a fly ball for four.** That ratio is
why environment moves xHR and does not move called strike or contact. Before fitting an
environmental rung, ask how long the air had to act.

**Do not keep a fix whose justification the experiment refuted.** Categorical shrinkage
was added to explain why park hurt the field-out model; it moved the number by 0.0007 and
explained nothing. Reverting it was cheaper than carrying a parameter with a story
attached that was not true.

**A closed roof does not stop the weather API.** Open-Meteo answers for the coordinates
whatever the roof is doing, so a domed game silently receives the outdoor wind. 19% of
the 2026 batted-ball sample was affected. MLB's own reported weather is the indoor
reading and is the fix. Any feature derived from outdoor weather has to be gated on roof
state.

**Pooled metrics on a rare, easily-separated outcome measure the easy majority.** 83% of
batted balls are obviously not home runs, and a model that says so scores an AUC of 0.993
without knowing anything interesting. Always report the contested subset beside the
pooled number, and define the subset from the BASELINE model so every rung is scored on
the same rows.

**Do not sweep a feature that another feature is computed from.** Carry index is computed
by flying a ball through the wind, so they correlate 0.854. Holding one fixed while
sweeping the other asks about a combination that never occurs, and the answer comes back
with the wrong sign. The fix is not a better sweep; it is not putting both in the model.

**A boosted model under monotonic constraints underpredicts where its data is thin.**
Here that is the middle of the probability range, which holds 4% of the sample and all of
the interesting cases, and the raw model was low by a factor of two there. It costs
nothing in ranking and everything in level, so it is invisible in AUC.

**Isotonic calibration is non-decreasing, not order-preserving.** It never inverts a
pair, but a flat block ties scores that were distinct and clamping at the fitted range
ties the tails, so AUC can fall. On this data it rose, because the miscalibration was
large enough that fixing the level also sharpened the ordering. Measure it; do not assume
either direction.

**Observed weather is not leakage for a batted-ball model.** xHR is scored on a ball that
has already been struck, so the air it flew through is contemporaneous. The same columns
WOULD be leakage in a pre-game simulation, which is what `fc_` is for — and the two
sources differ by 2.09°F on average, which is the size of the mistake available.

<!-- Append discoveries here as you hit them: API schema surprises, dtype issues,
     parks that behave strangely, anything that would confuse a fresh session -->

**Humid air is lighter, not heavier.** Water vapour has a lower molar mass than the nitrogen
it displaces, so humidity *helps* carry. The common intuition is backwards. A model that
finds the intuitive sign is picking up temperature or ball moisture, not air density.
`tests/test_physics.py::test_humid_air_is_less_dense_than_dry_air` pins this.

**Thin air cuts lift as well as drag.** Both scale with density. The net effect on carry is
positive but much smaller than the drag term alone suggests. A large altitude effect usually
means a dropped Magnus term.

**Station pressure, not altimeter setting.** Weather feeds commonly report sea-level-adjusted
pressure. Using it at a high-elevation park overstates density by several percent and erases
the elevation effect entirely.

**Wind direction is the direction it blows FROM.** Inverting it flips the sign of the single
most important environmental feature in the project, and nothing downstream would catch it.
The argument is named `wind_from_bearing_deg` for that reason.

**Spray angle must be handedness-signed.** Unsigned, left-handed and right-handed pull
average to roughly zero and the crosswind signal disappears.

**Elevation is nearly collinear with one park.** Any elevation coefficient is a park
coefficient in disguise unless park identity is already in the model. That park also runs a
humidor, whose effect points the other way, so its data is hard to use for either question.

**Savant's expected stats are environment-blind.** xBA, xSLG and xwOBA know exit velocity and
launch angle, not the air the ball flew through. That is exactly why actual-minus-expected is
a usable environmental residual rather than a circular one.

**Pitch movement versus air density is the best validation target available.** Both ends of a
60-foot flight are measured and the distance is fixed. If the physics engine cannot reproduce
break changes at altitude, it will not reproduce carry.

**ABS top and bottom boundaries scale with batter height** (53.5% and 27%). A roster height
error is therefore a zone error, and it only shows up in the top and bottom edge bins.

**MLB publishes park orientation.** I had assumed bearings would need hand-measuring from
aerial imagery. They are in the venues endpoint as `location.azimuthAngle`, for all 30
parks — but only if you pass `hydrate=location,fieldInfo,timezone`. Without it the endpoint
returns names and ids and looks useless.

**Venue elevation is in feet.** Coors Field reads 5190. Converting at the boundary is the
difference between 1582 m and an air density that manufactures a carry effect.

**A 0.0 bearing is real, not missing.** Chase Field, Progressive Field and Petco Park all
genuinely point due north, and zero is also the natural empty value for a float. Anything
touching that column has to preserve the distinction.

**A power alley can be deeper than center field.** Six parks are like that. Oracle Park's
right-center Triples Alley is 415 ft against a 391 ft center field. I nearly added a
validation rule that would have rejected all six as errors.

**The venues endpoint returns more than the 30 current parks** — spring training and
historical venues too, 62 rows in total. Filter through `/api/v1/teams`, or park factors
end up with denominators for parks that host no games.

**Independent sources disagree on two parks.** Target Field and Tropicana Field. That is
why `disputed` exists as a separate concept from `todo_verify`: one means the value is
missing, the other means it is present and contested.

**The GUMBO count is the count AFTER the pitch.** A model of a swing decision or a
called strike needs the count the batter was looking at. Derived in `parse/gumbo.py`;
the first pitch of every plate appearance must read 0-0.

**The published pitch call is the post-challenge call.** On an overturned pitch the feed
shows the corrected call, not what the umpire said. Umpire accuracy computed from it
measures the challenge system, not the umpire. `parse/silver.py` recovers the original.

**ABS challenges are `reviewDetails` with `reviewType: "MJ"`**, attached to the pitch
event. `gameData.absChallenges` gives only end-of-game totals. Replay reviews are a
separate allotment in `gameData.review` and must not be mixed in.

**A challenge can be recorded in two places.** On the pitch event when play
continued, or on the PLAY when the challenge resolved the plate appearance -- a
challenged called third strike or ball four. Walking only `playEvents` silently drops
about a third of all challenges, and it reconciles perfectly on games where every
challenge happened mid-count. Only the season-wide check caught it.

**Only failed challenges consume the allotment.** Successful ones are retained, so
remaining is `allotment - failures`, not `allotment - attempts`. One catcher challenged
four times in a single game in the fixture.

**Extra innings give a club that has run out another challenge, each inning.** See the
2026 section above. It came out of the season data, not the rules this project started
from, and was got wrong once: a part-season fitted "a third challenge for both", and the
complete season broke it. The invariant that exposes both -- nobody challenges with an
empty allotment -- is a check in `envbot parse verify`. A rule inferred from a partial
season is a hypothesis about the rest of it.

**Roof state is not a field.** A closed retractable roof reports
`weather.condition == "Roof Closed"` with `wind == "0 mph, None"`. A fixed dome reports
`"Dome"`. There is no direct roof-state field anywhere in the feed.

**MLB's wind direction is already park-relative** -- "Out To CF", "In From LF" -- not a
compass bearing. That needs no stadium join, but it cannot be mixed with Open-Meteo's
compass directions without conversion. Watch the "in from" pair: wind OUT OF left field
travels toward the right-field side, and swapping those two entries leaves every
magnitude correct while inverting every crosswind sign.

**Wind direction vocabulary** is eight directions plus `None`, `Varies` and `Calm`. The
last three are real readings with a speed and no usable vector.

**A season is not played at thirty parks.** 2026 used 34 venues: Mexico City, Las Vegas,
the Field of Dreams and the Little League Classic. Those venues have no published
bearing or elevation, so they carry nulls and are excluded from wind and solar splits.

**pandas `where(notna, None)` does not null out NaN** on a float column -- the dtype
stays float64 and the None coerces straight back. It then fails JSON serialisation with
a 500. Numeric columns need explicit sanitising on the way out.

**Savant and GUMBO number pitches differently, and it is not a constant offset.** Savant
emits a row for every call that was *awarded* rather than thrown — four per intentional
walk, one per pitch-clock violation — and counts them in `pitch_number`. GUMBO emits none
of them. From the first awarded call in a plate appearance the two numberings are out of
step, so a naive join attaches the wrong pitch's expected stats to everything after it.
On one sampled day that silently mis-joined 7 pitches and missed 2. Dropping the awarded
rows and renumbering joins 4,468 of 4,468 with none wrong. `parse/statcast.py` does this.

**Expected wOBA is a plate-appearance value, not a batted-ball one.** Savant populates it
on strikeouts and walks as well as on contact, so a "mean xwOBA over batted balls" that
filters on the column being non-null quietly averages in outcomes where no ball was hit.
Define the batted-ball set by one column -- launch speed -- and take every mean over that.

**A condition dimension appears in several split policies, each with its own baseline.**
Temperature is split for batting rates, for counting stats and for park factors. Picking
whichever policy came last attaches a league baseline to a batter-level split, which is
precisely the confounding the baselines exist to remove. The stat family being computed
selects the policy.

**The baseline group and the cell key have to match.** A baseline of "this batter at this
park" is only defined for a cell that is also park-specific; grouping the cell by batter
and season while grouping the baseline by batter, park and season does not merge.

**Total spin is the wrong regressor for lift.** A slider's spin is largely gyroscopic and
gyro spin produces no Magnus force, so measured lift per unit spin factor runs 0.28 for a
slider against 1.01 for a splitter. Fit lift against the TRANSVERSE spin factor, or against
pitch types that are nearly all transverse, or the curve comes out non-monotonic and the
dip is pitch mix rather than aerodynamics.

**The drag coefficient can only be measured where pitches live, 68 to 98 mph.** A batted
ball spends 77% of its flight outside that. Do not report an absolute batted-ball distance
from this engine; it is long by 15 to 20 feet. Report the index, which is a ratio and
moves by a point across the whole range of plausible assumptions about the unmeasured part.

**Runge-Kutta 4 needs a far coarser step than instinct suggests here.** Shrinking the
carry timestep from 10 ms to 1 ms changes the landing distance by half a thousandth of a
foot and costs ten times as much. The original 2 ms step made a full-season rebuild
unworkably slow for no accuracy at all.

**Most "night" games start in daylight.** 46% of plate appearances in scheduled night
games have the sun above the horizon. Any split on the day/night flag is measuring the
schedule, not the light. Use `sun_altitude_deg`, which is computed per event.

**Solar altitude has to be computed per event, not per game.** Over three hours it can
fall seventy degrees. Caching by park-minute makes that cheap: the sun moves a quarter
degree a minute, so anything finer is noise.

**The shadow-length ratio runs to infinity at the horizon.** 1/tan(altitude) is unbounded
as the sun touches zero, and an uncapped value poisons any model that takes a mean. It is
capped, and null below the horizon where everything is in shadow anyway.

**Open-Meteo's `surface_pressure` is station pressure; `pressure_msl` is sea-level.** The
substitution is the single easiest way to erase the elevation effect, and the result looks
entirely plausible. A verify check ranks air density by park and fails if Coors is not the
thinnest.

**Compass bearings cannot be averaged as numbers.** The mean of 350° and 10° is 180°,
pointing exactly backwards. The game-window wind average takes the vector mean.

**The Open-Meteo archive ends today, not at the end of the season.** Asking for a range
past it returns a 400 for the *whole request*, losing the months that were available along
with the days that were not. The adapter clamps the end date.

**Open-Meteo answers a bad request with a 400 and a readable reason.** Retrying it four
times burns the rate limit before failing with the same message, so 4xx is not retried.

**Sign agreement on wind looks terrible until you filter by strength.** Across all games
it is 57%, which sounds broken. 543 of those games have an MLB out-or-in component
averaging 0.03 mph, where the sign is pure noise. Above 2 mph agreement is 86%, above
10 mph it is 92%. Always condition the comparison on the quantity being meaningful.

**Spray angle has to be stored twice.** `spray_angle_deg` is signed toward the
right-field side and pairs with wind, since a crosswind pushes one way regardless of who
is batting. `spray_angle_pull_deg` is signed toward the batter's pull side and pairs with
batter tendency. Use one where the other belongs and the signal averages to zero. The
hit-coordinate origin was validated against the data rather than assumed: with it, the
outfielder who handled the ball sits at -29 degrees for left, 0 for centre and +30 for
right, and deep balls straddle the plus-or-minus 45 degree foul lines.

**The two sources' release speeds differ slightly on a handful of pitches.** Five of
660,007 across the season, topping out at 0.6 mph, with the same call, spin rate and pitch
type. That is two pipelines rounding the same measurement, not a bad join, and a speed
tolerance tighter than that fails on noise.

**Savant prepends a byte-order mark.** Read with `utf-8-sig` or the first column arrives
named `\ufeff"pitch_type"`, which matches nothing in the schema — so `pitch_type` lands
all-null *and* is reported as a brand-new column, both of which are warnings rather than
errors. A test caught it; the live parse had been wrong the whole time.

**Savant's at_bat_number is 1-based, GUMBO's at_bat_index is 0-based.**

**Statcast dtypes drift across days, not just seasons.** `zone` is int64 on a day where
every pitch was tracked and float64 on a day where one was not, because pandas widens an
integer column the moment a null appears. Concatenate two days and the dtype depends on
which came first. Every column is pinned to a pandas nullable dtype in
`parse/statcast_schema.py`.

**`uv` on this machine is slow on cold downloads.** pyarrow is a 34 MB wheel and took several
minutes. Once cached, `uv sync` is fast. `timeout` is not installed on macOS by default.
