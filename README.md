# Aether-Ball

**Every pitch of every MLB season since 2015, the conditions it was thrown in, and an
honest answer to the question every fan argues about: which players do the conditions
actually change?**

Aether-Ball holds **8,127,029 pitches from 27,622 games**, 2015 through 2026. Every pitch
is joined to the weather, the air density, the altitude, the wind, the position of the
sun and the game situation it happened in.

- **Pick any hitter or pitcher** and see how they fare in the cold, in thin air, with
  the wind blowing out, under the lights, against left-handers or in extra innings.
  Each split is measured against the player's own baseline, not the league's.
- **Put two hitters side by side** against the same pitchers.
- **Let the system search every player under every condition** and tell you which
  differences are real and which are just noise.

It runs entirely on one laptop, built from three free public sources: the MLB Stats
API, Baseball Savant and Open-Meteo.

**See it live: [jimmyghoyal-spec.github.io/aether-ball](https://jimmyghoyal-spec.github.io/aether-ball/)**,
a published snapshot of the dashboard.

## What you can do with it

**Put any player under any condition.** The catalog tracks 121 statistics and 46
conditions, for batters, pitchers or whole teams. The conditions include temperature,
air density, park elevation, wind out to center and across the field, sun altitude, day
or night, and roof open or closed. They also include home or away, the handedness
matchup, the inning, times through the order, the score margin and the month. Every
split is measured against the player's own overall line, so "Judge in the cold" is
compared with Judge, not with the league. A great hitter's talent never passes for a
weather effect.

**Compare two hitters on equal terms.** Two batters in different divisions face
different pitchers in different parks, so comparing their season lines partly compares
their schedules. Aether-Ball can restrict both hitters to the pitchers, or the teams,
they have both faced. It then breaks the matchup down by pitch type, zone, count,
pitcher or opponent, with each player's rolling form alongside.

**See how a player handles every pitch and every location.** Each player is broken down
by pitch type and by where the pitch crossed the plate, against the league on the same
pitch. Locations are banded heart, shadow, chase and waste. The bands are scaled to each
batter's own strike zone, so tall and short hitters are each judged by their own zone.
Two examples from 2026:

- Manny Machado's expected wOBA against four-seam fastballs was **.394**, against **.337**
  for the league on the same pitch. Against cutters it was **.416**, against .348.
- Tarik Skubal's four-seamer held hitters to an expected wOBA of **.276**, against the
  league's .337.

**Find the players who genuinely differ.** This is the part most stat sites can't do.

## The outliers it found

Splits are where baseball statistics go to lie. "Hits .400 in day games" is the
classic. Test enough players under enough conditions and thousands of splits look
remarkable by pure chance.

Aether-Ball's screen tested **408,390 player-condition comparisons**:

- every batter from 2015 to 2026, with at least 40 plate appearances in each split;
- under 18 conditions;
- in five rate statistics: batting average, on-base, slugging, strikeout rate and walk
  rate.

The usual test of significance, p < 0.05, would have flagged **12,020** of them.
Aether-Ball corrects for testing all 408,390 at once, using a false-discovery-rate
correction.
**Ten survive.** The expected number of flukes among those ten is about half of one.

| Player | Condition | Statistic | Under it | Overall | PA |
|---|---|---|---|---|---|
| José Ramírez | Extra innings | Walk rate | 29.6% | 10.1% | 115 |
| Andrés Giménez | Extra innings | Walk rate | 22.6% | 5.0% | 53 |
| Mike Trout | Extra innings | Walk rate | 38.8% | 16.0% | 80 |
| Paul Goldschmidt | Parks 300-800 m up | Walk rate | 16.5% | 12.0% | 1,592 |
| Aaron Judge | Extra innings | Walk rate | 39.0% | 16.3% | 77 |
| Jorge Polanco | Batting right vs left-handers | Walk rate | 4.6% | 8.6% | 1,360 |
| David Peralta | Extra innings | Walk rate | 22.4% | 7.5% | 85 |
| Eugenio Suárez | Against left-handers | Walk rate | 13.2% | 9.7% | 1,752 |
| Nolan Arenado | Air density under 1.10 kg/m³ | Slugging | .633 | .513 | 1,975 |
| Christian Walker | Parks above 800 m | Strikeout rate | 9.2% | 23.3% | 217 |

"Overall" is the player's own figure across every season in the store. Every one of
the ten has a real baseball story behind it, and the system found each one without
being told where to look.

**It found Coors Field from the air.** The screen was given air density, not ballpark
names, and it went straight to Denver.

- **Nolan Arenado** slugged .633 in the thinnest air in the majors, against .513
  overall. 96% of those plate appearances came at Coors Field, his home park from 2015
  to 2020. Some of that is home cooking, but no other park has thinner air.
- **Christian Walker** never played there as anything but a visitor. Above 800 m he
  struck out **9.2%** of the time, against 23.3% overall: less than half as often. Every
  one of those plate appearances was at Coors Field. That fits the physics this project
  models: a pitch's break comes from the air, and thin air gives the same spin less to
  push against. The split alone can't prove the cause, but it points straight at it.

**It found managers walking the star on purpose.** Five of the ten are extra-inning
walk rates. Since 2020, every extra inning starts with a runner on second, and putting
the next dangerous hitter on first sets up a force at every base. The data shows how
completely managers adopted that strategy:

- Before 2020, intentional walks were already six times as common in extra innings as
  in regulation.
- Since the rule, they are **27 times** as common: 6.0% of extra-inning plate
  appearances, against 0.2% in regulation.
- **26 of José Ramírez's 34** extra-inning walks were intentional. So were 20 of Aaron
  Judge's 30 and 16 of Mike Trout's 31.

Nobody asked the system about strategy. It found a managerial habit by reading the walk
column.

**It found a hitter at home.** Paul Goldschmidt walked 16.5% of the time at parks
between 300 and 800 m, against 12.0% overall. 1,377 of those plate appearances were
home games at Chase Field in Phoenix, from 2015 to 2018. The condition was altitude,
and the screen reports the finding as what it is: a park split.

**It found the platoon edge, both ways.** Eugenio Suárez walks 13.2% of the time
against left-handers, against 9.7% overall, over 1,752 plate appearances. Jorge Polanco
goes the other way: batting right-handed against lefties, he walks 4.6% of the time,
against 8.6% overall, over 1,360.

Just below the cut sit the names you would expect: Trevor Story's slugging in thin air
(.602 against .482) and Vladimir Guerrero Jr.'s extra-inning walks. The dashboard shows
both lists, the ten that survive and the largest uncorrected differences, each labelled
for what it is.

## The conditions are measured, not guessed

- **Air density** comes from station pressure, temperature and humidity. It does not
  use the sea-level pressure most weather feeds report, which would erase Denver's
  altitude while looking perfectly plausible. The verification step fails if Coors
  Field does not come out as the thinnest air in the league.
- **A physics engine** flies a reference fly ball through each game's air, with drag
  and spin lift. The distance it carries becomes a carry index for that game.
- **Wind is resolved against each park's own orientation**, using the home-plate-to-
  center-field bearing MLB publishes for every park. Each game's wind is split into
  "out to center" and "across", so a breeze is measured by what it does to a fly ball.
- **The sun's position is computed for every plate appearance.** Most "night" games
  start in daylight, so the day/night flag on its own measures the schedule, not the
  light.
- **Forecast and observed weather are kept apart.** Forecasts are used for anything
  predicted before a game, and observations for what actually happened. Closed-roof
  games get the indoor reading, never the outdoor wind.

**The proof that the air matters:**

- **Before games were played,** working from the forecast alone, the system flagged
  4,339 of 18,982 games (2018-2026) as unusually good or bad for carrying the ball.
- **The flags held up.** "Carries" games produced 0.31 more home runs than their park's
  average, and "holds up" games 0.32 fewer. That is a 0.64 home-run swing per game, at
  z 11.5.
- **On individual batted balls,** adding carry improves an out-of-sample home run
  model. The gain lands 7 to 1 in unusual air, exactly where physics says it should.
- **Where the air shouldn't matter, it doesn't.** A pitch is in flight for 0.4 seconds,
  so weather adds nothing to the called-strike and contact models. That is the result
  physics predicts, and it shows the pipeline isn't manufacturing effects.

## Built so the findings hold up

- **Two pitch sources, reconciled.** MLB's game feed and Baseball Savant are joined
  pitch by pitch and checked with 53 checks per season. All 53 pass on every one of the
  twelve seasons, and the two sources agree on the call for every joined pitch.
- **No peeking at the future.** Every model trains only on games before the ones it
  predicts. Every feature takes an `as_of` date and reads only data from before it, and
  a dedicated test suite enforces this.
- **Corrected screening.** Every outlier list publishes how many flukes to expect
  beside how many it found.
- **Nothing invented.** A value without a source stays empty and is declared as a gap.
  It is never filled with a plausible guess.
- **Raw data kept as fetched.** Every API response is archived unchanged, so the whole
  store can be rebuilt from scratch.
- **1,359 automated tests.** The physics engine is pure and strictly type-checked.

## The dashboard

A local, read-only website (`make dashboard`, then http://127.0.0.1:8787), or the
**Aether-Ball** Mac app (`envbot app install`).

The [live site](https://jimmyghoyal-spec.github.io/aether-ball/) is a static copy of it,
published with `envbot site build`. GitHub Pages serves files rather than running
queries, so the copy holds every overview, every statistic under every condition, a
pitch profile for every regular of 2026, and every pairing of the season's busiest
hitters. Free-text search and any other query run against the full store locally, and
the site says so where it applies.

Its views include:

- **Look up stats:** search any team, season or player, with min/max filters on any
  tracked statistic.
- **Under conditions:** any statistic under any condition, each player against their
  own baseline, plus the corrected outlier screen.
- **Compare players:** two hitters over shared pitchers or opponents, and their form
  over time.
- **Pitch type & location:** a hitter or pitcher by pitch type, by zone, and by pitch
  type and zone together, as a grid or as rings out from the heart of the plate.
- **What to look at:** games flagged before they were played, and games that surprised
  the model.
- **Can I trust it?:** every model's validation, calibration and backtest.
- **Reference:** every park, and every statistic and condition tracked.

## Running it

```
make install                                        # uv sync; Python 3.12
make check                                          # ruff, mypy (strict on physics/), pytest
envbot ingest backfill --first 2015 --last 2026     # every source, every season
envbot parse all && envbot parse verify             # raw -> bronze -> silver, then reconcile
envbot features build                               # the feature store
envbot profile build                                # pitch-type and location profiles
envbot model train all                              # the component models
make dashboard                                      # http://127.0.0.1:8787

envbot profile show Machado                         # a hitter by pitch type and location
envbot profile show Skubal --role pitcher           # a pitcher, the same way
```

A fresh clone has no data, because `data/` is not committed. The test suite runs on
committed fixtures.

On a 16 GB Apple-silicon laptop, the full build took:

- **Backfill:** about an hour per season, at the providers' rate limits.
- **Rebuild:** parsing 21 minutes, the feature store 39 CPU-minutes, profiles 7
  minutes, the component models about 2 hours.
- **Disk and memory:** a 4.9 GB raw archive, and about 6 GB of peak memory.

## Layout

```
src/mlb_env_bot/
  physics/    L0  air density, ball flight, wind, sun: pure, mypy --strict
  models/     L1  calibrated component models: home run, called strike, contact, field out
  sim/        L2  Monte Carlo game simulator composing L1
  anomaly/    L3  pre-game condition flags, post-game residuals
  features/       the statistic catalog, player splits, the outlier screen, pitch profiles
  dashboard/      the local website
  ingest/ parse/ storage.py   the pipeline: raw, bronze, silver, gold
  backtest/ betting/ sealed/ automation/ narrative/ cli.py
reference/        the stadium table: hand-curated, committed, with sources
docs/             how it works, the statistic catalog, features in depth, history
```

## Where to look

- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): what the system can and can't do, in
  plain language. Start here.
- [docs/STATISTICS.md](docs/STATISTICS.md): every tracked statistic and condition.
- [docs/PITCH_PROFILE.md](docs/PITCH_PROFILE.md): pitch type and location in depth.
- [docs/PHASE20_DIRECTIONAL_CARRY.md](docs/PHASE20_DIRECTIONAL_CARRY.md): how wind meets
  each batted ball's direction.
- [CLAUDE.md](CLAUDE.md): the design rules, and every data-source quirk found along the
  way.
- [reference/README.md](reference/README.md): where every stadium value came from.
