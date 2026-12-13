# Project history, Phase 0 to the betting audit

Moved out of CLAUDE.md on 2026-12-10 so that file holds what is true now. Nothing here
was edited on the way out.

**Every figure in this file was measured on the 2026 season alone, and only the part of
it archived by mid-September (2,245 of 2,430 games).** The store has since been rebuilt
over every season from 2015. Where a number below conflicts with CLAUDE.md or the
README, the later document is the current measurement and this one is the record of
how the project got there.

Three documents this history mentions no longer exist and are in git history only:
`reports/ACTUAL_MODEL_EDGE_REPORT.md` and `scratch/audit_report_lookahead_overfit_odds.md`
(retracted, their "market" was a copy of the model), and `docs/NOVEL_STATS_PREREG.md` /
`docs/TODO_NOVEL_STATS.md` (a plan for eight statistics whose code was never wired into
anything and was removed).

## Status as it stood

<!-- Update this at the end of every phase -->

- [x] Phase 0 — scaffold
- [x] Phase 1 — stadium reference table
- [x] Phase 2 — MLB Stats API ingest
- [x] Phase 3 — Statcast ingest
- [x] Phase 4 — weather ingest
- [x] Phase 5 — solar geometry
- [x] Phase 6 — physics engine
- [x] Phase 7 — feature store
- [x] Phase 8 — xHR model
- [x] Phase 9 — remaining component models
- [x] Phase 10 — game simulator
- [x] Phase 11 — anomaly detection
- [x] Phase 12 — backtest harness
- [x] Phase 13 — API + dashboard *(dashboard shell built early, in Phase 0, at my request —
      it renders live as each phase lands data. Phase 13 was the API hardening and the
      simplification down to four views.)*
- [x] Phase 14 — automation
- [x] Phase 15 — narrative layer

### State as of 2026-12-10 (read this before trusting any number below)

Audited after three months idle. What is true now, where the phase notes say otherwise:

- **Git.** Phases 8-22 and the betting layer were never committed; the last commit was
  Phase 7. They are now on branch `snapshot/2026-12-10`. **There is no remote** — the
  repository exists on this one machine.
- **Data stops mid-September.** The 2026 archive holds 2,245 of 2,430 regular-season
  games and no postseason; every figure in this file describes that partial season.
  The sealed slate of 16 Sep cannot be scored until those games are parsed.
- **Phase 17 stalled at one season of five.** 2021 is fully archived (feeds, Statcast,
  both weather endpoints). 2022-2025 hold only a schedule file. Nothing has been fetched
  since 17 Sep, and the resume script it named, `/tmp/backfill.py`, is gone. Resume with
  the committed CLI: `envbot ingest games|statcast|weather --season <year>`.
- **The betting layer was replaced by an odds analyser** (branch `rebuild/odds-analyzer`).
  Tickets, ledger, Kelly staking, the F5/totals/props engines, the hand-weighted ensemble,
  `game_outcome`, `f5_outcome`, the tendency parquet and 46 speculative feature modules
  are deleted. What remains: `models/win.py` (logistic, six leak-tested inputs, fortnightly
  walk-forward), `betting/odds.py` (fair prices, market comparison), `envbot odds`.
- **The system does not beat the market.** Pre-registered in `docs/MARKET_TEST_2021.md`
  and run against 2,420 real 2021 closing lines: carry flags went 96 won against 95.0
  priced (z +0.14, -3.5%); the win model lost to the closing moneyline by 0.015 log loss
  at z -3.9; betting its disagreements returned -3.8%. The earlier belief that it beat
  the books came from markets the code built itself.
- **Retracted:** `reports/ACTUAL_MODEL_EDGE_REPORT.md` and
  `scratch/audit_report_lookahead_overfit_odds.md`. Their "market" was a copy of the
  model. Reasons are at the top of each.
- **The scheduled job is gone.** `com.mlb-env-bot.ticket` (the betting job, installed
  despite the rule below) pointed at the project's old path and had failed twice a day
  since 19 Oct. It was removed. `envbot run daily` has never been scheduled.
- **Dashboard.** Opens on Odds. Two panels of hard-coded figures that nothing computed
  ("57.1% OOS ACC", "Kelly Optimum +11.8% Edge") were removed under rule 1.
- **Checks.** 1,340 tests pass. mypy is clean on all of `src/`. Ruff reports 25, all
  complexity and argument warnings in `sim/engine.py`, `features/novel_stats.py`,
  `betting/live_odds.py` and the harness; `make check` therefore still fails on lint.
- **Rule 3.** The game-level features that bypassed it are deleted. The win model reads
  only the Phase 7 rolling priors and `features/team_form.py`, which is registered and in
  the leakage suite.
- **Code carries no `#` comments.** They were stripped on request; docstrings remain
  because typer builds `--help` from them, and `noqa` / `type:` directives remain.

### Pitch type and location profiles

How a batter or pitcher fares by what was thrown and where it crossed, built on the
Statcast pitch grain that Phase 3 already landed. `docs/PITCH_PROFILE.md` carries the
detail; the parts worth knowing here are the three that were nearly wrong.

**Location is measured against the batter's own zone, not in absolute inches.** Savant
publishes attack zones against a nominal zone; applied to a real batter that mis-bands the
tails of the height distribution, which is exactly where an approach difference shows up.
Heart, shadow, chase and waste are fractions of each batter's own `sz_top`/`sz_bot`, and
the constants are OURS and stated rather than implied — the CSV does not publish Savant's
cuts, and a number that cannot be checked is not presented as sourced.

The banding is **Chebyshev, not Euclidean**, because the strike zone is a rectangle. A
radial measure ranks a pitch a foot off the plate at belt height as nearer the middle than
one that clipped the top, which is backwards.

**It validates against a boundary computed a different way.** `in_abs_zone` comes from the
ABS rulebook zone in `parse/silver.py` and knows nothing about these bands:

```
heart   100.0% inside the ABS zone
shadow   50.4%
chase     0.0%
waste     0.0%
```

Shadow at half and half is the strongest available confirmation that the band straddles
the edge rather than sitting on one side of it. It is reconciliation 47.

**Expected wOBA is a plate-appearance value and reading it as a contact value is a trap.**
CLAUDE.md has warned since Phase 3 that Savant populates it on strikeouts and walks;
54,032 of the 168,138 populated pitches here were never hit. Out of the zone the two
readings diverge hard, and the PA-level one is dominated by walks:

```
band      n    xwOBA(PA)   xwOBA(contact)
heart    441      0.565         0.629
shadow   868      0.385         0.448
chase    692      0.403         0.448
waste    418      0.445            --
```

A reader seeing .445 on waste pitches would conclude the batter handles them. He does not
— the contact reading out there is suppressed for too few batted balls, and the .445 is
ball four. Both columns ship, labelled.

**Which side is "inside" was settled from hit-by-pitch, not from reasoning.** A ball that
hits the batter is on the batter's own side of the plate, which makes it the unambiguous
marker: left-handers are hit at `plate_x` +1.97 ft, right-handers at −1.90. So positive
`plate_x` is inside to a left-hander. Confirmed independently by where pitchers work — the
mean sits on the opposite side from where each batter stands, which is the outer half.
Getting this backwards would mirror every left-hander's ring chart while leaving every
number in it correct, so both facts are pinned by tests.

**76 of 659 batters bat both ways**, so the player's own hand is not constant. It is
constant *within* a hand split — a switch hitter bats left against a right-hander — so the
mode within the group is exact everywhere except the pooled view, which says so rather than
picking one.

**Two implementations and a check they agree.** `metrics_for` is the per-slice
specification; `_prepare`/`_finalise` is the vectorised aggregation that builds the table
in 6 seconds rather than the ten-plus minutes the nested form took. They agree to 1e-9
across 25 players and 17 metrics — reconciliation 46, the same arrangement as
`features/rolling.py` against `features/build.py`.

**The league total run value is the sharpest validation available.** Run expectancy is
zero-sum across all pitches, so `RV/100` pooled over the season must come out at zero, and
nothing in the aggregation forces it to. It reads **+0.0037**.

**The 2026 plate-plane change was tested and is not visible in this data.** The reported
claim is that locations moved to mid-plate with ABS. Against the archived 2021 season,
`plate_z` ROSE for four-seamers and sinkers and fell for breaking balls — and a plane moved
toward the catcher can only push every pitch down, because gravity acts in one direction.
`|plate_x|` shrank for every pitch type where a deeper plane would grow it. What did change
is the zone itself, `sz_top` 3.386 to 3.215, which is the ABS definition replacing the
human-called estimate and is absorbed by measuring against the batter's own zone. A
`location_plane` flag is stored regardless so a future season that does move the plane can
be separated — recorded, not asserted.

**47 of 47 reconciliations pass. 1,246 tests.**

### What Phase 20 actually delivered

Two changes to how the environment reaches the model, both **measured** rather than fitted
to home runs, and a physics bug that had been invisible for four phases.

#### Only 71% of the forecast wind reaches the field

Open-Meteo answers for a grid cell at 10 m over open ground; a ball flies inside a bowl.
The pipeline had been treating those as the same wind. The sheltering factor is measured by
comparing two INDEPENDENT readings of the same quantity -- MLB's own park-relative wind,
taken at the stadium, against Open-Meteo's free stream. Neither knows anything about home
runs, so unlike a coefficient regressed on home run rate this is not circular.

```
League      0.708 of the forecast wind reaches the field
Range       0.528 (Coors, Angel Stadium) to 0.895 (Citizens Bank, Progressive)
Wrigley     0.815
```

**The per-park spread is real**: permuting park labels gives observed sd 0.154 against a
null of 0.069 ± 0.010, **z = +8.29**, zero of 400 permutations reaching it.

Fitting the two wind axes separately was tried and rejected — the axes correlate **−0.287**
across parks, and a genuinely sheltered park would shelter both. Petco's cross-axis slope
came out at 1.41, more wind inside than outside, which is not a physical value. The
negative correlation is noise, not structure.

Re-measured fortnightly from earlier games only, matching the Phase 14 cadence. The league
slope is stable across the season (0.729 → 0.707), which is what a physical property does.

#### The Magnus vector was wrong off-axis, and nothing had ever asked

The engine has been fully three-dimensional since Phase 6, but every caller used
`spray_angle_deg=0`. That hid a defect: the backspin vector was held fixed instead of
rotating with the azimuth, so `omega x v` stopped pointing up away from centre field.

```
azimuth    Magnus vertical component
   0 deg           +1.000     correct
  45 deg           +0.000     no lift at all
  90 deg           -1.000     lift became DOWNFORCE
```

Calm air has no preferred direction, so carry cannot depend on spray angle. It read 410.04
ft to centre and 289.33 ft to the line. **Nothing published is affected** — spray zero is
the one heading where the bug vanishes — but it would have corrupted every number in this
phase. Symmetry now holds to 1e-6, and it is reconciliation 48.

The fix bought a property the engine did not have: carry depends only on density and the
wind IN THE BALL'S FRAME, exact to 1e-6. Spray angle is not a separate dimension, which
collapses the flight cache and is itself a rotational-consistency check.

#### What direction is worth

A 10 mph crosswind is **+22 ft to a ball pulled toward right and −24 ft to one hit toward
left** — an 87-foot spread across the field that a single centre-field index calls zero.
An out-blowing wind reaches a ball down the line only in part, falling off as the cosine:
1.00 at centre, 0.80 at 40 degrees, 0.69 at 50.

**The control passes exactly.** Below 1 mph of park wind the directional and centre-field
indices differ by sd **0.079** index points — there is nothing for direction to act on —
rising monotonically to 3.36 above 10 mph. Over the season they differ by sd 2.0 points and
correlate 0.870, so about a quarter of the variance is new.

#### It improves the model, and the mechanism is suggestive but unresolved

Added ON TOP of the centre-field index, not in place of it, so the ladder stays nested and
the delta answers the conservative question.

```
*contact_park_directional     0.32484 contested log loss   0.9294 AUC
 contact_park_carry           0.32775                      0.9282

  directional over carry     log loss +0.00291   AUC +0.00121
  weather over directional   log loss -0.00036   AUC -0.00018
```

**+0.00291, about 38% of the size of the original carry-over-park gain**, and raw weather on
top is now negative — the placebo signature. Deployed.

**The concentration test does not resolve the mechanism, under either design.**

Two splits were pre-specified. On park wind speed at 6 mph: windy +0.005738
(z +1.67), calm +0.000434 (z +0.18), a 13.2:1 ratio. That design puts rows in
the treatment group the rung cannot help — 23% of "windy" balls have the two
indices within one index point, because a ball hit to centre carries the same
either way. So a second split was specified on the disagreement itself, on
principled grounds and with a predicted z near 2.6.

```
  disagree (>=2.0)   gain +0.003046   z +0.64   n 1,767
  agree    (< 2.0)   gain +0.002515   z +1.16   n 6,166
  ratio 1.2 : 1
```

**The prediction failed and the 13.2:1 was noise.** z fell rather than rose, and
the gain is nearly as large where the indices agree as where they disagree,
which the mechanism story cannot explain. Two pre-specified splits giving
13.2:1 and 1.2:1 at z of 1.67 and 0.64 are two draws from the same underexposed
comparison; reporting the flattering one would be selecting on the outcome. No
further re-cutting was attempted.

What IS established: the ladder gain is real and reproduced, and the calm-air
control is exact (sd 0.079 index points below 1 mph, where the mechanism demands
zero). What is NOT: that the gain concentrates where physics says it should.
8,008 contested rows cut two ways leaves under 2,000 in the treatment group.
**Phase 17's backfill is what would settle it**, not another test design.

#### The Magnus fix invalidated Phase 19's drag calibration

A reconciliation caught it: `engine_reproduces_distance` went from passing to
**+18.87 ft**. Phase 19 fitted `CD_LOW_SPEED_RISE` against 5,092 home runs, all
flown at their own spray angle, where the Magnus vector was wrong — so the
parameter was absorbing missing lift rather than measuring drag, and landed on
the textbook anchor by luck.

Refitting against the corrected engine gives **2.584**, implying Cd 0.737 at
40 mph and 1.14 at 10, where a sphere's subcritical value is about 0.50. The
selection check now drifts downward (2.577, 2.424, 1.890) where before it showed
none. Both say one drag parameter can no longer absorb the residual, and forcing
it to is the curve-fitting Phase 6 refused.

**The fit is withdrawn, the coefficient held on physical grounds at the value it
already had, and Phase 19's absolute-distance claim goes with it** — the engine
runs about 19 ft long, the same order Phase 6 reported.

**The index is untouched, measured not asserted.** Sweeping the parameter from
0.97 to 2.584 with both ends of the ratio on the same curve moves the index by
at most 0.31 points, usually 0.03. The failing check was replaced by two: one
bounding the distance bias, one asserting the index survives the drag
assumption.

**52 of 52 reconciliations pass. 1,284 tests.**

### What Phase 21 actually delivered

Two of the three items, and both came back as results rather than improvements.

#### Partial pooling for park effects is a null, and the reason is sample size

The worry was that 34 park levels invites overfitting on the thin ones. Empirical
Bayes says otherwise:

```
prior strength k = 901 batted balls
only 21% of the between-park variance is binomial noise -- 79% is real park spread

parks moved most by pooling
  field_of_dreams        50 balls   .0800 -> .0467
  las_vegas_ballpark    343         .0875 -> .0566
  estadio_harp_helu     114         .0789 -> .0487
  journey_bank_ballpark  56         .0179 -> .0433

the 30 parks with 2,000+ balls move by a median of 0.0011, 2.4% of the league rate,
and they hold 99.5% of all batted balls
```

**Park effects here are not small-sample.** Every real park has 3,400 to 4,100 batted
balls against a prior strength of 901, so the data dominates the prior four to one and
shrinkage has almost nothing to do. The four venues that move are novelty sites --
Field of Dreams, Las Vegas, Mexico City, the Little League Classic -- holding half a
percent of the data between them.

So pooling was not built. Phase 9 had already tried LightGBM's own categorical
shrinkage and reverted it for moving nothing; this says why, and the reason is the
data rather than the method.

#### Restoring home runs does not recover the carry effect, and Phase 9's explanation was wrong

`field_out` excludes home runs, and Phase 9 found carry worse than useless there
(-0.0013). It blamed the exclusion, on two mechanisms: the balls carry decides have
already left the sample, and the exclusion is conditioned on the outcome carry drives.

**Both are testable by changing the population, and they do not survive it.**
`models/field_out_all.py` is the same ladder with home runs put back in, scored as
not-an-out. It is a diagnostic and nothing consumes it -- the simulator checks the home
run model first and then asks about fielding, so it feeds `field_out` a population that
has already had home runs removed, and deploying the other version would be the exact
Phase 10 bug that cost eight points of strikeout rate.

```
field_out_all -- 114,736 rows, 63,057 contested
  park over contact                 log loss -0.00338
  alignment over park               log loss +0.00071
  carry over alignment              log loss -0.00062
```

Still negative. With 63,057 contested rows this has eight times the power of the xHR
comparison, so it is a well-powered null.

**The real reason is that fielding has no threshold.**

```
carry band      n        HR rate     field-out rate (non-HR)
<94         4,367         0.0323              0.6931
106+       15,566         0.0503              0.6940

HR rate moves 1.56x.  Field-out rate moves 1.001x.
```

Carry acts through a step function, and the fence is the only step function on a
baseball field: ten extra feet either clears it or does not, and near the wall that is
decisive. A fielder's catch probability is smooth in where the ball lands, and ten feet
on a four-hundred-foot flight is two and a half percent of the distance -- far too
little against exit velocity, launch angle and spray angle. The null is about the shape
of the outcome, not about the grain. It is now reconciliation 51.

#### A distribution over a game's home run total, and it is calibrated

`models/predictive.py`. The component models answer per batted ball; what
anyone wants is the spread of the total, and summing p gives only its mean.

**A normal interval is the wrong object here.** Fifty Bernoullis at p near
0.045 is strongly right-skewed, and mean minus two standard deviations reaches
-0.6, which is not a baseball score. The exact Poisson-binomial costs
microseconds, so it is computed rather than approximated.

**The Poisson-binomial is not enough either.** It assumes the balls are
independent given their probabilities, and they are not: every ball in a game
shares a park, an atmosphere, a starting pitcher and a lineup. Phase 11 already
measured the size of that -- residual z scores at sd 1.072 against a nominal
1.000 -- so the excess is modelled as a shared multiplicative factor on the
game's propensity and integrated out by quadrature. Not as a widening of the
interval: a widened normal puts the extra mass symmetrically, and the mechanism
puts it in the upper tail, where an unusually live night lives.

**Measured on 1,358 held-out games:**

```
  asked   interval holds   actually covers      gap   independent-only
   0.50          0.6974           0.7047   +0.0073             0.6915
   0.80          0.8876           0.8829   -0.0047             0.8660
   0.90          0.9495           0.9455   -0.0040             0.9367
```

**Coverage matches the mass held to within half a percentage point at every
level.** The comparison has to be against the mass the interval actually
holds, not the level requested: a whole-number interval on a count averaging
2.2 cannot land on 0.50, because the next count carries a large chunk, so
asking for half gets about 0.70. That overshoot is discreteness and is
expected. A gap between mass held and rate covered would be miscalibration,
and there is none.

The shared-game factor earns its place rather than being assumed -- it widens
the spread by 1.059x and moves coverage 1.3 to 1.7 points closer to truth at
every level. It is reconciliation 52.

```
envbot model coverage        do the intervals cover what they claim
envbot model forecast <pk>   the distribution for one game, not just the mean
```

### What Phase 22 actually delivered

An append-only, hash-chained log of predictions written before first pitch.

**What it defends against is me.** Every validation before this one is
walk-forward, which controls what the MODEL saw. None of them control what the
DEVELOPER saw. I chose the features, the rungs, the thresholds and the test
designs with the season already on disk. Phase 20 is the worked example: two
pre-specified concentration splits gave 13.2:1 and 1.2:1, and reporting the
first would have been a finding. A prediction sealed before the game cannot
have been shaped by the outcome, because the outcome did not exist.

**What it does not defend against is fraud.** This is a local file written by
the same person who reads it. The chain makes an edit detectable by anyone
holding an earlier head hash, and nothing more; somebody willing to rewrite the
whole file can. It defends against self-deception, which is the failure mode
that actually threatens this project. A third-party timestamping authority is
what the other one would need, and that is stated rather than glossed.

**The chain.** Each record carries the hash of the one before it, so altering
record N invalidates every record after it. Demonstrated on the live log:
editing one win probability was caught immediately at record 5, and restoring
the file reproduced the head hash exactly. A tamperer who recomputes the edited
record's own hash is caught by the NEXT record, which is the property a chain
buys over a per-record checksum. Appending to a broken chain is refused rather
than allowed to bury the break.

**What is sealed, and it is everything at once.** Win probability, the
simulator's 10-50-90 run quantiles, the forecast carry index, the pre-game
carry flag, and the provenance (git SHA, dirty flag, and whether the record is
therefore reproducible). Sealing only one of those would let a later reader
claim another was always the real product. There is no path through the module
that seals a subset.

The win probability is sealed together with
`win_probability_has_demonstrated_edge: false`, because it does not have one
and a permanent record should not let that be forgotten.

**A late seal is marked, not refused and not hidden.** Four of the first
fifteen were written after first pitch — West Coast games already underway —
and they are recorded with `sealed_before_first_pitch: false`, kept in the
chain, and excluded from the headline score. Refusing the write would have left
no trace that a prediction was attempted.

**The scorer cannot drop a record.** Every resolved record is scored, the
counts of sealed, resolved, unresolved and late must add up, and there is no
filter. A log whose scorer can exclude records is a cherry-pick with a hash
chain attached.

**First slate sealed: 15 games, chain intact, head
`357d8034...`.** It scores nothing yet, and says so:

```
15 sealed, none resolved yet. Nothing can be said until games are played.
  sealed 15   resolved 0   unresolved 11   late 4
```

That is the cost of the only validation hindsight cannot reach, and it is worth
paying. The chain is reconciliation 53.

### Predicting games that have not been played

`betting/upcoming.py` is the only module in the project that looks forward. It fetches the
schedule with probable starters, projects each club's lineup, pulls a live weather forecast,
flies the reference ball through it, and simulates.

**Forward is harder than the validation makes it look, in three specific ways.** The
validation was run with a deliberate look-ahead -- the lineups that actually batted -- to
measure the system's ceiling. A real slate has none of that:

- **The lineup is not posted.** A card goes up hours before first pitch. What stands in is a
  projection: the nine batters with the most plate appearances for that club over 21 days.
  It is wrong about rest days, platoon splits and September call-ups.
- **The starter is probable, not confirmed.** Where MLB has not published one, the field is
  null and the game says so rather than receiving a plausible substitute.
- **The weather is a live forecast.** The right source -- a game tomorrow has no observation
  -- but a forecast three days out is much weaker than one three hours out.

**A fourth endpoint was needed and it is not the one already wired up.**
`historical-forecast-api` serves the forecast *as it stood on a past date*, which is what a
backtest needs and is useless for tomorrow. `api.open-meteo.com/v1/forecast` is the only one
that answers about the future, it is the only one whose answer changes when you ask again,
and its response is therefore archived under the date it was FETCHED.

**The slate reproduces the home-field defect independently.** Across all 39 games of a
three-day slate the simulator's mean home win probability is 0.513 against a league rate of
0.589 -- the same 8-point shortfall measured on the 350 held-out games, on games that share
none of them. `envbot bet upcoming` prints that comparison under every slate, because it is the
check that says whether the numbers above it mean anything.

**Three bugs, each caught by a guard rather than by inspection:**

1. **The live forecast collided on its archive key.** Keyed by park and season like every
   other weather fetch, every date in a multi-day slate reused the first one fetched -- so
   day two silently read day one's hours. The 90-minute guard between first pitch and the
   nearest forecast hour turned that into 17 explicit skips instead of 17 games quietly
   played in the wrong weather.
2. **A loose roof match fed the league's one fixed dome an outdoor wind.** The check tested
   for `"dome"`; the stadium table says `fixed_dome`. That is exactly the Phase 8 bug --
   Open-Meteo answers for the sky above the building and the ball is indoors underneath it.
   The constants are the table's own vocabulary now, pinned against the `RoofType` literal.
3. **A forecast range ending on the last game date loses every late West Coast game on it.**
   First pitch is stored UTC, and 7pm Pacific is 02:00 the next day. The range runs one day
   past the slate.

**A retractable park is conditional, never unconditional.** The roof is shut on the day, by
people, for reasons no forecast contains -- the same rule Phase 11 established for pre-game
flags. Those games carry the caveat rather than a silent assumption either way.

**The CLI leads with the refusal.** Every slate opens with the measured accuracy against the
naive baseline, because a table of win probabilities reads as advice unless something says
otherwise in the first line.

### What the betting layer actually delivered

A moneyline layer that answers the question it was asked, and the answer is no.

**The foundational question is settled before anything is built on top of it.** Asked to
predict future games and attach a confidence interval to a moneyline, the obvious build is
a pricer: simulate, compare to the price, size a stake. That build works, produces
confident output, and is worthless, because nothing in it ever establishes that the
simulator can pick winners. So that was measured first:

```
350 held-out games
  winners called correctly   54.6% +/- 2.7
  always back the home side  58.9%
  break even at -110         52.4%
  log loss 0.6950   Brier 0.2508   AUC 0.5303
```

**The system has no skill at predicting winners.** Worse than always backing the home
side. Log loss worse than answering 50% to every game. Brier sitting at the outcome's own
irreducible variance. AUC 0.530 against 0.500 for a coin. This is what Phase 12 predicted
when it found that nothing predicts runs — a game's run total depends on sequencing,
baserunning and the bullpen, and a winner is a run total compared to another run total.

**So the tool refuses, and refusing is the design rather than a missing feature.**
`assess()` takes `demonstrated_edge: bool` and returns `NO_DEMONSTRATED_EDGE` whenever it
is false, no matter how large the apparent edge. A 0.85 probability against an even-money
price shows an edge of +0.35 and still comes back unplayable. The test that pins this is
the most important one in the package.

**The calibration says exactly what is wrong, and it is one number.** The simulator gives
the home side 50.5% on average; home sides won 58.9%. **There is no home-field advantage
in the simulator at all** — it resamples pitches and contact with no home or away term,
does not model the home side skipping the ninth when ahead, and has no last change or
bullpen usage. That 8.4-point gap is the entire shortfall against the naive baseline.

Adding a constant would fix the level and buy nothing. The market prices home sides
accordingly, so matching the naive rule is worth zero against a real price.

**The break-even is a floor, not the bar, and this is the easiest thing here to misread.**
52.4% is what a bettor needs at -110. But nobody can take every pick at -110: a home
favourite is priced nearer -160, and the market has already priced everything the naive
rule knows. Clearing 52.4% would prove a strategy is not losing to the vig outright; it
would not prove it beats the market. That test needs closing prices on the games actually
predicted, which this project does not hold. Failing the floor is still decisive in the
other direction.

**The interval is built from demonstrated error, not simulation noise.** Two thousand
simulations pin a win probability to about one percentage point. An interval that narrow
would call nearly every game playable — including every game from a model with no skill
whatsoever, which is precisely the situation here. The interval instead comes from the
Brier score measured on the held-out games, which is roughly three times wider.

**Edges are measured against the devigged price.** At -110 both ways the two sides imply
104.8%, and treating either 52.4% as the market's view manufactures about two and a half
points of edge out of the bookmaker's margin. Stakes, where any were ever recommended,
are quarter Kelly: full Kelly is growth-optimal only if the probability is exactly right,
and it never is.

**A bug the round-trip test now prevents.** `save_validation` hand-listed the fields it
wrote, so `home_rate` was never persisted and both diagnostic fields added later vanished
on write. Nothing failed — the file stayed valid JSON, `load_validation` returned a dict,
and the dashboard rendered a blank where the number belonged. It is serialised from the
dataclass now, and a test compares the loaded keys against the dataclass's own fields.

**45 of 45 reconciliations pass. 1,207 tests.**

### Post-audit roadmap

From the software audit of 15 Sep 2026. Ordered so that each phase unblocks the next:
the audit's headline recommendation is Phase 17, and Phase 16 exists because backfilling
five seasons into a system whose carry index cannot be computed causally, and whose CLI
silently defaults to 2026, would bake both faults into five times the data.

- [x] Phase 16 — audit remediation *(everything fixable without new data)*
      - [x] Carry index normalised against a physical reference. **Defect 02.**
      - [x] LightGBM moved to runtime dependencies. **Defect 03.**
      - [x] Season defaults read from settings. **Defect 05.**
      - [x] Orchestration coverage: harness 25→42%, sim/run 31→44%. **Defect 04.**
      - [x] Surface and fielding-alignment placebos asserted. **Defect 06.**
      - [x] Bootstrap interval on the season attribution. **Defect 07.**

- [~] Phase 17 — multi-season backfill *(the audit's one thing)* **STALLED 17 Sep**
      2021 is fully archived. 2022-2025 hold only a schedule file. Raw is immutable
      and archived finals are never refetched, so it is resumable -- but the script
      this note used to name, `/tmp/backfill.py`, was lost when /tmp was cleared.
      Resume with `envbot ingest games|statcast|weather --season <year>`. NOTHING
      DOWNSTREAM HAS BEEN REBUILT -- silver, gold, the models and every number in
      this file still describe 2026 alone.
      Five prior seasons. Converts the central question from underpowered to
      answerable: the backtest's power ratio is 0.41, and reaching 1.0 needs roughly
      six times the games. Gives a genuine held-out year and a pre-2026 sample against
      which the ABS regime change can be measured. **Defect 01.**

- [x] Phase 18 — external validation
      Score xHR against Savant's own environment-blind expectancy, and the fitted park
      effects against published park factors. Every comparison in the project is
      currently against its own baselines.

- [x] Phase 19 — drag at batted-ball speeds
      Fit the drag coefficient in the 95-110 mph band from Statcast landing coordinates
      and hang time, closing the 77%-of-flight gap. Would let the engine report a
      defensible absolute distance rather than only an index.

- [x] Phase 20 — directional carry and per-park wind
      Carry resolved onto each ball's own heading, and each park's measured share of the
      forecast wind. Deployed. Full detail in `docs/PHASE20_DIRECTIONAL_CARRY.md`.

- [x] Phase 21 — statistical sharpening
      Partial pooling for park effects: **measured, and a null** — see below.
      Field-out re-targeted at the full population: **done, and it refuted the Phase 9
      diagnosis**, replacing it with a better one.
      A predictive distribution rather than a point probability: **done**, and
      calibrated to within half a percentage point at every level.

- [x] Phase 22 — prospective sealed log
      Append-only, hash-chained pre-game predictions. The only validation hindsight
      cannot reach. `envbot sealed write | verify | score`.

- [~] Phases 23-28 — eight novel statistics *(Phase 23 done)*
      SGWS, PTP, COS, ICF, TSMI, DCL, PEE, FIG. Built to test one question: does any of
      them change the outcome of a simulation or a prediction? Full plan, data-availability
      audit and pre-registration requirement in **`docs/TODO_NOVEL_STATS.md`**.

      Three findings from the audit that shape the work:
      - **Pickoff throws are in raw and absent from bronze.** The parser keeps only
        `playEvents[].type == "pitch"`; pickoffs are ~7 per game, about 15,700 a season,
        and `bronze.actions` currently holds 102. Phase 23 recovers them by re-parse.
      - **DCL is not buildable** and is parked rather than scheduled. It needs per-fielder
        positional tracking at frame resolution, which no feed here carries. Building a
        proxy from published jump or route-efficiency leaderboards would measure range
        rather than communication -- the exact confound it exists to separate.
      - **SGWS cannot be built as specified.** Pitcher delivery time, catcher pop time and
        setup depth, and runner sprint speed are all absent. The buildable part is the
        pitcher-and-defence response, which ships under its own name,
        `runner_pressure_response`, with the runner-speed circularity declared.

      The budget is fixed in advance: 8 statistics x 4 outcome families x 2 grains = 64
      tests, Benjamini-Hochberg at q=0.05 across all of them. At a naive 5% that is three
      false positives before anything true exists.

### One row per player

**A lookup opened on the wrong grain.** Every batter table in the store is per game, because
that is what a rolling feature needs; searching for Sam Huff therefore returned him
sixty-nine times, once for each game he played. There was no season-level table at all.

`gold.batter_season` is now one row per batter per season -- 659 rows, 659 players -- with
the full slash line rather than the model's inputs, because "how is he hitting" is answered
in hits and walks and not in barrel rate. The lookup opens on it.

**"Show only" isolates one bin.** A six-bin condition like month spread each player across
six columns, and a reader who wanted October had to find it among them. The condition view
now carries a bin selector: pick September-October and the table narrows to that column
alone, one row per player, still ranked against each player's own overall figure.

The selector is populated from the catalog's bin labels for whichever condition is chosen,
so it follows the condition rather than keeping stale options, and it works the same way for
every condition -- home or away, elevation band, series position, roof state. There is no
per-condition special casing.

### Comparing players

**No duplicates.** The splits view listed a player once per bin, so a home-and-away cut
showed everyone twice and a six-bin condition showed them six times. Bins are columns now
and each player is one row, which is also the shape the question wants: the two values side
by side with the spread between them. Player search collapses to one row per player rather
than one per game.

**Two players over the opposition they both faced.** The point of the module is the
restriction: two batters in different divisions face different pitchers in different parks,
so putting their season lines side by side compares their schedules as much as themselves.
Every comparison runs on the INTERSECTION -- the pitchers both actually faced, or the clubs
both actually played -- and the size of that shared set is always shown, because a
difference over nine shared plate appearances is not a finding.

Arraez against Hoerner over their 133 shared pitchers, by pitch type:

```
                 contact rate
  changeup       .943  vs  .742
  splitter       .895  vs  .611
  curve         1.000  vs  .889
```

Cuts available: pitch type, **zone** (Statcast's grid as seen from behind the plate, 1-9
inside and 11-14 chasing), zone region, individual pitcher, count, opponent.

**Outcomes attach to the pitch that ended the turn.** A plate appearance has one result and
several pitches. Rates describing pitches -- swing, contact -- run over every pitch; rates
describing outcomes -- average, slugging -- belong only to the terminal pitch, or a home run
would be counted once for each of the six pitches in the at bat.

**A rolling window, not a season-to-date line.** Cumulative converges and flattens, so by
August a hot month is invisible. The window is rebuilt from its own numerator and
denominator rather than by averaging per-game rates, which would weight a
one-plate-appearance game as heavily as a six. The first games have no value and are drawn
as a gap rather than bridged.

**A bug this surfaced, which nothing failed on.** `pitch_event` joins both rolling tables,
and the join lets the right-hand frame win on a shared column name -- so attaching pitchers
second silently replaced the batter's club with the pitcher's. The column was populated,
plausible and wrong, and downstream a batter's "opponent" resolved to *his own team*: Arraez
showed two opponents all season, one of them San Francisco. The sides are now named
distinctly, and reconciliation 45 requires the two clubs to differ on essentially every
pitch, because a pitcher does not face his own lineup.

### Statistics under circumstances

Four things, from direct feedback: readable names, conditions applied to ordinary
statistics, an automatic screen for players who differ under a circumstance, and the
statistics that were missing.

**The missing statistics were the ordinary ones.** The store grew outward from the physics,
so what it carried first was what a carry model needs -- exit velocity, launch angle, barrel
rate, expected wOBA. Those are the right inputs and they are not what anyone means by "how
is he hitting". `features/stat_lines.py` now computes the slash line and the counting stats
from plate appearances under the standard definitions, which validate against the season:
league **.244 / .319 / .401**.

The definitions are written out rather than approximated, because each treats walks and
sacrifices differently and getting one wrong produces a number that looks right. The one
that catches people: a sacrifice FLY counts in the on-base denominator and a sacrifice BUNT
does not.

**Names come from the catalog, so they cannot drift.** `BATTER_SLG_PRIOR` now reads
"Slugging Percentage (entering the game)". The suffix is kept deliberately -- that column is
not slugging, it is slugging as it stood BEFORE the game, which is the entire reason it is
leak-free. Dropping it would hide the thing that makes it trustworthy.

**Five new conditions, all derived rather than fetched.** Home or away, game in series,
series position, decisive game, month. A series is consecutive games between the same two
clubs at the same park, allowing one off day; the club pair is unordered and the park keeps
a home-and-home apart. Series position is the record BEFORE the game, because including the
current result would make "leading the series" a description of the outcome.

The decisive game is the finale of a series with the clubs level going in. It is **not**
called a Game 7: this archive is regular season, and borrowing the label would be a small
lie that compounds. 2,245 games resolve into 726 series, 617 of them three games, with 636
deciders.

**The screen for unusual players, and why it reports almost nothing.** There are about 650
batters, 18 usable conditions and five testable statistics: **101,575 comparisons**. At a
naive five percent, thousands come back "significant" on a season where nothing is true.
That is where "player X is a .400 hitter in day games" comes from.

So a raw p-value is not used. A binomial or measured-variance model of each split's own
noise, then a Benjamini-Hochberg false discovery rate correction across every comparison,
then the expected false count printed beside the observed one.

```
comparisons                     101,575
naive p < 0.05 would report       1,806
surviving FDR correction              0
```

**Nothing survives.** Across a full season, no batter shows a split distinguishable from
chance. That is the honest answer and it agrees with the sabermetric consensus that
situational splits overwhelmingly do not replicate.

A screen that never fires is broken rather than conservative, so it is power-tested: inject
a player who genuinely hits 60% home runs at home and it flags him, and only him. The
dashboard therefore shows the largest raw splits regardless, clearly labelled as not
surviving correction, because those are what a reader came to see and hiding them would be
as misleading as presenting them as findings.

**A bug the flag list exposed.** Slugging and OPS dominated the first run. Total bases per
at bat is not a Bernoulli trial -- its variance is 0.767 against the 0.361 a binomial model
implies, a factor of 2.1, inflating every slugging z-score by 1.46. The variance is now
measured from each player's own at bats. OPS is displayed but never tested: it is the sum of
two correlated rates, and a screen that guessed at their covariance would report whatever
the guess implied.

### What Phases 18 and 19 actually delivered

Two audit items, and between them the project's strongest result and a correction to one
of its own long-standing beliefs.

#### The sharpest test in the project, and it passed

The ladder has always shown that adding carry beats park identity alone. What it could not
show is whether that gain comes from the physics. **A feature can improve a model by being
a useful covariate rather than by describing a mechanism, and the two look identical in an
aggregate delta.**

Physics makes a falsifiable prediction that distinguishes them. If carry works because the
air moves the ball, its gain must be CONCENTRATED where the air was unusual and near zero
where it was ordinary:

```
carry rung over park-only, paired per-ball log loss
  unusual air  (|carry - 100| >= 4)   +0.00191   z +3.19   n=24,446
  ordinary air                        +0.00027   z +0.88   n=44,764
```

**Seven to one, and the ordinary-air gain is not distinguishable from zero.** The threshold
was fixed in advance at about one standard deviation of the index, not chosen to maximise
the contrast. This now runs automatically inside `run_ladder` and lands in the manifest —
it costs nothing, because every rung is already fitted on identical folds and the two sets
of predictions are row-aligned.

#### The external benchmark, which says something weaker than it first appears

Savant's expected slugging is computed independently from exit velocity and launch angle,
and is environment-blind, which CLAUDE.md has noted since Phase 3 makes it a fair fight. It
is mapped to a home run probability by the same forward-fitted isotonic calibrator used
everywhere else, or the comparison would score a different quantity.

```
                log loss      AUC
  Savant xSLG    0.07678   0.9533
  xHR            0.03839   0.9942
```

xHR wins comfortably. **But the gain is flat: +0.03820 in unusual air against +0.03849 in
ordinary air.** So this result is about modelling quality — spray angle, park identity, a
gradient-boosted model against an isotonic map of a single scalar — and it is *not*
evidence about the environment. Reporting it as though it were would be exactly the
overclaim the narrative layer exists to prevent. The two tests above are deliberately
printed side by side for that reason.

#### Drag measured where the ball actually flies

> **Superseded by Phase 20.** The fit below absorbed the Magnus defect Phase 20 fixed.
> It was withdrawn, the coefficient is held on physical grounds, and the engine runs
> about 19 ft long. The absolute-distance claims in this section no longer hold.

Phase 6 measured drag from 658,252 pitches over 68-98 mph, observed that a fly ball spends
77% of its flight outside that window, and concluded the engine ran 15-20 feet long. It
therefore reported a park-relative index and declined to fit the unmeasured end against a
handful of aggregate cells — "it would be curve-fitting, not physics". That was the right
call on the evidence then available.

**The 15-20 foot figure turns out to have been an artefact of the comparison.** It set a
single reference ball flown in average conditions against one aggregate distance. Re-flying
home runs individually — each with its own exit velocity, launch angle, spray angle, air
density and wind — the engine was already within about a foot.

Statcast projects a home run's landing distance to field level, which is exactly the
quantity the integrator computes. (A caught fly ball's distance is where the glove was,
several feet short, so only home runs are comparable — 399 ft against 367 ft for the same
class of contact.) Fitting one parameter against 5,092 individually measured flights is a
measurement, not a curve fit:

```
low-speed rise      1.198     (textbook anchor was 1.0)
mean error         -0.87 ft over 5,092 home runs
median error       18.0 ft per ball
identification     about 10 ft of mean bias per unit of the parameter
```

**The criterion is an unbiased mean, not a minimal RMSE.** RMSE falls monotonically as the
parameter rises, past anything physical, because more drag compresses the spread of
predicted distances. That is not the curve fitting better; it is the curve absorbing
scatter from an input this project does not have — Statcast does not publish per-ball
backspin, so every flight uses the calibrated reference value. Zeroing the mean leaves that
variance visible in the residual instead of hiding it in the coefficient.

**Selection was checked rather than assumed.** Home runs are selected on distance, which
could bias a parameter controlling distance. Refitting on progressively longer home runs —
a ball hit 420 feet clears every fence, so selection is not operating there — gives 1.235,
1.206 and 1.358 at 340, 380 and 420 feet. No downward drift, which is the direction
selection bias would produce.

**Both ends are now stated rather than one.** Above 98 mph the curve was silently frozen,
which is a choice too and a worse one, since a ball leaves the bat near 105. Extending it
40% moves a 420-foot flight by 0.42 feet, so flat is now measured rather than assumed. The
`DragResult.clamped` flag was renamed `extrapolated`, because the curve is extended now and
the old name described behaviour that no longer exists.

**The engine can report a distance.** That was Phase 6's stated limitation and it is
closed; `envbot carry` no longer warns the number is long. The feature store still carries
the index, because a ratio remains robust to the residual uncertainty in a way an absolute
number is not. A new reconciliation re-flies 600 home runs on every verify run and requires
the mean error to stay inside 5 feet.

**44 of 44 reconciliations pass. 1,078 tests.**

### What Phase 16 actually delivered

The six audit defects that could be closed without new data. The one that mattered is the
first; the rest are hygiene that would otherwise have been baked into five times the data
by Phase 17.

**The carry index no longer divides by the future.** It divided each game's reference-ball
distance by that park's *realised seasonal mean*, which is not knowable until the season
ends — a June game was normalised by a denominator containing August weather. Worth 1.4
index points before mid-May, and in April not computable at all.

The fix keeps every property that mattered and drops the one that did not. The denominator
is now a **standard day at the park's own elevation** — ISA sea-level pressure carried up
the barometric formula, 20 °C, half saturation, calm — flown through the same engine:

```
Oracle Park     3 m     density 1.1984    standard carry 405.6 ft
Wrigley Field   182 m   density 1.1735    standard carry 409.2 ft
Coors Field     1580 m  density 0.9931    standard carry 436.7 ft
```

Still park-relative, because each park's baseline is its own elevation — the correlation
between index and elevation is −0.11, so the property the park-relative form exists to
protect is intact. Now also causal, stable across seasons, and defined on day one, which
Phase 17 needs.

**What changed in meaning.** 100 used to read "this park's average day" and now reads "a
standard day here", so a reliably windy park sits above it: Oracle averages 106.5 because
it carries the league's strongest out-blowing wind at +9.3 mph. That is a physical
statement rather than a circular one.

**The finding survived the fix, which is the point.** If the leak had been manufacturing
the carry effect, removing it would have removed the effect:

```
carry over park, contested log loss     before +0.00769    after +0.00773
                 contested AUC          before +0.00351    after +0.00366
```

Unchanged. The season attribution moved from +323 to **+453 home runs** — not because the
effect grew, but because the counterfactual is now "a standard night here" rather than "an
average night here", so it includes each park's climate instead of differencing it away.
Model calibration improved slightly in passing: expected 3,251 against 3,254 observed,
mean z +0.003, sd 1.065.

**Two reconciliations were rewritten rather than relaxed.** "Every park averages exactly
100" was true by construction under the old denominator and is false by design under the
new one; it is replaced by a check that a standard day reproduces 100 to nine decimal
places across 0–1580 m, plus the elevation-correlation guard. And the density check now
measures on **calm games only**, because pooled across every game a persistent nine-mph
breeze swamps density — which is why the pooled correlation looked like it had weakened to
−0.10 when the physical relationship had in fact strengthened to **−0.42**.

**The rest.** LightGBM and scipy moved to runtime dependencies, where the model, simulator
and backtest layers actually need them — a plain install previously produced a package
whose entire L1 layer raised `ImportError`. The season now lives in settings and defaults
to the current year, closing the trap where twelve CLI commands would silently backfill
2026 in 2027; parse commands keep `0` meaning "every archived season", ingest commands take
it from settings. The two declared-but-unmeasured placebos are now asserted: carry varies
by at most 0.27 of its own standard deviation across playing surface and infield alignment.
The season attribution ships with a bootstrap interval — **+453 [+419, +489]** — resampled
over games rather than batted balls, because balls within a game share a park and an
atmosphere and resampling them independently would return an interval far too narrow.

**Honest limit on the coverage work.** Harness and simulator assembly roughly doubled
(25→42%, 31→44%) by testing the outcome joins, the baselines, the resampling tables and the
lineup construction. The uncovered remainder is the network and full-store paths, which
need either a live API or a built feature store; those are still exercised only by running
them.

**43 of 43 reconciliations pass. 1,068 tests.**

### What Phase 15 actually delivered

The findings, in sentences. Three reports — a **preview** before a game, a **recap** after
one, and a **season** summary of what the system currently believes — generated by
deterministic templates. No language model: this runs locally, and a generative model would
be free to write a confidence the evidence does not support.

**The problem this phase exists for.** Every phase has been careful about uncertainty:
Phase 11 prints a false-flag budget beside its flags, Phase 12 prints the resolution floor
above the comparison it would otherwise flatter, Phase 8 reports a null as a finding. Prose
is where all of that gets thrown away. "+0.64 home runs per game at z = 3.19, park-adjusted"
becomes "the ball is flying out tonight", and nobody reading the second sentence knows they
are reading the first.

**So the wording is a function of the evidence, not of whoever wrote the template.**
`narrative/voice.py` defines the vocabulary and every template draws from it:

```
|z| < 1.0    "is indistinguishable from noise"      no claim made
1.0 - 1.5    "is not separable from noise"          no qualifier offered
1.5 - 2.5    "is suggestive but short of resolvable"   "perhaps"
2.5 - 4.0    "is clear"                              "likely"
|z| >= 4.0   "is unambiguous"                        "clearly"
```

**How sure and how much are kept separate.** They are independent — a large effect can be
poorly evidenced and a tiny one can be certain — and collapsing them is how "highly
significant" comes to mean "big". A 5.0 estimate at z = 0.3 reads as indistinguishable from
noise; a 0.05 estimate at z = 6.0 reads as unambiguous.

**An undefined z reads as the weakest case, never the strongest.** That is the same bug
Phase 12 shipped with once, where a NaN sailed past every threshold and came out as
"resolved" on no evidence at all.

**A banned register, enforced by a test.** Certain words cannot be earned by any evidence
this project can produce about one baseball game — `will`, `guaranteed`, `proves`,
`certainly`, `always`, `lock` — so they are never available. The test lints every sentence
from every report, including reports generated from the real season and from its five most
extreme games.

**It caught my own prose.** A Phase 12 caveat read "so the null was guaranteed before the
run started" — defensible statistically, and still a banned word. Reworded rather than
excepted, because a guard with exceptions is not a guard.

**Magnitudes are deliberately coarse.** "0.37 home runs" implies a precision one game does
not have, so the vocabulary says "a third of a home run or so". The number is exactly right
averaged over a thousand games and misleading on one.

**Caveats are not optional.** Every report carries them. A preview always says it is using a
forecast and quotes the season-long record of those flags, because a prediction without its
own hit rate attached is an opinion. A recap always says the residual is what the conditions
do *not* explain, because reading a large residual as a weather finding is exactly backwards.
An extreme recap adds that the tail fills up on its own.

**The season report states the Phase 12 null as a statement about sample size**, not about
the weather, because that is the one sentence in this project most likely to be misread.

**The same sentences appear on the dashboard front page**, generated by the same layer, so
the prose in the browser and the prose from `envbot say season` cannot disagree.

**42 of 42 reconciliations pass. 1,053 tests.**

### What Phase 14 actually delivered

One command that brings the system up to date, and a launchd job to run it every morning.
`automation/pipeline.py` orders the existing ingest, parse, feature and model steps; it adds
sequencing, a gate and a record, and nothing else. Anything it reimplemented would be a
second copy of something the CLI already does, and the two would drift.

**Verification is a gate, not a report.** Ingest and parse run first and unconditionally.
Then the 42 reconciliations run. Only if they pass do the model refit and the flag
publication happen. A model fitted on data that failed its own checks is worse than no new
model, and a flag published from it is worse still — so when the checks fail, the last good
model and the last good flags are left exactly where they are, and the run says so.

Gating the *parse* would be the wrong move: a failed check would leave the store stale, and
the next run would verify the same stale store and fail identically. Only the expensive half
is gated, and a test pins which steps those are.

**The full run, end to end on the archived season:**

```
--   ingest_schedule    skipped        (--skip-ingest)
--   ingest_games       skipped
--   ingest_statcast    skipped
--   ingest_weather     skipped
ok   parse_bronze        20.9s   2,245 games -> 660,373 pitches, 170,393 plays
ok   parse_statcast      19.9s   170 days -> 662,529 rows
ok   parse_weather        0.4s   313,632 hours
ok   parse_silver        66.8s   statcast joined 660,373/660,373 (100.0%)
ok   build_features       3.6s   batted_ball 114,736, pitch_event 660,373
ok   verify              10.1s   42/42 checks passed
ok   train_models       260.5s   four models refit
ok   publish_flags        0.1s   277 flagged of 1,580 eligible games
```

**Retraining is on the same fortnightly cadence the Phase 12 backtest was measured under.**
If the scheduled system refit daily while the backtest scored a fortnightly one, the backtest
would no longer describe the thing that is running. A second run the same day correctly
reports `not due; runs every 14 days` and skips 260 seconds of work.

**Every step is idempotent**, because the honest response to a half-finished run is to run
it again and that has to be safe. Completed games are never refetched and raw responses are
immutable, so a re-run in October costs almost nothing.

**Every run is recorded** under `data/models/runs/`, which is what makes "why is there no
flag for Tuesday" answerable three weeks after Tuesday. `envbot run status` reads them. A
record written by a run that was killed mid-write is skipped rather than fatal — it is a
log, not a dependency.

**A step that fails stops everything after it.** Parsing a half-fetched season produces a
table that looks complete, which is worse than no table. The failure is recorded with its
traceback and the process exits non-zero so a scheduler notices.

**Statcast truncation fails the run.** Savant caps a query at 30,000 rows and says nothing
when it truncates, so a truncated file in an immutable archive is a permanent hole. The step
raises rather than continuing on data that is quietly incomplete.

**The scheduler is generated, never installed.** `envbot run install-schedule` prints the
plist and writes it only with `--write`; loading it is left to you, because a scheduled job
is a persistent change to your machine. The plist uses an absolute path to `uv` — launchd
runs with a minimal PATH, and a bare command name fails silently every morning, which is the
worst failure mode for something nobody watches. `RunAtLoad` is false so installing it does
not immediately kick off a full ingest. A cron equivalent is printed for anyone not on macOS.

**The reference table is deliberately not automated.** `reference/stadiums.csv` is
hand-curated ground truth, and a nightly job that rewrote it from an API response would
overwrite a human-verified value the first time the endpoint changed shape. A test asserts
no step touches it.

**The dashboard now leads with freshness.** The front page says when the job last ran,
whether it passed, and which steps did not run — because month-old numbers with no
indication that the job has been failing since are worse than no numbers.

**42 of 42 reconciliations pass. 1,034 tests.**

### What Phase 13 actually delivered

**Eight tabs became four, with a default that answers a question.** The dashboard had
accreted one tab per phase — Explore, Conditions, Parks, Catalog, Models, Anomalies,
Backtest, Pipeline — which is a record of how it was built rather than a tool. It now
opens on **What to look at**, and the other three are *Look up stats*, *Can I trust it?*
and *Reference*.

**The header answers what someone opens this to ask.** It used to show tracked-statistic
counts and conditional cells — catalog plumbing. It now leads with the home runs the air
was worth (+323), observed against expected, games flagged against how many are chance,
whether the pre-game flags work (z 3.2), and whether the backtest passes.

**Findings are sentences, not rows.** The front page renders each flagged game as a line
someone can act on — *"Wrigley Field: the ball should carry, forecast index 109, higher
than 92% of nights here"* — with the roof caveat attached where it applies, and each
divergence as *"4 home runs against 0.7 expected — more than the model called for. The air
held them back by 0.2."* Both lists carry their honesty note: the flags' season-long track
record above one, the false-flag budget above the other.

**API hardening:**

* **`/api/overview`** assembles the front page server-side. One request and 10 KB instead
  of seven round trips and 170 KB of catalog.
* **A cache keyed on the data, not a clock.** The anomaly view flags every game in the
  season and detects residuals across 1,358 of them on each request; the key is now the
  newest modification time under silver, gold and models. A rebuild invalidates everything
  and nothing else does. 566 ms to 1 ms.
* The cache shipped broken first: it joined directory names onto the project root, which
  produced paths that do not exist, so every version came back 0.0 and it would never have
  invalidated. It now resolves the directories from settings and raises if they exist but
  report no mtime.

**The search now does what it was asked for in Phase 0.** "Search by teams, on-base
percentage, hits" needed a name and a team, and the gold tables had neither — only numeric
ids. `batter_game` and `pitcher_game` now carry `player_name` and `team_abbr`, the table
opens on batter-per-game rather than on `silver.games` (which showed venue ids and
timezones), and results lead with identity instead of making the reader scroll sideways
past `batter_id` to find out whose row it is.

**A bug that reported 100% coverage while being wrong 15% of the time.** Taking a player's
team from the posted lineup looked right and covered only 84.5% of batter-games — pinch
hitters and call-ups are not in the lineup — and every miss fell through to the OPPOSING
team. It put **89% of batters on more than one team**, some on five, while `team_abbr` was
non-null everywhere. Deriving the side from the half-inning the player appeared in has no
such hole: a batter in the top of an inning is on the away side by the rules of the game.
That took it to 9.9%, which is the real in-season trade rate, and it is now
reconciliation 42.

**42 of 42 reconciliations pass. 1,013 tests.**

### What Phase 12 actually delivered

A harness that rolls the whole system forward through the season under operational rules
and scores what it would have said. Every other evaluation here is walk-forward *inside* a
model; this is walk-forward around the system, refit cadence included.

**The rules are stricter than the model-level ones.** At each date every model, every
resampling pool and every baseline is built from games strictly before it — not the same
season, not "excluding this game". Every prediction uses the **forecast** weather. Models
refit fortnightly, a stated operational choice that was never varied to improve a result,
because daily refitting is not what anyone runs and would let the backtest use fresher
information than an operator would have.

Four predictions per game, each adding one thing: league average, park average, the models
at neutral air, the models with the forecast air.

```
home runs        mean abs error      paired comparison        delta      z
  league               1.3189
  park                 1.3086        park over league       +0.0103   +0.99
  neutral              1.2397        neutral over park      +0.0689   +5.73
  forecast             1.2385        forecast over neutral  +0.0012   +0.14

runs
  league               3.5972
  park                 3.5981        park over league       -0.0009   -0.03
  neutral              3.5988        neutral over park      -0.0006   -0.02
  forecast             3.6061        forecast over neutral  -0.0074   -0.55
```

**The models clearly beat a park baseline on home runs: +0.069 per game at z = 5.73.**
That is contact quality doing real work — knowing how the balls were actually struck beats
knowing only where the game was played.

**Nothing predicts runs.** Every method sits at 3.60 and no comparison reaches z = 1. A
game's run total depends on sequencing, baserunning and the bullpen, and the harness says
so plainly rather than dressing up a 0.007 difference.

**The forecast adds nothing measurable — and that null is about sample size, not weather.**
This is the phase's most important output and the easiest to misread. The environmental
adjustment is real and not small in its own terms: it moves a game's expected home runs by
0.36 (sd), with a 10th-to-90th percentile range of -0.43 to +0.40. But a backtest scores
mean absolute error, and for a signal small relative to the outcome spread the achievable
reduction goes as the **square** of signal over spread:

```
adjustment sd                      0.359 home runs
game-to-game spread                1.70
best achievable error reduction    0.0380
smallest detectable difference     0.0921
power ratio                        0.41
```

**A season could not resolve this even with a perfect model.** So `score()` now computes
the power analysis first-class and the CLI prints it *above* the comparison, because
"forecast adds nothing" reads as "the weather does not matter" — which would contradict
every other result in the project and would be wrong.

Phase 11 measures the same effect at z = 3.19 because comparing the high tail against the
low tail is a far more powerful design than detecting a small reduction in average error.
Both results are correct; they answer different questions with different amounts of
statistical leverage. Restricting this backtest to the games with the largest adjustments
gives +0.038 to +0.076 in the right direction at z near 1.1 — the right sign and roughly
the predicted magnitude, still unresolvable.

**Every comparison is paired**, on the same games, because game-level noise is enormous and
common to all four methods. Unpaired, a 4.6-run spread would bury everything.

**A bug the tests caught that would have been ugly.** `Comparison.verdict()` returned
"resolved" — the *most* confident wording — when z was NaN, which happens when two methods
never differ at all and the paired spread is exactly zero. Undefined evidence was being
reported as the strongest possible claim. Now an undefined z reads as not distinguishable.

**1,000 tests. 41 of 41 reconciliations pass.**

### What Phase 11 actually delivered

L3, and with it the thing the project description promises: flagging where reality
diverges from expectation. Two jobs, kept apart because one may only use what was
knowable before first pitch and the other only makes sense afterwards.

**The headline, and it is the only end-to-end result in the project.** Games flagged
before they were played, from forecast data alone, actually differed:

```
flagged "carries"    157 games   +0.31 home runs vs their own park mean
flagged "holds up"    80 games   -0.33 home runs vs their own park mean
                                  a gap of +0.64 per game, z = 3.19
```

Park-adjusted, because flags are not spread evenly across parks. Closed-roof games
excluded, because a shut roof voids a flag rather than falsifying it. Every layer is in
that number: the Phase 1 bearing, the Phase 4 forecast, the Phase 6 engine, the Phase 8
model, the Phase 11 percentile. It is now reconciliation 41.

**Pre-game flags read the forecast, never the observation.** Forecast carry correlates
0.804 with what the air actually did, mean absolute gap 1.85 index points. A flag built on
observations would be right far more often than one issued in advance could be, and right
for a reason nobody had at the time. Phase 4 fetched and kept both sources so this layer
could not quietly use the wrong one; the default argument enforces it and a test pins the
default.

The percentile is computed from each park's **earlier games only**, so a flag issued in
June is not informed by August. Fixed domes are never flagged. A retractable park is
flagged *conditionally* — the roof is shut on the day by people, for reasons no forecast
contains, so the flag stands only if the game is played outdoors. 40 of 277 flags were
voided that way.

**Post-game attribution is a counterfactual, not a multiplier.** Each fold now scores its
validation rows twice: once under the air that night, once with carry set to the park's own
seasonal normal. The difference is what the conditions were worth on that particular ball,
computed inside the fold that made the prediction, so it inherits the same walk-forward
guarantee and costs no extra fitting.

```
expected at neutral air   2949.9 home runs
+ attributed to conditions  322.8
= expected                 3272.6
+ unexplained                -18.6
= observed                 3254.0
```

**The hard part was never the arithmetic. It was the noise.** A game has about fifty batted
balls at a 4.5% home run rate, so the standard deviation of home runs in a game is near 1.5
— comparable to the mean. A game two home runs above expectation is barely one sigma.

So the detector reports its own false-flag budget, always, next to the flags:

```
|z| >= 2.0    94 flagged   ~84 expected by chance
|z| >= 2.5    36 flagged   ~27 expected by chance
|z| >= 3.0    14 flagged    ~7 expected by chance
```

**That is the honest finding: post-game residual detection finds very little.** Roughly
nine games of real signal across 1,358. A detector that reported 36 flags without the 27
would have reported nothing.

The budget is computed against the residuals' **own** spread, not a nominal standard
normal. Batted balls within a game share a park, an atmosphere, a pitcher and a lineup, so
the Poisson-binomial understates the variance and z comes out at sd 1.07 rather than 1.00.
Using the nominal tail would understate the false flags by about a third — precisely the
direction that cries wolf.

**A large z means two different things, and they are now separable.** Usually it is a
game-level divergence across many balls. But when the model was near-certain about one
particular ball — a 0.99 that stayed in the park — the variance collapses and one swing
gives z above four. 15 of the 36 flags are that. It is a real anomaly, often an interesting
one (a ball robbed at the wall), but it is not a strange night and the two should not be
read alike. `variance_concentration` says which is which.

**The diagnostic that makes any of it meaningful:** on data where outcomes are drawn from
the model's own stated probabilities, z comes back mean 0.00 and sd 1.00. Against the real
season it is mean -0.010, sd 1.072. The model is very slightly overconfident and otherwise
unbiased.

**41 of 41 reconciliations pass. 984 tests.**

### What Phase 10 actually delivered

L2: a Monte Carlo game simulator that composes the four L1 models, and nothing else.

**The rule the layer exists to honour.** There is no game-level weather multiplier, no
park factor applied to a simulated score, no adjustment of an L1 probability after the
model returned it. The only place a simulated game's conditions appear is in the feature
row handed to the xHR model. Change the weather, rerun with the same seed, and every
pitch drawn, every swing taken and every ball struck is byte-for-byte identical — the
difference between two runs is the environment and nothing else. `test_sim.py` asserts it.

**What is modelled and what is resampled.** The component models answer conditional
questions; a simulator needs to produce the batted ball in the first place. Everything the
models do not cover is RESAMPLED from what actually happened — pitches from a pitcher's
repertoire, batted balls from a batter's contact, swing decisions, fair/foul, hit type,
and baserunner advancement. None of it is fitted, because a generative model of exit
velocity and launch angle would carry error larger than the few percentage points being
measured, and we would end up measuring the generative model.

Resampling also hands us the counterfactual for free: take the same struck ball and fly it
through a different night's air, and everything about the contact is held fixed by
construction.

**No resampling pool may be conditioned on weather.** If one were, the environment would
enter twice — once in the draw and once in the model — which is the forbidden multiplier
wearing a different hat. A test greps the module for `env_` columns.

**Validated against reality, after a false alarm.** The first sweep showed runs moving 8.15
to 10.85 across the carry range, which looked far too large against an observed 8.79 to
9.68 across carry quintiles. That comparison was wrong: it set a Wrigley sweep against an
all-parks marginal over a wider span. Pooling parks attenuates the relationship badly,
because high-carry games are not evenly distributed between parks and park identity carries
a much larger effect of its own.

Comparing each park to itself is the like-for-like test, and it is now a reconciliation.
Across 30 parks the real within-park home run ratio is **1.27** over an 8.6-point carry
span. Simulated over the same span: Busch 1.30, Yankee Stadium 1.31, Oracle 1.29, Coors
1.24. Wrigley reads 1.46 — higher, and correctly so, since Wrigley's own within-park ratio
is **3.70** over 18 carry points, by far the largest in the league. The simulator was not
overstating; it was being measured against the wrong denominator.

**Calibration against the season**, at league-average lineups:

```
event         simulated   actual
strikeout        22.95%   21.96%
walk              9.07%    8.59%
out in play      44.70%   45.24%
single           14.77%   14.14%
double            4.17%    4.09%
triple            0.37%    0.35%
home run          3.98%    3.03%   (simulated at Wrigley; P(HR|ball) 5.86% vs 5.89% actual)
```

**Two bugs found on the way, both silent.**

1. **Categorical codes are not stable between fitting and inference.** pandas assigns
   category codes from whatever values are present, so predicting a single row gave
   `park_id` code 0 whatever park it named — a model trained with Coors at 0 and Wrigley at
   2 was being asked about Coors when handed Wrigley. Nothing failed; a plausible number
   came back and the park effect was scrambled. `FittedModel` now carries the training
   dtypes and reapplies them. This affected any inference on new data, not just the
   simulator.

2. **Each model must be fed the population it was fitted on.** Drawing a pitch and then
   deciding whether the batter swung looks equivalent to deciding first and drawing from
   the matching pool. It is not: the called-strike model is fitted on taken pitches, which
   are mostly balls, and the contact model on swung pitches, which are mostly strikes. Feed
   either one a pitch from the whole pool and it answers about a pitch nobody would have
   treated that way. Called strikes came back too high and contact too low, both pushing
   toward strikeouts — simulated strikeouts sat at **30.6%** against a league 22.0%.
   Reordering to draw *after* the swing decision fixed it to 22.95%.

**Made usable, not just correct.** The first working version ran at 517 ms per game, so a
five-condition sweep took twenty minutes. Because each pitch pool is keyed by the count,
a drawn pitch was thrown at the count it is scored at — its recorded features already are
the features the model wants, so every probability can be precomputed over the pool in one
batched call. The simulation becomes an array lookup: **1.6 ms per game, a 320x speedup**,
and it is exact rather than approximate.

**What this is not.** It is not a forecast of who wins. Pitch counts, bullpen usage, pinch
hitting, defensive substitution and baserunner identity are all absent, and each moves a
game more than the weather does. It is an instrument for asking how much the conditions
move the distribution with everything else held fixed.

**40 of 40 reconciliations pass. 963 tests.**

### What Phase 9 actually delivered

The rest of the L1 layer: **called strike**, **contact** and **field out**, joining xHR.
Together they partition the two grains the simulator needs — xHR and field out divide
the batted balls, called strike and contact divide the pitches.

**The harness is now shared, not copied.** `models/component.py` holds the walk-forward
folds, the nested ladder, the forward-fitted isotonic calibration, the contested-subset
reporting, the monotonic constraints and the manifest. A component declares its grain,
its target and its ladder; it cannot opt out of the validation. `models/xhr.py` shrank
from 634 lines to a definition.

**New gold table: `pitch_event`**, 660,373 rows, one per pitch. Location against the
batter's own height-scaled ABS zone, movement, count, challenge state, conditions. It
carries the umpire's **original** call, not the call that stood — the feed publishes the
post-challenge call, and 917 called strikes became balls on challenge in 2026, which are
exactly the edge pitches a framing model cares about.

```
model           grain                             rows      base    deployed rung
xhr             batted balls                   114,736     4.49%    contact_park_carry
called_strike   taken pitches                  343,413    30.86%    location_count_shape
contact         swings                         314,595    77.18%    pitch_zone_batter
field_out       balls in play, no home runs    109,584    69.97%    contact
```

**Both placebos passed, and that is the headline.** CLAUDE.md predicted that conditional
on measured location, weather has no channel left to act through. It does not:

* Called strike, weather rung: **−0.00042 log loss, −0.00030 AUC**. Worse.
* Contact, weather rung: **−0.00042 log loss, −0.00070 AUC**. Worse.

A feature carrying nothing but noise makes a model slightly worse, which is exactly what
both did. Had either shown a real environmental effect, the first hypothesis would have
been a leak — air density bends a pitch, but it bends it into the location the model is
already given.

**Three null results, reported rather than buried (rule 5):**

1. **ABS challenges remaining buys nothing** in the called-strike model: −0.00058 log
   loss, −0.00015 AUC. CLAUDE.md names it as a game state variable and it is a real one,
   but it does not move the umpire measurably. Either a catcher cannot frame differently
   enough to matter, or the effect is confined to too few edge pitches to show at this
   sample size. The rung is not deployed.

2. **Carry does nothing for field out.** The carry rung is *worse* by 0.0013 log loss.
   This is not a tuning failure: field-out rate across carry quintiles runs 69.6, 70.6,
   70.0, 70.0, 69.6 percent — no trend. Restricted to well-struck fly balls, where carry
   has its best chance, 79.5 to 78.7 percent — still no trend. Ground balls, where carry
   *cannot* act, wobble by the same amount, which sets the noise floor and the fly-ball
   "effect" sits inside it.

   Two mechanisms, both consequences of excluding home runs. The balls whose fate carry
   decides have already left the sample — a fly ball hanging on ten feet of carry mostly
   becomes a home run or a routine out. And the exclusion is itself conditioned on the
   outcome carry drives: in high-carry conditions the deepest fly balls leave as home
   runs, so the fly balls that remain there are systematically weaker, which cancels part
   of the physical effect.

3. **Park identity does nothing for field out either** (−0.0039 log loss), despite park
   BABIP genuinely varying by 5.6 percentage points with Coors Field the extreme. That
   variation is mostly in *which batted balls get hit there*, not in how a given batted
   ball is converted. Conditional on exit velocity, launch angle and spray angle the park
   has little left to say. The deployed field-out model is therefore the contact floor.

**A hypothesis I tested and discarded.** When park identity hurt the field-out model
while raw park variation was demonstrably real, I suspected LightGBM's categorical
handling was overfitting 34 levels and added categorical shrinkage. It moved the number
from −0.0038 to −0.0031 and changed nothing material, so it was reverted rather than kept
with a justification the experiment had refuted.

**What the models do find**, on the contested subset:

* Called strike is almost entirely location — AUC 0.985 from plate position and the
  batter's own zone alone. The count is worth +0.0134 log loss (umpires do widen on 3-0),
  pitch shape a further +0.0030.
* Contact is where the *batter* matters most: adding rolling batter and pitcher priors is
  worth +0.0163 log loss and +0.022 AUC, the largest single rung in the whole layer.
* Field out is almost entirely how the ball was struck. AUC 0.867 from exit velocity,
  launch angle and spray angle.

**Four new reconciliations**, all passing: the pitch grain partitions exactly into taken
and swung-at with no overlap (660,373 against silver's 660,373, 0.30% neither — hit
batsmen and pitchouts); a taken pitch in the ABS zone is called a strike 95.8% of the time
against 10.6% outside; swings make contact 87.0% inside against 64.1% outside; and no
batted ball is scored as both a home run and an out, which is what keeps L2 from
double-counting the same ball.

**39 of 39 reconciliations pass. 952 tests.**

### What Phase 8 actually delivered

xHR: calibrated home run probability per batted ball, over 114,736 batted balls and
5,152 home runs. LightGBM, chosen because it supplies both the monotonic constraints
CLAUDE.md requires and exact TreeSHAP without a second dependency.

**The headline number, on the contested subset:**

```
specification          log loss    Brier      AUC
contact                 0.36586   0.11549   0.9086
+ park                  0.33548   0.10480   0.9245
+ carry index           0.32780   0.10196   0.9280
+ raw weather           0.32643   0.10170   0.9284
```

**Every metric is reported twice, because pooled over all batted balls they are a lie
of omission.** 83% of batted balls sit outside any plausible home run window and carry
a 0.12% home run rate; a model earns an AUC of 0.993 by putting those at zero, which is
true and is not skill. The contested subset — where the contact baseline predicts
between 0.01 and 0.99 — is 8,008 balls at a 37% home run rate, and it is where the
model is actually being asked a question. The mask comes from the baseline alone, so
every rung is scored on identical rows.

**The environmental delta, stated plainly: carry index is worth +0.0077 log loss and
+0.0035 AUC over park identity alone.** Real, and small, exactly as CLAUDE.md predicts.
Swept across its observed range of 92 to 108 it moves mean home run probability from
3.35% to 5.63% — 2.3 percentage points.

**The negative result, per rule 5: the raw weather terms add almost nothing on top of
the carry index.** Wind, temperature and air density beside the index are worth a
further +0.0014 log loss and +0.0004 AUC, which is noise at this sample size. That is
the Phase 6 engine earning its place: it already integrates those quantities into the
distance a ball actually flies, and re-supplying its own inputs adds no information.
The deployed model is therefore `contact_park_carry`, two environmental terms rather
than five — and because no feature is computed from another, its SHAP values are
attributable, which is what Phase 11 needs.

**Sweeping wind while holding carry fixed produces a NEGATIVE wind effect.** It is not a
finding. Carry index correlates 0.854 with wind because it is computed by flying a ball
through that wind, so the sweep asks the model about a combination that does not occur.
This is why the raw terms are not in the deployed model.

**The bug the control group caught.** Closed-roof games were being fed outdoor weather.
Open-Meteo measures the sky above the stadium and the ball is indoors underneath it, so
424 games — 21,649 batted balls, 19% of the sample — carried an outdoor wind with a
5.2 mph standard deviation into a building whose roof exists to exclude it. The catalog
names closed-roof games as the control group for exactly this reason and it worked.

The correction is sourced, not assumed: MLB publishes its own conditions for those
games, averaging 72.0°F and 0.14 mph against Open-Meteo's outdoor 82.2°F and 6.9 mph.
A third view, `env_`, now carries what the ball actually flew through — outdoor
observations for an open-air game, MLB's reported indoor conditions with zero wind
under a closed roof. `obs_` and `fc_` are untouched beside it. Indoor humidity is
published nowhere, so the outdoor value is substituted and the substitution is flagged
per row rather than hidden. Fixing this raised the carry index's gain over park by 26%.

**Calibration, and a second defect it exposed.** Deciles are required and are reported,
but on this target eight of the ten sit at zero, so fixed probability bands are reported
underneath. Those showed the raw model underpredicting by a factor of two through the
middle of the range — 0.072 predicted against 0.152 observed. Tolerable for ranking and
fatal for everything downstream, since L2 composes these as probabilities and L3
subtracts them from reality. An isotonic map (pool-adjacent-violators, hand-rolled,
no new dependency) is now fitted on the most recent quarter of each training window and
applied forward. Worst remaining gap is 0.045, and every other band is inside 0.005.

The calibrator is fitted walk-forward like everything else. A calibrator fitted on its
own validation set is the same leak as a model fitted on it, and it flatters precisely
the metric that would otherwise expose it.

**Artifacts:** `data/models/xhr/` holds the manifest (git SHA, dirty flag, feature list,
date range, hyperparameters, per-fold metrics), 69,659 out-of-sample predictions with
raw and calibrated columns side by side, the reliability tables, and per-prediction SHAP
contributions. SHAP decomposes the RAW score — that is what the trees produce — and the
isotonic map is monotone, so it moves the level without disturbing the ordering the
attribution describes.

**35 of 35 reconciliations pass. 939 tests.**

### What Phase 7 actually delivered

The gold feature store, and the moment rule 3 stopped being aspirational. The leakage
suite has skipped since Phase 0 because nothing was registered under it. **It no longer
skips**: 17 features are registered, and every one is run twice per test, once on a frame
containing rows at and after `as_of` and once with them deleted, with the two answers
required to be identical. The suite also now proves it can fail, by running a deliberately
leaky feature through the same comparison.

**Two implementations of the same thing, and a check that they agree.** `features/rolling.py`
holds one function per feature, each taking `as_of`, each covered by the leakage suite —
those are the specification. `features/build.py` computes them all at once with expanding
sums, because calling the definitions per entity per game would be quadratic over 170,000
plate appearances. `envbot parse verify` checks 400 values from the store against the
registered definitions and requires exact agreement.

That check earned its place immediately: it caught my contact-quality definitions averaging
over every pitch carrying a value rather than over batted balls. Expected wOBA is populated
on strikeouts and walks too — it is a plate-appearance value, not a batted-ball one — so the
definitions disagreed with their own docstrings. The store was right.

**The window closes at the previous game, not the previous event.** Shifting by one event
would leave the rest of the same game in scope, so the third plate appearance of a game
would see the first two. Those have not happened when a pre-game prediction is made.

**Tables built:** batted_ball (114,736, the xHR training grain), batter_game (45,828),
pitcher_game (19,139), park_game, game_conditions, batter_condition_split (151,654 cells)
and league_condition_split.

**What the splits say.** Home run rate per batted ball rises monotonically with temperature,
from 3.0% in cold to 4.9% in hot; falls with air density, 4.7% thin against 3.2% dense; and
rises with wind, 3.4% strong-in against 4.8% strong-out. Distance moves the same way in all
three.

**And exit velocity does not move at all** — the largest spread across any atmospheric
dimension is 0.73 mph. That is the project's best placebo and it passes. Exit velocity is
measured at contact, before the ball has flown through anything, so a real flight effect
must leave it flat while moving distance and home run rate. Had it tracked air density, the
effect would have been a leak or a calibration artefact rather than physics, exactly as the
catalog warned. It is now a standing check.

**33 of 33 reconciliations pass.**

### What Phase 6 actually delivered

The drag and lift coefficients are no longer required arguments with no default. They are
**measured**, from 658,252 pitches of the 2026 season, using the method in Hall and Nathan
(2009), *Determining the Drag Coefficient from PITCHf/x Data*. Statcast publishes the same
nine-parameter fit that paper works from, so every pitch is a direct measurement — and the
air density is this project's own, computed per game from station pressure, which the
paper names as a significant error source when a nominal value is used.

- **Drag** is a shallow U in speed, the drag-crisis signature: 0.353 at 70 mph, a minimum
  of 0.336 at 87, back to 0.347 at 100.
- **Lift** saturates in the spin factor, Cl = 0.396·S/(0.221+S), R² = 0.980 against binned
  means. A linear form manages 0.596, so the saturation is real.
- **Validated end to end.** Integrating 4,000 held-out trajectories from release and
  comparing the predicted plate crossing to the observed one gives a median error of
  0.2 inches horizontally and 0.1 vertically over a 55-foot flight, with 90% inside about
  one ball width. CLAUDE.md said if the engine cannot reproduce this it will not reproduce
  carry. It reproduces it.

**Lift was fitted only on four-seamers, sinkers, changeups and splitters**, which convert
nearly all their spin into Magnus force. Measured lift per unit spin factor runs 0.91 to
1.01 for those against 0.28 for a slider, whose spin is largely gyroscopic and produces no
Magnus force at all. Fitting across all pitch types gives a curve that dips at S=0.25,
which is the pitch mix and not physics. The fitted relation is therefore Cl of the
**transverse** spin factor, which for a batted ball is nearly all of it.

**The honest limitation, and why Phase 6 ships an index and not a distance.** A batted ball
spends about 77% of its flight outside 68–98 mph, the range pitches occupy and therefore
the only range the coefficient could be measured over. The engine flies a fly ball some 15
to 20 feet further than the observed home run landing distance as a result, and I did not
fit three free parameters against fifteen cells to paper over that — it would be
curve-fitting, not physics. What I did instead was test whether it matters: sweeping the
unmeasured low-speed drag across its whole plausible range moves absolute distance by
21 feet and moves the **carry index by about one point**, because a ratio cancels what is
common to numerator and denominator. The index survives the uncertainty. A distance would
not, so none is reported.

The low-speed rise is anchored on the textbook subcritical sphere value of about 0.5 near
40 mph, a physical choice rather than a fit to observed distances.

**Carry indexed for 2,243 games.** Every park averages exactly 100 by construction, the
index correlates negatively with air density and positively with wind out to centre, and
the observed range is roughly 91 to 108. Coors on a calm day reads 108; a 10 mph wind
blowing out is worth about the same.

**29 of 29 reconciliations pass.**

### What Phase 5 actually delivered

Solar geometry at the event grain, computed for 832,237 plate appearances, pitches and
first pitches. The NOAA algorithm has been sitting in `physics/solar.py` since Phase 0;
this is the boundary that feeds it park coordinates and timestamps.

**The headline finding: the scheduled day/night flag is nearly useless, and the data says
so.** 46% of plate appearances in scheduled *night* games happen in daylight, because most
night games start before sunset. 1,375 of 2,245 games began in daylight and ended after it.
Within-game altitude drops reach 70 degrees. A game-level value, or the flag, is constant
within a game and therefore blind to all of it.

- **Per event, not per game.** Positions are solved once per distinct park-minute — the sun
  moves a quarter degree a minute, so finer is noise — which collapses 832,237 events to a
  fraction of that many computations and runs in about a second.
- **Sun altitude, azimuth, and bearing relative to the park's own axis**, plus the
  catalog's bins for each.
- **Only 3,779 plate appearances have the sun within 45 degrees of centre field.** Rare by
  design: MLB Rule 1.04 orients parks to avoid exactly that.
- **`envbot sun <park>`** prints the hour-by-hour walk, which is the quickest way to see
  what a game-level value would miss.

**Shadow state is still not computed, and that is the right answer.** Whether the shadow
line has reached the plate depends on rim height and its distance from home, and neither is
sourced. What is stored instead is `sun_shadow_length_ratio`: the feet of shadow cast per
foot of structure height, which is pure trigonometry, park-independent, and exactly the
factor a rim height would be multiplied by once someone sources one.

**27 of 27 reconciliations pass.**

### What Phase 4 actually delivered

Weather joined to every game, and run through the physics engine. This is where the first
three phases pay off: the stadium bearing turns a compass wind into a wind that blows out
or in, and the physics module turns temperature, station pressure and humidity into the
air density that sets drag.

- **Ingest.** Both endpoints, one request per park-season, rate limited to 1 req/s.
  313,632 hours over 33 parks, 4.5 MB.
- **Air density computed for 2,243 of 2,245 games.** Range 0.946 to 1.302 kg/m³, thinnest
  at Coors Field and densest at Oracle Park — a 19% spread, which is the elevation effect
  this project exists to measure.
- **Park-relative wind for 2,235 games.** The ten without it are neutral sites with no
  sourced bearing, and they carry nulls.
- **Observed and forecast kept side by side**, `obs_` and `fc_`, never merged.
- **First-pitch values and a three-hour game-window mean**, with wind direction averaged
  as a vector rather than as a number.

**Three independent validations, none of which had to work:**

1. Open-Meteo's grid-cell elevation agrees with the stadium table for all 33 parks.
2. Temperature agrees with MLB's own reported weather to a median of 1.6°F across 1,643
   open-air games, from two entirely unrelated sources.
3. The park-relative wind agrees with MLB's own park-relative call on 86% of games with
   2 mph or more of out-or-in component, rising to 92% above 10 mph, correlation 0.82.
   That single check exercises the Phase 1 bearing, the Phase 0 wind resolution, the
   Phase 2 weather-string parser and Open-Meteo all at once.

**Season parsed:** 24 of 24 reconciliations pass.

### What Phase 3 actually delivered

Baseball Savant Statcast joined onto the pitch grain, which is what makes
actual-minus-expected an environmental residual rather than a guess.

- **Ingest.** Day-chunked, rate limited to 1 req/s, archived as gzipped CSV. Any response
  near the 30,000-row cap is refused rather than archived, since a truncated file in an
  immutable store is a permanent, silent hole.
- **Explicit schema.** 109 columns pinned to pandas nullable dtypes, 10 dead columns
  dropped. A column the export gains is kept and reported, not discarded.
- **The realignment.** Savant counts awarded calls in its pitch numbering and GUMBO omits
  them. Joining on Savant's own number is wrong for every pitch after the first awarded
  call in a plate appearance; the realigned join is exact.
- **What it adds:** expected batting average, slugging and wOBA; barrel classification;
  fielding alignment; run and win expectancy; bat speed, swing length and attack angle;
  arm angle; rest days.
- **Spray angle**, in both the wind-facing and pull-facing forms, with the coordinate
  origin validated against where the ball actually went.
- **Free validation.** Savant's `n_thruorder_pitcher` agrees with our derived times
  through the order on 100% of joined pitches, and its count and out fields agree to
  within 0.05%.

**Season joined:** 662,529 Statcast rows over 170 game days, 146 MB archived. Every one of
660,373 pitches joins — 100.000% — with zero call-code disagreements. 18/18 reconciliations
pass.

### What Phase 2 actually delivered

The full 2026 regular season out of the MLB Stats API, archived, parsed and joined.

- **Ingest.** Season schedule in one request (2,458 games). Rate-limited GUMBO feed
  backfill; a completed game is immutable so an archived final is never refetched.
- **Bronze,** 1:1 with raw: games, plays, pitches, challenges, players, lineups,
  officials, runners, actions. Reads only from `data/raw/`, so a parser fix is a
  reprocess, not a re-scrape.
- **Silver:** weather parsed, roof state derived, stadium table joined, and the game
  state the feed only publishes as an end-state reconstructed by walking each game.
- **ABS challenges are fully modelled.** Every challenge, the call the umpire actually
  made, and challenges remaining on each side before every pitch. The running state
  reconciles exactly with the feed's own end-of-game totals.
- Weather parser covering all eight wind directions plus None, Varies and Calm, with
  unparseable strings logged and never defaulted.
- 100 new tests over committed fixtures; no network in the suite.
- `envbot parse verify`: fourteen reconciliations over the whole season, each comparing
  a derived value against a separate statement of the same fact. This caught two things no
  single-game test could: the play-level challenge bug, and the extra-innings challenge
  grant that is documented nowhere.

**Season actually parsed:** 2,245 games, 170,393 plate appearances, 660,373 pitches,
9,714 ABS challenges, 229,925 runner movements. All fourteen checks pass.

**The three derivations that matter**, none of which are recoverable downstream:

1. The count **before** each pitch. The feed publishes the count after.
2. The **base-out state and score before** each plate appearance. The feed publishes
   the state it ended in, which already contains the outcome being modelled.
3. The **umpire's original call**. The feed publishes the call that finally stood, so
   accuracy computed from it is post-challenge accuracy.

### What Phase 1 actually delivered

30 parks in `reference/stadiums.csv`, sourced rather than typed from memory.

- Ingest adapter for the MLB Stats API venues endpoint: rate limited, responses archived
  verbatim under `data/raw/`, rebuild costs no requests
- **Bearings for all 30 parks.** This was the field I expected to leave null; MLB publishes
  it as `location.azimuthAngle` and it was hiding behind the `hydrate` parameter
- Coordinates, elevation, IANA timezone, roof, surface, capacity and five distance markers,
  all 30 of 30, with feet converted to meters at the boundary
- An independent cross-check on every bearing, with disagreements surfaced rather than
  averaged away
- A validator that catches the failure modes that would otherwise be silent: an
  unconverted feet value, a fixed UTC offset, mislabelled distance markers, a duplicate
  venue, a `todo_verify` field that holds a value
- A Parks view in the dashboard, and 36 tests over committed fixtures

**Not sourced, null in every row:** wall heights, foul territory, humidor status, opened
season. The MLB API does not publish them.

**Two bearings disputed:** Target Field and Tropicana Field disagree with the independent
source by 39° and 46°. The MLB value is retained and flagged. Resolving them means
measuring from an aerial image.

### What Phase 0 actually delivered

- `uv` + Python 3.12 project, ruff, mypy (strict on `physics/`), pytest with markers
- Four layer packages with the import order enforced by a test, not by convention
- A physics core that is real, not stubbed: humid-air density, barometric pressure,
  park-relative wind decomposition, NOAA solar position, RK4 flight integration
- Empirical coefficients that are **not** sourced (drag Cd, lift Cl, stadium roughness) are
  required arguments with no default, so they cannot be silently guessed
- The `@feature` decorator, which rejects a bad `as_of` signature at import time
- `tests/test_leakage.py`, including a codebase scan that fails on any shuffled split
- `tests/test_physics_purity.py`, an AST walk that fails on I/O, network, config reads or
  module state inside `physics/`
- The statistic catalog, the generated `docs/STATISTICS.md`, and the dashboard
- `reference/stadiums.csv` as schema-only, with the Phase 1 sourcing procedure

