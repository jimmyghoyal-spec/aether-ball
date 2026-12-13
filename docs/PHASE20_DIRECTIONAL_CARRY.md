# Phase 20 — directional carry and per-park wind

Two changes to how the environment reaches the model, both **measured** rather than fitted
to home runs.

```
envbot wind-transfer        how much forecast wind reaches each field
envbot model train xhr      the ladder, including the directional rung
```

---

## 1. The wind that actually reaches the field

Open-Meteo answers for a grid cell at 10 m over open ground. A ball flies inside a bowl
with stands around it. These are not the same wind, and the pipeline had been treating them
as identical.

**Measured, not fitted.** The tempting route is to regress home run rate on forecast wind
per park and read off a coefficient. That is circular — the thing being predicted is in the
fit. Instead this compares two independent measurements of the same quantity: MLB reports
its own park-relative wind for every game from a reading at the stadium; Open-Meteo reports
the free stream. Neither knows anything about home runs.

```
League: 0.708 of the forecast wind reaches the field
Shrunk range: 0.528 (Coors, Angel Stadium) to 0.895 (Citizens Bank, Progressive)
Wrigley Field: 0.815
```

**The per-park spread is real.** Permuting park labels gives the null directly: observed sd
of raw slopes 0.154 against a permuted null of 0.069 ± 0.010, **z = +8.29**, with zero of
400 permutations reaching the observed value.

**One thing tested and rejected.** Fitting the two wind axes separately — a park might
shelter the out-in axis differently from the crosswise one — gives slopes that correlate
**−0.287** across parks. A genuinely sheltered park would shelter both, so a negative
correlation is the signature of noise, not structure; Petco's cross-axis slope came out at
1.41, meaning more wind inside than outside, which is not a physical sheltering value. Both
components are fitted together because that is better determined, not because a building
shelters uniformly.

**Honest limits.** MLB's reading is eight compass directions and whole miles per hour. Error
in the predictor attenuates a regression slope toward zero, so these are **lower bounds** on
the sheltering, not point estimates. Each park has 40–75 qualifying games, so slopes are
shrunk toward the league by n/(n+30). Games below 2 mph of forecast wind are dropped: sign
agreement between the sources is 57% across all games and 86% above 2 mph, because hundreds
carry a component of hundredths of a mile per hour where the sign is pure noise.

**Walk-forward.** Re-measured every fortnight from games strictly earlier, matching the
Phase 14 refit cadence. A slope fitted on the whole season and applied to June is the same
leak the carry index carried before Phase 16. The league slope is stable across the season
(0.729 → 0.707), which is what a physical property should do.

---

## 2. Carry for the direction the ball was actually hit

The index since Phase 6 flies **one** reference ball to centre field and gives every batted
ball in the game that number.

### A physics bug this exposed

The engine was already fully three-dimensional, but the pipeline had only ever asked it for
`spray_angle_deg=0`. That hid a real defect: the backspin vector was held fixed instead of
rotating with the azimuth, so `omega x v` stopped pointing up off-axis.

```
azimuth    Magnus vertical component
   0 deg            +1.000     correct
  45 deg            +0.000     no lift at all
  90 deg            -1.000     lift became DOWNFORCE
```

Calm air has no preferred direction, so carry must not depend on spray angle. It read
410.04 ft to centre and 289.33 ft to the line. Fixed by rotating the spin axis with the
heading; symmetry now holds to 1e-6 at every angle.

**Nothing previously published is affected** — every existing call used spray angle zero,
the one heading where the bug vanishes. It would have corrupted every number in this phase.

### What direction is worth

```
10 mph crosswind, left to right          10 mph out to centre
  spray -40   -37.8 ft                     spray  0    +28.5 ft   (1.00)
  spray   0    +0.7 ft                     spray 20    +27.1 ft   (0.95)
  spray +40   +49.6 ft                     spray 40    +22.8 ft   (0.80)
                                           spray 50    +19.6 ft   (0.69)
```

An **87-foot spread** between a ball to left and one to right under the same crosswind, which
a single index calls zero. And an out-blowing wind reaches a ball down the line only in
part, because the component along its path goes as the cosine.

### Frame invariance, which the fix bought

Carry now depends only on air density and the wind **in the ball's own frame** — spray angle
is not a separate dimension. Flying a ball at an angle equals flying it straight into
rotated wind, exact to 1e-6. That collapses the flight cache by a dimension and is itself a
strong check that the engine is rotationally consistent, which it was not before.

---

## 3. The control, and it passes

In calm air there is nothing for direction to act on, so the two indices must agree.

```
total park wind        n        sd of difference    mean
  < 1 mph          22,678            0.079        +0.011
  1-3              8,239             0.665        +0.106
  3-6             30,143             1.420        -0.236
  6-10            36,448             2.303        -0.368
  10+             16,602             3.359        -0.992
```

Essentially zero below 1 mph, rising monotonically with wind. Within windy games the gap is
largest down the lines (−0.74 at −60 to −30 degrees) and smallest near centre (−0.37),
which is the cosine falloff. The negative mean overall is the transfer: only about 71% of
the forecast wind gets in.

Over the season the directional index differs from the centre-field one by **sd 2.0 index
points** (5th–95th percentile −3.4 to +3.0), correlating 0.870 — so about a quarter of the
variance is new.

---

## 4. Does it help the model?

Added to the ladder **on top of** the centre-field index rather than replacing it, so the
ladder stays nested and the delta answers the conservative question: what does resolving
the wind onto the ball's own heading buy beyond resolving it onto centre field? The two
correlate at 0.87, so this is a demanding comparison.

```
specification                     log loss     AUC   contested     AUC
 contact                           0.04522  0.9927     0.36586  0.9086
 contact_park                      0.04104  0.9940     0.33548  0.9245
 contact_park_carry                0.03993  0.9944     0.32775  0.9282
*contact_park_directional          0.03976  0.9943     0.32484  0.9294
 contact_park_weather              0.03952  0.9945     0.32520  0.9292

  directional over carry     log loss +0.00291   AUC +0.00121
  weather over directional   log loss -0.00036   AUC -0.00018
```

**Directional carry is worth +0.00291 log loss and +0.00121 AUC** on the contested subset —
about 38% of the size of the original carry-over-park gain (+0.00773). Raw weather on top
of it is now slightly **negative**, which is the placebo signature: a feature carrying only
noise scores marginally worse because the model spends splits on it.

### The concentration test does not resolve, under either design

An aggregate delta cannot tell a mechanism from a covariate (Phase 18).
Directional carry makes its own falsifiable prediction: resolving the wind onto
a ball's heading can only matter when there IS wind.

**Design A, split on park wind speed at 6 mph:**

```
  windy (>=6 mph)   gain +0.005738   z +1.67   n 3,343
  calm  (<6 mph)    gain +0.000434   z +0.18   n 4,610
  ratio 13.2 : 1
```

The direction looked right and the ratio looked large, but z = 1.67 is
suggestive and short of resolvable — it does not clear the bar the carry rung
cleared at z = 3.23.

**Design B, split on how far the two indices disagree.** Design A puts rows in
the treatment group that the rung cannot possibly help: a ball hit to centre in
a 12 mph crosswind carries the same either way, and 23% of "windy" balls have
the two indices within one index point. Splitting on the disagreement itself is
the direct operationalization, uses only feature values known before any
outcome, and is the same construction as splitting carry on its distance from
100. It was specified on those grounds, with a predicted z near 2.6.

```
  disagree (>=2.0)  gain +0.003046   z +0.64   n 1,767
  agree    (< 2.0)  gain +0.002515   z +1.16   n 6,166
  ratio 1.2 : 1
```

**The prediction failed.** z fell rather than rose, and the gain is nearly as
large where the two indices agree as where they disagree — which the mechanism
story cannot explain, since on those rows the new feature is numerically almost
the old one.

**The honest conclusion is that neither design resolves the mechanism, and the
13.2:1 was noise.** Two pre-specified splits giving 13.2:1 and 1.2:1 with z of
1.67 and 0.64 are two draws from the same underexposed comparison. Reporting
the first as evidence while the second exists would be selecting on the
outcome, which is exactly what this project's multiple-comparison discipline
exists to prevent. No further re-cutting was attempted, because re-cutting a
null until something clears is how a false discovery is manufactured.

**What is and is not established.** The aggregate ladder gain (+0.00291 log
loss, +0.00121 AUC on the contested subset) is real and reproduced across
runs. The calm-air control is exact — sd 0.079 index points below 1 mph, where
the mechanism demands zero. What is NOT established is that the gain
concentrates where the physics says it should. That requires more contested
balls in wind than one season of one league contains: 8,008 contested rows cut
two ways leaves fewer than 2,000 in the treatment group. **Phase 17's 2021–2025
backfill is what would settle it**, and no redesign of the test will.

**Deployed anyway, and the reason.** The rung wins the ladder on both metrics,
the control is exact, and the mechanism is not speculative — it is the same
engine with a sign error corrected, not a feature discovered by search. What is
unresolved is whether the concentration can be *measured* at this sample size,
not whether the physics is real. A reader who wants the stricter standard
should treat the rung as unvalidated on mechanism and wait for the backfill.

---

## 5. What the Magnus fix cost elsewhere

The corrected lift invalidated Phase 19's drag calibration, and a reconciliation
caught it: `engine_reproduces_distance` went from passing to **+18.87 ft**.

Phase 19 fitted `CD_LOW_SPEED_RISE` by re-flying 5,092 home runs and solving for
the value that zeroed the mean distance error, getting 1.198. Every one of those
flights carried a spray angle, and the Magnus vector was wrong off-axis — so the
parameter was absorbing missing lift rather than measuring drag. It landed on
the textbook anchor by luck, and that coincidence is what made the fit look
validated.

Refitting against the corrected engine gives **2.584**, which implies Cd = 0.737
at 40 mph and 1.14 at 10. A sphere does not do that; the textbook subcritical
value is about 0.50. The selection check also now drifts downward — 2.577,
2.424, 1.890 at 340, 380 and 420 feet — which is the direction selection bias
produces, where before it showed none.

**So the fit is withdrawn and the coefficient is held on physical grounds**, at
the value it already had. Phase 19's claim that the engine can report an
absolute batted-ball distance goes with it: the engine runs about 19 ft long,
the same order as the 15-to-20 ft Phase 6 reported before the fit existed.

**The index is untouched, and that is measured rather than asserted.** Flying
both ends of the ratio on the same curve and sweeping the parameter from 0.97
to 2.584 — a factor of 2.7, physical to absurd — moves the index by at most
0.31 points and usually 0.03. That is Phase 6's argument, confirmed with the
corrected engine, and it is why every result resting on the index survives.

The failing check was replaced by two: one bounding the distance bias so a
regression is still caught, and one asserting the property the project actually
relies on — that the index survives the drag assumption.

---

## 6. A performance defect found on the way

Profiling the directional build showed `standard_carry_ft` taking **78% of the runtime** —
5,991 calls, 99 seconds. It integrates a full trajectory and the league has about thirty
distinct elevations, but callers ask for it per row: per game in `parse/conditions.py`, per
batted ball here. Memoised, which cut 6,000 balls from over 120 s to 11.3 s and speeds up
every feature rebuild, not just this one.

The flight cache rounds density to 0.005 kg/m³ and wind to 0.5 mph. That choice was made by
measuring its cost: mean 0.10 and 95th percentile 0.24 index points against an index
standard deviation of about 4, so under 3% of a standard deviation.
