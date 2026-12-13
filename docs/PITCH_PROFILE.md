# Pitch type and location profiles

How a batter or pitcher fares by what was thrown and where it crossed. Built on the
existing Statcast pitch grain — 660,373 pitches for 2026, joined to GUMBO on a realigned
pitch number (see CLAUDE.md, *Learned quirks*).

```
envbot profile build          aggregate every slice into gold.pitch_profile
envbot profile show <name>    one player by pitch type and by location
```

Dashboard: **Pitch type & location**. Deep-linkable as
`#profile&player=<id>&role=batter&hand=R&metric=xwoba`.

## The location model

Two coordinate systems, because they answer different questions.

**Discrete bands**, middle outward, scaled to *each batter's own* `sz_top`/`sz_bot`:

| band | outer limit | meaning |
|---|---|---|
| heart | 0.67 | inner two thirds of the zone in each axis |
| shadow | 1.33 | straddles the boundary, a third of the half-zone either side |
| chase | 2.00 | outside the zone and still reachable |
| waste | — | beyond |

Banding is **Chebyshev**, not Euclidean: the strike zone is a rectangle, and a radial
measure would rank a pitch a foot off the plate at belt height as closer to the middle
than one that clipped the top.

The constants are **ours** and are stated rather than implied. They reproduce the shape of
Savant's published attack zones but are not claimed to be byte-identical, because the CSV
does not publish the cuts and a number that cannot be checked should not be presented as
sourced. Savant expresses its bands in absolute inches against a nominal zone; applied to a
real batter that mis-bands the tails of the height distribution, which is exactly where an
approach difference would show up.

**Validated against an independent field.** `in_abs_zone` is computed in `parse/silver.py`
from the ABS rulebook zone, with no knowledge of these bands:

```
heart    100.0% in the ABS zone
shadow    50.6%
chase      0.0%
waste      0.0%
```

Shadow at 50/50 is the strongest single confirmation the band is centred on the edge.

**Continuous polar**, the *Rings* view: `radius` in half-zones from the middle, `theta`
in degrees counter-clockwise from catcher's-view right. Theta is stored **raw** — not
flipped for a left-handed batter — because "inside" is a display concept, and baking it in
makes two players' numbers incomparable without knowing which convention each was written
under. The rings match the discrete bands so the two views cannot disagree on the same page.

25 bins: the heart as one cell, then three rings of eight. The middle is **not** sliced —
at the centre of the zone the angle is meaningless and eight wedges there would invent a
distinction the geometry cannot support.

### Which side is "inside"

Settled from **hit-by-pitch**, where the ball is unambiguously on the batter's own side:

```
left-handed batters  hit at plate_x  +1.97 ft
right-handed batters hit at plate_x  -1.90 ft
```

So positive `plate_x` is inside to a left-hander. Confirmed independently by where pitchers
actually work — mean location is −0.145 for left-handers and +0.162 for right-handers, the
opposite of where each stands, which is the outer half. Both are pinned by tests: getting
this backwards would mirror every left-hander's chart while leaving every number in it
correct.

Wedge boundaries sit **on** the axes, so each wedge is one octant running from an axis to
the next diagonal, never centred on either. Naming by dominant axis alone would give two
wedges the same name, so each carries which half it covers — "in, upper", "up, in half".
All eight are distinct for both hands and mirror between them.

### Switch hitters

76 of 659 batters bat both ways, so the player's own hand is **not** constant. It is
constant *within a hand split* — a switch hitter bats left against a right-hander — so the
mode within the group is exact for every split except the pooled one. A `switch` flag rides
along, and the pooled view says plainly that there is no single "inside" and to pick a
pitcher hand.

A suppressed cell is **hatched**, never left blank. Transparent reads as a rendering gap and
a solid colour reads as a low value; both are claims the data does not support.

## The denominators

Five rates over five different populations. Using the wrong one produces a number that
looks entirely reasonable.

| metric | denominator | floor |
|---|---|---|
| swing rate | every pitch | 15 pitches |
| whiff rate | **swings** | 15 swings |
| chase rate | pitches **outside the zone** | 15 |
| wOBA, xwOBA | **plate appearances** | 10 PA |
| contact quality | **batted balls** | 8 BIP |

Below the floor the value is `null` and the UI renders a dash. A dash is not a zero.

### Expected wOBA comes in two readings

`estimated_woba_using_speedangle` is a **plate-appearance** value. Savant populates it on
strikeouts, walks and hit batsmen as well as on contact — 54,032 of the 168,138 populated
pitches here were never hit. Both readings are carried:

- `xwoba` — the standard PA-level figure
- `xwoba_contact` — batted balls only

They diverge most out of the zone, and the divergence is a trap. Yordan Alvarez shows a
`waste` xwOBA of **.445**, which reads as though he hits waste pitches well. He does not:
`xwoba_contact` out there is suppressed for too few batted balls. The .445 is walks. A
waste pitch that ends a plate appearance usually ends it with ball four.

```
band      n    xwOBA(PA)   xwOBA(contact)
heart    441      0.565         0.629
shadow   868      0.385         0.448
chase    692      0.403         0.448
waste    418      0.445            --
```

### wOBA's denominator is not the plate-appearance count

For Alvarez, `gold.batter_season` reports 638 PA and `woba_denom` sums to 604. The gap is
intentional and is two things: wOBA excludes intentional walks by definition, and an
intentional walk is **awarded, never thrown**, so `parse/statcast.py` drops those rows and
the plate appearance has no pitch on the joined grain at all. League-wide the gap is 1,756
of 169,971, about 1%, which is the intentional-walk rate.

## Validation

League-scale values, all landing where they should:

```
wOBA            0.3255        swing rate      0.4766
xwOBA           0.3148        whiff/swing     0.2282
barrel rate     0.0770        chase rate      0.3386
sweet spot      0.3523        avg EV          88.05
RV/100         +0.0037
```

**RV/100 at +0.0037 is the sharpest of these.** Run expectancy is zero-sum across all
pitches, so the league total must come out at zero, and nothing in the aggregation forces
it to.

Chase (33.9%) and in-zone (39.6%) sit a little off Savant's published figures because the
zone here is the **ABS rulebook zone**, which is tighter than the 17-inch plate Savant's
`zone` field uses. More pitches therefore count as out of zone. That is a definitional
difference, not a discrepancy.

**Two implementations, and a check that they agree.** `metrics_for()` is the per-slice
definition; `_prepare()` / `_finalise()` is the vectorised aggregation that actually builds
the table, 6 seconds against ten-plus minutes for the nested form. They agree to 1e-9 on
all sixteen metrics.

## The 2025 → 2026 plate plane

The claim: from 2026, `plate_x`/`plate_z` are measured at mid-plate for ABS alignment,
where through 2025 they were front-of-plate.

**Tested against the archived 2021 season, and not visible in this data.**

```
pitch   2021 plate_z   2026 plate_z    delta    2021 |x|   2026 |x|
FF          2.7361        2.7910      +0.0550    0.6200     0.5803
SI          2.3077        2.3611      +0.0534    0.6781     0.6242
SL          1.8797        1.8396      -0.0402    0.7499     0.6911
CH          1.8229        1.7715      -0.0515    0.6900     0.6827
CU          1.8290        1.7619      -0.0671    0.7024     0.6506
```

Moving the plane 8.5 inches toward the catcher can only push `plate_z` **down** — gravity
acts in one direction. Four-seamers and sinkers went **up**. And `|plate_x|` shrank for
every pitch type, where a deeper plane would grow it as horizontal break continues.

What did change is the zone itself: `sz_top` 3.386 → 3.215 and `sz_bot` 1.574 → 1.622,
which is the ABS definition (53.5% and 27% of batter height) replacing the human-called
estimate. Every location in this module is measured against the batter's own zone, so that
redefinition is absorbed rather than mixed in.

**Honest limit.** Two seasons five years apart cannot separate a plane change from five
years of pitching behaviour, and the ordering of the deltas by pitch speed is consistent
with *some* small geometric component. What can be said is that no uniform plane shift is
present, and the differences are better explained by ABS-era location behaviour.

Rows carry a `location_plane` flag regardless, so a future season that does move the plane
can be marked without rewriting history. It is recorded, not asserted.
