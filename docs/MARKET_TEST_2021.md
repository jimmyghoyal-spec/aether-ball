# Does the system beat the closing line? A pre-registered test on 2021

Written 2026-12-10, before any of the 2021 closing lines were joined to a
prediction. Committed before the results exist, so the design cannot have been
chosen to fit them.

## Why this test, and why 2021

Every earlier claim in this repository that the system beats the sportsbooks
was scored against a market the code built itself: a shrunken copy of the
model, or a smaller model trained on a subset of the same features. Those
claims are retracted. No real sportsbook price had ever been compared with a
prediction.

The public closing-line archive (sportsbookreviewsonline.com) covers seasons
through 2021, and 2021 is the one prior season this project has fully archived
(GUMBO, Statcast, both weather endpoints). So 2021 is the only season where a
real test is possible.

## Data

- Closing moneyline and closing total, with the over and under prices, from
  `data/raw/sbr_odds/2021/mlb-odds-2021.xlsx.gz` (archived verbatim, sha256 in
  the meta file).
- Regular season only. The archive's rows are joined to MLB game ids by date,
  teams and doubleheader order. **The join is accepted only if the archive's
  final score matches MLB's for every joined game**; any mismatch fails the
  test rather than being dropped.
- Weather is the FORECAST (`fc_`), never the observation.

## The one thing the system has shown that might be priced wrongly

Pre-game carry flags: a game whose forecast carry index sits in the top or
bottom tenth of its park's own earlier games (minimum 20), from
`anomaly.flags.flag_games`, unchanged. In 2026 these separated home runs by
+0.64 per game at z = 3.19. The question is whether the market already knew.

## Tests, in order of priority

**T1 (primary).** On flagged games: bet the OVER on "carries" and the UNDER on
"holds up", at the closing total and closing price. Pushes are excluded.
Fixed domes are never flagged. A flag at a retractable park stands only if the
roof was open.

- Score: wins minus the sum of the devigged closing probabilities for the side
  taken, divided by the square root of the sum of p(1 - p). This is z against
  the market's own view.
- Also reported: profit per unit staked at the closing price.

**T2.** Over all eligible open-air games, regress the residual (actual total
runs minus closing total) on the forecast carry index. If the market prices
the weather fully, the slope is zero.

**T3.** Moneyline. A win model built only from leak-tested inputs (starter
and lineup priors from the rolling tables, team record to date, home field),
refit fortnightly on games strictly before each date. Compare its log loss
with the devigged closing price, game by game (paired). Also reported: the
subset where model and market differ by at least 4 points, bet at the closing
price.

## Decision rule, fixed now

A strength is claimed only if a test reaches **z >= 2.0 in the stated
direction AND shows a profit at closing prices**. Anything short of that is
reported as not demonstrated, with its numbers. Thresholds, subsets and
directions are not changed after the results are seen. If a re-cut is tried,
it is reported as a re-cut, beside the pre-registered result.

## Known limits, stated in advance

- One season. About 2,400 games, of which perhaps 15-20% get a weather flag.
  A real but small effect may not reach z = 2.
- 25% of 2021 games have no weather (the 2021 weather backfill covered 26
  parks), and three venues are not in the stadium table. Those games are
  excluded, not imputed.
- The closing line is the sharpest price available. Beating it is the hard
  test; beating the open would be easier and is reported only as secondary.
- 2021 seven-inning doubleheaders are kept. Their closing totals already
  reflect the shorter game, so the residual is unaffected.

---

## Results (added 2026-12-10, after the run; nothing above was changed)

**No strength was found. The market beat the system on every test.** Reproduce
with `envbot odds market-test --season 2021 --store <root>`, where the root holds a
store built from 2021 alone; that is what this run used. On the multi-season store the
win model starts 2021 with six seasons behind it, which the replication below reports.

### The join, and one deviation from the rule above

2,420 of 2,462 archived games joined. The 37 unmatched are postseason (MLB
silver holds the regular season only).

The first join failed the score check on 17 games. Twelve were six
doubleheaders paired in the wrong order: the archive's rotation numbers do not
follow first-pitch order. That was a bug in the join, the check caught it, and
doubleheaders are now paired by final score. Five mismatches remain, and they
are not join errors:

- four suspended games (MLB's feed carries a `resumeDate` for each) that the
  archive scored at the point of suspension: AZ@CIN 20 Apr, MIA@PHI 17 Jul,
  SD@WSH 17 Jul, SD@ATL 21 Jul;
- one rain-shortened game, LAD@PIT 10 Jun, that the archive scores 5-3 and MLB
  scores 6-3.

**The rule as written says any mismatch fails the test. These five were
excluded instead**, because they are archive grading quirks rather than a
broken join. None of the five is a flagged game, so T1 is identical either
way; five games out of 2,120 cannot move T3's z of -3.9.

The over/under convention (visitor row carries the over price) was checked
against outcomes: the devigged over probability correlates +0.042 with the
over hitting, z +2.0. Weak, because closing totals prices barely vary, but in
the right direction.

### T1 (primary): carry flags at the closing total

```
                     bets   won   priced      z      ROI
all flags             190    96     95.0  +0.14    -3.5%
carries -> over       112    58     55.9  +0.40    -0.5%
holds up -> under      78    38     39.2  -0.26    -7.8%
at the opening total  187    96     93.3  +0.39    -2.2%
```

**Not demonstrated.** The flags won almost exactly as often as the closing
price said they would. In 2026 these flags separated home runs at z 3.19;
the market already knows it. The forecast is public, and that is the simplest
explanation.

### T2: runs over the closing total, on forecast carry

+0.035 runs per index point, standard error 0.025, z +1.42, n 1,456 open-air
games. The right sign for a market that slightly underprices the air, and not
resolved. A ten-point carry swing would be worth about a third of a run if it
were real.

### T3: the win model against the moneyline

The model is the one specified: posted lineup's on-base and slugging to date,
starter's strikeout-minus-walk and contact quality allowed to date, each
club's record on earlier dates regressed 70 games toward .500, home field as
the intercept, logistic, refit fortnightly, first fit after 300 games.

```
walk-forward, 2,127 games    log loss 0.6813   home rate alone 0.6902
paired against the close     model 0.6815   market 0.6664   z -3.91
paired against the open      model 0.6815   market 0.6663   z -4.02

model and close differ by >= 4 points: 1,207 bets, z -0.50, ROI -3.8%
  backing home   651 bets   ROI -0.8%
  backing away   556 bets   ROI -7.3%
```

**The market is clearly better.** The model has skill of its own (it beats
the home rate by 0.009 log loss) and the market has nearly twice as much. Where
the two disagree, the market was right more often than its price implied.

### A finding inside the model

Both lineup weights come out negative, in 2021 and in 2026. It is not a
leak and not a side swap: lineup sides match the half-inning on every plate
appearance, and a batter's rating predicts his own on-base rate in the game
(+0.05). Across the 30 clubs, the lineup rating tracks runs per game at
r = 0.71. Within a club, games where the lineup rated above that club's own
average produced FEWER runs (r = -0.07). Team run differential already
carries the between-club signal, so what is left for the lineup term is the
within-club part, and that part points the wrong way. The mechanism is not
established.

### What this means

The belief that the system "predicted certain identifiable games better than
the books" came from comparisons against markets the code built itself. Against
a real closing line it does not hold for the weather flags, for the totals, or
for winners. The product is therefore an odds analyser that reports its own
fair price beside the market's and calls the gap a difference of opinion.

---

## Replication across 2015-2021 (registered 2026-12-11, before any of these lines were fetched)

The 2021 test above was run on a store holding 2021 alone, so its win model started the
season knowing nothing and its first fortnight was unpredicted. The store now holds every
season from 2015, which is as far back as Statcast goes, and the public closing-line
archive covers 2015-2021. This section fixes, before any of the 2015-2020 lines are
fetched, how the same three tests are run on all seven seasons. Nothing in the design
above changes.

- **Data.** The closing-line archive for each of 2015-2020, one request per season,
  archived verbatim beside 2021's. The join and its score check are as above, with the
  2021 deviation made a rule: a joined game whose final score disagrees with MLB's is
  excluded and counted, and a season where more than 1% of joined games disagree is
  reported as a failed join rather than scored.
- **Store.** The multi-season store. The win model is refit fortnightly on every game
  strictly before each date, across seasons, first fit after 300 games. So 2015's first
  300 games are unpredicted and every later game is predicted by a model trained on
  everything before it. Its inputs, form and refit cadence are exactly T3's.
- **Which tests run where.** T1 and T2 need the forecast, and Open-Meteo's historical
  forecast holds values only from 2018, so they run on 2018-2021. T3 runs on all seven.
- **Pooling.** Each season is reported on its own. The headline is pooled: T1 as
  (total won minus total priced) over the square root of the summed p(1 - p); T3 as the
  paired per-game log-loss difference over every predicted game, with z from its
  standard error; disagreement bets as total profit over total staked.
- **Decision rule.** Unchanged: a strength is claimed only if a pooled test reaches
  z >= 2.0 in the stated direction AND shows a profit at closing prices.
- **2021 appears twice.** The result above stays the pre-registered one. 2021 inside
  the replication will differ because its model has six seasons behind it, and both are
  reported.

### Replication results (added 2026-12-11, after the run; nothing above was changed)

**No strength demonstrated under the registered rule.** One pooled test reaches z 2 in
its stated direction, T2, and the only way to collect on it, T1, makes no money at the
closing price. Reproduce with `envbot odds replicate`; the record is
`data/models/market_replication/replication.json`.

**The join.** Every season passed the 1% rule. Joined games per season, with those
excluded on score: 2015 2,425 (4), 2016 2,420 (6), 2017 2,427 (3), 2018 2,427 (4),
2019 2,423 (4), 2020 895 (1), 2021 2,420 (5). The unmatched archive rows are postseason
games, as in 2021. The 2015-2020 sheets differ from 2021's in four ways, each handled in
`parse/market_lines.py`: header spellings (`Open OU` for `OpenOU`), three team codes
(`BRS`, `LOS`, `SFG`), a final recorded as text (`NL`) for an abandoned game, and games
at a neutral site marked `N`/`N` instead of `V`/`H`.

#### T1: carry flags at the closing total (2018-2021)

```
                      bets   won   priced      z      ROI
2018  all flags        311   142    155.5   -1.53   -12.8%
2019  all flags        426   238    212.9   +2.43    +6.7%
2020  all flags        122    69     61.0   +1.44    +7.6%
2021  all flags        513   269    257.1   +1.06    -0.0%

pooled all flags      1372   718    686.5   +1.70    -0.2%
  carries -> over      831   430    415.8   +0.99    -1.3%
  holds up -> under    541   288    270.7   +1.49    +1.6%
```

**Not demonstrated.** Below z 2 pooled, and no profit. The seasons disagree in sign:
2019 alone would have passed the rule, and 2018 alone was a 12.8% loss. Picking one of
the four is the selection this design exists to prevent.

2021 has 513 flags here against 190 in the single-season test. Two things changed.
A flag needs 20 earlier games at the same park, and with 2018-2020 behind it every park
qualifies from opening day. Weather now covers every 2021 park, against 26 before.

#### T2: runs over the closing total, on forecast carry (2018-2021)

```
        slope (runs per carry point)      z        n
2018         +0.0266                   +0.82    2,069
2019         +0.0213                   +0.94    2,049
2020         +0.0903                   +2.38      717
2021         +0.0204                   +0.96    1,987
pooled       +0.0310 (se 0.0137)       +2.26    6,822
```

**Resolved in the stated direction, and not a strength under the rule.** All four
seasons have a positive slope, and the pooled z clears 2. At the closing total the
market slightly underreacts to the forecast air: a ten-point carry swing is worth about
a third of a run that the total did not include.
The rule also demands a profit at the closing price. The bet that would collect on it is
T1, and T1 lost 0.2%. A third of a run on a total moves the chance of the over by a few
points, which is about what the margin takes back. The standard error is ordinary least
squares, and eight pooled statistics were reported, so one reaching 2.26 is weaker
evidence than the number suggests on its own.

#### T3: the win model against the moneyline (2015-2021)

```
        model    close    home rate     z      n
2015    0.6848   0.6745    0.6898    -3.04   2,122
2016    0.6819   0.6734    0.6915    -3.52   2,420
2017    0.6780   0.6745    0.6902    -1.63   2,427
2018    0.6742   0.6709    0.6919    -1.40   2,427
2019    0.6693   0.6635    0.6914    -2.58   2,423
2020    0.6799   0.6742    0.6884    -1.21     895
2021    0.6746   0.6702    0.6902    -2.13   2,420
pooled  0.6771   0.6713    0.6907    -6.01  15,134

model and close differ by >= 4 points: 7,130 bets, z +0.41, ROI -1.6%
  backing home   3,742 bets   ROI -1.4%
  backing away   3,388 bets   ROI -1.8%
```

**The market is better in every season.** The model beats the home rate every season,
by 0.014 log loss pooled, and the closing line beats the model by 0.006 more. The gap
narrows as the model's training history grows, from 0.009-0.010 in 2015-16 to
0.003-0.006 in 2017-2021. Even the narrower gap is a loss. Betting the disagreements lost
1.6%, close to the margin, which is what a bettor with no information would lose.

2021 inside the replication scores 0.6746 against 0.6815 in the single-season test,
because its model starts the season with six years behind it. Against the close it is
still z -2.13.

#### What this changes

Nothing about the conclusion. Seven seasons and 15,134 priced games give the same answer
as one season gave: the closing line knows what this system knows about winners and
somewhat more, and knows nearly all of what it knows about the air. The one place the
market looks slow, carry against the total, is too small to clear the price of betting
it.
