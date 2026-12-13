# How the system works

This guide explains what mlb-env-bot can do and how it does it, in plain language.
Short definitions of the technical terms are in the [glossary](#glossary) at the end.

## In one paragraph

The system measures how the air a baseball game is played in changes what happens on
the field. That means temperature, pressure, humidity, wind, altitude and sun. It
collects every pitch since 2015 together with the weather for each game. It works out
how far a fly ball would carry in that air, and learns how carry changes the chance of
a home run. Then it uses that to describe upcoming games and to price them. It also
checks itself against real betting markets. The answer so far is that the effect is real
and the market already prices it. So the system reports and explains, and never
recommends a bet.

It runs on one computer. It needs no cloud services and no accounts, and its data
sources are free and public.

---

## What it can do

| Capability | What you get | Command |
|---|---|---|
| Measure the air | A carry index for every game since 2015. 100 is a normal day at that park; higher means the ball flies further. | `envbot carry`, `envbot reference show <park>` |
| Predict events | The chance of a home run, a called strike, contact on a swing, or an out on a ball in play. | `envbot model train all` |
| Simulate a game | Thousands of simulated games give a range of likely run totals and home runs. | `envbot sim game <park>` |
| Flag games in advance | Games whose forecast air is unusual for that park, before first pitch. | `envbot anomaly flags` |
| Explain games afterwards | Games that surprised the model, and how much of the surprise the air accounts for. | `envbot anomaly residuals`, `envbot anomaly game <pk>` |
| Price games | A fair moneyline for each upcoming game, with the market's price beside it. | `envbot odds slate` |
| Test itself against the market | Scores against real closing lines for 2015-2021, under rules written down first. | `envbot odds replicate` |
| Keep an honest record | Predictions sealed before first pitch in a tamper-evident log, scored with no way to filter out the misses. | `envbot sealed write / verify / score` |
| Explain in plain English | A preview before a game, a recap after it, and a season summary. The wording is tied to the strength of the evidence. | `envbot say preview / recap / season` |
| Look up players | Stats, how a player does under particular conditions, and how he does by pitch type and location. | dashboard, `envbot profile show <name>` |
| Run itself | A daily job that collects, checks, retrains and publishes. | `envbot run daily` |
| Show it all | A local website with eight views. | `make dashboard` |

**What it will not do:** place bets, size bets, connect to any betting account, or call
a price gap an "edge". The evidence says the market predicts winners better than this
system does.

---

## How it works

The work flows in one direction: collect, clean, measure the air, model, simulate,
then report. Each step only uses what the step before it produced.

### 1. Collecting the data

The system downloads from five sources:

| Source | What it provides |
|---|---|
| **MLB Stats API** | Every pitch and play, lineups, the umpire's calls, ABS challenges, and MLB's own weather note, which reveals whether the roof was closed. |
| **Baseball Savant** (Statcast) | Tracking data for each pitch: speed, spin, location, and the exit velocity and launch angle of every batted ball. |
| **Open-Meteo** | Hourly weather at each park, in two versions kept strictly apart: **what actually happened** (`obs_`) and **what was forecast beforehand** (`fc_`). |
| **The stadium table** | Each park's location, elevation, the compass direction from home plate to centre field, roof type and fence distances. It is hand-checked and kept in `reference/stadiums.csv`. |
| **A closing-line archive** | The final betting prices for every game from 2015 to 2021, used only to test the system. |

Two rules govern collection:

- **Every download is saved exactly as received** and never edited or deleted. If a
  bug is found later, the data is reprocessed from these originals instead of being
  downloaded again.
- **No value is ever guessed.** If a park's elevation or direction isn't published, it
  is left blank and listed as a gap. A plausible wrong number is worse than a visible
  gap, because nobody would ever catch it.

The store holds every regular season from 2015 to 2026: 27,622 games and 8,127,029
pitches. It starts in 2015 because that is when Statcast tracking began.

### 2. Cleaning, joining and checking

The data moves through four layers:

```
raw      exactly what was downloaded
bronze   the same data, turned into tables
silver   cleaned, typed, and the sources joined together
gold     the features the models use
```

Joining the two pitch sources is harder than it looks, because they number pitches
differently. Savant counts pitches that were awarded rather than thrown, such as an
intentional walk; MLB doesn't. The system realigns the numbering before joining.

Then `envbot parse verify` runs **53 checks on every season**. For example:

- every pitch MLB calls a ball, Savant must also call a ball;
- Coors Field must have the thinnest air;
- nobody may make an ABS challenge with none left.

All 53 pass on all twelve seasons.

### 3. Turning weather into carry

This is the heart of the system.

**Step 1: how thick is the air?** Thinner air lets a ball fly further. Air density
comes from:

- **Temperature:** warm air is thinner.
- **Pressure at the park:** this is lower at altitude. The system takes care to use the
  pressure actually measured at the park, not the figure adjusted to sea level that
  weather reports usually quote. At Coors Field the two differ by 160 hPa, and mixing
  them up would erase the altitude effect.
- **Humidity:** humid air is *lighter*, not heavier, which surprises most people. Water
  vapour weighs less than the nitrogen it replaces.

**Step 2: which way is the wind blowing, relative to the field?** The weather service
reports the direction the wind blows *from*, as a compass bearing. The system combines
that with the park's own orientation to split the wind into "out toward centre field"
and "across the field".

**Step 3: fly a ball through it.** A physics engine flies one fixed, typical deep fly
ball through that air: 102.4 mph off the bat, 28 degrees up, with normal backspin.
The engine accounts for drag, lift from spin and gravity.

**Step 4: compare with a normal day at the same park.** The same ball is flown through
a standard day at that park's elevation: 20 °C, half-saturated air, standard pressure
for the height. The ratio, times 100, is the **carry index**. 100 means a normal day
at this park; 105 means the ball goes about 5% further. In 2026 games ranged from
about 91 to 108.

Why a ratio and not a distance in feet? Two reasons:

- **It keeps the park out of the weather signal.** Denver is always high, so raw
  distance would mostly measure "is this Coors Field".
- **It survives what the engine can't measure.** The engine's absolute distances run
  about 16 ft long, because part of a ball's drag can't be measured from tracking data.
  That error cancels in a ratio.

There is also a **directional** version. It flies the ball in the direction each real
batted ball was hit, so a wind blowing toward right field helps a ball hit to right
and not one hit to left.

**Roofs.** When a roof is closed, the outdoor weather is replaced with MLB's indoor
reading. The weather service doesn't know about roofs. Before this was fixed, outdoor wind
was being fed to 19% of 2026 batted balls, all of them hit indoors.

### 4. The four component models

Instead of one big model of "who wins", the system has four small models, one for each
event where conditions could matter:

| Model | Question it answers | Does the air matter? |
|---|---|---|
| **Home run** | This ball was hit this hard at this angle, in this park and this air. What is the chance it goes out? | **Yes.** This is where the effect shows up. |
| **Called strike** | This pitch was taken. What is the chance the umpire calls it a strike? | No, as expected: a pitch is only in the air for 0.4 seconds. |
| **Contact** | The batter swung at this pitch. What is the chance he hits it? | No, for the same reason. |
| **Field out** | This ball was put in play. What is the chance it becomes an out? | No measurable effect. Park and fielder positioning matter instead. |

Each model is a gradient-boosted tree model (LightGBM). Where physics demands it, a
constraint applies: the chance of a home run can only go *up* as exit velocity or
carry goes up. Afterwards each model is calibrated, so that a predicted 20% happens
about 20% of the time.

**How each model proves its inputs earn their place: the ladder.** Each model is built
in steps. It starts with a baseline, then adds one input at a time, and every step is
scored on the same games. An input is kept only if it improves the score on games the
model has never seen. For home runs the ladder runs:

```
contact quality (exit velocity, angle)    baseline
+ park                                    better
+ carry index                             better
+ directional carry                       better
+ raw weather on top                      almost nothing more
```

### 5. The game simulator

The simulator plays out a game pitch by pitch, thousands of times. For each plate
appearance:

1. Decide whether the batter swings, based on the count.
2. If he takes the pitch, draw a real pitch from those taken on that count. The
   called-strike model decides ball or strike.
3. If he swings, draw a real pitch he swung at. The contact model decides whether he
   hits it.
4. If the ball is put in play, draw a real batted ball from that batter's history. The
   home run model, which **is the only place the weather enters**, decides whether it
   leaves the park. The field-out model decides whether it is caught.
5. Move the runners, using how runners really advanced in that situation.

It uses real pitches and real batted balls, resampled, rather than invented ones. That
keeps every realistic detail and lets it ask a clean question: *the same balls, in
different air: what changes?*

The starter is pulled at around 84 pitches. One reliever follows, and a closer
pitches a close ninth. Extra innings start with a runner on second. The result is a
range of outcomes: the average runs for each side, and the 10th, 50th and 90th
percentile of the total.

### 6. Flags before the game

Before a game, the system compares its **forecast** carry with that park's own earlier
games, needing at least 20 of them. A game in the top tenth is flagged "carries"; a
game in the bottom tenth is flagged "holds up".

- Fixed domes are never flagged.
- At a retractable roof the flag is marked **conditional**, because staff decide on the
  day whether to close it.
- Only forecasts are used, never what the weather actually did. Otherwise the flag
  would be using information from after first pitch.

### 7. Explaining games afterwards

After a game, the system compares actual home runs with what it predicted. It works
out how unusual the gap is and lists the games that were genuinely surprising.

It also publishes its own **false-flag budget**. In any season some games will look
surprising by chance. In the 2026 part-season, for example, 36 of 1,358 games looked
surprising, and about 27 of those were expected by chance. Reporting the first number
without the second would turn noise into "findings".

For any single game (`envbot anomaly game <pk>`), it splits the result into what the
balls themselves explain and what the air explains.

### 8. The win model and fair odds

The win model is deliberately simple. It compares the two teams on six things, each as
home minus away:

- lineup on-base and slugging;
- the starting pitcher's strikeouts minus walks, and the quality of contact he allows;
- each team's record and run difference so far.

Every two weeks it is refit on all earlier games, and never on the games it predicts.

Its probability becomes a **fair price**. For example, 60% becomes -150 and 40% becomes
+150.

If an Odds API key is set in `.env`, the slate shows the market's price beside it:

- the bookmaker's margin is removed first, which is called "devigging";
- the market price is the middle of several books' prices;
- a book quoting something wildly different from the rest is dropped.

A gap between the two prices is shown as a **difference of opinion**, never as a
recommendation.

### 9. Testing against the market

Before any closing line was downloaded, the rules of the test were written into
[MARKET_TEST_2021.md](MARKET_TEST_2021.md) and saved in git:

- **T1:** bet over on "carries" games and under on "holds up" games, at the closing
  total. Does it make money?
- **T2:** does the closing total underestimate runs when carry is high?
- **T3:** is the win model more accurate than the closing moneyline?

A strength is claimed only if a test is clearly beyond chance in the stated direction
(z of 2 or more) **and** makes money at closing prices. The rules were fixed first so
that they could not be bent to fit the results.

### 10. Sealed predictions

Before first pitch, predictions can be written to a log in which each entry contains a
fingerprint (a hash) of the one before it. Changing any old entry breaks every
fingerprint after it, so tampering shows. `envbot sealed verify` checks the whole chain.

A prediction written after first pitch is kept but marked late, and left out of the
score. The scorer has no filter option, so the bad predictions can't be quietly
dropped.

### 11. Plain-English output

`envbot say` turns results into sentences. The wording is controlled by the evidence:

- strong evidence (z of 2.5 or more) can be described as **clear**;
- between 1.5 and 2.5 the wording **hedges**;
- below 1.5 it **makes no claim**.

**How sure** and **how much** are kept separate, so a tiny but certain effect is never
called "big". Words like "will", "guaranteed" and "lock" are banned, and a test checks
the real output for them. Sizes are rounded to what one game can support: "about a
third of a home run", not "0.37".

### 12. The daily run

`envbot run daily` does, in order:

1. Download anything new.
2. Turn it into tables.
3. Run all the checks.
4. Retrain the models every two weeks, matching the backtest.
5. Publish the pre-game flags.

If the checks fail, it stops before retraining, so a bad day of data never reaches the
models. It records failures instead of crashing.

The schedule is printed by `envbot run install-schedule` and is never installed
without your say-so.

### 13. The dashboard

A local website at `http://127.0.0.1:8787`. Nothing leaves the machine. It has eight
views:

| View | What it shows |
|---|---|
| **Odds** (opens here) | The slate with fair and market prices, the win model's track record, and every market test. |
| **What to look at** | Games flagged before they were played, and games that surprised the model, each as a sentence. |
| **Look up stats** | Search by team, season and name, with min/max filters on any statistic. |
| **Under conditions** | A statistic split by a condition, such as heat or wind, with each player compared to *himself*. It also lists the few players who genuinely differ, after correcting for testing thousands of splits. |
| **Compare players** | Two players side by side, broken down by pitch type, zone, pitcher, count or opponent. You can limit it to pitchers or opponents both have faced, so the comparison is like for like. Also shows each player's form over a rolling window of games. |
| **Pitch type & location** | How a player does by pitch type and by zone, against the league on the same pitch. |
| **Can I trust it?** | The model ladders, calibration, diagnostics and backtest. |
| **Reference** | Parks, the statistic catalog, and what has been built. |

One rule runs through the dashboard: **missing is not zero**. A table that hasn't been
built is shown as "not built", never as an empty chart.

The page uses five colours and nothing else: red, off-white, blue, yellow and near-black.
The pitch-location tables shade each cell by which third of that table's range it falls in:
red for the top third, yellow for the middle and no shading for the rest. For whiff and
chase rate the order is flipped.

**Pitch locations** are banded from the middle outward: heart, shadow, chase and waste.
The bands are scaled to each batter's own strike zone, so tall and short batters are
compared fairly.

---

## How it avoids fooling itself

| Safeguard | What it prevents |
|---|---|
| **Walk-forward only:** every model trains on earlier dates and is tested on later ones | Testing on the past it learned from, which makes any model look brilliant |
| **Every feature takes a cutoff date** and may only see data from before it, enforced by tests | Information leaking backwards from the future |
| **Forecast weather for anything pre-game** | Using weather that wasn't known yet |
| **Each park compared with itself** | Mistaking "this is Coors Field" for "the air is thin" |
| **Placebos:** foul-territory size and turf can't affect carry, so a carry model that reacts to them is broken | Picking up something other than physics |
| **Closed-roof games as a control group** | Weather effects appearing where there is no weather |
| **Scoring the contested cases separately** | 83% of batted balls are obviously not home runs, and scoring on all of them hides everything interesting |
| **The concentration test:** the gain from carry should be largest where the air is unusual | Crediting the air for something that merely correlates with it |
| **Power before results:** stating what a test *could* detect before running it | Reading "couldn't detect" as "doesn't exist" |
| **Rules written before the data** for every market test | Moving the goalposts after seeing the answer |
| **Negative results reported** | Quietly dropping what didn't work |

---

## What it has found

| Question | Answer | Evidence |
|---|---|---|
| Does the air change home runs? | **Yes, by a small amount.** | Carry improves the home run model on unseen games. The gain is about 7 times larger when the air is unusual (z 12.7) than when it is ordinary (z 4.2). |
| Can it be seen before the game? | **Yes.** | Across 2018-2026, games flagged "carries" averaged 0.31 more home runs than usual for their park, and "holds up" games 0.32 fewer. The gap is 0.64 per game, z 11.5. |
| Does the air affect umpire calls or swings and misses? | **No.** | Adding weather makes those models very slightly worse, which is what pure noise does. |
| Can it predict winners? | **Somewhat.** | Log loss 0.6783 against 0.6911 for "always pick the home team". It is right 56.7% of the time against 53.3%. |
| Does it beat the betting market? | **No.** | The closing moneyline beats the win model in all seven seasons tested (z -6.0). Betting where the two disagreed lost 1.6%. |
| Does the market price the weather? | **Almost fully.** | Totals slightly underreact to carry: about a third of a run per 10 points, z 2.3. Betting the flags at closing prices lost 0.2%. |

Full figures are in the [README](../README.md) and in
[MARKET_TEST_2021.md](MARKET_TEST_2021.md).

---

## Limits

- **It doesn't beat the market**, so it isn't a betting tool, and says so.
- **Some simulator settings are hand-set**, not learned from data: the 84-pitch starter
  limit, the closer rule and a small bump to called strikes for the home pitcher. They
  affect run totals, not the weather comparison.
- **ABS challenge effects can't be tested yet.** 2026 is the only season with the
  system, and walk-forward training hasn't reached it.
- **The flight engine's distances run long** by about 16 ft. Only the carry index, which
  cancels the error, is reported.
- **There is no forecast weather before 2018.** Seasons 2015-2017 train the models but
  can't be used for pre-game tests.
- **Some parks have gaps.** Turner Field (Atlanta, 2015-16) has no published
  coordinates. Sahlen Field (Toronto, 2020-21) has no published direction or elevation.
  A few one-off venues have neither. Their games carry no carry index rather than a
  guessed one.
- **The sealed log holds one slate** of 15 predictions, far too few to judge.

---

## Glossary

**Carry index.** How far a standard fly ball would travel in a game's air, compared with
a normal day at the same park. 100 is normal.

**Walk-forward.** Training on the past and testing on the future, then rolling forward.
It is the only honest way to test a prediction over time.

**Log loss.** A score for probability forecasts. Lower is better. It punishes confident
mistakes much more than cautious ones.

**z.** How many "units of noise" an effect sits away from zero. Around 2 or more is
unlikely to be chance; below 1.5 is indistinguishable from chance.

**Calibrated.** Predictions mean what they say: of all the times the model says 30%,
about 30% happen.

**Contested.** Batted balls whose outcome was genuinely in doubt (a home-run chance
between 1% and 99%), as opposed to routine grounders.

**Moneyline.** A price on who wins. -150 means bet $150 to win $100; +150 means bet
$100 to win $150.

**Devig.** Removing the bookmaker's built-in margin from a price, to get the market's
real probability.

**Closing line.** The final price before a game starts. It is the sharpest price
available, and the hardest to beat.

**Pre-registered.** The test design was written and saved before the data was seen.

**Residual.** What actually happened minus what was predicted.

---

## Command cheat sheet

```
Set up and check
  make install                          install dependencies
  make check                            lint, type-check and run all 1,348 tests

Build the data (first time: several hours)
  envbot ingest backfill --first 2015 --last 2026
  envbot parse all && envbot parse verify
  envbot features build
  envbot profile build

Train
  envbot model train all                the four component models
  envbot odds train                     the win model

Use it
  envbot odds slate                     fair prices for upcoming games
  envbot odds price 0.58 --home -140 --away 120   a probability against two prices
  envbot anomaly flags                  unusual air, before the games
  envbot say preview <game>             a plain-English preview
  envbot say recap <game>               what happened, against what was expected
  envbot profile show "<player>"        pitch type and location profile
  make dashboard                        the website, at http://127.0.0.1:8787

Test it
  envbot odds replicate                 the market tests, 2015-2021
  envbot backtest run                   replay a season day by day
  envbot sealed verify                  check the prediction log is untampered

Keep it running
  envbot run daily                      the whole pipeline, once
  envbot run install-schedule           print the daily schedule (installs nothing)
```
