"""Called strike: will the umpire call a taken pitch a strike?

Trained on the pitches the batter did not offer at, against the call the
umpire ACTUALLY MADE rather than the call that finally stood.

THE 2026 COMPLICATION
---------------------
The feed publishes the post-challenge call. On an overturned pitch that is not
what the umpire said, and a model trained on it is measuring the ABS system
rather than the human being modelled. Phase 2 recovered the original into
``umpire_call_code``; 917 called strikes across the season became balls on
challenge, and those are exactly the edge pitches a framing model cares about.

This also means the target is a HUMAN judgment in a season where humans can be
overruled. Challenges remaining is a genuine game-state variable -- a catcher
frames differently with two challenges in hand than with none -- so it is in
the ladder as its own rung rather than mixed into context.

WHAT ENVIRONMENT SHOULD DO HERE: NOTHING
----------------------------------------
This model is the project's cleanest placebo.

Air density bends a pitch: thinner air means less break. But break changes
WHERE THE PITCH ENDS UP, and this model is given where it ended up. Conditional
on measured location, the umpire's decision has no remaining physical channel
through which weather could act. A real environmental effect here would
therefore be evidence of a leak, not of atmospheric physics -- the opposite of
the reading it would get in xHR.

The weather rung is fitted anyway, precisely so the null can be reported
rather than assumed. Rule 5 cuts both ways: a null result is a finding, and
this is the one place a null is the *desired* finding.

WHAT THE SEASON SAID
--------------------
The placebo passed. Weather made the model very slightly WORSE -- log loss
-0.00042 and area under the curve -0.00030 on the contested subset -- which is
the signature of a feature carrying nothing but noise. A useless feature does
not score zero; it scores marginally negative, because the model spends splits
on it.

Challenges remaining also bought nothing: -0.00058 log loss, -0.00015 area
under the curve. That is a null, and it is reported rather than buried. The
plausible reading is that a catcher cannot frame differently enough to move an
umpire measurably, or that the effect is confined to too few edge pitches to
show at this sample size. Neither rung is deployed, because a rung that buys
nothing is noise with a name.
"""

from mlb_env_bot.models.component import Component, Specification

TARGET = "is_called_strike"
SOURCE_TABLE = "pitch_event"

LOCATION_FEATURES: tuple[str, ...] = (
    "plate_x_ft",
    "plate_z_ft",
    "strike_zone_top_ft",
    "strike_zone_bottom_ft",
    "distance_from_zone_edge_in",
)
"""Where the pitch crossed, and where this batter's zone sits.

Both zone edges are features rather than a single "in the zone" flag because
the ABS zone scales with batter height -- top at 53.5% and bottom at 27% -- so
the same plate_z is a strike for one hitter and a ball for another.
"""

COUNT_FEATURES: tuple[str, ...] = (
    "balls_before",
    "strikes_before",
    "bat_side",
    "pitch_hand",
)
"""The count the umpire was looking at, and who was standing where.

The count before the pitch, never after. Phase 2 derived it because the feed
publishes the count that resulted, which already contains the call being
modelled.
"""

SHAPE_FEATURES: tuple[str, ...] = (
    "start_speed_mph",
    "break_vertical_induced_in",
    "break_horizontal_in",
    "pitch_type_code",
)
"""How the pitch got there. The closest thing to a framing proxy available
without catcher identity: a pitch breaking hard into the zone edge is judged
differently from a straight one crossing the same point.
"""

ERA_FEATURES: tuple[str, ...] = ("abs_era",)
"""1 from the season the ABS challenge system began, 0 before it.

Umpires call differently when a wrong call can be overturned in front of
everyone. With several seasons in the store the model would otherwise average
the two regimes; this rung measures whether separating them buys anything.
"""

CHALLENGE_FEATURES: tuple[str, ...] = (
    "challenges_remaining_batting",
    "challenges_remaining_fielding",
)
"""ABS challenges in hand, which CLAUDE.md names as a game state variable.

Computed by :class:`~mlb_env_bot.parse.gumbo.ChallengeLedger`, not read from the
feed, whose ``remaining`` field is ``max(0, 2 - failures)`` and misses the
extra-innings grant. An allotment column used to ride along to patch that; with
remaining computed per club it carried nothing the two counts do not.

What is NOT here: whether this pitch was challenged, and whether the challenge
succeeded. Both are consequences of the call being predicted.
"""

WEATHER_FEATURES: tuple[str, ...] = (
    "env_air_density_kg_m3",
    "env_temp_f",
    "env_wind_cross_l_to_r_mph",
)
"""The placebo rung. Expected to buy nothing; fitted so the null is measured."""

CATEGORICAL: tuple[str, ...] = ("bat_side", "pitch_hand", "pitch_type_code")

MONOTONIC: dict[str, int] = {}
"""None.

Physics constrains a batted ball's flight. It does not constrain a human
judgment, and asserting that called-strike probability rises monotonically in
any of these would be inventing a shape rather than enforcing one.
"""

SPECIFICATIONS: tuple[Specification, ...] = (
    Specification(
        "location",
        LOCATION_FEATURES,
        "Where the pitch crossed, against this batter's own zone. The floor, "
        "and most of the answer.",
    ),
    Specification(
        "location_count",
        LOCATION_FEATURES + COUNT_FEATURES,
        "Adds the count and the handedness pair. Umpires are known to widen "
        "the zone on 3-0 and shrink it on 0-2.",
        categorical=CATEGORICAL,
    ),
    Specification(
        "location_count_shape",
        LOCATION_FEATURES + COUNT_FEATURES + SHAPE_FEATURES,
        "Adds pitch speed, break and type. How the ball arrived, given where it arrived.",
        categorical=CATEGORICAL,
    ),
    Specification(
        "location_count_shape_era",
        LOCATION_FEATURES + COUNT_FEATURES + SHAPE_FEATURES + ERA_FEATURES,
        "Adds whether the ABS challenge system was in force. Matters only once "
        "the store holds seasons from both regimes.",
        categorical=CATEGORICAL,
    ),
    Specification(
        "location_count_shape_challenge",
        LOCATION_FEATURES + COUNT_FEATURES + SHAPE_FEATURES + ERA_FEATURES + CHALLENGE_FEATURES,
        "Adds ABS challenges remaining on both sides, the 2026 game state "
        "variable that did not exist in earlier seasons.",
        categorical=CATEGORICAL,
    ),
    Specification(
        "location_count_shape_challenge_weather",
        LOCATION_FEATURES
        + COUNT_FEATURES
        + SHAPE_FEATURES
        + ERA_FEATURES
        + CHALLENGE_FEATURES
        + WEATHER_FEATURES,
        "The placebo. Conditional on measured location the weather has no "
        "channel left to act through, so this rung should buy nothing.",
        categorical=CATEGORICAL,
    ),
)

CALLED_STRIKE = Component(
    name="called_strike",
    source_table=SOURCE_TABLE,
    target=TARGET,
    specifications=SPECIFICATIONS,
    deployed="location_count_shape",
    description="Called strike probability for a taken pitch.",
    monotonic=MONOTONIC,
    row_filter="is_taken",
    required_columns=("plate_x_ft", "plate_z_ft"),
)
