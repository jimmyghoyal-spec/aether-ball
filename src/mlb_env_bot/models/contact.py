"""Contact: will a swing meet the ball?

Trained on the pitches the batter offered at. A foul tip counts as contact --
the ball changed direction, so the bat found it -- while a swinging strike,
a blocked swinging strike and a missed bunt do not.

WHERE ENVIRONMENT COULD ACT, AND WHY IT IS WEAKER THAN IT LOOKS
---------------------------------------------------------------
There is a real physical channel here, unlike the called-strike model. Air
density sets drag and Magnus force on the pitch, so a ball in thin air breaks
less and arrives a little differently than the same delivery at sea level.
Less break should mean easier contact.

But the channel is largely closed by the features. Measured break is in the
ladder, and measured break already contains whatever the air did to it. The
weather rung is therefore asking a narrow question: given how much this pitch
actually broke, does knowing the air it broke in add anything?

The honest prior is that it adds very little, and the rung exists to measure
that rather than to assume it. Where a real effect could survive is timing
rather than shape -- the same release arriving a few milliseconds differently
-- which the break columns do not capture.

Contrast with xHR, where the ball flies for four seconds through the air and
the environmental effect is large enough to matter. A pitch is in flight for
about four tenths of a second.
"""

from mlb_env_bot.models.component import Component, Specification

TARGET = "is_contact"
SOURCE_TABLE = "pitch_event"

PITCH_FEATURES: tuple[str, ...] = (
    "start_speed_mph",
    "break_vertical_induced_in",
    "break_horizontal_in",
    "spin_rate_rpm",
    "plate_x_ft",
    "plate_z_ft",
)
"""What the batter had to hit, and where. The floor.

Location matters as much as movement: a pitch off the plate is swung at only
when the batter has already been fooled, and it is missed far more often.
"""

ZONE_FEATURES: tuple[str, ...] = (
    "distance_from_zone_edge_in",
    "strike_zone_top_ft",
    "strike_zone_bottom_ft",
)
"""How far outside this batter's own zone the pitch was.

Height-scaled, like the called-strike model, because the ABS zone is a
fraction of batter height rather than a fixed rectangle.
"""

BATTER_FEATURES: tuple[str, ...] = (
    "batter_k_rate_prior",
    "batter_bb_rate_prior",
    "pitcher_k_rate_prior",
    "handedness_matchup",
    "balls_before",
    "strikes_before",
    "times_through_order",
)
"""Who was swinging, who was pitching, and the situation.

Every prior is an expanding aggregate over EARLIER games only, built in Phase
7 and covered by the leakage suite. Strikeout rate is the closest available
standing measure of how often a batter misses.
"""

WEATHER_FEATURES: tuple[str, ...] = (
    "env_air_density_kg_m3",
    "env_temp_f",
)
"""The air the pitch broke in, on top of how much it actually broke."""

CATEGORICAL: tuple[str, ...] = ("handedness_matchup",)

MONOTONIC: dict[str, int] = {}
"""None.

Contact probability is not monotone in pitch speed once location is held --
a batter makes weak contact on a slow pitch out of the zone and misses a fast
one over the plate -- and nothing in physics fixes the sign of any of these.
"""

SPECIFICATIONS: tuple[Specification, ...] = (
    Specification(
        "pitch",
        PITCH_FEATURES,
        "Speed, movement and location. What the bat was asked to find.",
    ),
    Specification(
        "pitch_zone",
        PITCH_FEATURES + ZONE_FEATURES,
        "Adds distance outside this batter's own height-scaled zone.",
    ),
    Specification(
        "pitch_zone_batter",
        PITCH_FEATURES + ZONE_FEATURES + BATTER_FEATURES,
        "Adds who was involved and the count, from earlier games only.",
        categorical=CATEGORICAL,
    ),
    Specification(
        "pitch_zone_batter_weather",
        PITCH_FEATURES + ZONE_FEATURES + BATTER_FEATURES + WEATHER_FEATURES,
        "Adds the air. Measured break is already in the model, so this asks "
        "whether the conditions add anything beyond the movement they caused.",
        categorical=CATEGORICAL,
    ),
)

CONTACT = Component(
    name="contact",
    source_table=SOURCE_TABLE,
    target=TARGET,
    specifications=SPECIFICATIONS,
    deployed="pitch_zone_batter",
    description="Contact probability for a swing.",
    monotonic=MONOTONIC,
    row_filter="is_swing",
    required_columns=("plate_x_ft", "plate_z_ft"),
)
