"""xHR: calibrated home run probability for a batted ball.

The first L1 component model, and the one the whole project points at.
Environment enters HERE, at the component grain, and nowhere else. A
game-level environmental multiplier applied in sim/ or anomaly/ would be the
design violation CLAUDE.md exists to prevent.

MONOTONIC CONSTRAINTS
---------------------
P(HR) must be non-decreasing in exit velocity and in carry index. Physics says
so: a ball hit harder, or through thinner air, cannot be less likely to leave
the yard holding everything else fixed. Unconstrained boosting will happily
learn a wiggle there from noise, and the wiggle will look like a discovery.
The constraint is in the model config, not a post-hoc check.

THE BASELINE LADDER
-------------------
Three specifications, each adding one thing, each scored on the same
walk-forward folds:

    contact      exit velocity, launch angle, spray angle
    + park       park identity, which absorbs geometry AND altitude
    + weather    carry index, wind, air density, temperature

The third minus the second is the number this project exists to produce. It is
also the one most likely to be small, because park identity already contains
most of the altitude signal -- which is exactly why the ladder is built this
way rather than comparing weather against contact alone.

CLAUDE.md rule 5: a null result here is a finding and gets reported as one.

OBSERVED WEATHER, AND WHY THAT IS ALLOWED HERE
----------------------------------------------
This model reads ``env_`` columns, which derive from OBSERVED weather. That
would be leakage in a pre-game prediction, and CLAUDE.md is explicit that
backtests of pre-game predictions use the forecast.

It is not leakage here. xHR is a component model scored on a batted ball that
has already been struck: it takes that ball's own exit velocity and launch
angle as inputs, so the weather it flew through is contemporaneous with the
event, not ahead of it.

The distinction matters downstream. When L2 composes this model into a
pre-game simulation, it must feed the ``fc_`` forecast columns instead, and
the 2.09F mean gap between the two is the size of the mistake available to
anyone who forgets.
"""

from mlb_env_bot.models.component import Component, Specification

TARGET = "is_home_run"
DATE_COLUMN = "official_date"
SOURCE_TABLE = "batted_ball"

CONTACT_FEATURES: tuple[str, ...] = (
    "launch_speed_mph",
    "launch_angle_deg",
    "spray_angle_pull_deg",
)
"""What the bat did. Measured at contact, so upstream of every air effect."""

PARK_FEATURES: tuple[str, ...] = ("park_id",)
"""Park identity, as a category.

Absorbs fence geometry and altitude together, which is the point: it is the
control the environmental features have to beat, not a convenience.
"""

CARRY_FEATURES: tuple[str, ...] = (
    "env_carry_index",
    "env_wind_cross_l_to_r_mph",
)
"""The physics composite, and the one thing it does not contain.

Carry index is Phase 6's engine run on the day's air: it already absorbs wind,
temperature, humidity, pressure and altitude into a single number, because it
is literally the distance a reference ball flies through them. Crosswind rides
alongside it because the reference ball is hit to centre, so a left-to-right
wind moves the real ball's landing point without moving the index.
"""

DIRECTIONAL_FEATURES: tuple[str, ...] = (
    "directional_carry_index",
    "wind_along_path_mph",
)
"""Phase 20's addition, carried ON TOP of the pair above.

The index is the same engine flown along the ball's OWN heading rather than
toward centre field, with the park's measured wind transfer applied first.

Added rather than substituted because the ladder is nested -- every rung is a
superset of the one below, which is what makes a delta attributable to the one
thing that changed. It also makes the test the conservative one: not "is
directional carry better than nothing" but "is it worth anything the
centre-field index does not already carry". The two correlate at 0.87, so this
is a demanding comparison.
"""

WEATHER_FEATURES: tuple[str, ...] = (
    "env_carry_index",
    "env_wind_out_to_center_mph",
    "env_wind_cross_l_to_r_mph",
    "env_air_density_kg_m3",
    "env_temp_f",
)
"""The day's air, as raw terms. What Phase 4 and Phase 6 exist to supply."""

COLLINEAR_WITH_CARRY: dict[str, float] = {
    "env_wind_out_to_center_mph": 0.854,
    "env_temp_f": 0.261,
    "env_air_density_kg_m3": -0.194,
}
"""Observed correlation of each raw weather term with the carry index.

Not a warning about multicollinearity hurting accuracy -- boosted trees cope
with that. It is a warning about ATTRIBUTION. Carry index is computed FROM
these quantities, so a model holding both splits the same physical effect
between them arbitrarily, and the SHAP values Phase 11 depends on stop meaning
what they appear to mean.

Sweeping wind while pinning carry produces a NEGATIVE wind effect, which is
not a finding about baseball. It is the model being asked about a combination
that does not occur.
"""

MONOTONIC: dict[str, int] = {
    "launch_speed_mph": 1,
    "env_carry_index": 1,
}
"""Constraints physics demands, as LightGBM expects them.

Only these two. Launch angle is emphatically NOT monotonic -- there is an
optimal window around 25 to 30 degrees and home run probability falls away on
both sides -- and constraining it would be imposing a shape physics does not
have.
"""

SPECIFICATIONS: tuple[Specification, ...] = (
    Specification(
        "contact",
        CONTACT_FEATURES,
        "What the bat did, and nothing else. The floor.",
    ),
    Specification(
        "contact_park",
        CONTACT_FEATURES + PARK_FEATURES,
        "Adds park identity, which absorbs fence geometry and altitude "
        "together. This is the control the weather has to beat.",
        categorical=PARK_FEATURES,
    ),
    Specification(
        "contact_park_carry",
        CONTACT_FEATURES + PARK_FEATURES + CARRY_FEATURES,
        "Adds the physics engine's carry index and the crosswind it cannot "
        "contain. Two environmental terms instead of five, and no feature is "
        "computed from another, so SHAP stays attributable.",
        categorical=PARK_FEATURES,
    ),
    Specification(
        "contact_park_directional",
        CONTACT_FEATURES + PARK_FEATURES + CARRY_FEATURES + DIRECTIONAL_FEATURES,
        "ADDS carry for the direction each ball was actually hit, through "
        "each park's measured share of the forecast wind, on top of the "
        "centre-field index rather than in place of it. Nested, like every "
        "other rung, so the delta answers the conservative question: what "
        "does resolving the wind onto the ball's own heading buy BEYOND "
        "resolving it onto centre field?",
        categorical=PARK_FEATURES,
    ),
    Specification(
        "contact_park_weather",
        CONTACT_FEATURES + PARK_FEATURES + WEATHER_FEATURES + DIRECTIONAL_FEATURES,
        "Adds the raw weather terms alongside both composites. Tests whether "
        "the engine leaves anything on the table, at the cost of "
        "attributability. Sits at the top of the ladder because it is the "
        "least attributable rung, not because it is expected to win -- it "
        "did not before Phase 20 and the directional rung makes it a harder "
        "sell, since the engine now resolves the wind the raw terms describe.",
        categorical=PARK_FEATURES,
    ),
)

XHR = Component(
    name="xhr",
    source_table=SOURCE_TABLE,
    target=TARGET,
    specifications=SPECIFICATIONS,
    deployed="contact_park_directional",
    description="Home run probability for a batted ball.",
    monotonic=MONOTONIC,
    date_column=DATE_COLUMN,
    required_columns=("launch_speed_mph", "launch_angle_deg"),
    counterfactual={
        "env_carry_index": 100.0,
        "env_wind_cross_l_to_r_mph": 0.0,
        "directional_carry_index": 100.0,
        "wind_along_path_mph": 0.0,
    },
    environment_rung="contact_park_carry",
    directional_rung="contact_park_directional",
    directional_column="directional_disagreement",
    directional_neutral=0.0,
    directional_threshold=2.0,
)
