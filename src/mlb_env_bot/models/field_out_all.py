"""Field out, with home runs put back into the population.

A DIAGNOSTIC LADDER, NOT A DEPLOYED MODEL. Nothing consumes this. It exists to
test one claim Phase 9 made and could not check from inside its own grain.

THE CLAIM BEING TESTED
-----------------------
`field_out` excludes home runs, and Phase 9 found that carry buys nothing
there -- worse by 0.0013 log loss. It diagnosed the null as an artefact of the
exclusion rather than an absence of physics:

* the balls whose fate carry decides have already left the sample as home runs
* and the exclusion is conditioned on the outcome carry drives, so the fly
  balls that REMAIN in high-carry conditions are systematically weaker, which
  works against the physical effect

Both are statements about the population, and the way to test a statement
about a population is to change it. This ladder is identical to `field_out` in
every respect except the row filter: home runs are included and score as
not-an-out, because a home run is not fielded.

WHY THIS IS NOT THE DEPLOYED MODEL
-----------------------------------
The simulator draws a batted ball, checks the home run model FIRST, and only
then asks whether the ball was fielded. So it feeds `field_out` a population
that has already had home runs removed -- which is exactly the population
`field_out` is fitted on. Deploying this version instead would hand a model
fitted on all balls a population with the home runs taken out, which is the
precise bug Phase 10 found and fixed, and it cost eight percentage points of
strikeout rate when it was a called-strike model.

HOW TO READ THE RESULT
-----------------------
If carry helps here and did not there, the Phase 9 diagnosis is confirmed and
the null was about the grain rather than about the air.

But "helps here" has a trivial reading that has to be excluded: carry predicts
home runs, home runs are not outs, so a model given carry can earn credit on
this grain by re-learning xHR. That is why the ladder is also scored on the
non-home-run rows alone. If the gain survives that restriction, carry has real
purchase on whether a ball is caught. If it vanishes, carry's only route to
this target is through the fence, which confirms Phase 9's null for the
conditional question and explains it rather than overturning it.
"""

from mlb_env_bot.models.component import Component, Specification
from mlb_env_bot.models.field_out import (
    ALIGNMENT_FEATURES,
    CARRY_FEATURES,
    CONTACT_FEATURES,
    MONOTONIC,
    PARK_FEATURES,
    TARGET,
)

SOURCE_TABLE = "batted_ball"

SPECIFICATIONS: tuple[Specification, ...] = (
    Specification(
        "contact",
        CONTACT_FEATURES,
        "What the bat did, and nothing else. The floor.",
    ),
    Specification(
        "contact_park",
        CONTACT_FEATURES + PARK_FEATURES,
        "Adds park identity, which carries fence geometry -- and with home "
        "runs back in the sample, fence geometry finally has something to act "
        "on.",
        categorical=PARK_FEATURES,
    ),
    Specification(
        "contact_park_alignment",
        CONTACT_FEATURES + PARK_FEATURES + ALIGNMENT_FEATURES,
        "Adds where the fielders were standing.",
        categorical=PARK_FEATURES + ALIGNMENT_FEATURES,
    ),
    Specification(
        "contact_park_alignment_carry",
        CONTACT_FEATURES + PARK_FEATURES + ALIGNMENT_FEATURES + CARRY_FEATURES,
        "The rung the whole component exists to measure. In `field_out` this "
        "was worse than the rung below it by 0.0013 log loss.",
        categorical=PARK_FEATURES + ALIGNMENT_FEATURES,
    ),
)

FIELD_OUT_ALL = Component(
    name="field_out_all",
    source_table=SOURCE_TABLE,
    target=TARGET,
    specifications=SPECIFICATIONS,
    deployed="contact",
    description="Diagnostic: is a ball in play an out, home runs included?",
    monotonic=MONOTONIC,
    row_filter=None,
    required_columns=("launch_speed_mph", "launch_angle_deg"),
    environment_rung="contact_park_alignment_carry",
)
