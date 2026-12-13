"""Field out: will a ball in play be turned into an out?

Every batted ball except a home run. This is the other half of what the air
does -- xHR answers whether the ball left the yard, and this answers what
happened to the ones that did not.

WHY THIS IS THE SECOND-BEST ENVIRONMENTAL TARGET IN THE PROJECT
---------------------------------------------------------------
A fly ball that carries an extra ten feet in thin air does not usually become
a home run. It becomes a ball that lands in front of the warning track instead
of in a fielder's glove, or clears an infielder who would have caught it. The
population of balls affected by carry is far larger here than in xHR, because
almost every ball in play is in it.

Home runs are excluded rather than scored as not-out. They are neither fielded
nor fieldable, and leaving them in would let the model earn credit on this
grain for the thing xHR already models -- the two components would overlap and
L2 would double-count the same physics.

THE RESULT, WHICH IS A NULL
---------------------------
That reasoning was wrong, and the season says so plainly.

Carry buys NOTHING here. The carry rung is worse than the one below it by
0.0013 log loss on the contested subset. Park identity is worse by 0.0039.
Only the fielding alignment rung helps, and only by 0.0010. The
best-performing specification on this grain is the contact floor, and that is
what ships.

This is not a tuning failure. In the raw data, field-out rate across carry
quintiles runs 69.6%, 70.6%, 70.0%, 70.0%, 69.6% -- no trend. Restricting to
well-struck fly balls, where carry has its best chance, gives 79.5% to 78.7%
across the same range, still no trend. Ground balls, where carry CANNOT act,
wobble by the same amount, which sets the noise floor: the fly-ball "effect"
is inside it.

Phase 9 blamed the exclusion above, and proposed two mechanisms: that the
balls carry decides have already left the sample as home runs, and that the
exclusion is itself conditioned on the outcome carry drives, so the fly balls
remaining in high-carry conditions are systematically weaker.

**PHASE 21 TESTED THAT AND IT IS WRONG.** `field_out_all` is this ladder with
home runs put back in the population, scored as not-an-out. If the null were
an artefact of the exclusion, restoring the population would recover the
effect. It does not: the carry rung there is still negative, -0.00062 against
-0.0013 here, on 63,057 contested rows -- eight times the power of the xHR
comparison, so a well-powered null rather than an underexposed one.

THE REAL REASON IS THAT FIELDING HAS NO THRESHOLD. Carry acts through a step
function, and the fence is the only step function on a baseball field. Across
the observed carry range the two rates behave completely differently:

    carry band      n        HR rate     field-out rate (non-HR)
    <94         4,367         0.0323              0.6931
    94-98      14,591         0.0423              0.7000
    98-102     47,716         0.0438              0.7025
    102-106    31,933         0.0463              0.6999
    106+       15,566         0.0503              0.6940

    HR rate moves 1.56x. Field-out rate moves 1.001x.

Ten extra feet either clears the fence or does not, and near the wall that is
decisive. A fielder's catch probability is a smooth function of where the ball
lands, and ten feet on a four-hundred-foot flight is two and a half percent of
the distance -- far too little to move a probability that is already almost
entirely determined by exit velocity, launch angle and spray angle.

So the null is not about the grain. It is about the shape of the outcome.

Park identity fails for a related reason. Park BABIP genuinely varies -- the
spread is 5.6 percentage points and Coors Field is the extreme -- but that
variation is mostly in which batted balls get hit there, not in how a given
batted ball is converted. Conditional on exit velocity, launch angle and spray
angle, the park has little left to say.

The rungs are kept in the ladder anyway. A null that is measured and reported
is worth more than a rung quietly deleted, and Phase 12 will want to know that
this was tested rather than assumed.
"""

from mlb_env_bot.models.component import Component, Specification

TARGET = "is_field_out"
SOURCE_TABLE = "batted_ball"

CONTACT_FEATURES: tuple[str, ...] = (
    "launch_speed_mph",
    "launch_angle_deg",
    "spray_angle_deg",
)
"""What the bat did.

Spray angle here is the WIND-FACING form, signed toward the right-field side,
not the pull-signed form xHR uses. A crosswind pushes a ball one way over the
ground regardless of who is batting, and fielders stand in fixed places. The
pull-signed version would average the two handednesses to nothing.
"""

PARK_FEATURES: tuple[str, ...] = ("park_id",)
"""Park identity: fence distances, foul ground, and how much outfield there is
to cover. The control the environment must beat.
"""

ALIGNMENT_FEATURES: tuple[str, ...] = (
    "if_fielding_alignment",
    "of_fielding_alignment",
    "base_out_state_before",
)
"""Where the defence was standing.

A shifted infield converts ground balls a standard one does not, and the
alignment is chosen before the pitch, so it is known in advance rather than a
consequence of the ball.
"""

CARRY_FEATURES: tuple[str, ...] = (
    "env_carry_index",
    "env_wind_cross_l_to_r_mph",
)
"""The same physics composite xHR deploys, for the same reason.

Carry index integrates wind, temperature, humidity, pressure and altitude into
one number by flying a reference ball through them, so its constituents are
not supplied alongside it.
"""

CATEGORICAL: tuple[str, ...] = (
    "park_id",
    "if_fielding_alignment",
    "of_fielding_alignment",
    "base_out_state_before",
)

MONOTONIC: dict[str, int] = {
    "env_carry_index": -1,
}
"""Carry is constrained DOWNWARD here, and that is not a contradiction.

The constraint is retained even though the carry rung is not deployed, so that
the rung measures a correctly-shaped null rather than an unconstrained one.

In xHR, more carry means more home runs: +1. Here, more carry means the ball
travels further past the fielders, so the probability of it being caught can
only fall: -1. Same physical fact, opposite sign, because the target is the
complement. Getting this sign wrong would be the single most plausible way to
ship a model that looks fine and is backwards.

Exit velocity is deliberately NOT constrained. Harder contact is caught more
often at some launch angles -- a screaming line drive at a fielder is an out
where a soft looper falls in -- so the true shape is not monotone.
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
        "Adds park identity, which carries fence distance and foul ground.",
        categorical=CATEGORICAL,
    ),
    Specification(
        "contact_park_defence",
        CONTACT_FEATURES + PARK_FEATURES + ALIGNMENT_FEATURES,
        "Adds where the fielders were standing and the base-out state that put them there.",
        categorical=CATEGORICAL,
    ),
    Specification(
        "contact_park_defence_carry",
        CONTACT_FEATURES + PARK_FEATURES + ALIGNMENT_FEATURES + CARRY_FEATURES,
        "Adds the day's carry. The number this model exists to produce.",
        categorical=CATEGORICAL,
    ),
)

FIELD_OUT = Component(
    name="field_out",
    source_table=SOURCE_TABLE,
    target=TARGET,
    specifications=SPECIFICATIONS,
    deployed="contact",
    description="Probability a ball in play is turned into an out.",
    monotonic=MONOTONIC,
    row_filter="not is_home_run",
    required_columns=("launch_speed_mph", "launch_angle_deg"),
)
