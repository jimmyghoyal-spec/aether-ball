"""Carry: how far a reference batted ball flies under given conditions.

The whole project turns on this. Environmental effects reach home run
probability through flight distance, and flight distance is what this module
computes.

THE REFERENCE BALL
------------------
Carry is measured with a fixed batted ball so that only the *conditions* vary.
Its exit velocity and launch angle are the medians of every 2026 batted ball
that carried past 360 feet: 102.4 mph at 28 degrees.

WHY IT IS AN INDEX, NOT A DISTANCE
----------------------------------
Two reasons, and the second is the one that matters.

First, the raw distance is dominated by which park a game is in, because
elevation is nearly collinear with park identity. Reported park-relative --
against that park's own seasonal mean -- it carries only what the conditions
did, and cannot smuggle park identity into an environmental coefficient
(CLAUDE.md).

Second, the absolute distance is not trustworthy. A batted ball spends about
77% of its flight outside the speed range the drag coefficient could be
measured over, and the engine flies it some 15 to 20 feet further than the
observed home run landing distance as a result. Sweeping the unmeasured part
of the drag curve across its whole plausible range moves absolute distance by
21 feet and moves the index by about one point, because a ratio cancels what
is common to numerator and denominator. The index survives the uncertainty;
a distance would not.

Pure. Conditions come in as arguments; nothing is looked up.
"""

from functools import lru_cache
from math import cos, radians, sin
from typing import Final, NamedTuple

from mlb_env_bot.physics import atmosphere
from mlb_env_bot.physics.aero import (
    DEFAULT_EXTENSION,
    DragExtension,
    drag_coefficient,
    lift_coefficient,
)
from mlb_env_bot.physics.constants import BALL_MASS_KG, STANDARD_GRAVITY_M_S2
from mlb_env_bot.physics.drag import Vector3, aerodynamic_force_n, ball_radius_m
from mlb_env_bot.physics.trajectory import FlightResult, integrate_flight
from mlb_env_bot.physics.units import feet_to_meters, m_s_to_mph, mph_to_m_s

REFERENCE_EXIT_VELOCITY_MPH: Final[float] = 102.4
"""Median exit velocity of a 2026 batted ball carrying past 360 feet."""

REFERENCE_LAUNCH_ANGLE_DEG: Final[float] = 28.0
"""Median launch angle of the same set."""

REFERENCE_BACKSPIN_RPM: Final[float] = 2100.0
"""Backspin on the reference ball.

Batted-ball spin is not published by any source this project reads, so this is
a stated property of the reference ball rather than a measurement. It sits in
the middle of the range commonly reported for well-struck fly balls.

It does not need to be exactly right. The reference ball is the same in every
game, so its spin cancels out of the index the same way the unmeasured part of
the drag curve does. It would matter for an absolute distance, which this
engine does not claim to produce.
"""

REFERENCE_CONTACT_HEIGHT_M: Final[float] = 0.9
"""Roughly waist height. The ball leaves the bat from here, not the ground."""

LEAGUE_MEAN_AIR_DENSITY_KG_M3: Final[float] = 1.1845
"""Mean observed air density across the 2026 season, for calibration."""

OBSERVED_HOME_RUN_DISTANCE_FT: Final[float] = 391.0
"""Observed mean landing distance for 100-104 mph at 26-30 degrees, 2026.

The engine flies the reference ball roughly 15 to 20 feet further than this.
That gap is documented in physics/aero.py: most of a batted ball's flight
happens outside the speed range the drag coefficient could be measured over.
It is why this module reports an index and not a distance.
"""

INTEGRATION_TIMESTEP_S: Final[float] = 0.010
"""Ten milliseconds.

Runge-Kutta 4 is accurate enough here that shrinking this to one millisecond
changes the landing distance by half a thousandth of a foot, while costing ten
times as much. The step is set by what the integrator needs, not by caution.
"""

MAX_INTEGRATION_STEPS: Final[int] = 1500
"""Fifteen seconds of flight. A fly ball hangs for about six."""


class CarryResult(NamedTuple):
    """Outcome of flying the reference ball.

    Attributes:
        distance_ft: Horizontal distance at landing.
        hang_time_s: Time of flight.
        apex_ft: Greatest height reached.
        landed: False when the step budget ran out, which makes the distance
            censored rather than short.
        drag_extrapolated_fraction: Share of integration steps whose speed fell
            outside the range the drag coefficient was measured over. High
            values mean the trajectory spent its time where the coefficient is
            an extrapolation held at the boundary.
    """

    distance_ft: float
    hang_time_s: float
    apex_ft: float
    landed: bool
    drag_extrapolated_fraction: float


def fly_reference_ball(
    air_density_kg_m3: float,
    wind_out_to_center_mph: float = 0.0,
    wind_cross_l_to_r_mph: float = 0.0,
    *,
    exit_velocity_mph: float = REFERENCE_EXIT_VELOCITY_MPH,
    launch_angle_deg: float = REFERENCE_LAUNCH_ANGLE_DEG,
    backspin_rpm: float = REFERENCE_BACKSPIN_RPM,
    spray_angle_deg: float = 0.0,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    drag_extension: DragExtension = DEFAULT_EXTENSION,
) -> CarryResult:
    """Fly a batted ball and report how far it carries.

    Args:
        air_density_kg_m3: Air density at the park, from the physics engine.
        wind_out_to_center_mph: Wind along the centre-field axis, positive out.
        wind_cross_l_to_r_mph: Crosswind, positive toward the right-field line.
        exit_velocity_mph: Speed off the bat.
        launch_angle_deg: Vertical angle off the bat.
        backspin_rpm: Backspin. The default is calibrated, not assumed.
        spray_angle_deg: Horizontal angle, positive toward right field.
        gravity_m_s2: Local gravity.
        drag_extension: Shape of the drag curve outside the measured 68-98 mph
            window, which is most of a batted ball's flight.

    Returns:
        The flight.

    Raises:
        ValueError: If density is not positive or the launch angle is not a
            batted ball.
    """
    if air_density_kg_m3 <= 0.0:
        msg = f"air_density_kg_m3 must be positive, got {air_density_kg_m3}"
        raise ValueError(msg)
    if not -90.0 < launch_angle_deg < 90.0:
        msg = f"launch_angle_deg must lie in (-90, 90), got {launch_angle_deg}"
        raise ValueError(msg)

    speed = mph_to_m_s(exit_velocity_mph)
    elevation = radians(launch_angle_deg)
    azimuth = radians(spray_angle_deg)

    velocity = Vector3(
        speed * cos(elevation) * cos(azimuth),
        speed * cos(elevation) * sin(azimuth),
        speed * sin(elevation),
    )
    position = Vector3(0.0, 0.0, REFERENCE_CONTACT_HEIGHT_M)

    wind = Vector3(mph_to_m_s(wind_out_to_center_mph), mph_to_m_s(wind_cross_l_to_r_mph), 0.0)

    omega = backspin_rpm * 2.0 * 3.141592653589793 / 60.0
    spin = Vector3(omega * sin(azimuth), -omega * cos(azimuth), 0.0)
    radius = ball_radius_m()

    steps = {"total": 0, "extrapolated": 0}

    def force(position_m: Vector3, velocity_m_s: Vector3) -> Vector3:
        """Aerodynamic force on the ball, counting steps outside the drag domain."""
        _ = position_m
        relative = velocity_m_s.minus(wind)
        speed_rel = relative.magnitude()
        if speed_rel <= 0.0:
            return Vector3(0.0, 0.0, 0.0)

        drag = drag_coefficient(m_s_to_mph(speed_rel), drag_extension)
        steps["total"] += 1
        steps["extrapolated"] += int(drag.extrapolated)

        lift = lift_coefficient(radius * omega / speed_rel)
        return aerodynamic_force_n(relative, spin, air_density_kg_m3, drag.coefficient, lift)

    flight: FlightResult = integrate_flight(
        initial_position_m=position,
        initial_velocity_m_s=velocity,
        force_model=force,
        gravity_m_s2=gravity_m_s2,
        mass_kg=BALL_MASS_KG,
        timestep_s=INTEGRATION_TIMESTEP_S,
        terminal_height_m=0.0,
        max_steps=MAX_INTEGRATION_STEPS,
    )

    extrapolated = steps["extrapolated"] / steps["total"] if steps["total"] else 0.0
    return CarryResult(
        distance_ft=flight.carry_distance_m / feet_to_meters(1.0),
        hang_time_s=flight.hang_time_s,
        apex_ft=flight.apex_height_m / feet_to_meters(1.0),
        landed=flight.landed,
        drag_extrapolated_fraction=extrapolated,
    )


def carry_index(distance_ft: float, park_reference_ft: float) -> float:
    """Carry relative to a park's own baseline, scaled so 100 is neutral.

    Park-relative by construction. Elevation is nearly collinear with park
    identity, so a raw distance would let a model attribute the park to the
    weather; dividing by a baseline computed at that park's own elevation
    leaves only what the conditions did.

    The baseline to pass is :func:`standard_carry_ft`, which is a standard day
    at that elevation. A realised seasonal mean also works arithmetically and
    is not causal -- see that function for why the project moved off it.

    Args:
        distance_ft: Reference-ball distance under the conditions of interest.
        park_reference_ft: That park's baseline for the same quantity.

    Returns:
        The index. Above 100 means the air carried better than a standard day
        at this park.

    Raises:
        ValueError: If the reference is not positive.
    """
    if park_reference_ft <= 0.0:
        msg = f"park_reference_ft must be positive, got {park_reference_ft}"
        raise ValueError(msg)
    return 100.0 * distance_ft / park_reference_ft


STANDARD_SEA_LEVEL_PRESSURE_PA: Final[float] = 101_325.0
"""ISA sea-level pressure. The anchor for every park's baseline."""

STANDARD_TEMP_K: Final[float] = 293.15
"""20 degrees Celsius. A mild day, near the league's median game temperature."""

STANDARD_RELATIVE_HUMIDITY: Final[float] = 0.50
"""Half saturated.

Humidity is the smallest of the three terms -- across its whole range it moves
density by about 1% against 2% for ten degrees -- so the exact choice matters
little. It is fixed rather than omitted because omitting it would mean dry
air, which is the extreme rather than the middle.
"""


def standard_density_at_elevation(elevation_m: float) -> float:
    """Air density on a standard day at a given elevation.

    The barometric formula from sea level, then humid-air density at 20C and
    half saturation. Depends only on elevation, which is a sourced reference
    datum, so it is knowable before a season starts and identical every year.

    Args:
        elevation_m: Park elevation above sea level.

    Returns:
        Density in kg/m^3.
    """
    pressure = atmosphere.pressure_at_elevation_pa(
        elevation_m,
        sea_level_pressure_pa=STANDARD_SEA_LEVEL_PRESSURE_PA,
        sea_level_temp_k=STANDARD_TEMP_K,
    )
    return atmosphere.air_density_kg_m3(STANDARD_TEMP_K, pressure, STANDARD_RELATIVE_HUMIDITY)


@lru_cache(maxsize=512)
def standard_carry_ft(elevation_m: float) -> float:
    """How far the reference ball flies on a standard day at this elevation.

    Memoised, because this integrates a full trajectory and the league has
    about thirty distinct elevations. Callers ask for it once per row -- per
    game in `parse/conditions.py`, per batted ball in Phase 20's directional
    carry -- and uncached it was 78% of the runtime of the directional build
    and about two minutes of every feature rebuild, all of it recomputing
    thirty answers a hundred thousand times.

    The cache does not make this impure under rule 4: the function is a
    deterministic map from one float, it reads nothing outside its argument,
    and memoising it changes no observable behaviour. `tests/test_physics_purity.py`
    continues to pass, and `test_standard_carry_is_memoised` pins the speedup
    so it cannot be silently removed.

    THE DENOMINATOR OF THE CARRY INDEX, and the reason the index is causal.

    The first version of this project divided by each park's own SEASONAL MEAN
    carry. That is park-relative, which is the property that matters -- it
    keeps elevation out of the weather signal, because elevation is nearly
    collinear with park identity and a raw distance would let a model
    attribute the park to the air.

    But a seasonal mean is not knowable until the season is over. A June game
    was being normalised by a denominator containing August weather, which is
    future information in a feature fed to a walk-forward model. The effect
    was mild in mid-season and reached 1.4 index points before mid-May, and in
    April the quantity could not be computed at all.

    Flying the same ball through a STANDARD day at the park's own elevation
    keeps every property that mattered and drops the one that did not:

    * park-relative, because each park's baseline is its own elevation;
    * causal, because elevation is a fixed reference datum;
    * stable across seasons, so a 2024 index and a 2026 index mean the same
      thing -- which any multi-season work needs;
    * defined on the first day of a season.

    What changes in meaning: 100 now reads "a standard day at this park"
    rather than "this park's average day". A reliably hot park therefore sits
    above 100 on a typical night, which is a physical statement rather than a
    circular one. Park identity is a separate model feature and absorbs the
    park's climate, so nothing downstream loses the ability to tell them apart.

    Args:
        elevation_m: Park elevation above sea level.

    Returns:
        Distance in feet.

    Raises:
        ValueError: If the reference ball does not land, which would mean the
            integrator bounds are wrong rather than the air being unusual.
    """
    flight = fly_reference_ball(standard_density_at_elevation(elevation_m), 0.0, 0.0)
    if not flight.landed:
        msg = f"reference ball did not land at elevation {elevation_m} m"
        raise ValueError(msg)
    return flight.distance_ft
