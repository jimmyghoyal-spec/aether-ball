"""Wind decomposition relative to park orientation, and height scaling.

A wind speed with no direction and no park bearing is close to useless. What
matters to carry is the component along the home-plate-to-centre-field axis,
and what matters to spray-dependent outcomes is the crosswind component.

Pure. Every function takes the park bearing explicitly -- it is never looked
up here, because that would be a config read (CLAUDE.md rule 4) and the
stadium table is the only place bearings live.
"""

from math import cos, log, radians, sin
from typing import NamedTuple

from mlb_env_bot.physics.units import signed_bearing_delta_deg


class WindComponents(NamedTuple):
    """Wind resolved into park-relative components, in m/s.

    Attributes:
        out_to_center_m_s: Along the home-plate-to-centre-field axis. Positive
            blows out toward centre field and helps carry. Negative blows in.
        cross_l_to_r_m_s: Perpendicular to that axis. Positive pushes from the
            left-field line toward the right-field line, from the batter's
            point of view.
        speed_m_s: Total wind speed, the magnitude of the two components.
    """

    out_to_center_m_s: float
    cross_l_to_r_m_s: float
    speed_m_s: float


def resolve_wind(
    wind_speed_m_s: float,
    wind_from_bearing_deg: float,
    park_center_field_bearing_deg: float,
) -> WindComponents:
    """Resolve a meteorological wind onto a park's own axes.

    Meteorological convention is the direction wind blows *from*. A "270
    degree wind" comes out of the west and blows toward the east. Getting this
    inverted flips the sign of the single most important environmental feature
    in the project, so the argument is named ``wind_from_bearing_deg`` rather
    than anything ambiguous.

    Args:
        wind_speed_m_s: Wind speed in meters per second. Must be non-negative.
        wind_from_bearing_deg: Compass bearing the wind blows FROM, degrees
            clockwise from true north.
        park_center_field_bearing_deg: Compass bearing from home plate toward
            centre field, degrees clockwise from true north. Comes from the
            stadium reference table. If that field is null for a park, the
            caller must not call this function -- it must propagate the null.

    Returns:
        The park-relative decomposition.

    Raises:
        ValueError: If the speed is negative.
    """
    if wind_speed_m_s < 0.0:
        msg = f"wind_speed_m_s must be non-negative, got {wind_speed_m_s}"
        raise ValueError(msg)

    blowing_toward_deg = (wind_from_bearing_deg + 180.0) % 360.0

    theta = radians(signed_bearing_delta_deg(park_center_field_bearing_deg, blowing_toward_deg))

    return WindComponents(
        out_to_center_m_s=wind_speed_m_s * cos(theta),
        cross_l_to_r_m_s=wind_speed_m_s * sin(theta),
        speed_m_s=wind_speed_m_s,
    )


def log_wind_profile_m_s(
    reference_speed_m_s: float,
    reference_height_m: float,
    target_height_m: float,
    roughness_length_m: float,
) -> float:
    """Scale a wind speed from one height to another, log-law profile.

    Reported station wind is measured at 10 m in the open. A fly ball spends
    most of its flight between 10 and 40 m, inside a bowl that blocks and
    redirects flow. The log law is the standard neutral-stability correction
    for the height part of that gap. It does NOT model the stadium bowl.

    ``roughness_length_m`` has no default on purpose. A stadium's effective
    roughness is not a datum this project has sourced, and guessing it would
    put a fabricated number into every wind feature (CLAUDE.md rule 1). Until
    Phase 6 sources or fits it per park, callers pass a value explicitly and
    record the choice, or do not call this function at all.

    Args:
        reference_speed_m_s: Measured wind speed.
        reference_height_m: Height of the measurement, typically 10 m.
        target_height_m: Height to scale to.
        roughness_length_m: Surface roughness length z0.

    Returns:
        Wind speed at the target height, in m/s.

    Raises:
        ValueError: If any height is not above the roughness length.
    """
    if roughness_length_m <= 0.0:
        msg = f"roughness_length_m must be positive, got {roughness_length_m}"
        raise ValueError(msg)
    if reference_height_m <= roughness_length_m:
        msg = (
            f"reference_height_m ({reference_height_m}) must exceed "
            f"roughness_length_m ({roughness_length_m})"
        )
        raise ValueError(msg)
    if target_height_m <= roughness_length_m:
        msg = (
            f"target_height_m ({target_height_m}) must exceed "
            f"roughness_length_m ({roughness_length_m})"
        )
        raise ValueError(msg)

    return reference_speed_m_s * (
        log(target_height_m / roughness_length_m) / log(reference_height_m / roughness_length_m)
    )


def roof_attenuation(wind_speed_m_s: float, roof_is_closed: bool) -> float:
    """Zero the wind when the roof is closed, pass it through when open.

    Deliberately a hard gate rather than a tunable factor. A closed roof means
    no meaningful ambient wind at the field, and a partial factor would be an
    invented number. Retractable parks with the roof open are treated as open
    air; whether that is right is an open question for Phase 6, and it is
    listed in docs/STATISTICS.md as a condition to test rather than assume.

    Args:
        wind_speed_m_s: Ambient wind speed.
        roof_is_closed: Roof state at first pitch, from the game feed. If the
            feed does not report it, the caller must propagate null rather
            than assuming open.

    Returns:
        Effective field-level wind speed in m/s.
    """
    return 0.0 if roof_is_closed else wind_speed_m_s


class BallFrameWind(NamedTuple):
    """Wind resolved onto a batted ball's own direction of travel.

    Attributes:
        along_m_s: Component along the ball's path. Positive is a tailwind and
            carries the ball further.
        across_m_s: Component perpendicular to it, positive toward the ball's
            right. It shortens carry a little by raising the relative airspeed,
            and it moves the ball sideways.
    """

    along_m_s: float
    across_m_s: float


def resolve_to_ball_frame(
    wind_out_to_center_m_s: float,
    wind_cross_l_to_r_m_s: float,
    spray_angle_deg: float,
) -> BallFrameWind:
    """Rotate a park-relative wind onto the heading a ball was actually hit.

    The park frame has x toward centre field and y toward the right-field
    line. A ball hit at spray angle ``phi`` travels along ``(cos phi, sin
    phi)``, so the wind's component along its path is the projection onto that
    heading and the crosswise component is the projection onto the normal.

    This is what makes carry directional. A single index per game says a
    crosswind does nothing, when in fact the same 10 mph wind is worth about
    +22 ft to a ball pulled to right field and -24 ft to one hit to left.

    Args:
        wind_out_to_center_m_s: Park-relative wind, positive blowing out.
        wind_cross_l_to_r_m_s: Park-relative crosswind, positive toward the
            right-field line.
        spray_angle_deg: Where the ball was hit, positive toward right field.
            Must be the wind-facing spray angle, NOT the pull-signed one --
            the wind pushes one way regardless of who is batting.

    Returns:
        The wind in the ball's own frame.
    """
    angle = radians(spray_angle_deg)
    cosine, sine = cos(angle), sin(angle)
    return BallFrameWind(
        along_m_s=wind_out_to_center_m_s * cosine + wind_cross_l_to_r_m_s * sine,
        across_m_s=-wind_out_to_center_m_s * sine + wind_cross_l_to_r_m_s * cosine,
    )
