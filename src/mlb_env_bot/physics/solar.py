"""Solar geometry: where the sun is, from a park, at an instant.

Drives three distinct condition families that are usually collapsed into a
single "day game" flag and should not be:

  * shadow line position relative to the plate and the mound
  * sun altitude and azimuth relative to the batter's eye
  * radiative heating of the field surface and the air above it

Implements the NOAA Solar Position Algorithm in its standard low-precision
form (Meeus, *Astronomical Algorithms*, 2nd ed., ch. 25 and 13). Accurate to
better than 0.1 degrees for the years and latitudes involved here, which is
far tighter than the shadow geometry needs.

Pure: no timezone-database reads, no config. Callers pass a UTC-aware instant
and explicit coordinates.
"""

from datetime import UTC, datetime
from math import acos, asin, atan2, cos, degrees, radians, sin, tan
from typing import NamedTuple

from mlb_env_bot.physics.units import signed_bearing_delta_deg


class SolarPosition(NamedTuple):
    """The sun's apparent position from a point on the ground.

    Attributes:
        altitude_deg: Degrees above the horizon. Negative means below it.
            Civil twilight is roughly -6 to 0.
        azimuth_deg: Compass bearing to the sun, degrees clockwise from true
            north. Directly comparable to a park's centre-field bearing.
        declination_deg: Solar declination for the instant.
        hour_angle_deg: Local hour angle. Negative before solar noon.
    """

    altitude_deg: float
    azimuth_deg: float
    declination_deg: float
    hour_angle_deg: float


def julian_day(instant_utc: datetime) -> float:
    """Julian Day number for a UTC-aware instant.

    Args:
        instant_utc: A timezone-aware datetime. Naive datetimes are rejected
            rather than assumed to be UTC, because a naive local timestamp
            would put the sun in the wrong place by up to eight hours and the
            resulting shadow features would look plausible.

    Returns:
        Julian Day, including fractional day.

    Raises:
        ValueError: If the datetime is naive.
    """
    if instant_utc.tzinfo is None:
        msg = "instant_utc must be timezone-aware; naive datetimes are rejected"
        raise ValueError(msg)

    dt = instant_utc.astimezone(UTC)
    year, month = dt.year, dt.month
    day = dt.day + (dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond / 1e6) / 3600.0) / 24.0

    if month <= 2:
        year -= 1
        month += 12

    a = year // 100
    b = 2 - a + a // 4
    return int(365.25 * (year + 4716)) + int(30.6001 * (month + 1)) + day + b - 1524.5


def solar_position(
    instant_utc: datetime,
    latitude_deg: float,
    longitude_deg: float,
) -> SolarPosition:
    """Apparent solar position from a ground point at an instant.

    Args:
        instant_utc: Timezone-aware instant.
        latitude_deg: Positive north.
        longitude_deg: Positive east. US parks are negative. A sign error here
            shifts apparent solar time by twice the longitude offset, so the
            convention is stated rather than inferred.

    Returns:
        The position.

    Raises:
        ValueError: If coordinates are out of range or the instant is naive.
    """
    if not -90.0 <= latitude_deg <= 90.0:
        msg = f"latitude_deg out of range: {latitude_deg}"
        raise ValueError(msg)
    if not -180.0 <= longitude_deg <= 180.0:
        msg = f"longitude_deg out of range: {longitude_deg}"
        raise ValueError(msg)

    jd = julian_day(instant_utc)
    t = (jd - 2451545.0) / 36525.0

    geom_mean_long_deg = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360.0
    geom_mean_anom_deg = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    eccentricity = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)

    m_rad = radians(geom_mean_anom_deg)
    center = (
        sin(m_rad) * (1.914602 - t * (0.004817 + 0.000014 * t))
        + sin(2.0 * m_rad) * (0.019993 - 0.000101 * t)
        + sin(3.0 * m_rad) * 0.000289
    )

    true_long_deg = geom_mean_long_deg + center
    omega_deg = 125.04 - 1934.136 * t
    apparent_long_deg = true_long_deg - 0.00569 - 0.00478 * sin(radians(omega_deg))

    mean_obliquity_deg = (
        23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0
    )
    obliquity_deg = mean_obliquity_deg + 0.00256 * cos(radians(omega_deg))

    declination_deg = degrees(asin(sin(radians(obliquity_deg)) * sin(radians(apparent_long_deg))))

    var_y = tan(radians(obliquity_deg / 2.0)) ** 2
    l0_rad = radians(geom_mean_long_deg)
    eq_of_time_min = 4.0 * degrees(
        var_y * sin(2.0 * l0_rad)
        - 2.0 * eccentricity * sin(m_rad)
        + 4.0 * eccentricity * var_y * sin(m_rad) * cos(2.0 * l0_rad)
        - 0.5 * var_y * var_y * sin(4.0 * l0_rad)
        - 1.25 * eccentricity * eccentricity * sin(2.0 * m_rad)
    )

    dt = instant_utc.astimezone(UTC)
    minutes_utc = dt.hour * 60.0 + dt.minute + (dt.second + dt.microsecond / 1e6) / 60.0
    true_solar_time_min = (minutes_utc + eq_of_time_min + 4.0 * longitude_deg) % 1440.0

    hour_angle_deg = true_solar_time_min / 4.0 - 180.0

    lat_rad = radians(latitude_deg)
    dec_rad = radians(declination_deg)
    ha_rad = radians(hour_angle_deg)

    cos_zenith = sin(lat_rad) * sin(dec_rad) + cos(lat_rad) * cos(dec_rad) * cos(ha_rad)
    cos_zenith = max(-1.0, min(1.0, cos_zenith))
    zenith_rad = acos(cos_zenith)
    altitude_deg = 90.0 - degrees(zenith_rad)

    azimuth_rad = atan2(
        sin(ha_rad),
        cos(ha_rad) * sin(lat_rad) - tan(dec_rad) * cos(lat_rad),
    )
    azimuth_deg = (degrees(azimuth_rad) + 180.0) % 360.0

    return SolarPosition(
        altitude_deg=altitude_deg,
        azimuth_deg=azimuth_deg,
        declination_deg=declination_deg,
        hour_angle_deg=hour_angle_deg,
    )


def sun_relative_to_park_deg(
    solar_azimuth_deg: float,
    park_center_field_bearing_deg: float,
) -> float:
    """Where the sun sits relative to the centre-field axis, in ``(-180, 180]``.

    Zero means the sun is directly beyond centre field -- straight into the
    batter's eye. Plus or minus 180 means it is behind the plate.

    Args:
        solar_azimuth_deg: Compass bearing to the sun.
        park_center_field_bearing_deg: Compass bearing from home plate toward
            centre field, from the stadium reference table.

    Returns:
        Signed bearing difference in degrees, positive clockwise.
    """
    return signed_bearing_delta_deg(park_center_field_bearing_deg, solar_azimuth_deg)


def is_daylight(altitude_deg: float, horizon_deg: float = 0.0) -> bool:
    """Whether the sun is above a horizon.

    Args:
        altitude_deg: Solar altitude.
        horizon_deg: Threshold. Zero is the geometric horizon; -6 is civil
            twilight. Stadium rims sit well above the geometric horizon, so a
            park-specific effective horizon belongs in the stadium table. It
            is not defaulted here.

    Returns:
        True when the sun is above the given horizon.
    """
    return altitude_deg > horizon_deg
