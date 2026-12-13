"""Unit conversion. SI internally; convert only at the system boundary.

Column names carry their units (``temp_f``, ``wind_speed_mph``, ``distance_ft``,
``elevation_m``), so every function here is named for the direction it moves.

Pure: no I/O, no state. Part of the physics purity contract.
"""

from math import radians

from mlb_env_bot.physics.constants import ZERO_CELSIUS_IN_KELVIN

_FEET_PER_METER = 3.280839895013123
_METERS_PER_FOOT = 0.3048
_METERS_PER_MILE = 1609.344
_SECONDS_PER_HOUR = 3600.0
_PA_PER_INHG = 3386.388640341
_PA_PER_MBAR = 100.0


def fahrenheit_to_kelvin(temp_f: float) -> float:
    """Convert degrees Fahrenheit to kelvin."""
    return (temp_f - 32.0) * 5.0 / 9.0 + ZERO_CELSIUS_IN_KELVIN


def kelvin_to_fahrenheit(temp_k: float) -> float:
    """Convert kelvin to degrees Fahrenheit."""
    return (temp_k - ZERO_CELSIUS_IN_KELVIN) * 9.0 / 5.0 + 32.0


def celsius_to_kelvin(temp_c: float) -> float:
    """Convert degrees Celsius to kelvin."""
    return temp_c + ZERO_CELSIUS_IN_KELVIN


def kelvin_to_celsius(temp_k: float) -> float:
    """Convert kelvin to degrees Celsius."""
    return temp_k - ZERO_CELSIUS_IN_KELVIN


def feet_to_meters(distance_ft: float) -> float:
    """Convert feet to meters."""
    return distance_ft * _METERS_PER_FOOT


def meters_to_feet(distance_m: float) -> float:
    """Convert meters to feet."""
    return distance_m * _FEET_PER_METER


def inches_to_meters(distance_in: float) -> float:
    """Convert inches to meters."""
    return distance_in * _METERS_PER_FOOT / 12.0


def meters_to_inches(distance_m: float) -> float:
    """Convert meters to inches."""
    return distance_m * _FEET_PER_METER * 12.0


def mph_to_m_s(speed_mph: float) -> float:
    """Convert miles per hour to meters per second."""
    return speed_mph * _METERS_PER_MILE / _SECONDS_PER_HOUR


def m_s_to_mph(speed_m_s: float) -> float:
    """Convert meters per second to miles per hour."""
    return speed_m_s * _SECONDS_PER_HOUR / _METERS_PER_MILE


def inhg_to_pa(pressure_inhg: float) -> float:
    """Convert inches of mercury to pascals."""
    return pressure_inhg * _PA_PER_INHG


def pa_to_inhg(pressure_pa: float) -> float:
    """Convert pascals to inches of mercury."""
    return pressure_pa / _PA_PER_INHG


def mbar_to_pa(pressure_mbar: float) -> float:
    """Convert millibars (hectopascals) to pascals."""
    return pressure_mbar * _PA_PER_MBAR


def pa_to_mbar(pressure_pa: float) -> float:
    """Convert pascals to millibars (hectopascals)."""
    return pressure_pa / _PA_PER_MBAR


def compass_to_math_radians(bearing_deg: float) -> float:
    """Convert a compass bearing to a standard math-convention angle.

    Compass bearings run clockwise from north. Math angles run
    counter-clockwise from east. Getting this backwards silently mirrors every
    wind-relative-to-park-bearing feature, so it lives in one place.
    """
    return radians(90.0 - bearing_deg)


def normalize_bearing_deg(bearing_deg: float) -> float:
    """Wrap any bearing into ``[0, 360)``."""
    return bearing_deg % 360.0


def signed_bearing_delta_deg(from_deg: float, to_deg: float) -> float:
    """Smallest signed rotation from one bearing to another, in ``(-180, 180]``.

    Positive is clockwise. Used to place wind direction against a park's
    home-plate-to-centre-field bearing.
    """
    delta = (to_deg - from_deg + 180.0) % 360.0 - 180.0
    return delta + 360.0 if delta <= -180.0 else delta
