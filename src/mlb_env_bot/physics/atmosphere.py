"""Air state: vapour pressure, humid-air density, pressure at elevation.

Air density is the single most important environmental quantity in this
project. It sets the drag force, which sets carry. Everything downstream of
"how far does a ball fly" runs through this module.

All inputs and outputs SI. Pure.
"""

from math import exp

from mlb_env_bot.physics.constants import (
    MOLAR_MASS_DRY_AIR_KG_MOL,
    SPECIFIC_GAS_CONSTANT_DRY_AIR_J_KG_K,
    SPECIFIC_GAS_CONSTANT_WATER_VAPOR_J_KG_K,
    STANDARD_GRAVITY_M_S2,
    TROPOSPHERIC_LAPSE_RATE_K_M,
    UNIVERSAL_GAS_CONSTANT_J_MOL_K,
    ZERO_CELSIUS_IN_KELVIN,
)


def saturation_vapor_pressure_pa(temp_k: float) -> float:
    """Saturation vapour pressure of water over liquid, in pascals.

    Buck (1981), equation 4a, "New Equations for Computing Vapor Pressure and
    Enhancement Factor", J. Appl. Meteorol. 20, 1527-1532. Accurate to better
    than 0.2% over -30 to +50 degC, which covers every game ever played.

    Args:
        temp_k: Air temperature in kelvin. Must be above absolute zero.

    Returns:
        Saturation vapour pressure in pascals.

    Raises:
        ValueError: If ``temp_k`` is not physical.
    """
    if temp_k <= 0.0:
        msg = f"temp_k must be positive, got {temp_k}"
        raise ValueError(msg)

    temp_c = temp_k - ZERO_CELSIUS_IN_KELVIN
    e_s_hpa = 6.1121 * exp((18.678 - temp_c / 234.5) * temp_c / (257.14 + temp_c))
    return e_s_hpa * 100.0


def vapor_pressure_pa(temp_k: float, relative_humidity: float) -> float:
    """Actual partial pressure of water vapour, in pascals.

    Args:
        temp_k: Air temperature in kelvin.
        relative_humidity: Fraction in ``[0, 1]``, not a percentage. A value
            above 1 is rejected rather than clipped, because a percentage
            passed here by mistake would otherwise silently produce a 100x
            error in vapour pressure.

    Returns:
        Water vapour partial pressure in pascals.

    Raises:
        ValueError: If ``relative_humidity`` is outside ``[0, 1]``.
    """
    if not 0.0 <= relative_humidity <= 1.0:
        msg = (
            f"relative_humidity must be a fraction in [0, 1], got {relative_humidity}. "
            "If this came from a percentage field, divide by 100 at the boundary."
        )
        raise ValueError(msg)

    return relative_humidity * saturation_vapor_pressure_pa(temp_k)


def air_density_kg_m3(
    temp_k: float,
    pressure_pa: float,
    relative_humidity: float,
) -> float:
    """Density of humid air, in kg/m^3.

    Humid air is *less* dense than dry air at the same temperature and
    pressure, because water vapour has a lower molar mass than the nitrogen
    and oxygen it displaces. This is counter-intuitive and is a common source
    of sign errors in carry models.

    Uses the partial-pressure form: rho = p_d/(R_d T) + p_v/(R_v T).

    Args:
        temp_k: Air temperature in kelvin.
        pressure_pa: Total (station) barometric pressure in pascals. This is
            station pressure, not sea-level-adjusted altimeter pressure.
            Passing an altimeter setting for a high-elevation park will
            overstate density by several percent.
        relative_humidity: Fraction in ``[0, 1]``.

    Returns:
        Air density in kg/m^3.

    Raises:
        ValueError: If any input is unphysical.
    """
    if temp_k <= 0.0:
        msg = f"temp_k must be positive, got {temp_k}"
        raise ValueError(msg)
    if pressure_pa <= 0.0:
        msg = f"pressure_pa must be positive, got {pressure_pa}"
        raise ValueError(msg)

    p_v = vapor_pressure_pa(temp_k, relative_humidity)
    if p_v > pressure_pa:
        msg = (
            f"vapor pressure {p_v:.1f} Pa exceeds total pressure {pressure_pa:.1f} Pa; "
            "inputs are inconsistent"
        )
        raise ValueError(msg)

    p_d = pressure_pa - p_v
    return p_d / (SPECIFIC_GAS_CONSTANT_DRY_AIR_J_KG_K * temp_k) + p_v / (
        SPECIFIC_GAS_CONSTANT_WATER_VAPOR_J_KG_K * temp_k
    )


def pressure_at_elevation_pa(
    elevation_m: float,
    sea_level_pressure_pa: float,
    sea_level_temp_k: float,
) -> float:
    """Station pressure at an elevation, via the barometric formula.

    Uses the ISA troposphere form with a constant lapse rate. Valid to roughly
    11 km, which comfortably covers Coors Field at 1580 m.

    Args:
        elevation_m: Height above mean sea level in meters.
        sea_level_pressure_pa: Mean-sea-level pressure in pascals. For
            backtests this is the reported altimeter setting.
        sea_level_temp_k: Mean-sea-level temperature in kelvin.

    Returns:
        Station pressure in pascals.

    Raises:
        ValueError: If any input is unphysical.
    """
    if sea_level_pressure_pa <= 0.0:
        msg = f"sea_level_pressure_pa must be positive, got {sea_level_pressure_pa}"
        raise ValueError(msg)
    if sea_level_temp_k <= 0.0:
        msg = f"sea_level_temp_k must be positive, got {sea_level_temp_k}"
        raise ValueError(msg)

    exponent = (
        STANDARD_GRAVITY_M_S2
        * MOLAR_MASS_DRY_AIR_KG_MOL
        / (UNIVERSAL_GAS_CONSTANT_J_MOL_K * TROPOSPHERIC_LAPSE_RATE_K_M)
    )
    ratio = 1.0 - (TROPOSPHERIC_LAPSE_RATE_K_M * elevation_m) / sea_level_temp_k
    if ratio <= 0.0:
        msg = f"elevation_m={elevation_m} is above the troposphere model's valid range"
        raise ValueError(msg)

    return float(sea_level_pressure_pa * ratio**exponent)
