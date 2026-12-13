"""Physical constants and officially-specified baseball dimensions.

Every value here is either a defined SI constant or a published MLB rule.
Nothing is estimated. Each entry carries its source.
"""

from typing import Final

STANDARD_GRAVITY_M_S2: Final[float] = 9.80665
"""Standard acceleration of free fall. Defined exactly (CGPM, 3rd, 1901)."""

UNIVERSAL_GAS_CONSTANT_J_MOL_K: Final[float] = 8.314462618
"""Molar gas constant R. Defined exactly by the 2019 SI redefinition."""

SPECIFIC_GAS_CONSTANT_DRY_AIR_J_KG_K: Final[float] = 287.0528
"""R_d for dry air. CIPM-2007 composition."""

SPECIFIC_GAS_CONSTANT_WATER_VAPOR_J_KG_K: Final[float] = 461.495
"""R_v for water vapour."""

STANDARD_SEA_LEVEL_PRESSURE_PA: Final[float] = 101325.0
"""ISA sea-level pressure. Defined exactly."""

STANDARD_SEA_LEVEL_TEMPERATURE_K: Final[float] = 288.15
"""ISA sea-level temperature, 15 degC."""

TROPOSPHERIC_LAPSE_RATE_K_M: Final[float] = 0.0065
"""ISA temperature lapse rate in the troposphere."""

MOLAR_MASS_DRY_AIR_KG_MOL: Final[float] = 0.0289652
"""ISA dry-air molar mass."""

ZERO_CELSIUS_IN_KELVIN: Final[float] = 273.15
"""Defined exactly."""


BALL_MASS_KG: Final[float] = 0.14515
"""Midpoint of the rule-legal 5.00-5.25 oz range."""

BALL_MASS_MIN_KG: Final[float] = 0.14175
"""5.00 oz, the rule-legal floor."""

BALL_MASS_MAX_KG: Final[float] = 0.14883
"""5.25 oz, the rule-legal ceiling."""

BALL_CIRCUMFERENCE_M: Final[float] = 0.23178
"""Midpoint of the rule-legal 9.00-9.25 in range."""


EARTH_RADIUS_M: Final[float] = 6_371_008.8
"""IUGG mean Earth radius."""


UNSOURCED: Final[None] = None
"""Explicit marker for a datum this project has not yet verified.

CLAUDE.md rule 1: emit ``None`` and record the field in ``todo_verify``.
Never substitute a plausible-looking number.
"""
