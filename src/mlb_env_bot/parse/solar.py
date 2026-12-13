"""Solar geometry for timestamped events.

The sun moves. Over a three-hour evening game at Coors Field its altitude
falls from 25 degrees to below the horizon and its azimuth swings 28 degrees,
which is the entire reason this is computed per event rather than per game: a
game-level value, like the scheduled day/night flag, is constant within a game
and therefore blind to the thing worth measuring.

The NOAA position algorithm lives in physics/solar.py and is pure. This module
is the boundary that feeds it timestamps and park coordinates and turns the
result into columns.

What is NOT computed here is the shadow state. Whether the shadow line has
reached the plate depends on the stadium's rim height and its distance from
home, and neither is sourced (CLAUDE.md rule 1). What is computed instead is
``shadow_length_ratio``, the shadow a structure casts per foot of its own
height -- pure trigonometry, park-independent, and exactly the factor a rim
height would be multiplied by once someone sources one.
"""

from dataclasses import dataclass
from math import isfinite, tan
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.physics.solar import solar_position, sun_relative_to_park_deg

log = get_logger(__name__)

TWILIGHT_CEILING_DEG = 10.0
LOW_SUN_CEILING_DEG = 30.0

BATTERS_EYE_HALF_WIDTH_DEG = 45.0
BEHIND_BATTER_THRESHOLD_DEG = 135.0

MAX_SHADOW_RATIO = 100.0
"""Cap on the shadow-length ratio.

The ratio is 1/tan(altitude), which runs to infinity as the sun touches the
horizon. Past a hundred feet of shadow per foot of structure the number has
stopped meaning anything a ballpark cares about, and an unbounded value would
poison any model that takes a mean.
"""


@dataclass(slots=True)
class SolarReport:
    """What a solar build produced."""

    events: int = 0
    computed: int = 0
    missing_timestamp: int = 0
    missing_coordinates: int = 0
    missing_bearing: int = 0
    unique_positions: int = 0
    daylight: int = 0

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"{self.events:,} events, {self.computed:,} positioned "
            f"({self.unique_positions:,} distinct park-minutes), "
            f"{self.daylight:,} in daylight; "
            f"{self.missing_timestamp} without a timestamp, "
            f"{self.missing_coordinates} without coordinates, "
            f"{self.missing_bearing} without a park bearing"
        )


def daylight_state(altitude_deg: float | None) -> str | None:
    """Bucket the sun's altitude, matching the catalog's bins.

    Replaces the scheduled day/night flag, which is constant within a game and
    so cannot see the sun setting during one.
    """
    if altitude_deg is None or not isfinite(altitude_deg):
        return None
    if altitude_deg <= 0.0:
        return "night"
    if altitude_deg < TWILIGHT_CEILING_DEG:
        return "twilight"
    if altitude_deg < LOW_SUN_CEILING_DEG:
        return "low"
    return "high"


def sun_sector(relative_deg: float | None) -> str | None:
    """Which part of the park the sun sits over, matching the catalog's bins.

    Zero means the sun is beyond centre field, straight down the batter's line
    of sight.
    """
    if relative_deg is None or not isfinite(relative_deg):
        return None
    if abs(relative_deg) <= BATTERS_EYE_HALF_WIDTH_DEG:
        return "batters_eye"
    if abs(relative_deg) >= BEHIND_BATTER_THRESHOLD_DEG:
        return "behind_batter"
    return "first_base_side" if relative_deg > 0 else "third_base_side"


def shadow_length_ratio(altitude_deg: float | None) -> float | None:
    """Feet of shadow cast per foot of structure height.

    Pure trigonometry and park-independent: 1/tan(altitude). At 45 degrees a
    structure casts a shadow as long as it is tall; at 10 degrees, nearly six
    times its height.

    This is deliberately not a shadow *state*. Turning it into one needs the
    stadium's rim height and its distance from home plate, and neither is
    sourced -- so what is stored is the factor a rim height would be
    multiplied by, and the state stays null (CLAUDE.md rule 1).

    Returns:
        The ratio, capped; or None when the sun is at or below the horizon,
        where everything is in shadow and the ratio is meaningless.
    """
    if altitude_deg is None or not isfinite(altitude_deg) or altitude_deg <= 0.0:
        return None
    tangent = tan(np.radians(altitude_deg))
    if tangent <= 0.0:
        return None
    return float(min(1.0 / tangent, MAX_SHADOW_RATIO))


@dataclass(frozen=True, slots=True)
class ParkGeometry:
    """The park facts solar geometry needs.

    Attributes:
        latitude_deg: Positive north.
        longitude_deg: Positive east.
        center_field_bearing_deg: Home plate toward centre field, or None.
    """

    latitude_deg: float
    longitude_deg: float
    center_field_bearing_deg: float | None


def park_geometry(stadiums: dict[str, Any]) -> dict[str, ParkGeometry]:
    """Extract what this module needs from the stadium table.

    A park missing coordinates is absent from the result rather than defaulted
    to anywhere, so its events carry null solar columns.
    """
    out: dict[str, ParkGeometry] = {}
    for park_id, stadium in stadiums.items():
        latitude = getattr(stadium, "latitude_deg", None)
        longitude = getattr(stadium, "longitude_deg", None)
        if latitude is None or longitude is None:
            continue
        out[park_id] = ParkGeometry(
            float(latitude),
            float(longitude),
            getattr(stadium, "center_field_bearing_deg", None),
        )
    return out


Position = tuple[float | None, float | None, float | None]


def _solve_positions(
    keys: set[tuple[str, Any]], geometry: dict[str, ParkGeometry]
) -> tuple[dict[tuple[str, Any], Position], int, int]:
    """Solve the sun's position once per distinct park-minute.

    Returns:
        ``(positions, parks_without_coordinates, parks_without_a_bearing)``.
    """
    positions: dict[tuple[str, Any], Position] = {}
    missing_coordinates = 0
    missing_bearing = 0

    for key in keys:
        park_id, moment = key
        park = geometry.get(park_id)
        if park is None:
            positions[key] = (None, None, None)
            missing_coordinates += 1
            continue

        position = solar_position(moment, park.latitude_deg, park.longitude_deg)
        if park.center_field_bearing_deg is None:
            relative = None
            missing_bearing += 1
        else:
            relative = sun_relative_to_park_deg(position.azimuth_deg, park.center_field_bearing_deg)
        positions[key] = (position.altitude_deg, position.azimuth_deg, relative)

    return positions, missing_coordinates, missing_bearing


def attach_solar(
    frame: pd.DataFrame,
    stadiums: dict[str, Any],
    *,
    timestamp_column: str,
    park_column: str = "park_id",
    prefix: str = "sun",
) -> tuple[pd.DataFrame, SolarReport]:
    """Add solar columns to a frame of timestamped events.

    Positions are computed once per distinct park-minute and mapped back. The
    sun moves a quarter of a degree a minute, so finer resolution is noise, and
    a season of pitches collapses to a fraction of that many distinct
    positions.

    Args:
        frame: Events to annotate.
        stadiums: Park id to :class:`~mlb_env_bot.schemas.Stadium`.
        timestamp_column: Column holding a UTC timestamp.
        park_column: Column holding the park id.
        prefix: Column prefix for the results.

    Returns:
        ``(frame, report)``. Every added column is null where an input was
        missing; nothing is defaulted.
    """
    report = SolarReport(events=len(frame))
    if frame.empty:
        return frame, report

    geometry = park_geometry(stadiums)
    out = frame.copy()

    times = pd.to_datetime(out[timestamp_column], utc=True, errors="coerce")
    parks = out[park_column].astype("string")
    minutes = times.dt.floor("min")

    report.missing_timestamp = int(times.isna().sum())

    keys = pd.Series(
        [
            None if pd.isna(m) or pd.isna(p) else (str(p), m.to_pydatetime())
            for p, m in zip(parks, minutes, strict=True)
        ],
        index=out.index,
    )

    positions, missing_coordinates, missing_bearing = _solve_positions(
        {k for k in keys if k is not None}, geometry
    )
    report.unique_positions = len(positions)

    altitude: list[float | None] = []
    azimuth: list[float | None] = []
    relative_to_cf: list[float | None] = []
    for key in keys:
        if key is None or key not in positions:
            altitude.append(None)
            azimuth.append(None)
            relative_to_cf.append(None)
            continue
        a, z, r = positions[key]
        altitude.append(a)
        azimuth.append(z)
        relative_to_cf.append(r)

    out[f"{prefix}_altitude_deg"] = pd.array(altitude, dtype="Float64")
    out[f"{prefix}_azimuth_deg"] = pd.array(azimuth, dtype="Float64")
    out[f"{prefix}_relative_to_cf_deg"] = pd.array(relative_to_cf, dtype="Float64")
    out[f"{prefix}_daylight_state"] = pd.array(
        [daylight_state(a) for a in altitude], dtype="string"
    )
    out[f"{prefix}_sector"] = pd.array([sun_sector(r) for r in relative_to_cf], dtype="string")
    out[f"{prefix}_shadow_length_ratio"] = pd.array(
        [shadow_length_ratio(a) for a in altitude], dtype="Float64"
    )
    out[f"{prefix}_is_daylight"] = pd.array(
        [None if a is None else a > 0.0 for a in altitude], dtype="boolean"
    )

    report.computed = int(out[f"{prefix}_altitude_deg"].notna().sum())
    report.daylight = int(out[f"{prefix}_is_daylight"].fillna(False).sum())
    report.missing_coordinates = missing_coordinates
    report.missing_bearing = missing_bearing

    log.info(
        "solar_attached",
        events=report.events,
        computed=report.computed,
        distinct_positions=report.unique_positions,
    )
    return out, report
