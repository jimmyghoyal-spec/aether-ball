"""Open-Meteo responses to hourly rows.

The response is columnar -- one list of timestamps and a parallel list per
variable -- so this module's job is to transpose it into rows and pin the
types, the same discipline as the Statcast schema.

Nothing here computes physics. Air density and park-relative wind happen in
silver, where the stadium table is available to supply the bearing.
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

VARIABLE_COLUMNS: dict[str, str] = {
    "temperature_2m": "temp_f",
    "relative_humidity_2m": "relative_humidity_pct",
    "dew_point_2m": "dew_point_f",
    "surface_pressure": "station_pressure_hpa",
    "pressure_msl": "sea_level_pressure_hpa",
    "wind_speed_10m": "wind_speed_mph",
    "wind_direction_10m": "wind_from_bearing_deg",
    "wind_gusts_10m": "wind_gust_mph",
    "precipitation": "precipitation_mm",
    "cloud_cover": "cloud_cover_pct",
}

COLUMN_DTYPES: dict[str, str] = dict.fromkeys(VARIABLE_COLUMNS.values(), "Float64")


@dataclass(slots=True)
class WeatherParseReport:
    """What a weather parse produced."""

    rows: int = 0
    parks: int = 0
    missing_variables: dict[str, int] = field(default_factory=dict)
    elevation_gaps: list[tuple[str, float, float]] = field(default_factory=list)

    def describe(self) -> str:
        """One-line human summary."""
        bits = [f"{self.rows:,} hours", f"{self.parks} parks"]
        if self.missing_variables:
            bits.append(f"{len(self.missing_variables)} variables missing somewhere")
        if self.elevation_gaps:
            bits.append(f"{len(self.elevation_gaps)} elevation disagreements")
        return ", ".join(bits)


def parse_response(payload: dict[str, Any], park_id: str, is_forecast: bool) -> pd.DataFrame:
    """Transpose one park-season response into hourly rows.

    Args:
        payload: Parsed Open-Meteo JSON.
        park_id: Park the request was for.
        is_forecast: Whether this came from the historical-forecast endpoint.
            Carried on every row, because grading a pre-game prediction
            against an observation scores the model on information it did not
            have (CLAUDE.md).

    Returns:
        One row per hour.
    """
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        return pd.DataFrame()

    data: dict[str, Any] = {
        "park_id": park_id,
        "valid_time_utc": pd.to_datetime(times, utc=True),
        "is_forecast": is_forecast,
    }

    for variable, column in VARIABLE_COLUMNS.items():
        values = hourly.get(variable)
        if values is None:
            log.warning("weather_variable_missing", park_id=park_id, variable=variable)
            data[column] = pd.Series([None] * len(times), dtype="Float64")
        else:
            data[column] = pd.Series(values, dtype="Float64")

    frame = pd.DataFrame(data)
    frame["source_elevation_m"] = payload.get("elevation")
    return frame


def build_weather_bronze(
    responses: list[tuple[str, dict[str, Any], bool]],
    stadium_elevations: dict[str, float] | None = None,
    elevation_tolerance_m: float = 100.0,
) -> tuple[pd.DataFrame, WeatherParseReport]:
    """Parse every archived response into one bronze table.

    Args:
        responses: ``(park_id, payload, is_forecast)`` triples.
        stadium_elevations: Park id to sourced elevation, for the cross-check.
        elevation_tolerance_m: How far the weather grid cell may sit from the
            park before it is worth flagging. A grid cell is a few kilometres
            across, so some disagreement is expected in hilly terrain; a large
            one means the coordinates point somewhere else.

    A park-season fetched in pieces overlaps on the day each top-up starts.
    Each hour is kept once: the reading with the most values present, and of
    equally complete ones the most recent fetch.

    Returns:
        ``(frame, report)``.
    """
    report = WeatherParseReport()
    frames: list[pd.DataFrame] = []
    seen: set[str] = set()

    for park_id, payload, is_forecast in responses:
        frame = parse_response(payload, park_id, is_forecast)
        if frame.empty:
            continue
        frames.append(frame)
        seen.add(park_id)

        sourced = (stadium_elevations or {}).get(park_id)
        reported = payload.get("elevation")
        if sourced is not None and reported is not None:
            gap = abs(float(reported) - float(sourced))
            if gap > elevation_tolerance_m:
                report.elevation_gaps.append((park_id, float(sourced), float(reported)))
                log.warning(
                    "weather_elevation_disagrees",
                    park_id=park_id,
                    stadium_table_m=sourced,
                    open_meteo_m=reported,
                    gap_m=round(gap, 1),
                )

    if not frames:
        return pd.DataFrame(), report

    combined = pd.concat(frames, ignore_index=True)
    keys = ["park_id", "is_forecast", "valid_time_utc"]
    if all(k in combined.columns for k in keys):
        values = [c for c in combined.columns if c not in keys]
        combined["_filled"] = combined[values].notna().sum(axis=1)
        combined["_order"] = range(len(combined))
        combined = (
            combined.sort_values([*keys, "_filled", "_order"])
            .drop_duplicates(subset=keys, keep="last")
            .drop(columns=["_filled", "_order"])
            .sort_values(keys)
            .reset_index(drop=True)
        )
    report.rows = len(combined)
    report.parks = len(seen)
    return combined, report
