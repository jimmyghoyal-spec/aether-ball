"""Game conditions: weather at first pitch, run through the physics engine.

This is where the first three phases meet. The stadium table supplies the
bearing that turns a compass wind into a wind that blows out or in. The
physics engine turns temperature, station pressure and humidity into the air
density that actually sets drag. The game feed supplies the first pitch time
that says which hour to read.

Two rules govern everything here.

**Forecast and observation never mix.** Both are computed and both are kept,
side by side, because a backtest of a pre-game prediction must use what was
forecast and an attribution of a completed game should use what happened
(CLAUDE.md). A single "weather" column would make the wrong one reachable.

**A missing input propagates.** A park with no bearing gets a null wind
component, not a zero. A game with no first pitch time gets null weather, not
the nearest hour to midnight.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.physics import atmosphere, units, wind
from mlb_env_bot.physics.carry import (
    carry_index,
    fly_reference_ball,
    standard_carry_ft,
)

log = get_logger(__name__)

GAME_WINDOW_HOURS = 3
"""Hours after first pitch the game-window average covers.

A game runs about three hours, and conditions move over that. The first-pitch
value is what a pre-game prediction has; the window mean is closer to what the
game was actually played in. Both are kept because they answer different
questions.
"""


@dataclass(slots=True)
class ConditionsReport:
    """What a conditions build produced."""

    games: int = 0
    with_weather: int = 0
    with_density: int = 0
    with_wind_vector: int = 0
    missing_first_pitch: int = 0
    missing_bearing: int = 0
    no_weather_row: int = 0
    roof_closed: int = 0
    roof_closed_indoor_temp: int = 0
    density_failures: dict[str, int] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"{self.games:,} games; {self.with_weather:,} with weather, "
            f"{self.with_density:,} with air density, "
            f"{self.with_wind_vector:,} with a park-relative wind; "
            f"{self.missing_first_pitch} without a first pitch time, "
            f"{self.missing_bearing} without a park bearing, "
            f"{self.no_weather_row} with no matching hour; "
            f"{self.roof_closed:,} played under a closed roof, "
            f"{self.roof_closed_indoor_temp:,} of those with a reported "
            "indoor temperature"
        )


def _circular_mean_deg(bearings: pd.Series) -> float | None:
    """Vector mean of compass bearings, in degrees.

    Averaging 350 and 10 arithmetically gives 180, which points the opposite
    way. The components have to be averaged, not the angles.
    """
    values = pd.to_numeric(bearings, errors="coerce").dropna()
    if values.empty:
        return None
    radians = np.radians(values.to_numpy(dtype=float))
    east = float(np.mean(np.sin(radians)))
    north = float(np.mean(np.cos(radians)))
    if abs(east) < 1e-12 and abs(north) < 1e-12:
        return None
    return float(np.degrees(np.arctan2(east, north)) % 360.0)


def _air_density(
    temp_f: Any, pressure_hpa: Any, relative_humidity_pct: Any
) -> tuple[float | None, str | None]:
    """Humid air density in kg/m^3, or a reason it could not be computed.

    Unit conversion happens here, at the boundary into physics, and nowhere
    else: Fahrenheit to kelvin, hectopascals to pascals, percent to fraction.

    Station pressure, never the sea-level figure. At Coors Field the two
    differ by 160 hPa, and using the wrong one overstates density by about
    19% -- which would erase the elevation effect this project exists to
    measure.
    """
    if any(v is None or pd.isna(v) for v in (temp_f, pressure_hpa, relative_humidity_pct)):
        return None, "missing_input"

    try:
        return (
            atmosphere.air_density_kg_m3(
                units.fahrenheit_to_kelvin(float(temp_f)),
                units.mbar_to_pa(float(pressure_hpa)),
                float(relative_humidity_pct) / 100.0,
            ),
            None,
        )
    except ValueError as exc:
        return None, str(exc)[:60]


def _resolve_wind(
    speed_mph: Any, from_bearing_deg: Any, park_bearing_deg: float | None
) -> tuple[float | None, float | None]:
    """Park-relative wind components in mph, or nulls.

    Returns ``(out_to_center_mph, cross_l_to_r_mph)``. Both are null when the
    park has no sourced bearing: without it the wind is an unsigned speed that
    predicts nothing, and a zero would be a claim rather than an absence.
    """
    if park_bearing_deg is None:
        return None, None
    if any(v is None or pd.isna(v) for v in (speed_mph, from_bearing_deg)):
        return None, None

    resolved = wind.resolve_wind(
        wind_speed_m_s=units.mph_to_m_s(float(speed_mph)),
        wind_from_bearing_deg=float(from_bearing_deg),
        park_center_field_bearing_deg=float(park_bearing_deg),
    )
    return (
        units.m_s_to_mph(resolved.out_to_center_m_s),
        units.m_s_to_mph(resolved.cross_l_to_r_m_s),
    )


def _window_summary(rows: pd.DataFrame) -> dict[str, Any]:
    """Mean conditions across the game window.

    Scalars are averaged directly. Wind direction is averaged as a vector,
    because the arithmetic mean of 350 and 10 degrees is 180 -- exactly
    backwards.
    """
    if rows.empty:
        return {}
    return {
        "window_temp_f": float(rows["temp_f"].mean()) if rows["temp_f"].notna().any() else None,
        "window_relative_humidity_pct": (
            float(rows["relative_humidity_pct"].mean())
            if rows["relative_humidity_pct"].notna().any()
            else None
        ),
        "window_station_pressure_hpa": (
            float(rows["station_pressure_hpa"].mean())
            if rows["station_pressure_hpa"].notna().any()
            else None
        ),
        "window_wind_speed_mph": (
            float(rows["wind_speed_mph"].mean()) if rows["wind_speed_mph"].notna().any() else None
        ),
        "window_wind_from_bearing_deg": _circular_mean_deg(rows["wind_from_bearing_deg"]),
        "window_precipitation_mm": (
            float(rows["precipitation_mm"].sum())
            if rows["precipitation_mm"].notna().any()
            else None
        ),
        "window_hours": len(rows),
    }


def _source_block(
    hour_row: pd.Series | None,
    window: pd.DataFrame,
    park_bearing: float | None,
    prefix: str,
) -> tuple[dict[str, Any], bool, bool]:
    """Build one source's columns, at first pitch and across the window.

    Args:
        hour_row: The hour containing first pitch, or None.
        window: Hours covering the game.
        park_bearing: Home-plate-to-centre-field bearing, or None.
        prefix: ``obs`` or ``fc``.

    Returns:
        ``(columns, has_density, has_wind_vector)``.
    """
    out: dict[str, Any] = {}
    if hour_row is None:
        return out, False, False

    for column in (
        "temp_f",
        "relative_humidity_pct",
        "dew_point_f",
        "station_pressure_hpa",
        "sea_level_pressure_hpa",
        "wind_speed_mph",
        "wind_from_bearing_deg",
        "wind_gust_mph",
        "precipitation_mm",
        "cloud_cover_pct",
    ):
        value = hour_row.get(column)
        out[f"{prefix}_{column}"] = None if pd.isna(value) else float(value)

    density, failure = _air_density(
        hour_row.get("temp_f"),
        hour_row.get("station_pressure_hpa"),
        hour_row.get("relative_humidity_pct"),
    )
    out[f"{prefix}_air_density_kg_m3"] = density
    out[f"{prefix}_air_density_failure"] = failure

    out_to_cf, cross = _resolve_wind(
        hour_row.get("wind_speed_mph"), hour_row.get("wind_from_bearing_deg"), park_bearing
    )
    out[f"{prefix}_wind_out_to_center_mph"] = out_to_cf
    out[f"{prefix}_wind_cross_l_to_r_mph"] = cross

    for key, value in _window_summary(window).items():
        out[f"{prefix}_{key}"] = value

    window_density, _ = _air_density(
        out.get(f"{prefix}_window_temp_f"),
        out.get(f"{prefix}_window_station_pressure_hpa"),
        out.get(f"{prefix}_window_relative_humidity_pct"),
    )
    out[f"{prefix}_window_air_density_kg_m3"] = window_density

    window_out, window_cross = _resolve_wind(
        out.get(f"{prefix}_window_wind_speed_mph"),
        out.get(f"{prefix}_window_wind_from_bearing_deg"),
        park_bearing,
    )
    out[f"{prefix}_window_wind_out_to_center_mph"] = window_out
    out[f"{prefix}_window_wind_cross_l_to_r_mph"] = window_cross

    return out, density is not None, out_to_cf is not None


def build_game_conditions(
    games: pd.DataFrame,
    weather: pd.DataFrame,
    stadiums: dict[str, Any],
) -> tuple[pd.DataFrame, ConditionsReport]:
    """Attach observed and forecast conditions to every game.

    Args:
        games: Silver games, carrying ``first_pitch_utc`` and ``park_id``.
        weather: Bronze hourly weather for both sources.
        stadiums: Park id to :class:`~mlb_env_bot.schemas.Stadium`.

    Returns:
        ``(frame, report)``. One row per game, with observed values prefixed
        ``obs_`` and forecast values ``fc_``.
    """
    report = ConditionsReport(games=len(games))
    if games.empty:
        return pd.DataFrame(), report

    if weather.empty:
        log.warning("weather_absent", detail="games carry no conditions")
        return pd.DataFrame(), report

    hourly = weather.copy()
    hourly["valid_time_utc"] = pd.to_datetime(hourly["valid_time_utc"], utc=True)
    indexed = {
        (park, bool(forecast)): block.set_index("valid_time_utc").sort_index()
        for (park, forecast), block in hourly.groupby(["park_id", "is_forecast"])
    }

    rows: list[dict[str, Any]] = []
    for game in games.to_dict("records"):
        park_id = str(game.get("park_id")) if game.get("park_id") else ""
        raw_first_pitch = game.get("first_pitch_utc")
        first_pitch = (
            pd.to_datetime(str(raw_first_pitch), utc=True, errors="coerce")
            if raw_first_pitch is not None and not pd.isna(raw_first_pitch)
            else pd.NaT
        )

        record: dict[str, Any] = {
            "game_pk": game.get("game_pk"),
            "park_id": park_id or None,
            "season": game.get("season"),
            "official_date": game.get("official_date"),
            "first_pitch_utc": game.get("first_pitch_utc"),
            "roof_state": game.get("roof_state"),
            "elevation_m": game.get("elevation_m"),
            "surface": game.get("surface"),
            "center_field_bearing_deg": game.get("center_field_bearing_deg"),
            "mlb_temp_f": game.get("temp_f"),
            "mlb_wind_speed_mph": game.get("wind_speed_mph"),
        }

        if pd.isna(first_pitch):
            report.missing_first_pitch += 1
            rows.append(record)
            continue

        stadium = stadiums.get(park_id)
        bearing = getattr(stadium, "center_field_bearing_deg", None) if stadium else None
        if bearing is None:
            report.missing_bearing += 1

        record["weather_hour_utc"] = first_pitch.floor("h").isoformat()
        record["minutes_past_the_hour"] = int(first_pitch.minute)

        found_any = False
        for prefix, is_forecast in (("obs", False), ("fc", True)):
            block = indexed.get((park_id, is_forecast)) if park_id else None
            if block is None:
                continue
            hour = first_pitch.floor("h")
            window_end = hour + pd.Timedelta(hours=GAME_WINDOW_HOURS)
            hour_row = block.loc[hour] if hour in block.index else None
            if isinstance(hour_row, pd.DataFrame):
                hour_row = hour_row.iloc[0]
            window = block.loc[hour:window_end]

            columns, has_density, has_wind = _source_block(hour_row, window, bearing, prefix)
            record.update(columns)
            if hour_row is not None:
                found_any = True
            if prefix == "obs":
                report.with_density += int(has_density)
                report.with_wind_vector += int(has_wind)

        if found_any:
            report.with_weather += 1
        else:
            report.no_weather_row += 1

        rows.append(record)

    frame = pd.DataFrame(rows)
    log.info(
        "conditions_built",
        games=report.games,
        with_weather=report.with_weather,
        with_density=report.with_density,
    )
    return frame, report


def attach_carry(conditions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fly the reference ball under every game's conditions and index it.

    Two columns per source. ``*_carry_ft`` is the raw flight distance, which
    runs about 19 ft long on the mean (Phase 20) and is kept so the index is
    auditable. ``*_carry_index`` is the number to use: that distance against a
    standard day at the park's own elevation (Phase 16), scaled so 100 reads
    "a standard day here". It is causal: no denominator looks past the game.

    Park-relative on purpose. Elevation is nearly collinear with park identity,
    so a raw distance would let a model attribute the park to the weather --
    and the denominator here is a standard day at the park's own elevation,
    which is park-relative without being retrospective.

    Args:
        conditions: Silver game conditions carrying air density and wind.

    Returns:
        ``(frame, stats)``.
    """
    if conditions.empty:
        return conditions, {}

    out = conditions.copy()
    stats: dict[str, int] = {}

    for prefix in ("obs", "fc", "env"):
        density_column = f"{prefix}_air_density_kg_m3"
        wind_column = f"{prefix}_wind_out_to_center_mph"
        cross_column = f"{prefix}_wind_cross_l_to_r_mph"
        if density_column not in out.columns:
            continue

        distances: list[float | None] = []
        for record in out.to_dict("records"):
            density = record.get(density_column)
            if density is None or pd.isna(density):
                distances.append(None)
                continue
            out_wind = record.get(wind_column)
            cross_wind = record.get(cross_column)
            flight = fly_reference_ball(
                float(density),
                0.0 if out_wind is None or pd.isna(out_wind) else float(out_wind),
                0.0 if cross_wind is None or pd.isna(cross_wind) else float(cross_wind),
            )
            distances.append(flight.distance_ft if flight.landed else None)

        out[f"{prefix}_carry_ft"] = pd.array(distances, dtype="Float64")
        out[f"{prefix}_wind_in_carry"] = out[wind_column].notna() if wind_column in out else False

        out[f"{prefix}_carry_index"] = pd.array(
            [
                None
                if pd.isna(d) or pd.isna(e)
                else carry_index(float(d), standard_carry_ft(float(e)))
                for d, e in zip(out[f"{prefix}_carry_ft"], _column(out, "elevation_m"), strict=True)
            ],
            dtype="Float64",
        )
        stats[prefix] = int(out[f"{prefix}_carry_index"].notna().sum())

    log.info("carry_attached", **stats)
    return out, stats


CLOSED_ROOF_STATES: frozenset[str] = frozenset({"retractable_closed", "fixed_dome"})
"""Roof states where outdoor weather is not what the ball flew through."""

INDOOR_WIND_MPH: float = 0.0
"""Wind under a closed roof.

Not an assumption. MLB reports ``"0 mph, None"`` for a closed roof, and across
the 2026 season the reported indoor wind speed averages 0.14 mph. A closed
roof is a windbreak; this is the sourced value, not a convenient one.
"""


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    """One column, or an all-null column of the right length if it is absent.

    Keeps the caller from branching on presence, which is how a missing column
    quietly becomes a default value.
    """
    if name in frame.columns:
        return frame[name]
    return pd.Series([None] * len(frame), index=frame.index, dtype="object")


def apply_playing_environment(
    conditions: pd.DataFrame, report: ConditionsReport | None = None
) -> pd.DataFrame:
    """Derive ``env_*``: the air the ball actually flew through.

    For an open-air game this is the observed outdoor weather, unchanged.

    For a game under a closed roof it is not. Open-Meteo measures the sky above
    the stadium, and the ball is indoors underneath it. Across the 2026 season
    the outdoor reading for those games averages 82.2F with 6.9 mph of wind,
    while MLB's own reported indoor conditions average 72.0F and 0.14 mph. A
    model fed the outdoor figures is being told that indoor fly balls ride a
    wind that the roof is there to exclude, and it will happily learn a wind
    effect from games that had no wind.

    That is exactly the check the catalog calls the control group: closed-roof
    games should show near-zero environmental weight, and if they do not, the
    pipeline is leaking. Before this correction the closed-roof wind carried a
    standard deviation of 5.2 mph, indistinguishable from open air.

    The observed and forecast blocks are left untouched. ``env_`` is a third
    view, not a merge of the other two.

    Args:
        conditions: Game conditions carrying ``obs_`` columns and a roof state.
        report: Counters to update.

    Returns:
        The frame with ``env_`` columns added.
    """
    if conditions.empty:
        return conditions

    out = conditions.copy()
    closed = _column(out, "roof_state").isin(CLOSED_ROOF_STATES).to_numpy()

    for column in [c for c in out.columns if c.startswith("obs_")]:
        out[f"env_{column[4:]}"] = out[column]

    out["env_source"] = np.where(closed, "indoor_reported", "outdoor_observed")
    out["env_roof_closed"] = closed

    if not closed.any():
        return out

    indoor_temp = pd.to_numeric(_column(out, "mlb_temp_f"), errors="coerce")
    has_indoor_temp = closed & indoor_temp.notna().to_numpy()

    out.loc[closed, "env_wind_out_to_center_mph"] = INDOOR_WIND_MPH
    out.loc[closed, "env_wind_cross_l_to_r_mph"] = INDOOR_WIND_MPH
    out.loc[closed, "env_wind_speed_mph"] = INDOOR_WIND_MPH
    out.loc[closed, "env_window_wind_out_to_center_mph"] = INDOOR_WIND_MPH
    out.loc[closed, "env_window_wind_cross_l_to_r_mph"] = INDOOR_WIND_MPH
    out.loc[has_indoor_temp, "env_temp_f"] = indoor_temp[has_indoor_temp]

    densities: list[float | None] = []
    for is_closed, temp, pressure, humidity in zip(
        closed,
        out["env_temp_f"],
        _column(out, "env_station_pressure_hpa"),
        _column(out, "env_relative_humidity_pct"),
        strict=True,
    ):
        if not is_closed:
            densities.append(None)
            continue
        density, _ = _air_density(temp, pressure, humidity)
        densities.append(density)

    recomputed = pd.Series(densities, index=out.index, dtype="Float64")
    out.loc[closed, "env_air_density_kg_m3"] = recomputed[closed].to_numpy(
        dtype="float64", na_value=np.nan
    )
    out["env_indoor_humidity_assumed"] = (
        closed & _column(out, "env_relative_humidity_pct").notna().to_numpy()
    )

    if report is not None:
        report.roof_closed = int(closed.sum())
        report.roof_closed_indoor_temp = int(has_indoor_temp.sum())

    log.info(
        "playing_environment_applied",
        roof_closed=int(closed.sum()),
        with_indoor_temp=int(has_indoor_temp.sum()),
        humidity_substituted=int(out["env_indoor_humidity_assumed"].sum()),
    )
    return out
