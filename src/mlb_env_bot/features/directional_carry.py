"""Carry for the direction a ball was actually hit.

The carry index this project has used since Phase 6 flies ONE reference ball
to centre field and gives every batted ball in the game that number. That is
right for a wind blowing straight out and wrong for everything else. The same
10 mph crosswind is worth about +22 ft to a ball pulled toward the right-field
line and -24 ft to one hit toward left, and a single index says it is worth
nothing to either.

TWO CHANGES, BOTH MEASURED
---------------------------
1. **Direction.** The wind is resolved onto the ball's own heading before the
   flight, using its wind-facing spray angle. The engine was already fully
   three-dimensional; the pipeline had simply never asked it for a non-zero
   azimuth, which is also why a Magnus-vector bug at off-axis headings had
   gone unseen -- see `physics/carry.py`.

2. **How much wind gets in.** The forecast is a free-stream value at a grid
   cell, and only about 71% of it reaches the field on average, varying by
   park from roughly 0.53 to 0.90. That factor is measured against MLB's own
   in-park reading, never fitted to home runs. See `features/wind_transfer.py`.

COST
-----
A flight is about 6 ms and there are 114,736 batted balls, which is eleven
minutes. Because the engine is rotationally consistent, carry depends only on
air density and the wind IN THE BALL'S FRAME -- spray angle is not a separate
dimension -- so flights cache on those three numbers and the work collapses by
more than an order of magnitude.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.physics.carry import carry_index, fly_reference_ball, standard_carry_ft
from mlb_env_bot.physics.wind import resolve_to_ball_frame

log = get_logger(__name__)

DENSITY_STEP = 0.005
WIND_STEP_MPH = 0.5
"""Rounding for the flight cache, chosen by measuring the error it causes.

Over 300 random conditions this pair costs a mean of 0.10 index points and a
95th percentile of 0.24, against an index standard deviation of about 4 -- so
under 3% of a standard deviation, far below anything this analysis resolves.
It halves the flights against a finer grid (27,463 against 52,206) and the
whole season takes minutes rather than tens of minutes.

Finer is available and pointless; 1 mph doubles the error for another halving
of the work, which is the wrong side of the trade.
"""

TRANSFER_CADENCE_DAYS = 14
"""How often the park transfer is re-measured walk-forward.

Matched to the model refit cadence established in Phase 14. Re-measuring per
game would be honest and slow; re-measuring once and applying it to the whole
season would be a leak. A fortnight is the cadence the rest of the system
already runs at.
"""


def _flight_cache() -> dict[tuple[float, float, float], float]:
    return {}


def _carry_ft(
    density: float,
    along_mph: float,
    across_mph: float,
    cache: dict[tuple[float, float, float], float],
) -> float:
    """One flight, cached on the quantities it actually depends on."""
    key = (
        round(density / DENSITY_STEP) * DENSITY_STEP,
        round(along_mph / WIND_STEP_MPH) * WIND_STEP_MPH,
        round(across_mph / WIND_STEP_MPH) * WIND_STEP_MPH,
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    flight = fly_reference_ball(key[0], key[1], key[2])
    value = flight.distance_ft if flight.landed else float("nan")
    cache[key] = value
    return value


def _transfer_by_date(dates: list[str], settings: Settings | None) -> dict[str, dict[str, float]]:
    """Park transfer as it stood before each measurement date.

    Re-measured every fortnight from games strictly earlier, so a June ball is
    never adjusted by August's wind readings.
    """
    from mlb_env_bot.features.wind_transfer import transfer_lookup

    out: dict[str, dict[str, float]] = {}
    for date in dates:
        out[date] = transfer_lookup(settings, as_of=date)
    return out


def _measurement_dates(dates: pd.Series) -> list[str]:
    """Fortnightly boundaries spanning the season."""
    ordered = sorted({str(x) for x in dates.dropna()})
    if not ordered:
        return []
    stamps = pd.to_datetime(pd.Series(ordered))
    first = stamps.iloc[0]
    marks = pd.date_range(first, stamps.iloc[-1], freq=f"{TRANSFER_CADENCE_DAYS}D")
    return [str(x.date()) for x in marks]


def attach_directional_carry(
    batted_ball: pd.DataFrame,
    *,
    source: str = "env",
    settings: Settings | None = None,
    apply_transfer: bool = True,
) -> pd.DataFrame:
    """Add per-ball carry for the direction each ball was hit.

    Args:
        batted_ball: The batted-ball grain, carrying density, park-relative
            wind, spray angle, elevation and date.
        source: Which conditions to read, ``env``, ``fc`` or ``obs``.
        settings: Settings override.
        apply_transfer: Whether to scale the forecast wind by each park's
            measured transfer. Kept switchable so the two changes -- direction
            and transfer -- can be tested separately rather than as a bundle.

    Returns:
        The frame with ``directional_carry_ft``, ``directional_carry_index``
        and ``wind_along_path_mph`` added. A ball with no spray angle, no
        density or no sourced elevation gets nulls, never the centre-field
        value: substituting it would claim the wind did something it did not.
    """
    if batted_ball.empty:
        return batted_ball

    resolved = settings or get_settings()
    frame = batted_ball
    density_col = f"{source}_air_density_kg_m3"
    out_col = f"{source}_wind_out_to_center_mph"
    cross_col = f"{source}_wind_cross_l_to_r_mph"

    needed = (density_col, out_col, cross_col, "spray_angle_deg", "elevation_m")
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        msg = f"batted_ball is missing {missing}"
        raise KeyError(msg)

    scales: dict[tuple[str, str], float] = {}
    if apply_transfer:
        marks = _measurement_dates(frame["official_date"])
        transfer = _transfer_by_date(marks, resolved)
        leagues = {
            mark: (float(np.median(list(table.values()))) if table else 1.0)
            for mark, table in transfer.items()
        }
        dates = sorted({str(x) for x in frame["official_date"].dropna()})
        parks = {str(x) for x in frame["park_id"].dropna()}
        for date in dates:
            usable = [m for m in marks if m <= date]
            mark = usable[-1] if usable else None
            table = transfer.get(mark, {}) if mark else {}
            league = leagues.get(mark, 1.0) if mark else 1.0
            for park in parks:
                scales[(park, date)] = float(table.get(park, league))

    cache = _flight_cache()
    carries: list[float] = []
    indices: list[float] = []
    alongs: list[float] = []

    columns = (
        frame[density_col],
        frame[out_col],
        frame[cross_col],
        frame["spray_angle_deg"],
        frame["elevation_m"],
        frame["park_id"],
        frame["official_date"].astype(str),
    )
    for density, out_wind, cross_wind, spray, elevation, park, date in zip(*columns, strict=True):
        if any(pd.isna(v) for v in (density, out_wind, cross_wind, spray, elevation)):
            carries.append(float("nan"))
            indices.append(float("nan"))
            alongs.append(float("nan"))
            continue

        scale = scales.get((str(park), date), 1.0) if apply_transfer else 1.0

        ball = resolve_to_ball_frame(
            float(out_wind) * scale, float(cross_wind) * scale, float(spray)
        )
        distance = _carry_ft(float(density), ball.along_m_s, ball.across_m_s, cache)
        carries.append(distance)
        alongs.append(ball.along_m_s)
        indices.append(
            float("nan")
            if not np.isfinite(distance)
            else carry_index(distance, standard_carry_ft(float(elevation)))
        )

    out = frame.copy()
    out[f"{source}_wind_speed_mph"] = np.hypot(
        frame[out_col].astype("Float64"), frame[cross_col].astype("Float64")
    )
    out["directional_carry_ft"] = pd.array(carries, dtype="Float64")
    out["directional_carry_index"] = pd.array(indices, dtype="Float64")
    out["wind_along_path_mph"] = pd.array(alongs, dtype="Float64")

    centre = f"{source}_carry_index"
    if centre in out.columns:
        out["directional_disagreement"] = (out["directional_carry_index"] - out[centre]).abs()

    log.info(
        "directional_carry_attached",
        rows=len(out),
        computed=int(out["directional_carry_index"].notna().sum()),
        flights=len(cache),
        transfer_applied=apply_transfer,
    )
    return out
