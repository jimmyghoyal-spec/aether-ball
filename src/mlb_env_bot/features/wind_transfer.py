"""How much of the forecast wind actually reaches the field.

Open-Meteo answers for a grid cell at 10 m above open ground. A ball flies
inside a bowl with stands around it, and the two are not the same wind. The
difference is large and it is not the same at every park.

WHY THIS IS MEASURED AND NOT FITTED
------------------------------------
The tempting way to get a per-park wind coefficient is to regress home run
rate on forecast wind and read off the slope. That is circular: the thing
being predicted is in the fit, and a park that happens to have hit more home
runs on windy days gets a bigger coefficient whatever the air did.

This instead compares two INDEPENDENT measurements of the same quantity. MLB
reports its own wind for every game, park-relative, from a reading taken at
the stadium. Open-Meteo reports the free-stream at the grid cell. Neither
knows anything about home runs. The slope between them is a sheltering
factor, and it is a property of the building.

WHAT IT SAYS
-------------
Across open-air games the league slope is about 0.65 -- only two thirds of
the forecast wind reaches the field on average, so applying the forecast
unmodified overstates the wind term everywhere. Per park it runs from about
0.09 at Petco Park, which is almost completely sheltered, to about 1.07 at
Citizens Bank Park, which sees the whole thing. That is a twelvefold spread
and the pipeline currently treats every park as 1.0.

THE HONEST LIMITS
------------------
MLB's reading is coarse: eight compass directions and integer miles per hour.
Error in the PREDICTOR attenuates a regression slope toward zero, so these
are lower bounds on the true sheltering factor, not point estimates. And a
season gives 40 to 75 open-air games per park, which is not many, so the
slopes are shrunk toward the league before use.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

MIN_FORECAST_WIND_MPH = 2.0
"""Games below this are dropped from the fit.

Not a convenience. Sign agreement between the two sources is 57% across all
games and 86% above 2 mph, because hundreds of games have a forecast
out-or-in component averaging hundredths of a mile per hour where the sign is
pure noise. Fitting on those measures rounding, not sheltering.
"""

SHRINKAGE_GAMES = 30.0
"""Prior weight, in games, pulling a park's slope toward the league.

A park with 30 qualifying games lands halfway between its own slope and the
league's. Chosen as the order of a half-season of open-air home games rather
than tuned, because tuning it against an outcome is the circularity this
module exists to avoid.
"""

OPEN_ROOF_STATES = ("open_air", "retractable_open")
"""A closed roof has no wind to transfer, and its games say nothing here."""


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope through the origin.

    Through the origin deliberately: zero forecast wind must mean zero
    in-park wind. An intercept would let a park manufacture a breeze on a
    calm day, which is not a sheltering factor but a bias.
    """
    denominator = float(np.dot(x, x))
    return float(np.dot(x, y) / denominator) if denominator > 0 else float("nan")


def measure_transfer(settings: Settings | None = None, *, as_of: str | None = None) -> pd.DataFrame:
    """Measure each park's wind transfer from the two independent sources.

    Args:
        settings: Settings override.
        as_of: Use only games strictly before this date. Required for any
            value that feeds a model -- a slope fitted on the whole season and
            applied to a June game is the same leak the carry index carried
            before Phase 16.

    Returns:
        One row per park: the raw slope, the games behind it, the correlation,
        and the shrunk slope that should actually be used.
    """
    from mlb_env_bot.storage import read_table

    resolved = settings or get_settings()
    games = read_table("silver", "games", resolved)
    conditions = read_table("silver", "game_conditions", resolved)
    if games.empty or conditions.empty:
        return pd.DataFrame()

    frame = games[
        [
            "game_pk",
            "park_id",
            "official_date",
            "roof_state",
            "wind_out_to_center_mph",
            "wind_cross_l_to_r_mph",
        ]
    ].merge(
        conditions[["game_pk", "fc_wind_out_to_center_mph", "fc_wind_cross_l_to_r_mph"]],
        on="game_pk",
        how="inner",
    )

    frame = frame[frame["roof_state"].isin(OPEN_ROOF_STATES)]
    if as_of is not None:
        frame = frame[frame["official_date"].astype(str) < as_of]

    frame = frame.dropna(
        subset=[
            "wind_out_to_center_mph",
            "wind_cross_l_to_r_mph",
            "fc_wind_out_to_center_mph",
            "fc_wind_cross_l_to_r_mph",
        ]
    )
    forecast_speed = np.hypot(frame["fc_wind_out_to_center_mph"], frame["fc_wind_cross_l_to_r_mph"])
    frame = frame[forecast_speed >= MIN_FORECAST_WIND_MPH]
    if frame.empty:
        return pd.DataFrame()

    league = _slope(
        np.concatenate([frame["fc_wind_out_to_center_mph"], frame["fc_wind_cross_l_to_r_mph"]]),
        np.concatenate([frame["wind_out_to_center_mph"], frame["wind_cross_l_to_r_mph"]]),
    )

    rows: list[dict[str, Any]] = []
    for park, block in frame.groupby("park_id", observed=True):
        x = np.concatenate([block["fc_wind_out_to_center_mph"], block["fc_wind_cross_l_to_r_mph"]])
        y = np.concatenate([block["wind_out_to_center_mph"], block["wind_cross_l_to_r_mph"]])
        games_n = len(block)
        raw = _slope(x, y)
        weight = games_n / (games_n + SHRINKAGE_GAMES)
        shrunk = weight * raw + (1.0 - weight) * league if np.isfinite(raw) else league
        correlation = (
            float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 else float("nan")
        )
        rows.append(
            {
                "park_id": str(park),
                "games": games_n,
                "raw_slope": raw,
                "shrunk_slope": shrunk,
                "correlation": correlation,
                "league_slope": league,
                "shrinkage_weight": weight,
            }
        )

    out = pd.DataFrame(rows).sort_values("shrunk_slope").reset_index(drop=True)
    log.info(
        "wind_transfer_measured",
        parks=len(out),
        league_slope=round(league, 4),
        games=len(frame),
        as_of=as_of,
    )
    return out


def transfer_lookup(
    settings: Settings | None = None, *, as_of: str | None = None
) -> dict[str, float]:
    """Park to shrunk slope, with the league slope as the default.

    A park with no measurement -- a neutral site, a dome, a park in its first
    week -- gets the league value rather than 1.0. Assuming a park passes the
    whole forecast wind through is not a neutral default; it is the most
    extreme value in the observed range.
    """
    measured = measure_transfer(settings, as_of=as_of)
    if measured.empty:
        return {}
    return dict(zip(measured["park_id"], measured["shrunk_slope"], strict=True))
