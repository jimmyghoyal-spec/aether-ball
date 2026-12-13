"""Pre-game condition flags: which games are worth looking at before they start.

The other half of L3, and the half with a rule of its own: **a pre-game flag
may only use what was knowable before the game**. That means the FORECAST
conditions, never the observations.

The distinction is not bookkeeping. Forecast carry correlates 0.804 with what
the air actually did, with a mean absolute gap of 1.85 index points, so a flag
built on observations would be right far more often than a flag issued in
advance could ever be -- and it would be right for a reason nobody had access
to at the time. Phase 4 fetched and kept both sources precisely so this layer
cannot quietly use the wrong one.

PARK-RELATIVE, AND BACKWARD-LOOKING
------------------------------------
"Unusual" means unusual FOR THIS PARK. Coors Field is thin every day, and a
flag that fired on absolute air density would fire on Coors eighty-one times a
season and say nothing. The carry index is already park-relative by
construction; the percentile makes it doubly so.

The percentile is computed from that park's games strictly BEFORE the one
being flagged, so a flag issued in June is not informed by August. That is the
same walk-forward discipline as everywhere else, and it means early-season
flags rest on thin history and are marked as such rather than suppressed.

THE ROOF PROBLEM, WHICH HAS NO CLEAN ANSWER
-------------------------------------------
A retractable roof is closed on the day, by people, for reasons the forecast
does not contain. Pre-game there is no honest way to know whether tonight's
game is outdoors. So a flag at a retractable park is issued on the forecast
outdoor air AND marked conditional: if the roof shuts, the flag is void.

A fixed dome is different -- it is closed every day and known to be -- so
those games are never flagged at all.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

FIXED_ROOF = "fixed_dome"
RETRACTABLE = ("retractable_closed", "retractable_open")

EXTREME_PERCENTILE = 0.10
"""How far into a park's own tail a forecast has to sit to be flagged.

Top or bottom tenth. Loose enough to fire a few times a week across the
league, tight enough that a flag means something -- and the threshold is
stated here rather than tuned, because tuning it against outcomes would turn
a pre-game flag into a backward-looking fit.
"""

MIN_HISTORY = 20
"""Games needed at a park before its percentiles mean anything.

Below this the tails are undefined in any useful sense: with ten games the
"top decile" is one game.
"""


@dataclass(slots=True)
class FlagReport:
    """Pre-game flags for a set of games.

    Attributes:
        flags: One row per flagged game.
        tested: How many games were eligible to be flagged.
        skipped_domes: Games at fixed domes, never flagged.
        skipped_thin_history: Games whose park had too little history yet.
    """

    flags: pd.DataFrame
    tested: int
    skipped_domes: int
    skipped_thin_history: int

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"{len(self.flags)} flagged of {self.tested:,} eligible games; "
            f"{self.skipped_domes:,} fixed-dome games not flagged, "
            f"{self.skipped_thin_history:,} skipped for thin park history"
        )


def flag_games(
    conditions: pd.DataFrame,
    *,
    carry_column: str = "fc_carry_index",
    extreme: float = EXTREME_PERCENTILE,
    min_history: int = MIN_HISTORY,
) -> FlagReport:
    """Flag games whose forecast air is extreme for their park.

    Args:
        conditions: Silver game conditions, one row per game.
        carry_column: Which carry index to read. Defaults to the FORECAST,
            and passing the observed one is a leak in any pre-game use.
        extreme: Tail share, each side.
        min_history: Games a park needs before it can be flagged.

    Returns:
        The report.

    Raises:
        ValueError: If the carry column is absent.
    """
    if carry_column not in conditions.columns:
        msg = f"conditions carry no {carry_column!r}"
        raise ValueError(msg)

    frame = conditions.dropna(subset=[carry_column, "park_id", "official_date"]).copy()
    frame["official_date"] = pd.to_datetime(frame["official_date"])
    frame = frame.sort_values("official_date").reset_index(drop=True)

    roof = (
        frame["roof_state"]
        if "roof_state" in frame.columns
        else pd.Series([None] * len(frame), index=frame.index)
    )
    domes = int((roof == FIXED_ROOF).sum())
    frame = frame.loc[roof != FIXED_ROOF]

    rows: list[dict[str, object]] = []
    thin = 0

    for park, block in frame.groupby("park_id", observed=True):
        values = block[carry_column].to_numpy()
        for position in range(len(block)):
            history = values[:position]
            if len(history) < min_history:
                thin += 1
                continue

            record = block.iloc[position]
            carry = float(values[position])
            percentile = float((history < carry).mean())
            if extreme < percentile < 1.0 - extreme:
                continue

            game_roof = record.get("roof_state")
            rows.append(
                {
                    "game_pk": record["game_pk"],
                    "official_date": record["official_date"].date().isoformat(),
                    "park_id": park,
                    "forecast_carry_index": round(carry, 2),
                    "park_percentile": round(percentile, 3),
                    "history_games": len(history),
                    "direction": "carries" if percentile >= 0.5 else "holds up",
                    "forecast_wind_out_mph": _maybe(record.get("fc_wind_out_to_center_mph")),
                    "forecast_temp_f": _maybe(record.get("fc_temp_f")),
                    "conditional_on_roof": game_roof in RETRACTABLE,
                }
            )

    flags = pd.DataFrame(rows)
    if not flags.empty:
        flags = flags.sort_values("official_date").reset_index(drop=True)

    log.info(
        "pregame_flags",
        flagged=len(flags),
        tested=len(frame) - thin,
        domes=domes,
        thin_history=thin,
    )
    return FlagReport(
        flags=flags,
        tested=len(frame) - thin,
        skipped_domes=domes,
        skipped_thin_history=thin,
    )


def _maybe(value: Any) -> float | None:
    """A float, or None where the source had nothing. Never a default."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), 2)


def flag_outcome_separation(
    flags: pd.DataFrame, batted_ball: pd.DataFrame, conditions: pd.DataFrame
) -> dict[str, float]:
    """Did games flagged before they were played actually differ?

    The end-to-end test of the whole project, and the only one that uses
    nothing but information available in advance. A flag is issued from the
    forecast; this asks what then happened.

    Park-adjusted, because flags are not spread evenly across parks -- some
    have far more variable weather than others -- and an unadjusted comparison
    would partly measure which parks got flagged. Each game is scored against
    its own park's outdoor mean.

    Closed-roof and dome games are excluded: the roof voids the flag rather
    than falsifying it, and keeping them would dilute the comparison with
    games the forecast could not have applied to.

    Returns:
        Counts, park-adjusted means per direction, and the z of the gap.
    """
    if flags.empty:
        return {"flags": 0.0}

    per_game = (
        batted_ball.groupby("game_pk", observed=True)
        .agg(home_runs=("is_home_run", "sum"), batted_balls=("is_home_run", "size"))
        .reset_index()
    )
    merged = per_game.merge(
        conditions[["game_pk", "park_id", "roof_state"]], on="game_pk", how="inner"
    )
    outdoor = merged[~merged["roof_state"].isin(["retractable_closed", FIXED_ROOF])]
    outdoor = outdoor.assign(
        home_runs_vs_park=outdoor["home_runs"]
        - outdoor.groupby("park_id", observed=True)["home_runs"].transform("mean")
    )

    joined = flags[["game_pk", "direction"]].merge(outdoor, on="game_pk", how="inner")
    high = joined[joined["direction"] == "carries"]["home_runs_vs_park"]
    low = joined[joined["direction"] == "holds up"]["home_runs_vs_park"]
    if len(high) < 20 or len(low) < 20:
        return {"flags": float(len(flags)), "note_too_few_to_compare": 1.0}

    difference = float(high.mean() - low.mean())
    standard_error = float(np.sqrt(high.var() / len(high) + low.var() / len(low)))

    return {
        "flags": float(len(flags)),
        "compared_outdoors": float(len(joined)),
        "high_flag_games": float(len(high)),
        "low_flag_games": float(len(low)),
        "high_home_runs_vs_park": float(high.mean()),
        "low_home_runs_vs_park": float(low.mean()),
        "difference_home_runs_per_game": difference,
        "standard_error": standard_error,
        "z": difference / standard_error if standard_error else float("nan"),
    }
