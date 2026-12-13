"""Assemble reports from what the pipeline has already produced.

Reads persisted artifacts and hands them to :mod:`reports`. Computes nothing
of its own -- a narrative layer that derived its own numbers would be a second
source of truth, and the prose could then disagree with the dashboard.
"""

from typing import Any

import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.narrative.reports import Report, preview, recap, season
from mlb_env_bot.storage import read_table

log = get_logger(__name__)


def _predictions(settings: Settings) -> pd.DataFrame | None:
    """Out-of-sample xHR predictions, or None if never trained."""
    path = settings.models / "xhr" / "predictions.parquet"
    return pd.read_parquet(path) if path.exists() else None


def season_report(settings: Settings | None = None) -> Report | None:
    """What the system believes, assembled from the persisted artifacts.

    Returns:
        The report, or None if the models have not been trained.
    """
    resolved = settings or get_settings()
    predictions = _predictions(resolved)
    if predictions is None or "predicted_neutral" not in predictions.columns:
        return None

    from mlb_env_bot.anomaly.flags import flag_games, flag_outcome_separation
    from mlb_env_bot.anomaly.residual import (
        attribution_interval,
        calibration_of_residuals,
        detect,
        season_attribution,
    )

    report = detect(predictions)
    attribution = season_attribution(report.games)
    calibration = calibration_of_residuals(report.games)

    separation: dict[str, float] | None = None
    conditions = read_table("silver", "game_conditions", resolved)
    batted = read_table("gold", "batted_ball", resolved, columns=("game_pk", "is_home_run"))
    if not conditions.empty and not batted.empty:
        flags = flag_games(conditions)
        if not flags.flags.empty:
            measured = flag_outcome_separation(flags.flags, batted, conditions)
            if "z" in measured:
                separation = measured

    backtest: dict[str, Any] | None = None
    backtest_path = resolved.models / "backtest" / "games.parquet"
    if backtest_path.exists():
        from mlb_env_bot.backtest.score import score

        scored = score(pd.read_parquet(backtest_path))
        comparisons = {
            f"{c['better']}_over_{c['worse']}": c for c in scored["home_runs"]["comparisons"]
        }
        backtest = {
            "power_ratio": scored["power"]["power_ratio"],
            "forecast_beats_neutral": comparisons.get("forecast_over_neutral"),
        }

    return season(
        attribution,
        calibration,
        interval=attribution_interval(report.games),
        flag_separation=separation,
        backtest=backtest,
    )


def recap_report(game_pk: int, settings: Settings | None = None) -> Report | None:
    """A recap for one completed game.

    Returns:
        The report, or None if the game was never predicted out of sample --
        which for a walk-forward model means it fell in the first training
        window.
    """
    resolved = settings or get_settings()
    predictions = _predictions(resolved)
    if predictions is None:
        return None

    from mlb_env_bot.anomaly.explain import explain_game

    conditions = read_table("silver", "game_conditions", resolved)
    try:
        explanation = explain_game(game_pk, predictions, conditions)
    except (KeyError, ValueError):
        return None
    return recap(explanation)


def preview_report(game_pk: int, settings: Settings | None = None) -> Report | None:
    """A preview for one game, from the forecast alone.

    Returns:
        The report, or None if the game has no forecast conditions.
    """
    resolved = settings or get_settings()
    conditions = read_table("silver", "game_conditions", resolved)
    if conditions.empty:
        return None

    row = conditions[conditions["game_pk"] == game_pk]
    if row.empty:
        return None
    record = row.iloc[0]

    carry = record.get("fc_carry_index")
    carry_value = None if carry is None or pd.isna(carry) else float(carry)

    percentile = None
    if carry_value is not None:
        park = conditions[conditions["park_id"] == record.get("park_id")].copy()
        park["official_date"] = pd.to_datetime(park["official_date"])
        played = pd.Timestamp(str(record.get("official_date")))
        earlier = park[park["official_date"] < played]["fc_carry_index"].dropna()
        if len(earlier) >= 20:
            percentile = float((earlier < carry_value).mean())

    separation_z = separation_effect = None
    from mlb_env_bot.anomaly.flags import flag_games, flag_outcome_separation

    batted = read_table("gold", "batted_ball", resolved, columns=("game_pk", "is_home_run"))
    if not batted.empty:
        flags = flag_games(conditions)
        if not flags.flags.empty:
            measured = flag_outcome_separation(flags.flags, batted, conditions)
            if "z" in measured:
                separation_z = measured["z"]
                separation_effect = measured["difference_home_runs_per_game"]

    return preview(
        str(record.get("park_id") or "unknown"),
        carry_value,
        percentile,
        roof_conditional=str(record.get("roof_state"))
        in ("retractable_closed", "retractable_open"),
        separation_z=separation_z,
        separation_effect=separation_effect,
    )
