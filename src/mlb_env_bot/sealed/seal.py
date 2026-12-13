"""Seal today's predictions before the games are played.

What goes in is everything the system is willing to say in advance, together,
in one record per game. Together matters: sealing only the win probability
would let a later reader claim the home run call was always the real product,
and the point of the exercise is that nothing can be chosen afterwards.

WHAT IS SEALED
---------------
- the win probability from the simulator
- the expected home run total and the 80% interval from the predictive
  distribution
- the forecast carry index, and the pre-game flag if the park earned one
- the provenance: git SHA, whether the tree was dirty, and whether the record
  is therefore reproducible

Everything is written whether or not it looks good. There is no path through
this module that seals a subset.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.sealed.log import SealedRecord, append, provenance_now, verify

log = get_logger(__name__)


def seal_slate(
    start: str | None = None,
    days: int = 1,
    *,
    simulations: int = 800,
    settings: Settings | None = None,
) -> list[SealedRecord]:
    """Predict and seal every scheduled game in a window.

    Games already in the log are skipped rather than sealed twice: a second
    prediction for the same game is a revision, and this log does not revise.
    The skip is reported, not silent.

    Returns:
        The records actually written.

    Raises:
        ValueError: If the existing chain does not verify.
    """
    from mlb_env_bot.betting.upcoming import predict_upcoming

    resolved = settings or get_settings()
    status = verify(resolved)
    if not status.intact:
        msg = f"chain is broken at record {status.broken_at}: {status.reason}"
        raise ValueError(msg)

    first = date.fromisoformat(start) if start else datetime.now(UTC).date()
    last = first + timedelta(days=max(days, 1) - 1)

    predictions, skipped = predict_upcoming(
        first.isoformat(), last.isoformat(), simulations=simulations, settings=resolved
    )

    from mlb_env_bot.sealed.log import read_all

    already = {r.game_pk for r in read_all(resolved)}
    provenance = provenance_now()

    written: list[SealedRecord] = []
    for prediction in predictions:
        matchup = prediction.matchup
        if matchup.game_pk in already:
            log.info("sealed_already", game_pk=matchup.game_pk)
            continue

        written.append(
            append(
                game_pk=matchup.game_pk,
                official_date=matchup.official_date,
                first_pitch_utc=matchup.first_pitch_utc,
                matchup=matchup.label,
                park_id=matchup.park_id,
                prediction=_prediction_payload(prediction, resolved),
                provenance=provenance,
                settings=resolved,
            )
        )

    log.info(
        "slate_sealed",
        window=f"{first} to {last}",
        sealed=len(written),
        already=len(predictions) - len(written),
        not_predicted=len(skipped),
    )
    return written


def _prediction_payload(prediction: Any, settings: Settings) -> dict[str, Any]:
    """Everything the system is willing to say about one game, in advance."""
    payload: dict[str, Any] = {
        "home_win_probability": round(float(prediction.home_win_probability), 4),
        "home_runs_mean_simulated": round(float(prediction.home_runs_mean), 3),
        "away_runs_mean_simulated": round(float(prediction.away_runs_mean), 3),
        "carry_index": (
            round(float(prediction.carry_index), 2) if prediction.carry_index is not None else None
        ),
        "conditions_source": prediction.conditions_source,
        "simulations": int(prediction.simulations),
        "starters_known": bool(prediction.matchup.starters_known),
        "projected_lineups": True,
        "caveats": list(prediction.caveats),
        "win_probability_has_demonstrated_edge": False,
    }
    payload["total_runs_quantiles"] = {
        k: round(float(v), 3) for k, v in prediction.total_runs_quantiles.items()
    }
    payload.update(_carry_flag(prediction.matchup.park_id, prediction.carry_index, settings))
    return payload


def _carry_flag(
    park_id: str | None, carry_index: float | None, settings: Settings
) -> dict[str, Any]:
    """The project's one validated prospective claim, for this game.

    Phase 11 flags a game when its FORECAST carry sits in the extreme tail of
    that park's own earlier nights, and across the season those flags
    separated outcomes by +0.64 home runs per game at z = 3.19. That is the
    only thing this system says in advance that has been shown to work, so it
    is the thing most worth sealing.

    Computed here rather than read from the flag table, because an unplayed
    game has no row in it. Same rule, same constants: the percentile is
    against that park's earlier games only, and a park without enough history
    is not flagged.

    Returns:
        The flag and the percentile, or nulls with a reason. Never a default:
        a park with no history gets no flag, not a neutral one.
    """
    from mlb_env_bot.anomaly.flags import EXTREME_PERCENTILE, MIN_HISTORY
    from mlb_env_bot.storage import read_table

    if park_id is None or carry_index is None:
        return {
            "carry_flag": None,
            "carry_percentile": None,
            "carry_flag_reason": "no park or no forecast carry",
        }

    conditions = read_table("silver", "game_conditions", settings)
    if conditions.empty or "fc_carry_index" not in conditions.columns:
        return {
            "carry_flag": None,
            "carry_percentile": None,
            "carry_flag_reason": "no historical conditions to compare against",
        }

    history = conditions[(conditions["park_id"] == park_id) & conditions["fc_carry_index"].notna()][
        "fc_carry_index"
    ]
    if len(history) < MIN_HISTORY:
        return {
            "carry_flag": None,
            "carry_percentile": None,
            "carry_flag_reason": f"park has {len(history)} prior games, "
            f"below the {MIN_HISTORY} needed",
        }

    percentile = float((history < carry_index).mean())
    flag: str | None = None
    if percentile >= 1.0 - EXTREME_PERCENTILE:
        flag = "carries"
    elif percentile <= EXTREME_PERCENTILE:
        flag = "holds_up"

    return {
        "carry_flag": flag,
        "carry_percentile": round(percentile, 4),
        "carry_flag_reason": None,
        "carry_flag_history_games": len(history),
    }
