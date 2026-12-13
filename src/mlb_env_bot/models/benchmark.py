"""xHR against an outside opinion.

Every comparison in this project has been against its own baselines: a
contact-only rung, a park average, a league average. Those are honest controls
and they are all built from the same data by the same hands. A model that
beats them may simply be a model that agrees with itself.

Baseball Savant publishes expected statistics computed from exit velocity and
launch angle through a league-wide lookup. They are entirely independent of
this project, and CLAUDE.md has noted since Phase 3 exactly why they are a
fair fight:

    Savant's expected stats are environment-blind. xBA, xSLG and xwOBA know
    exit velocity and launch angle, not the air the ball flew through.

So the comparison has a sharp form. On a batted ball, Savant sees what the bat
did. xHR sees that plus the air. If the air is worth anything, xHR should win,
and it should win MOST on the games where the air was most unusual. If it wins
uniformly, the gain is coming from the modelling rather than from the physics,
which would be a different and much weaker claim.

Savant's expected slugging is not a home run probability, so it is mapped to
one by the same isotonic calibrator used everywhere else, fitted forward on
earlier folds only. Without that the comparison would be scoring a different
quantity and Savant would lose for the wrong reason.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.models.calibration import IsotonicCalibrator
from mlb_env_bot.models.walk_forward import WalkForwardSplit, auc, brier, log_loss

log = get_logger(__name__)

SAVANT_COLUMN = "estimated_slg_using_speedangle"
EXTREME_CARRY = 4.0
"""Index points from neutral at which a game counts as environmentally extreme.

About one standard deviation of the carry index. Chosen before looking at the
comparison, and stated here rather than tuned, because picking the threshold
that maximises the gap is how a null becomes a finding.
"""


@dataclass(slots=True)
class BenchmarkResult:
    """xHR against Savant, overall and where the air was unusual.

    Attributes:
        rows: Batted balls compared.
        savant: Metrics for the calibrated Savant baseline.
        xhr: Metrics for this project's model.
        extreme: The same comparison restricted to unusual air.
        ordinary: And to ordinary air, which is the control.
    """

    rows: int
    savant: dict[str, float]
    xhr: dict[str, float]
    extreme: dict[str, Any]
    ordinary: dict[str, Any]

    def describe(self) -> str:
        """One-line human summary."""
        gain = self.savant["log_loss"] - self.xhr["log_loss"]
        return (
            f"{self.rows:,} batted balls: xHR log loss {self.xhr['log_loss']:.5f} "
            f"against Savant {self.savant['log_loss']:.5f}, a gain of {gain:+.5f}"
        )


def savant_probabilities(
    frame: pd.DataFrame,
    target: str = "is_home_run",
    *,
    date_column: str = "official_date",
    n_folds: int = 5,
) -> np.ndarray:
    """Map Savant's expected slugging to a home run probability.

    Walk-forward, like everything else: the map for each fold is fitted on
    earlier folds only. Rows in the first training window are not scored, and
    come back as NaN rather than as a guess.
    """
    values = pd.to_numeric(frame[SAVANT_COLUMN], errors="coerce").to_numpy()
    actual = frame[target].to_numpy().astype(int)
    out = np.full(len(frame), np.nan)

    for _fold, train_idx, valid_idx in WalkForwardSplit(
        date_column=date_column, n_folds=n_folds
    ).split(frame):
        usable = train_idx[~np.isnan(values[train_idx])]
        if len(usable) < 500:
            continue
        calibrator = IsotonicCalibrator.fit(values[usable], actual[usable])
        scored = valid_idx[~np.isnan(values[valid_idx])]
        out[scored] = calibrator.transform(values[scored])

    return out


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Score one set of predictions."""
    return {
        "log_loss": log_loss(actual, predicted),
        "brier": brier(actual, predicted),
        "auc": auc(actual, predicted),
        "n": float(len(actual)),
    }


def _paired(actual: np.ndarray, ours: np.ndarray, theirs: np.ndarray) -> dict[str, float]:
    """Paired comparison of per-row log loss.

    Paired because both models score the same batted balls, and the ball-level
    variation is enormous and common to both. Unpaired, the standard error
    would be dominated by variation that cancels.
    """

    def loss(predicted: np.ndarray) -> np.ndarray:
        p = np.clip(predicted, 1e-9, 1 - 1e-9)
        per_row = -(actual * np.log(p) + (1 - actual) * np.log(1 - p))
        return np.asarray(per_row, dtype=float)

    difference = loss(theirs) - loss(ours)
    n = len(difference)
    standard_error = float(difference.std() / np.sqrt(n)) if n else float("nan")

    return {
        "gain": float(difference.mean()),
        "standard_error": standard_error,
        "z": float(difference.mean() / standard_error) if standard_error else float("nan"),
        "n": float(n),
    }


def compare(
    frame: pd.DataFrame,
    xhr_predictions: pd.DataFrame,
    *,
    carry_column: str = "env_carry_index",
    extreme: float = EXTREME_CARRY,
) -> BenchmarkResult:
    """Score xHR against Savant on the same batted balls.

    Args:
        frame: The batted-ball grain, carrying Savant's expectancy and carry.
        xhr_predictions: Persisted out-of-sample xHR predictions.
        carry_column: Carry index, for the extremity split.
        extreme: Index points from neutral that count as unusual air.

    Returns:
        The comparison.

    Raises:
        ValueError: If Savant's expectancy is absent.
    """
    if SAVANT_COLUMN not in frame.columns:
        msg = f"batted_ball lacks {SAVANT_COLUMN!r}; rebuild from Statcast"
        raise ValueError(msg)

    keys = ["game_pk", "at_bat_index", "pitch_number"]
    joined = xhr_predictions.merge(
        frame[[*keys, SAVANT_COLUMN, carry_column]], on=keys, how="inner"
    )
    joined["savant_p"] = savant_probabilities(joined, target="actual")
    joined = joined.dropna(subset=["savant_p", "predicted", carry_column])

    actual = joined["actual"].to_numpy().astype(int)
    ours = joined["predicted"].to_numpy()
    theirs = joined["savant_p"].to_numpy()

    distance = (joined[carry_column] - 100.0).abs().to_numpy()
    unusual = distance >= extreme

    result = BenchmarkResult(
        rows=len(joined),
        savant=_metrics(actual, theirs),
        xhr=_metrics(actual, ours),
        extreme={
            "carry_at_least_points_from_neutral": extreme,
            **_paired(actual[unusual], ours[unusual], theirs[unusual]),
        },
        ordinary=_paired(actual[~unusual], ours[~unusual], theirs[~unusual]),
    )
    log.info("savant_benchmark", **{"summary": result.describe()})
    return result
