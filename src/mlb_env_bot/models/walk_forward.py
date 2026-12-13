"""Walk-forward validation. The only kind this project permits.

CLAUDE.md rule 2: this is time-series data. Never a shuffled split, never a
random K-fold. Train through date T, validate on T+1 forward, roll.

The reason is not pedantry. A shuffled split trains on September and validates
on April, so the model has seen the season's weather, the roster moves, the
ball, and the parks it is about to be scored on. Every metric it produces is
fiction, and the fiction is flattering -- which is why it survives review.

There is no option here to turn it off. The splitter takes dates and returns
contiguous forward folds, and that is the only interface.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Fold:
    """One walk-forward fold.

    Attributes:
        index: Position in the sequence, from zero.
        train_start: First date in the training window.
        train_end: Last date in the training window, inclusive.
        valid_start: First date being predicted.
        valid_end: Last date being predicted, inclusive.
        train_rows: Training row count.
        valid_rows: Validation row count.
    """

    index: int
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    train_rows: int
    valid_rows: int

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"fold {self.index}: train {self.train_start} to {self.train_end} "
            f"({self.train_rows:,}), predict {self.valid_start} to {self.valid_end} "
            f"({self.valid_rows:,})"
        )


@dataclass(slots=True)
class WalkForwardSplit:
    """Contiguous forward folds over a date column.

    Attributes:
        date_column: Column holding the event date.
        n_folds: Number of validation windows.
        min_train_fraction: Share of the timeline reserved for the first
            training window, so the earliest fold is not trained on almost
            nothing.
    """

    date_column: str = "official_date"
    n_folds: int = 5
    min_train_fraction: float = 0.4

    def split(self, frame: pd.DataFrame) -> Iterator[tuple[Fold, np.ndarray, np.ndarray]]:
        """Yield folds in chronological order.

        Each fold trains on everything strictly before its validation window
        and predicts that window. The training window grows; it is never
        re-randomised and never wraps.

        Args:
            frame: Rows carrying the date column.

        Yields:
            ``(fold, train_positions, valid_positions)``.

        Raises:
            ValueError: If the date column is absent or the frame is too small
                to split.
        """
        if self.date_column not in frame.columns:
            msg = f"frame has no {self.date_column!r} column to order folds by"
            raise ValueError(msg)

        dates = pd.to_datetime(frame[self.date_column], errors="coerce")
        if dates.isna().all():
            msg = f"{self.date_column!r} holds no parseable dates"
            raise ValueError(msg)

        ordered = np.sort(dates.dropna().unique())
        if len(ordered) < self.n_folds + 1:
            msg = f"{len(ordered)} distinct dates cannot make {self.n_folds} forward folds"
            raise ValueError(msg)

        first_valid = int(len(ordered) * self.min_train_fraction)
        boundaries = np.linspace(first_valid, len(ordered), self.n_folds + 1).astype(int)

        positions = np.arange(len(frame))
        for index in range(self.n_folds):
            valid_lo, valid_hi = boundaries[index], boundaries[index + 1]
            if valid_hi <= valid_lo:
                continue

            train_cutoff = ordered[valid_lo]
            valid_dates = ordered[valid_lo:valid_hi]

            is_train = (dates < train_cutoff).to_numpy()
            is_valid = dates.isin(valid_dates).to_numpy()
            if is_train.sum() == 0 or is_valid.sum() == 0:
                continue

            fold = Fold(
                index=index,
                train_start=str(pd.Timestamp(ordered[0]).date()),
                train_end=str(pd.Timestamp(ordered[valid_lo - 1]).date()),
                valid_start=str(pd.Timestamp(valid_dates[0]).date()),
                valid_end=str(pd.Timestamp(valid_dates[-1]).date()),
                train_rows=int(is_train.sum()),
                valid_rows=int(is_valid.sum()),
            )
            yield fold, positions[is_train], positions[is_valid]


@dataclass(slots=True)
class FoldResult:
    """Metrics from one fold."""

    fold: Fold
    log_loss: float
    brier: float
    auc: float
    base_rate: float
    mean_prediction: float

    def as_dict(self) -> dict[str, Any]:
        """Flat form for a manifest."""
        return {
            "fold": self.fold.index,
            "train_end": self.fold.train_end,
            "valid_start": self.fold.valid_start,
            "valid_end": self.fold.valid_end,
            "train_rows": self.fold.train_rows,
            "valid_rows": self.fold.valid_rows,
            "log_loss": self.log_loss,
            "brier": self.brier,
            "auc": self.auc,
            "base_rate": self.base_rate,
            "mean_prediction": self.mean_prediction,
        }


def log_loss(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Binary cross-entropy, the metric a probability model is scored on.

    Clipped away from zero and one, because a single confident miss would
    otherwise send the whole score to infinity and hide everything else.
    """
    p = np.clip(predicted, 1e-9, 1 - 1e-9)
    return float(-np.mean(actual * np.log(p) + (1 - actual) * np.log(1 - p)))


def brier(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean squared error of the probability. Rewards calibration."""
    return float(np.mean((predicted - actual) ** 2))


def auc(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Area under the ROC curve, by rank.

    Measures ordering only. A model can rank perfectly and still be badly
    calibrated, which is why this is never reported alone.
    """
    positives = actual == 1
    n_pos = int(positives.sum())
    n_neg = int(len(actual) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(predicted, kind="mergesort")
    ranks = np.empty(len(predicted), dtype=float)
    ranks[order] = np.arange(1, len(predicted) + 1)

    sorted_scores = predicted[order]
    start = 0
    for end in range(1, len(sorted_scores) + 1):
        if end == len(sorted_scores) or sorted_scores[end] != sorted_scores[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end

    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score_fold(fold: Fold, actual: np.ndarray, predicted: np.ndarray) -> FoldResult:
    """Score one fold on every metric that matters.

    All three are reported because they disagree usefully. Area under the curve
    sees only ordering; log loss and Brier see calibration too, and a model
    that ranks well while predicting the wrong level is worse than useless
    downstream.
    """
    return FoldResult(
        fold=fold,
        log_loss=log_loss(actual, predicted),
        brier=brier(actual, predicted),
        auc=auc(actual, predicted),
        base_rate=float(np.mean(actual)),
        mean_prediction=float(np.mean(predicted)),
    )


@dataclass(slots=True)
class WalkForwardResult:
    """Every fold from one walk-forward run."""

    folds: list[FoldResult] = field(default_factory=list)

    def mean(self, metric: str) -> float:
        """Mean of one metric across folds, weighted by validation rows.

        Weighted because the folds are not the same size and an unweighted
        mean would let a short fold count as much as a long one.
        """
        values = [getattr(f, metric) for f in self.folds]
        weights = [f.fold.valid_rows for f in self.folds]
        finite = [(v, w) for v, w in zip(values, weights, strict=True) if np.isfinite(v)]
        if not finite:
            return float("nan")
        total = sum(w for _, w in finite)
        return float(sum(v * w for v, w in finite) / total)

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"{len(self.folds)} folds: log loss {self.mean('log_loss'):.5f}, "
            f"Brier {self.mean('brier'):.5f}, AUC {self.mean('auc'):.4f}"
        )
