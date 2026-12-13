"""Isotonic calibration, fitted forward like everything else.

A boosted model under monotonic constraints and heavy regularisation is
conservative where its training data is thin. On this target the thin region is
the middle of the probability range -- most batted balls are obviously not home
runs and a few are obviously gone, leaving about 4% of the sample carrying the
whole interesting range. The raw model underpredicts there by a factor of two.

That is tolerable for ranking and fatal for everything this project does next.
The simulator composes these as probabilities, and the anomaly layer subtracts
them from reality; both need the level right, not just the order.

The map is non-decreasing, so it can never invert a pair: if the raw model
ranked one ball above another, the calibrated model still does. What it can do
is tie them. Points beyond the fitted range are clamped rather than
extrapolated, and a flat block maps a span of raw scores to one value, so
ranking resolution can be lost at the extremes even though no pair is
reordered.

In practice on this target it gains resolution rather than losing it, because
the raw model is miscalibrated badly enough that fixing the level also sharpens
the ordering. That is measured per run, not assumed.

Fitted the same way as every other number here -- on data strictly earlier than
what it is applied to. A calibrator fitted on its own validation set is the
same leak as a model fitted on it, and it is harder to notice because it
improves exactly the metric that would otherwise reveal it.
"""

from dataclasses import dataclass

import numpy as np


def pool_adjacent_violators(
    x: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a non-decreasing step function to ``y`` against ``x``.

    The standard PAVA: walk left to right, and wherever a block's mean falls
    below the block before it, merge the two and take their weighted mean.
    Repeat until no block violates the order. What remains is the closest
    non-decreasing fit in weighted least squares.

    Args:
        x: Predictor, sorted internally.
        y: Target, in the same order as ``x``.
        weight: Per-point weights. Uniform when None.

    Returns:
        ``(thresholds, values)``, both non-decreasing.
    """
    order = np.argsort(x, kind="mergesort")
    xs = np.asarray(x, dtype=float)[order]
    ys = np.asarray(y, dtype=float)[order]
    ws = np.ones(len(xs)) if weight is None else np.asarray(weight, dtype=float)[order]

    sums: list[float] = []
    weights: list[float] = []
    edges: list[float] = []

    for value, w, right_edge in zip(ys, ws, xs, strict=True):
        sums.append(value * w)
        weights.append(w)
        edges.append(right_edge)
        while len(sums) > 1 and sums[-2] / weights[-2] >= sums[-1] / weights[-1]:
            merged_sum = sums.pop() + sums[-1]
            merged_weight = weights.pop() + weights[-1]
            merged_edge = edges.pop()
            sums[-1], weights[-1], edges[-1] = merged_sum, merged_weight, merged_edge

    values = np.array([s / w for s, w in zip(sums, weights, strict=True)])
    return np.array(edges), values


@dataclass(slots=True)
class IsotonicCalibrator:
    """A monotone map from raw score to calibrated probability.

    Attributes:
        thresholds: Right edge of each fitted block.
        values: Calibrated probability for each block.
    """

    thresholds: np.ndarray
    values: np.ndarray

    @classmethod
    def fit(cls, predicted: np.ndarray, actual: np.ndarray) -> "IsotonicCalibrator":
        """Fit on held-out predictions and their outcomes.

        Args:
            predicted: Raw model probabilities.
            actual: Binary outcomes.

        Returns:
            The fitted calibrator.
        """
        thresholds, values = pool_adjacent_violators(predicted, actual)
        return cls(thresholds=thresholds, values=values)

    def transform(self, predicted: np.ndarray) -> np.ndarray:
        """Apply the map.

        Linear between fitted blocks so the result is continuous, and clamped
        to the fitted range at both ends rather than extrapolated -- there is
        no evidence out there, and an extrapolated probability can leave [0, 1]
        entirely.
        """
        if len(self.thresholds) == 0:
            return np.asarray(predicted, dtype=float)
        mapped = np.interp(
            np.asarray(predicted, dtype=float),
            self.thresholds,
            self.values,
            left=float(self.values[0]),
            right=float(self.values[-1]),
        )
        return np.asarray(mapped, dtype=float)
