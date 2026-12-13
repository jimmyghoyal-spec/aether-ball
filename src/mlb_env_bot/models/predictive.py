"""A distribution over a game's home run total, not a point estimate.

The component models answer per batted ball: this ball has probability p of
leaving the yard. A game is fifty-odd such balls, and what anyone actually
wants to know is the spread of the total, not its mean.

WHY THE MEAN IS NOT ENOUGH, AND WHY A NORMAL INTERVAL IS WRONG
---------------------------------------------------------------
Summing p gives the expected total, about 2.2 home runs. The sum of fifty
Bernoullis at p near 0.045 is strongly right-skewed: zero is common, six is
possible, and there is no mass below zero. A mean plus or minus two standard
deviations reaches -0.6 at the bottom, which is not a baseball score. The
exact distribution is a Poisson-binomial and it is cheap to compute, so it is
computed rather than approximated.

THE SECOND SOURCE OF SPREAD, WHICH THE POISSON-BINOMIAL MISSES
----------------------------------------------------------------
That exact distribution assumes the balls are independent given their
probabilities. They are not. Every batted ball in a game shares a park, an
atmosphere, a starting pitcher and a lineup, so an error common to all of them
moves the whole game together. Phase 11 measured exactly how much: residual z
scores come back at **sd 1.072** against a nominal 1.000, so the true variance
is about 15% larger than the Poisson-binomial says.

That is modelled here as a shared multiplicative factor on the game's
propensity -- which is what "they share a park and an atmosphere" means -- and
integrated out by quadrature. Not as a fudge on the width: a widened normal
would put the extra mass symmetrically, and the mechanism puts it in the upper
tail, where an unusually live night lives.

THE ONLY THING THAT MAKES AN INTERVAL WORTH ANYTHING
------------------------------------------------------
Its stated coverage has to match reality. An 80% interval that contains the
truth 62% of the time is worse than no interval, because it invites confidence
it has not earned. :func:`coverage` measures it on held-out games and is a
standing reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

RESIDUAL_SD = 1.072
"""Measured standard deviation of residual z scores, Phase 11.

A nominal 1.000 would mean the Poisson-binomial captured all the spread. It
does not, because batted balls within a game are not independent. This number
is a MEASUREMENT and is what the overdispersion below is derived from; it is
re-measured by `calibration_of_residuals` and pinned by a reconciliation.
"""

QUADRATURE_NODES = 9
"""Gauss-Hermite nodes for integrating out the shared game factor.

Nine is far more than the smoothness needs -- the integrand is a lognormal
mixture of a discrete distribution -- and it costs nothing at this size.
"""


@dataclass(frozen=True, slots=True)
class PredictiveDistribution:
    """The full distribution of a game's home run total.

    Attributes:
        pmf: Probability of exactly k home runs, index k from 0.
        mean: Expected total.
        sd: Standard deviation, including the shared-game factor.
        independent_sd: What the Poisson-binomial alone would have said.
        balls: Batted balls the distribution was built from.
    """

    pmf: np.ndarray
    mean: float
    sd: float
    independent_sd: float
    balls: int

    def interval(self, level: float = 0.80) -> tuple[int, int]:
        """Narrowest whole-number interval covering at least ``level``.

        Whole numbers because a game cannot end in 2.4 home runs, and the
        narrowest such interval rather than equal tails because the
        distribution is skewed and equal tails waste width on a lower tail
        that is bounded at zero.
        """
        order = np.argsort(self.pmf)[::-1]
        mass, chosen = 0.0, []
        for k in order:
            chosen.append(int(k))
            mass += float(self.pmf[k])
            if mass >= level:
                break
        return min(chosen), max(chosen)

    def probability_at_least(self, count: int) -> float:
        """Chance of at least this many home runs."""
        if count <= 0:
            return 1.0
        if count >= len(self.pmf):
            return 0.0
        return float(self.pmf[count:].sum())

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe form, with the interval a reader actually wants."""
        low, high = self.interval(0.80)
        return {
            "mean": self.mean,
            "sd": self.sd,
            "independent_sd": self.independent_sd,
            "balls": self.balls,
            "interval_80": [low, high],
            "p_zero": float(self.pmf[0]) if len(self.pmf) else None,
            "p_three_or_more": self.probability_at_least(3),
            "pmf": [float(x) for x in self.pmf[:12]],
        }


def poisson_binomial_pmf(probabilities: np.ndarray) -> np.ndarray:
    """Exact distribution of the number of successes among independent trials.

    Dynamic programming, convolving one Bernoulli at a time. Exact rather than
    a Poisson or normal approximation: at fifty balls and p near 0.045 the
    Poisson approximation is decent and the normal is not, and there is no
    reason to accept either when the exact answer costs microseconds.
    """
    clean = np.asarray(
        [p for p in probabilities if np.isfinite(p) and 0.0 <= p <= 1.0], dtype=float
    )
    pmf = np.zeros(len(clean) + 1)
    pmf[0] = 1.0
    for i, p in enumerate(clean):
        pmf[1 : i + 2] = pmf[1 : i + 2] * (1.0 - p) + pmf[0 : i + 1] * p
        pmf[0] *= 1.0 - p
    return pmf


def _shared_factor_sigma(mean: float, independent_variance: float) -> float:
    """Spread of the game-wide factor that reproduces the measured excess.

    A shared multiplicative factor ``exp(u)`` with ``u`` normal of spread
    sigma adds roughly ``mean^2 * sigma^2`` to the variance, so sigma follows
    from the excess the residuals actually show. Returns zero where there is
    no mean to scale, rather than dividing by it.
    """
    excess = (RESIDUAL_SD**2 - 1.0) * independent_variance
    if mean <= 0.0 or excess <= 0.0:
        return 0.0
    return float(np.sqrt(excess) / mean)


def predictive_distribution(
    probabilities: np.ndarray, *, shared_factor: bool = True
) -> PredictiveDistribution:
    """Distribution of the home run total for one game.

    Args:
        probabilities: Per-batted-ball home run probability.
        shared_factor: Whether to include the game-wide factor measured in
            Phase 11. Switchable so the two sources of spread can be reported
            apart, which is what `coverage` needs to show the second one
            earning its place.

    Returns:
        The distribution. An empty game returns a point mass at zero rather
        than an error -- a game with no batted balls has no home runs, which
        is a fact and not a missing value.
    """
    clean = np.asarray(
        [p for p in probabilities if np.isfinite(p) and 0.0 <= p <= 1.0], dtype=float
    )
    if clean.size == 0:
        return PredictiveDistribution(np.array([1.0]), 0.0, 0.0, 0.0, 0)

    base = poisson_binomial_pmf(clean)
    mean = float(clean.sum())
    independent_variance = float((clean * (1.0 - clean)).sum())
    independent_sd = float(np.sqrt(independent_variance))

    sigma = _shared_factor_sigma(mean, independent_variance) if shared_factor else 0.0
    if sigma <= 0.0:
        return PredictiveDistribution(base, mean, independent_sd, independent_sd, int(clean.size))

    nodes, weights = np.polynomial.hermite.hermgauss(QUADRATURE_NODES)
    weights = weights / weights.sum()

    mixed = np.zeros_like(base)
    for node, weight in zip(nodes, weights, strict=True):
        factor = float(np.exp(np.sqrt(2.0) * sigma * node - 0.5 * sigma**2))
        scaled = np.clip(clean * factor, 0.0, 1.0)
        mixed += weight * poisson_binomial_pmf(scaled)

    mixed = mixed / mixed.sum()
    counts = np.arange(len(mixed), dtype=float)
    mixed_mean = float((counts * mixed).sum())
    mixed_sd = float(np.sqrt(((counts - mixed_mean) ** 2 * mixed).sum()))
    return PredictiveDistribution(mixed, mixed_mean, mixed_sd, independent_sd, int(clean.size))


def coverage(
    settings: Any = None, *, levels: tuple[float, ...] = (0.5, 0.8, 0.9)
) -> dict[str, Any]:
    """Does an interval contain the truth as often as it claims?

    The only test that makes a predictive interval worth anything. An 80%
    interval that covers 62% of the time is worse than none, because it
    invites a confidence it has not earned -- and the failure is invisible
    unless somebody counts.

    Run on the out-of-sample predictions the deployed model already persisted,
    so nothing here is scored on data it was fitted on.

    Returns:
        Observed coverage at each level, with and without the shared-game
        factor, so the second source of spread has to earn its place rather
        than being assumed.
    """
    import pandas as pd

    from mlb_env_bot.config import get_settings
    from mlb_env_bot.storage import read_table, table_path

    resolved = settings or get_settings()
    predictions_path = (
        table_path("gold", "batted_ball", resolved).parent.parent
        / "models"
        / "xhr"
        / "predictions.parquet"
    )
    if not predictions_path.exists():
        return {"state": "absent", "message": "xhr has no persisted predictions"}

    predictions = pd.read_parquet(predictions_path)
    if predictions.empty:
        return {"state": "absent", "message": "no predictions"}

    truth = read_table("gold", "batted_ball", resolved)[
        ["game_pk", "at_bat_index", "pitch_number", "is_home_run"]
    ]
    joined = predictions.merge(truth, on=["game_pk", "at_bat_index", "pitch_number"], how="inner")
    if joined.empty:
        return {"state": "absent", "message": "predictions did not join to outcomes"}

    rows: list[dict[str, Any]] = []
    for _, block in joined.groupby("game_pk", observed=True):
        actual = int(block["is_home_run"].sum())
        probabilities = block["predicted"].to_numpy()
        rows.append(
            {
                "actual": actual,
                "with_factor": predictive_distribution(probabilities),
                "without_factor": predictive_distribution(probabilities, shared_factor=False),
            }
        )

    out: dict[str, Any] = {
        "state": "measured",
        "games": len(rows),
        "levels": [],
    }
    for level in levels:
        entry: dict[str, Any] = {"nominal": level}
        for key, label in (("with_factor", "observed"), ("without_factor", "independent")):
            covered, claimed = 0, 0.0
            for row in rows:
                distribution = row[key]
                low, high = distribution.interval(level)
                covered += int(low <= row["actual"] <= high)
                claimed += float(distribution.pmf[low : high + 1].sum())
            entry[label] = round(covered / len(rows), 4) if rows else None
            entry[f"{label}_claimed"] = round(claimed / len(rows), 4) if rows else None
        out["levels"].append(entry)

    mean_sd = float(np.mean([r["with_factor"].sd for r in rows]))
    mean_independent = float(np.mean([r["without_factor"].sd for r in rows]))
    out["mean_sd"] = round(mean_sd, 4)
    out["mean_independent_sd"] = round(mean_independent, 4)
    out["widening"] = round(mean_sd / mean_independent, 4) if mean_independent else None

    log.info("predictive_coverage", games=len(rows), widening=out["widening"])
    return out
