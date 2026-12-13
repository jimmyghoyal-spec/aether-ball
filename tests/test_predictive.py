"""Tests for the predictive distribution over a game's home run total.

Two things are easy to get wrong here and both produce a plausible number: the
exact Poisson-binomial, which a normal approximation would silently replace
with something that puts mass below zero, and the shared-game factor, which
must widen the distribution without moving its mean.
"""

import numpy as np
import pytest

from mlb_env_bot.models.predictive import (
    RESIDUAL_SD,
    poisson_binomial_pmf,
    predictive_distribution,
)


def test_poisson_binomial_reduces_to_the_binomial() -> None:
    """Equal probabilities must give the textbook binomial."""
    from math import comb

    p, n = 0.3, 8
    pmf = poisson_binomial_pmf(np.full(n, p))

    for k in range(n + 1):
        expected = comb(n, k) * p**k * (1 - p) ** (n - k)
        assert pmf[k] == pytest.approx(expected, abs=1e-12)


def test_poisson_binomial_on_a_hand_checkable_case() -> None:
    """Two trials at 0.5 and 0.2: 0.40, 0.50, 0.10."""
    pmf = poisson_binomial_pmf(np.array([0.5, 0.2]))

    assert pmf[0] == pytest.approx(0.5 * 0.8)
    assert pmf[1] == pytest.approx(0.5 * 0.8 + 0.5 * 0.2)
    assert pmf[2] == pytest.approx(0.5 * 0.2)


def test_the_distribution_sums_to_one() -> None:
    """A probability distribution, on a realistic game."""
    rng = np.random.default_rng(3)
    pmf = poisson_binomial_pmf(rng.uniform(0.001, 0.4, 55))

    assert pmf.sum() == pytest.approx(1.0)
    assert (pmf >= 0).all()


def test_certainty_and_impossibility() -> None:
    """All ones give n; all zeros give zero. No mass anywhere else."""
    assert poisson_binomial_pmf(np.ones(4))[4] == pytest.approx(1.0)
    assert poisson_binomial_pmf(np.zeros(4))[0] == pytest.approx(1.0)


def test_the_mean_is_the_sum_of_probabilities() -> None:
    """A property that holds whatever the individual probabilities are."""
    rng = np.random.default_rng(11)
    probabilities = rng.uniform(0.0, 0.5, 40)
    pmf = poisson_binomial_pmf(probabilities)

    mean = float((np.arange(len(pmf)) * pmf).sum())
    assert mean == pytest.approx(float(probabilities.sum()))


def _game(n: int = 50, p: float = 0.045) -> np.ndarray:
    return np.full(n, p)


def test_the_shared_factor_widens_without_moving_the_mean() -> None:
    """A game that is more uncertain, not a game with more home runs.

    Getting this wrong would inflate every prediction rather than its spread,
    and the mean is the one part of the distribution already validated by the
    model's own calibration.
    """
    plain = predictive_distribution(_game(), shared_factor=False)
    widened = predictive_distribution(_game(), shared_factor=True)

    assert widened.sd > plain.sd
    assert widened.mean == pytest.approx(plain.mean, rel=0.02)


def test_the_widening_matches_the_measured_overdispersion() -> None:
    """The factor is derived from Phase 11's measurement, not chosen.

    Residual z scores come back at sd 1.072, so the variance is about 15%
    larger than independence implies and the standard deviation about 7%.
    """
    plain = predictive_distribution(_game(), shared_factor=False)
    widened = predictive_distribution(_game(), shared_factor=True)

    assert widened.sd / plain.sd == pytest.approx(RESIDUAL_SD, abs=0.03)


def test_the_extra_mass_goes_into_the_upper_tail() -> None:
    """A shared factor is multiplicative, so it cannot be symmetric.

    A widened normal would put the extra mass equally on both sides. The
    mechanism -- a night that is live for every ball at once -- puts it above.
    """
    plain = predictive_distribution(_game(), shared_factor=False)
    widened = predictive_distribution(_game(), shared_factor=True)

    assert widened.probability_at_least(6) > plain.probability_at_least(6)


def test_an_interval_covers_at_least_what_it_claims() -> None:
    """The contract: at least the requested mass, never less."""
    distribution = predictive_distribution(_game())

    for level in (0.5, 0.8, 0.9, 0.99):
        low, high = distribution.interval(level)
        assert float(distribution.pmf[low : high + 1].sum()) >= level - 1e-9


def test_an_interval_never_reaches_below_zero() -> None:
    """A game cannot end in negative home runs.

    Mean minus two standard deviations is about -0.6 on a typical game, which
    is why a normal interval is the wrong object here.
    """
    distribution = predictive_distribution(_game())

    assert distribution.interval(0.9)[0] >= 0
    assert distribution.mean - 2 * distribution.sd < 0


def test_a_wider_level_is_never_narrower() -> None:
    """Monotone in the requested level."""
    distribution = predictive_distribution(_game())
    widths = [
        distribution.interval(level)[1] - distribution.interval(level)[0]
        for level in (0.5, 0.8, 0.9, 0.99)
    ]

    assert widths == sorted(widths)


def test_a_game_with_no_batted_balls_is_a_point_mass_at_zero() -> None:
    """A fact, not a missing value."""
    distribution = predictive_distribution(np.array([]))

    assert distribution.mean == 0.0
    assert distribution.pmf[0] == pytest.approx(1.0)
    assert distribution.balls == 0


def test_probability_at_least_is_a_tail() -> None:
    """Monotone down from one, and zero beyond the last possible count."""
    distribution = predictive_distribution(_game(n=10))

    assert distribution.probability_at_least(0) == 1.0
    assert distribution.probability_at_least(1) > distribution.probability_at_least(3)
    assert distribution.probability_at_least(99) == 0.0


def test_unusable_probabilities_are_dropped_not_defaulted() -> None:
    """A null probability is not a zero probability."""
    distribution = predictive_distribution(np.array([0.1, np.nan, 0.2, np.inf]))

    assert distribution.balls == 2
    assert distribution.mean == pytest.approx(0.3, rel=0.05)
