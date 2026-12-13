"""Post-game residual attribution: where reality diverged from expectation.

The project's stated purpose ends here. Everything upstream exists so that
this layer can say, for a game that has been played, how many home runs the
conditions were worth, how many the model expected, and whether what actually
happened was surprising.

THE HARD PART IS NOT THE ARITHMETIC. IT IS THE NOISE.
------------------------------------------------------
A game has about fifty batted balls at a home run rate near 4.5%, so the
standard deviation of home runs in a game is about 1.5 -- comparable to the
mean. A game two home runs above expectation is a bit over one standard
deviation, which is to say completely ordinary.

An anomaly detector that flags on raw differences will therefore flag
constantly, and every flag will look like a finding. The residual is
standardised against its own Poisson-binomial spread for that reason, and the
expected number of false flags is reported alongside the real ones, because
over a season of games the tail fills up on its own.

THE DECOMPOSITION
-----------------
    expected at neutral air        what these balls do on an ordinary day
  + environmental contribution     what the day's air was worth
  = expected                       the model's prediction
  + residual                       everything left, which is mostly noise

The environmental term is a counterfactual computed inside the walk-forward
fold that made the prediction: the same struck balls, scored again with carry
set to the park's own seasonal normal. It is not a multiplier and not a park
factor -- it is the model's own answer to "what would these balls have done on
an average night here".

WHAT A LARGE RESIDUAL IS NOT
----------------------------
It is not an environmental effect. The environmental effect is the term
already subtracted. A residual is what the conditions do NOT explain --
defence, luck, the ball, a wind that shifted after first pitch, or nothing at
all. Reading a large residual as a weather finding would be exactly backwards.
"""

from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

MIN_BATTED_BALLS = 20
"""Below this a game's residual is too noisy to be worth standardising.

A rain-shortened game with twelve batted balls has a home run standard
deviation near 0.7, so a single swing is more than one sigma.
"""

FLAG_Z = 2.5
"""Threshold for calling a game surprising.

Chosen against the multiple-comparison budget rather than from convention. A
season is a couple of thousand games, so a two-sigma rule would flag about
forty games by chance alone and every one would look like a discovery. At 2.5
the expected false count is roughly a dozen -- still not zero, which is why it
is always reported next to the observed count.
"""


@dataclass(slots=True)
class ResidualReport:
    """Per-game residuals and what they add up to.

    Attributes:
        games: One row per game.
        flagged: The subset past the threshold.
        expected_false_flags: How many of those the null alone would produce,
            measured against the residuals' own observed spread.
        dispersion: Observed standard deviation of z. One means the model's
            stated uncertainty is right.
        threshold: The z used.
    """

    games: pd.DataFrame
    flagged: pd.DataFrame
    expected_false_flags: float
    dispersion: float
    threshold: float

    def describe(self) -> str:
        """One-line human summary, with the false-flag budget attached."""
        return (
            f"{len(self.games):,} games; {len(self.flagged)} flagged at "
            f"|z| >= {self.threshold}, of which about "
            f"{self.expected_false_flags:.0f} are what chance alone produces "
            f"at the observed dispersion of {self.dispersion:.2f}"
        )


def game_residuals(
    predictions: pd.DataFrame, *, min_batted_balls: int = MIN_BATTED_BALLS
) -> pd.DataFrame:
    """Aggregate out-of-sample batted-ball predictions to the game.

    Args:
        predictions: The persisted xHR predictions, carrying ``predicted``,
            ``predicted_neutral`` and ``actual`` per batted ball.
        min_batted_balls: Games below this are dropped as too noisy.

    Returns:
        One row per game.

    Raises:
        ValueError: If the counterfactual column is absent, which means the
            model was trained before counterfactual scoring existed and the
            environmental term cannot be computed honestly.
    """
    if "predicted_neutral" not in predictions.columns:
        msg = (
            "predictions carry no 'predicted_neutral'; retrain xhr so the "
            "counterfactual is scored inside each fold"
        )
        raise ValueError(msg)

    grouped = predictions.groupby("game_pk", observed=True)
    games = grouped.agg(
        official_date=("official_date", "first"),
        batted_balls=("actual", "size"),
        actual=("actual", "sum"),
        expected=("predicted", "sum"),
        expected_neutral=("predicted_neutral", "sum"),
    ).reset_index()

    variance = grouped["predicted"].apply(lambda p: float((p * (1 - p)).sum()))
    games = games.merge(variance.rename("variance").reset_index(), on="game_pk", how="left")

    concentration = grouped["predicted"].apply(
        lambda p: (
            float((p * (1 - p)).max() / (p * (1 - p)).sum())
            if float((p * (1 - p)).sum()) > 0
            else float("nan")
        )
    )
    games = games.merge(
        concentration.rename("variance_concentration").reset_index(),
        on="game_pk",
        how="left",
    )

    games["environment"] = games["expected"] - games["expected_neutral"]
    games["residual"] = games["actual"] - games["expected"]
    games["sd"] = np.sqrt(games["variance"])
    games["z"] = games["residual"] / games["sd"].replace(0.0, np.nan)

    return games[games["batted_balls"] >= min_batted_balls].reset_index(drop=True)


def detect(
    predictions: pd.DataFrame,
    *,
    threshold: float = FLAG_Z,
    min_batted_balls: int = MIN_BATTED_BALLS,
) -> ResidualReport:
    """Find games that diverged from expectation by more than noise explains.

    The expected false-flag count is computed from the normal tail and the
    number of games tested, and it is part of the result rather than a
    footnote. A detector that reports twenty flags without saying that twelve
    are expected has not reported anything.

    Args:
        predictions: Out-of-sample batted-ball predictions.
        threshold: Absolute z beyond which a game is flagged.
        min_batted_balls: Games below this are not tested.

    Returns:
        The report.
    """
    games = game_residuals(predictions, min_batted_balls=min_batted_balls)
    usable = games[games["z"].notna()]
    flagged = usable[usable["z"].abs() >= threshold].copy()
    flagged = flagged.sort_values("z", key=abs, ascending=False)

    dispersion = float(usable["z"].std()) or 1.0
    tail = erfc(threshold / dispersion / sqrt(2))
    expected_false = tail * len(usable)

    log.info(
        "residuals_detected",
        games=len(games),
        flagged=len(flagged),
        expected_false=round(expected_false, 1),
        dispersion=round(dispersion, 3),
        threshold=threshold,
    )
    return ResidualReport(
        games=games,
        flagged=flagged,
        expected_false_flags=expected_false,
        dispersion=dispersion,
        threshold=threshold,
    )


def season_attribution(games: pd.DataFrame) -> dict[str, float]:
    """What the conditions were worth across every game, in home runs.

    The season total is where the environmental term is worth reading. A
    single game's environmental contribution is a fraction of a home run and
    is swamped by its own noise; summed over a thousand games the noise
    averages out and the systematic part does not.
    """
    return {
        "games": float(len(games)),
        "batted_balls": float(games["batted_balls"].sum()),
        "actual_home_runs": float(games["actual"].sum()),
        "expected_home_runs": float(games["expected"].sum()),
        "expected_at_neutral_air": float(games["expected_neutral"].sum()),
        "attributed_to_conditions": float(games["environment"].sum()),
        "unexplained_residual": float(games["residual"].sum()),
        "residual_sd_per_game": float(games["residual"].std()),
        "mean_absolute_z": float(games["z"].abs().mean()),
    }


def attribution_interval(
    games: pd.DataFrame, *, draws: int = 2000, seed: int = 17
) -> dict[str, float]:
    """A bootstrap interval on the home runs attributed to conditions.

    The season attribution is the most quotable number this project produces
    and was the only one reported without uncertainty -- which matters more
    here than elsewhere, because the narrative layer surfaces it in a sentence
    and a bare figure invites being repeated as exact.

    Resampled over GAMES rather than batted balls. Balls within a game share a
    park, an atmosphere and a pitcher, so resampling them independently would
    treat correlated observations as independent and return an interval far
    too narrow -- the same dependence that makes the residual z overdispersed
    at 1.07.

    Note this covers sampling variation only. It says how much the figure
    would move across seasons like this one; it says nothing about whether the
    model is right, which is what the calibration diagnostics are for.

    Args:
        games: Per-game residuals from :func:`game_residuals`.
        draws: Bootstrap resamples.
        seed: Seeded for reproducibility.

    Returns:
        The point estimate and a 95% interval, in home runs.
    """
    environment = games["environment"].to_numpy()
    if len(environment) < 30:
        return {"attributed": float(environment.sum()), "n": float(len(environment))}

    rng = np.random.default_rng(seed)
    n = len(environment)
    totals = np.array([environment[rng.integers(0, n, n)].sum() for _ in range(draws)])

    return {
        "attributed": float(environment.sum()),
        "low": float(np.percentile(totals, 2.5)),
        "high": float(np.percentile(totals, 97.5)),
        "standard_error": float(totals.std()),
        "n": float(n),
        "draws": float(draws),
    }


def calibration_of_residuals(games: pd.DataFrame) -> dict[str, float]:
    """Is the residual actually distributed the way the model claims?

    If the model is honest, ``z`` has mean zero and standard deviation one. It
    is the single most informative diagnostic in this module, because it says
    whether the flags mean anything at all:

    * standard deviation well ABOVE one means the model understates its own
      uncertainty, and every flag is inflated;
    * well BELOW one means it overstates it, and real anomalies are being
      missed;
    * a mean far from zero means a systematic bias, which is a model problem
      rather than an anomaly.
    """
    z = games["z"].dropna()
    return {
        "mean_z": float(z.mean()),
        "sd_z": float(z.std()),
        "share_beyond_2": float((z.abs() >= 2).mean()),
        "share_beyond_2_if_normal": 0.0455,
        "n": float(len(z)),
    }
