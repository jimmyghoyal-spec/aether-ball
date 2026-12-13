"""Score a backtest, and be honest about what a season can resolve.

A season is about 2,400 games and a game's run total has a standard deviation
near 4.3. That sets a hard floor on what any backtest here can detect: the
standard error on a mean absolute error computed from 1,400 games is roughly
0.08 runs, so two methods differing by less than about 0.1 runs per game are
not distinguishable with this much data, whatever the point estimates say.

Every comparison therefore ships with a paired test rather than two separate
means. The same games are predicted by every method, so the difference per
game is paired and its standard error is far smaller than the difference of
two independent averages would suggest -- which is the only reason effects
this small are measurable at all.
"""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

RUN_METHODS: dict[str, str] = {
    "league": "league_runs",
    "park": "park_runs",
    "neutral": "neutral_runs",
    "forecast": "forecast_runs",
}

HOME_RUN_METHODS: dict[str, str] = {
    "league": "league_home_runs",
    "park": "park_home_runs",
    "neutral": "predicted_home_runs_neutral",
    "forecast": "predicted_home_runs_forecast",
}


@dataclass(slots=True)
class Comparison:
    """One method against another, on the games both predicted.

    Attributes:
        better: The method with the lower error.
        worse: The other one.
        delta: Mean improvement in absolute error, per game. Positive means
            ``better`` really is.
        standard_error: Paired standard error of that difference.
        z: Delta over its standard error.
        n: Games compared.
    """

    better: str
    worse: str
    delta: float
    standard_error: float
    z: float
    n: int

    def verdict(self) -> str:
        """Plain reading of whether the difference is resolvable.

        An undefined z -- two methods that never differ, so the paired spread
        is exactly zero -- reads as not distinguishable. Falling through to
        the confident branch would report the strongest possible claim on no
        evidence at all, which is the worst failure this class could have.
        """
        if not np.isfinite(self.z) or abs(self.z) < 1.5:
            return "not distinguishable from zero with a season of games"
        if abs(self.z) < 2.5:
            return "suggestive, but a season is not enough to call it"
        return "resolved"

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"{self.better} beats {self.worse} by {self.delta:+.4f} per game "
            f"(se {self.standard_error:.4f}, z {self.z:+.2f}) -- {self.verdict()}"
        )


def add_home_run_predictions(games: pd.DataFrame) -> pd.DataFrame:
    """Turn predicted home run RATES into predicted home run COUNTS.

    The model predicts a probability per batted ball; a game's expectation is
    that probability times the balls the game produced.

    Using the game's ACTUAL batted-ball count is deliberate, and it is not a
    leak of the outcome being predicted. How many balls are put in play is a
    property of the pitching matchup, not of the air -- Phase 7 showed exit
    velocity is flat across every atmospheric dimension -- and holding it
    fixed isolates the question the environment actually bears on: given these
    balls, how many left the yard. Predicting the ball count too would add a
    second, larger source of error on top of the one being measured.
    """
    out = games.copy()
    out["predicted_home_runs_forecast"] = out["forecast_home_run_rate"] * out["batted_balls"]
    out["predicted_home_runs_neutral"] = out["neutral_home_run_rate"] * out["batted_balls"]
    return out


def errors(games: pd.DataFrame, actual: str, methods: dict[str, str]) -> pd.DataFrame:
    """Absolute error per game, per method, on the games all methods predicted."""
    usable = games.dropna(subset=[actual, *methods.values()])
    frame = pd.DataFrame(index=usable.index)
    for name, column in methods.items():
        frame[name] = (usable[column] - usable[actual]).abs()
    return frame


def compare(frame: pd.DataFrame, better: str, worse: str) -> Comparison:
    """Paired comparison of two methods' absolute errors.

    Paired on purpose. The same games are predicted by both, and game-level
    noise is enormous and common to them, so differencing within a game
    removes almost all of it. An unpaired comparison of two means would bury
    a real effect under variance that cancels.
    """
    difference = frame[worse] - frame[better]
    n = int(difference.notna().sum())
    delta = float(difference.mean())
    standard_error = float(difference.std() / np.sqrt(n)) if n else float("nan")

    return Comparison(
        better=better,
        worse=worse,
        delta=delta,
        standard_error=standard_error,
        z=delta / standard_error if standard_error else float("nan"),
        n=n,
    )


def score(games: pd.DataFrame) -> dict[str, Any]:
    """Score a backtest on both targets.

    Returns:
        Mean absolute errors per method and the paired comparisons that
        matter, for home runs and for runs.
    """
    prepared = add_home_run_predictions(games)

    home_run_errors = errors(prepared, "actual_home_runs", HOME_RUN_METHODS)
    run_errors = errors(prepared, "actual_runs", RUN_METHODS)

    def ladder(frame: pd.DataFrame) -> list[dict[str, Any]]:
        comparisons = [
            compare(frame, "park", "league"),
            compare(frame, "neutral", "park"),
            compare(frame, "forecast", "neutral"),
        ]
        return [{**asdict(c), "verdict": c.verdict()} for c in comparisons]

    return {
        "games": len(prepared),
        "home_runs": {
            "mean_absolute_error": {k: float(v) for k, v in home_run_errors.mean().items()},
            "comparisons": ladder(home_run_errors),
        },
        "runs": {
            "mean_absolute_error": {k: float(v) for k, v in run_errors.mean().items()},
            "comparisons": ladder(run_errors),
        },
        "resolution_floor": _resolution_floor(prepared),
        "power": power_analysis(prepared),
    }


def _resolution_floor(games: pd.DataFrame) -> dict[str, float]:
    """The smallest per-game effect this many games could detect.

    Reported first-class, because it is the honest frame for everything else
    in the result. A backtest that cannot resolve 0.05 runs per game should
    not report a 0.03 improvement as a finding.
    """
    n = len(games)
    return {
        "games": float(n),
        "runs_sd": float(games["actual_runs"].std()),
        "home_runs_sd": float(games["actual_home_runs"].std()),
        "detectable_runs_per_game": float(2 * games["actual_runs"].std() / np.sqrt(n))
        if n
        else float("nan"),
        "detectable_home_runs_per_game": float(2 * games["actual_home_runs"].std() / np.sqrt(n))
        if n
        else float("nan"),
    }


def power_analysis(games: pd.DataFrame) -> dict[str, float]:
    """Could this backtest have detected the effect, if the model were perfect?

    The question that decides whether a null here means anything, and it has
    to be asked BEFORE reading the forecast-over-neutral comparison.

    The environmental adjustment is real and not small in its own terms: it
    moves a game's expected home runs by about 0.36 either way. But a backtest
    scores mean absolute error, and for a signal small relative to the outcome
    spread the achievable reduction goes as the SQUARE of the signal over the
    spread. A 0.36 adjustment against a 1.70 game-to-game spread buys roughly
    0.04 home runs of mean absolute error -- while a season of games can only
    resolve about 0.09.

    So a null on `forecast over neutral` is a statement about how much data a
    season contains, not about whether the weather matters. Phase 11 measures
    the same effect at z above three, because comparing the high tail against
    the low tail is a far more powerful design than detecting a small
    reduction in average error.

    Reporting this alongside the comparison is what stops the null being read
    as "the weather does not matter", which would contradict every other
    result in the project and would be wrong.

    Returns:
        The adjustment's size, the detectable difference, and the ratio
        between what is achievable and what is resolvable.
    """
    prepared = add_home_run_predictions(games)
    adjustment = prepared["predicted_home_runs_forecast"] - prepared["predicted_home_runs_neutral"]
    spread = float(prepared["actual_home_runs"].std())
    n = len(prepared)

    adjustment_sd = float(adjustment.std())
    achievable = adjustment_sd**2 / (2 * spread) if spread else float("nan")
    detectable = 2 * spread / np.sqrt(n) if n else float("nan")

    return {
        "adjustment_mean_absolute": float(adjustment.abs().mean()),
        "adjustment_sd": adjustment_sd,
        "outcome_sd": spread,
        "achievable_mae_gain": achievable,
        "detectable_mae_gain": detectable,
        "power_ratio": achievable / detectable if detectable else float("nan"),
    }
