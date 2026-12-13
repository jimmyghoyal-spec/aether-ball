"""One game, decomposed: what was expected, what the air was worth, what is left.

The reporting surface for L3. Everything here is assembled from the two
modules beside it; nothing is recomputed, and no number is produced that the
walk-forward pipeline did not already stand behind.

The decomposition it prints is deliberately in home runs rather than runs.
Home runs are the event the environment is physically identified on -- a ball
in the air for four seconds -- and converting to runs would require the
simulator's baserunning, which would add its own error to a quantity the whole
point of which is to be defensible.
"""

from dataclasses import dataclass

import pandas as pd

from mlb_env_bot.anomaly.residual import game_residuals
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

SHAP_ENVIRONMENT = ("shap_env_carry_index", "shap_env_wind_cross_l_to_r_mph")
SHAP_CONTACT = (
    "shap_launch_speed_mph",
    "shap_launch_angle_deg",
    "shap_spray_angle_pull_deg",
)


@dataclass(slots=True)
class GameExplanation:
    """Why one game's home run total was what it was.

    Attributes:
        game_pk: The game.
        official_date: Date played.
        park_id: Where.
        batted_balls: Balls in play, home runs included.
        actual: Home runs hit.
        expected: What the model expected under the air that night.
        expected_neutral: What it would have expected on an ordinary night at
            this park.
        environment: The difference between those two.
        residual: Actual minus expected. Mostly noise.
        z: The residual in units of its own standard deviation.
        carry_index: The air, as Phase 6 indexes it.
    """

    game_pk: int
    official_date: str
    park_id: str | None
    batted_balls: int
    actual: int
    expected: float
    expected_neutral: float
    environment: float
    residual: float
    z: float
    carry_index: float | None

    def narrative(self) -> str:
        """Plain sentences, with the uncertainty attached rather than implied."""
        air = (
            f"carry index {self.carry_index:.1f}"
            if self.carry_index is not None
            else "carry index unavailable"
        )
        direction = "helped" if self.environment >= 0 else "suppressed"
        lines = [
            f"{self.official_date} at {self.park_id or 'an unknown park'} "
            f"({air}): {self.actual} home runs on {self.batted_balls} batted balls.",
            f"The model expected {self.expected:.2f}. On an ordinary night at "
            f"this park the same batted balls would have been worth "
            f"{self.expected_neutral:.2f}, so the air {direction} them by "
            f"{abs(self.environment):.2f}.",
        ]

        if abs(self.z) < 1:
            lines.append(
                f"What happened was within one standard deviation of that "
                f"({self.residual:+.2f}, z {self.z:+.2f}). Nothing to explain."
            )
        elif abs(self.z) < 2.5:
            lines.append(
                f"The game finished {self.residual:+.2f} against expectation "
                f"(z {self.z:+.2f}), which a game this size produces routinely."
            )
        else:
            lines.append(
                f"The game finished {self.residual:+.2f} against expectation "
                f"(z {self.z:+.2f}), which is genuinely unusual -- though "
                "across a season the tail fills up on its own, so this is a "
                "game to look at, not a conclusion."
            )
        return " ".join(lines)


def explain_game(
    game_pk: int,
    predictions: pd.DataFrame,
    conditions: pd.DataFrame,
) -> GameExplanation:
    """Decompose one game.

    Args:
        game_pk: The game to explain.
        predictions: Out-of-sample batted-ball predictions, with the
            counterfactual column.
        conditions: Silver game conditions.

    Returns:
        The explanation.

    Raises:
        KeyError: If the game has no out-of-sample predictions, which for a
            walk-forward model means it fell in the first training window and
            was never predicted.
    """
    games = game_residuals(predictions, min_batted_balls=1)
    row = games[games["game_pk"] == game_pk]
    if row.empty:
        msg = (
            f"game {game_pk} has no out-of-sample prediction; it likely falls "
            "in the first training window, which is never predicted"
        )
        raise KeyError(msg)

    record = row.iloc[0]
    context = conditions[conditions["game_pk"] == game_pk]
    park = str(context["park_id"].iloc[0]) if not context.empty else None
    carry = (
        float(context["env_carry_index"].iloc[0])
        if not context.empty and pd.notna(context["env_carry_index"].iloc[0])
        else None
    )

    return GameExplanation(
        game_pk=int(game_pk),
        official_date=str(record["official_date"]),
        park_id=park,
        batted_balls=int(record["batted_balls"]),
        actual=int(record["actual"]),
        expected=float(record["expected"]),
        expected_neutral=float(record["expected_neutral"]),
        environment=float(record["environment"]),
        residual=float(record["residual"]),
        z=float(record["z"]),
        carry_index=carry,
    )


def feature_attribution(game_pk: int, shap: pd.DataFrame) -> dict[str, float]:
    """Mean SHAP contribution per feature for one game's batted balls.

    In log-odds, which is what the trees produce. These say which feature
    moved each prediction and by how much; they do NOT decompose the outcome,
    because the outcome contains the noise that dominates a single game.

    Use the counterfactual in :class:`GameExplanation` for "what the air was
    worth in home runs". Use this for "which features the model leaned on".
    """
    block = shap[shap["game_pk"] == game_pk]
    if block.empty:
        return {}

    columns = [c for c in block.columns if c.startswith("shap_")]
    means = block[columns].mean()
    grouped = {
        "contact": float(means[[c for c in SHAP_CONTACT if c in means]].sum()),
        "environment": float(means[[c for c in SHAP_ENVIRONMENT if c in means]].sum()),
        "park": float(means.get("shap_park_id", 0.0)),
        "base": float(means.get("shap_base", 0.0)),
    }
    grouped.update({str(c).removeprefix("shap_"): float(v) for c, v in means.items()})
    return grouped
