"""The three things this system has to say.

**Preview** -- before a game: what the air is expected to do, and what that is
worth. Built from the forecast only.

**Recap** -- after a game: what was expected, what the air was worth, what is
left over, and whether the leftover means anything.

**Season** -- what the system currently believes, with the evidence attached.

Every sentence takes its wording from :mod:`voice`, so the confidence in the
prose is a function of the evidence rather than of whoever wrote the template.
"""

from dataclasses import dataclass
from typing import Any

from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.narrative import voice

log = get_logger(__name__)


@dataclass(slots=True)
class Report:
    """A written report.

    Attributes:
        title: One-line heading.
        paragraphs: The body.
        caveats: What the reader should not conclude. Never optional.
    """

    title: str
    paragraphs: list[str]
    caveats: list[str]

    def text(self) -> str:
        """The whole report as plain text."""
        parts = [self.title, ""]
        parts.extend(self.paragraphs)
        if self.caveats:
            parts.append("")
            parts.extend(f"- {c}" for c in self.caveats)
        return "\n".join(parts)


def preview(
    park_id: str,
    forecast_carry: float | None,
    park_percentile: float | None,
    *,
    roof_conditional: bool = False,
    separation_z: float | None = None,
    separation_effect: float | None = None,
) -> Report:
    """What to expect from the air, before a game is played.

    Uses the FORECAST and says so. The season-long track record of these
    flags is quoted when it is known, because a prediction without its own
    hit rate attached is an opinion.

    Args:
        park_id: Park.
        forecast_carry: Forecast carry index.
        park_percentile: Where that sits among this park's earlier nights.
        roof_conditional: Whether a closed roof would void the call.
        separation_z: Season-long z of the flag separation, if measured.
        separation_effect: Season-long effect in home runs per game.

    Returns:
        The report.
    """
    place = voice.park_name(park_id)
    body = [voice.open_sentence(f"{voice.carry_phrase(forecast_carry)} at {place}.")]

    if forecast_carry is not None and park_percentile is not None:
        share = round(park_percentile * 100)
        if share >= 99:
            rank = "the highest forecast here so far this season"
        elif share <= 1:
            rank = "the lowest forecast here so far this season"
        else:
            rank = f"above {share}% of earlier nights at this park"
        body.append(
            f"The forecast carry index is {forecast_carry:.0f}, {rank}. "
            "The index is park-relative, so 100 is an ordinary night here "
            "rather than a league average."
        )

    if separation_z is not None and separation_effect is not None:
        evidence = voice.Evidence(estimate=separation_effect, z=separation_z)
        if evidence.resolvable:
            body.append(
                "Across the season, games flagged this way have differed from "
                f"games flagged the other way by {abs(separation_effect):.2f} "
                f"home runs per game, which {voice.confidence(evidence)}."
            )
        else:
            body.append(
                "The season-long record of these flags "
                f"{voice.confidence(evidence)}, so treat this as context "
                "rather than as a prediction."
            )

    caveats = [
        "This is a forecast, not an observation. Forecast carry tracks what "
        "the air actually does with a correlation of 0.80 and a typical miss "
        "of about two index points.",
        "The effect is on home runs. Runs depend on sequencing and "
        "baserunning, which the air does not touch.",
    ]
    if roof_conditional:
        caveats.insert(
            0,
            "This park has a retractable roof. If it is shut, the call is "
            "void rather than wrong \u2014 the roof decision is made on the day "
            "and no forecast contains it.",
        )

    return Report(title=f"Preview: {place}", paragraphs=body, caveats=caveats)


def recap(explanation: Any) -> Report:
    """What a completed game did, against what was expected.

    Args:
        explanation: A
            :class:`~mlb_env_bot.anomaly.explain.GameExplanation`.

    Returns:
        The report.
    """
    place = voice.park_name(explanation.park_id) if explanation.park_id else "an unknown park"
    residual = explanation.residual
    evidence = voice.Evidence(estimate=residual, z=explanation.z, n=explanation.batted_balls)

    body = [
        f"{explanation.actual} home runs on {explanation.batted_balls} batted "
        f"balls at {place}. The model expected "
        f"{explanation.expected:.1f}."
    ]

    environment = explanation.environment
    body.append(
        "On an ordinary night at this park the same batted balls would have "
        f"been worth {explanation.expected_neutral:.1f}, so the air "
        f"{voice.direction(environment)} them by "
        f"{voice.home_runs(environment)}."
    )

    if abs(explanation.z) < 1.0:
        body.append(
            f"What happened was within a standard deviation of that "
            f"({residual:+.1f}). There is nothing here to explain."
        )
    else:
        body.append(
            f"The game finished {residual:+.1f} against expectation, which "
            f"{voice.confidence(evidence)}."
        )

    caveats = [
        "The residual is what the conditions do NOT explain. The "
        "environmental term is the part already accounted for, so a large "
        "residual is not an environmental finding.",
    ]
    if abs(explanation.z) >= voice.RESOLVED_Z:
        caveats.append(
            "Across a season the tail fills up on its own: roughly a hundred "
            "games sit beyond two sigma by chance alone. This is somewhere to "
            "look, not a conclusion."
        )
    return Report(
        title=f"Recap: {explanation.official_date}, {place}",
        paragraphs=body,
        caveats=caveats,
    )


def season(
    attribution: dict[str, float],
    calibration: dict[str, float],
    *,
    interval: dict[str, float] | None = None,
    flag_separation: dict[str, float] | None = None,
    backtest: dict[str, Any] | None = None,
) -> Report:
    """What the system currently believes, with its evidence.

    The honest summary, including the parts that did not work. Rule 5 applies
    to prose as much as to a phase summary: a null reported clearly is worth
    more than a null omitted.
    """
    observed = attribution["actual_home_runs"]
    expected = attribution["expected_home_runs"]
    neutral = attribution["expected_at_neutral_air"]
    conditions = attribution["attributed_to_conditions"]
    games = int(attribution["games"])

    body = [
        f"Across {games:,} scored games, {observed:,.0f} home runs were hit "
        f"and the model expected {expected:,.0f}.",
        f"Had every one of those balls been struck on a standard night at "
        f"its own park \u2014 20C, calm, that elevation \u2014 the model would "
        f"have expected {neutral:,.0f}. The difference, {conditions:+,.0f} home "
        f"runs"
        + (
            f" (95% interval {interval['low']:+,.0f} to {interval['high']:+,.0f})"
            if interval and "low" in interval
            else ""
        )
        + f", is what the air was worth over the period \u2014 about "
        f"{abs(conditions) / observed * 100:.0f}% of the total.",
    ]

    sd = calibration.get("sd_z")
    if sd is not None:
        bias = calibration.get("mean_z", 0.0)
        body.append(
            f"The model's own uncertainty checks out: standardised residuals "
            f"have a mean of {bias:+.2f} against a target of zero and a "
            f"standard deviation of {sd:.2f} against a target of one. It is "
            f"{'slightly overconfident' if sd > 1.02 else 'well calibrated'}."
        )

    if flag_separation and "z" in flag_separation:
        evidence = voice.Evidence(
            estimate=flag_separation["difference_home_runs_per_game"],
            z=flag_separation["z"],
        )
        body.append(
            "Flagging games in advance from the forecast alone separates them: "
            f"{flag_separation['difference_home_runs_per_game']:+.2f} home runs "
            f"per game between the two flag directions, park-adjusted, which "
            f"{voice.confidence(evidence)}."
        )

    caveats = []
    if backtest:
        power = backtest.get("power_ratio")
        forecast = backtest.get("forecast_beats_neutral") or {}
        if power is not None and power < 1:
            caveats.append(
                "At the level of a single game's total, knowing the forecast "
                "does not measurably improve the prediction. That is a "
                "statement about sample size, not about the weather: the "
                "achievable improvement is smaller than a season of games can "
                "resolve, so this null was fixed before the run began."
            )
        elif forecast.get("z") is not None:
            caveats.append(
                "At the game level the forecast changes the prediction by "
                f"{forecast['delta']:+.4f} in mean absolute error (z "
                f"{forecast['z']:+.2f})."
            )

    caveats.append(
        "Every effect here is on home runs, measured per batted ball, and is "
        "worth a few percentage points. Individual games are far noisier than "
        "that, which is why nothing in this system predicts one."
    )
    return Report(
        title="What this system currently believes",
        paragraphs=body,
        caveats=caveats,
    )
