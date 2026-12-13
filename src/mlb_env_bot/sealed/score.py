"""Score the sealed predictions against what happened.

THE ONE RULE
-------------
Every record that has resolved is scored. There is no argument, no filter and
no facility for excluding one. A sealed log whose scorer can drop records is a
cherry-pick with extra steps, so the scorer reports the count it found, the
count it could resolve, and the count it could not, and the three must add up.

Late seals -- records written after first pitch, which the log marks rather
than refuses -- are reported separately and excluded from the headline,
because they are not prospective. They are not deleted.

WHAT SCORING CAN AND CANNOT SAY YET
-------------------------------------
Very little, and that is the honest state of a log that starts today. A season
of sealed games is the point; a week of them is a demonstration that the
machinery works. The scorer prints the sample size first for that reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.sealed.log import read_all, verify

log = get_logger(__name__)


@dataclass(slots=True)
class SealedScore:
    """What the sealed predictions were worth.

    Attributes:
        sealed: Records in the log.
        resolved: Records whose game has a result.
        unresolved: Records whose game has not been played or not parsed.
        late: Records sealed after first pitch, excluded from the headline.
        chain_intact: Whether the log verifies.
        win: Winner-calling accuracy against the always-home baseline.
        flags: How the pre-game carry flags separated outcomes.
        runs: Coverage of the sealed 10-90 run interval.
    """

    sealed: int
    resolved: int
    unresolved: int
    late: int
    chain_intact: bool
    win: dict[str, Any] = field(default_factory=dict)
    flags: dict[str, Any] = field(default_factory=dict)
    runs: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        """One line, leading with the sample size."""
        if self.resolved == 0:
            return (
                f"{self.sealed} sealed, none resolved yet. Nothing can be said "
                "until games are played."
            )
        return (
            f"{self.resolved} of {self.sealed} sealed predictions have resolved"
            f"{f', {self.late} sealed late and excluded' if self.late else ''}"
        )


def _outcomes(settings: Settings) -> dict[int, dict[str, Any]]:
    """Final score and home run total per game, from the parsed season."""
    from mlb_env_bot.storage import read_table

    plate = read_table("silver", "plate_appearances", settings)
    if plate.empty:
        return {}

    totals = (
        plate.groupby("game_pk", observed=True)
        .agg(home=("home_score_after", "max"), away=("away_score_after", "max"))
        .reset_index()
    )
    batted = read_table("gold", "batted_ball", settings)
    home_runs = (
        batted.groupby("game_pk", observed=True)["is_home_run"].sum() if not batted.empty else None
    )

    out: dict[int, dict[str, Any]] = {}
    for row in totals.to_dict(orient="records"):
        game_pk = int(row["game_pk"])
        home, away = int(row["home"]), int(row["away"])
        out[game_pk] = {
            "home_score": home,
            "away_score": away,
            "home_won": home > away,
            "total_runs": home + away,
            "home_runs": (int(home_runs.get(game_pk, 0)) if home_runs is not None else None),
        }
    return out


def score(settings: Settings | None = None) -> SealedScore:
    """Score every resolved sealed prediction.

    Returns:
        The scorecard. Reports the chain status alongside, because a score
        computed over a log that does not verify is worthless.
    """
    resolved_settings = settings or get_settings()
    status = verify(resolved_settings)
    records = read_all(resolved_settings)
    outcomes = _outcomes(resolved_settings)

    usable = [
        (r, outcomes[r.game_pk])
        for r in records
        if r.sealed_before_first_pitch and r.game_pk in outcomes
    ]
    late = sum(1 for r in records if not r.sealed_before_first_pitch)
    unresolved = len(records) - len(usable) - late

    out = SealedScore(
        sealed=len(records),
        resolved=len(usable),
        unresolved=unresolved,
        late=late,
        chain_intact=status.intact,
    )
    if not usable:
        return out

    out.win = _score_winners(usable)
    out.flags = _score_flags(usable)
    out.runs = _score_runs(usable)
    log.info("sealed_scored", **{"resolved": len(usable), "sealed": len(records)})
    return out


def _score_winners(usable: list[tuple[Any, dict[str, Any]]]) -> dict[str, Any]:
    """Did the sealed win probabilities call winners?

    Scored against always-picking-home, which is the baseline that needs no
    model and which the system has never beaten out of sample.
    """
    called = np.array([1 if r.prediction["home_win_probability"] >= 0.5 else 0 for r, _ in usable])
    actual = np.array([1 if o["home_won"] else 0 for _, o in usable])
    probabilities = np.array([float(r.prediction["home_win_probability"]) for r, _ in usable])

    n = len(actual)
    accuracy = float((called == actual).mean())
    home_rate = float(actual.mean())
    clipped = np.clip(probabilities, 1e-9, 1 - 1e-9)
    return {
        "games": n,
        "accuracy": round(accuracy, 4),
        "always_home": round(home_rate, 4),
        "edge_over_naive": round(accuracy - home_rate, 4),
        "standard_error": round(float(np.sqrt(accuracy * (1 - accuracy) / n)), 4),
        "brier": round(float(np.mean((probabilities - actual) ** 2)), 4),
        "log_loss": round(
            float(-np.mean(actual * np.log(clipped) + (1 - actual) * np.log(1 - clipped))),
            4,
        ),
    }


def _score_flags(usable: list[tuple[Any, dict[str, Any]]]) -> dict[str, Any]:
    """Did the pre-game carry flags separate home run totals?

    The season-long retrospective answer is +0.64 home runs per game between
    flag directions at z = 3.19. This is the same comparison on games nobody
    could have tuned against, which is the whole reason the log exists.
    """
    carries = [
        o["home_runs"]
        for r, o in usable
        if r.prediction.get("carry_flag") == "carries" and o["home_runs"] is not None
    ]
    holds = [
        o["home_runs"]
        for r, o in usable
        if r.prediction.get("carry_flag") == "holds_up" and o["home_runs"] is not None
    ]

    out: dict[str, Any] = {"carries": len(carries), "holds_up": len(holds)}
    if not carries or not holds:
        out["verdict"] = "not enough flagged games in either direction yet"
        return out

    gap = float(np.mean(carries) - np.mean(holds))
    pooled = float(
        np.sqrt(np.var(carries, ddof=1) / len(carries) + np.var(holds, ddof=1) / len(holds))
    )
    out.update(
        {
            "mean_when_carries": round(float(np.mean(carries)), 3),
            "mean_when_holds_up": round(float(np.mean(holds)), 3),
            "gap": round(gap, 3),
            "z": round(gap / pooled, 2) if pooled else None,
            "park_adjusted": False,
        }
    )
    return out


def _score_runs(usable: list[tuple[Any, dict[str, Any]]]) -> dict[str, Any]:
    """Did the sealed 10-90 run interval contain the actual total?

    Phase 12 established that nothing in this system predicts runs, so the
    interval is the only part of a run prediction worth scoring. It should
    cover about 80% of games; covering far more means it is uselessly wide.
    """
    covered, total = 0, 0
    for record, outcome in usable:
        quantiles = record.prediction.get("total_runs_quantiles") or {}
        low, high = quantiles.get("p10"), quantiles.get("p90")
        if low is None or high is None:
            continue
        total += 1
        covered += int(low <= outcome["total_runs"] <= high)

    if not total:
        return {"games": 0, "verdict": "no sealed run intervals yet"}
    return {
        "games": total,
        "nominal": 0.80,
        "observed": round(covered / total, 4),
    }
