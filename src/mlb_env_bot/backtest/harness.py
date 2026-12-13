"""Roll the whole system forward through a season and score what it said.

THE RULES, WHICH ARE STRICTER THAN THE MODEL-LEVEL ONES
-------------------------------------------------------
1. **Only the past.** At date T every model, every resampling pool and every
   baseline is built from games strictly before T. Not the same season, not
   "excluding this game" -- strictly before.

2. **The forecast, never the observation.** A pre-game prediction gets the
   weather that was forecast. CLAUDE.md is explicit about this and it matters:
   forecast carry correlates 0.804 with what the air actually did, so a
   backtest fed observations would flatter itself with information nobody had.

3. **A realistic refit cadence.** Refitting every day is not what anyone
   operates, and it would make the backtest cheaper to believe than it should
   be. Models are refit on a fixed cadence and the most recent fit is used for
   every date until the next one, which is both honest and what a real system
   does.

WHAT IT PREDICTS, AND WHY HOME RUNS COME FIRST
-----------------------------------------------
Home runs are the primary target. They are the event the environment is
physically identified on -- a ball in the air for four seconds -- and the
expectation can be computed analytically from the L1 model without adding the
simulator's baserunning error on top.

Runs are secondary and are simulated. They are what anyone actually cares
about and also what the weather has least purchase on, because a run depends
on sequencing, baserunning and the bullpen, none of which the air touches.
Expect the environmental signal to be much weaker there, and expect the
backtest to say so.

THE COMPARISON IS THE POINT
---------------------------
Four predictions per game, each adding one thing:

    league      the league's runs per game so far this season
    park        that park's own runs per game so far
    neutral     the models, with the air set to that park's seasonal normal
    forecast    the models, with the forecast air

`forecast` minus `neutral` is the value of knowing tomorrow's weather. It is
the number this phase exists to produce, and it is expected to be small.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.betting.predict import (
    LINEUP_BATTED_COLUMNS,
    LINEUP_PLATE_COLUMNS,
    lineups_for_game,
)
from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.sim.engine import GameConditions
from mlb_env_bot.sim.run import (
    build_tables,
    condition_board,
    league_average_lineup,
    simulate,
)
from mlb_env_bot.storage import read_table

log = get_logger(__name__)

REFIT_DAYS = 14
"""How often the models are refit.

Fortnightly. Daily refitting is not what anyone runs and would quietly let the
backtest use fresher information than an operator would have; monthly starts
to lag the roster. Fourteen days is a stated operational choice, not a tuned
one -- it was never varied to improve a result.
"""

POOL_SAMPLE = 30_000
"""Batted balls used to score a condition board.

A FIXED sample, drawn once and reused for every game and every condition. That
matters more than the size: because the same balls are scored under forecast
and neutral air, the difference between the two is exact, and only the
absolute level carries sampling error -- about 2% on a mean home run
probability near 0.045.

The alternative, resampling per game, would put sampling noise directly into
the quantity being measured.
"""

MIN_HISTORY_GAMES = 200
"""Games needed before the backtest will predict anything at all.

Below this the baselines are noise and the models are fitted on a fraction of
a season. Starting earlier would produce a long stretch of bad predictions
that say more about the warm-up than about the system.
"""


@dataclass(slots=True)
class BacktestResult:
    """Per-game predictions and what actually happened.

    Attributes:
        games: One row per predicted game.
        refits: How many times the models were rebuilt.
        skipped: Games that could not be predicted, and why.
    """

    games: pd.DataFrame
    refits: int
    skipped: dict[str, int] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line human summary."""
        skipped = sum(self.skipped.values())
        return (
            f"{len(self.games):,} games predicted across {self.refits} refits; {skipped:,} skipped"
        )


def _baselines(history: pd.DataFrame, park_id: str) -> tuple[float, float, float, float]:
    """League and park means from games already played.

    Returns:
        ``(league_runs, park_runs, league_home_runs, park_home_runs)``.
    """
    park = history[history["park_id"] == park_id]
    park_runs = float(park["runs"].mean()) if len(park) >= 10 else float("nan")
    park_home_runs = float(park["home_runs"].mean()) if len(park) >= 10 else float("nan")
    return (
        float(history["runs"].mean()),
        park_runs,
        float(history["home_runs"].mean()),
        park_home_runs,
    )


def run_backtest(
    *,
    start: str = "2026-06-01",
    end: str = "2026-09-13",
    refit_days: int = REFIT_DAYS,
    sims: int = 300,
    pool_sample: int = POOL_SAMPLE,
    settings: Settings | None = None,
) -> BacktestResult:
    """Walk the season forward, predicting each day from its own past.

    Args:
        start: First date predicted.
        end: Last date predicted.
        refit_days: Days between model refits.
        sims: Monte Carlo games per prediction, for the runs target.
        pool_sample: Batted balls used to score a condition board.
        settings: Settings override.

    Returns:
        The result.

    Raises:
        ValueError: If the feature store is missing.
    """
    resolved = settings or get_settings()
    conditions = read_table("silver", "game_conditions", resolved)
    batted = read_table(
        "gold",
        "batted_ball",
        resolved,
        columns=tuple(dict.fromkeys(("game_pk", "is_home_run", *LINEUP_BATTED_COLUMNS))),
    )
    plate = read_table(
        "silver",
        "plate_appearances",
        resolved,
        columns=tuple(
            dict.fromkeys(("home_score_after", "away_score_after", *LINEUP_PLATE_COLUMNS))
        ),
    )
    if conditions.empty or batted.empty:
        msg = "feature store is empty; run `envbot features build`"
        raise ValueError(msg)

    outcomes = _game_outcomes(batted, plate, conditions)
    schedule = outcomes[
        (outcomes["official_date"] >= pd.Timestamp(start))
        & (outcomes["official_date"] <= pd.Timestamp(end))
    ].sort_values("official_date")

    lineup = league_average_lineup()
    rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    refits = 0
    tables = predictors = None
    pool_index: np.ndarray | None = None
    fitted_through: pd.Timestamp | None = None

    for raw_date, block in schedule.groupby("official_date", observed=True):
        date = pd.Timestamp(str(raw_date))
        history = outcomes[outcomes["official_date"] < date]
        if len(history) < MIN_HISTORY_GAMES:
            skipped["thin_history"] = skipped.get("thin_history", 0) + len(block)
            continue

        stale = fitted_through is None or (date - fitted_through).days >= refit_days
        if stale:
            tables, predictors, _ = build_tables(date.date().isoformat(), settings=resolved)
            fitted_through = date
            refits += 1
            pool = tables.batted_balls.frame
            rng = np.random.default_rng(17)
            pool_index = (
                rng.choice(len(pool), size=pool_sample, replace=False)
                if len(pool) > pool_sample
                else np.arange(len(pool))
            )

        if tables is None or predictors is None or pool_index is None:
            skipped["not_fitted"] = skipped.get("not_fitted", 0) + len(block)
            continue

        for game in block.to_dict("records"):
            park = str(game["park_id"])
            league_runs, park_runs, league_hr, park_hr = _baselines(history, park)

            forecast_carry = game.get("fc_carry_index")
            if forecast_carry is None or pd.isna(forecast_carry):
                skipped["no_forecast"] = skipped.get("no_forecast", 0) + 1
                continue

            g_lineups = lineups_for_game(
                int(game["game_pk"]), date.date().isoformat(), plate, batted
            )
            if g_lineups is not None:
                h_lineup, a_lineup = g_lineups
            else:
                h_lineup = a_lineup = lineup

            predicted = _predict_game(
                park=park,
                carry=float(forecast_carry),
                crosswind=float(game.get("fc_wind_cross_l_to_r_mph") or 0.0),
                tables=tables,
                predictors=predictors,
                home_lineup=h_lineup,
                away_lineup=a_lineup,
                pool_index=pool_index,
                sims=sims,
            )

            rows.append(
                {
                    "game_pk": game["game_pk"],
                    "official_date": date.date().isoformat(),
                    "park_id": park,
                    "forecast_carry_index": float(forecast_carry),
                    "realised_carry_index": game.get("env_carry_index"),
                    "actual_runs": game["runs"],
                    "actual_home_runs": game["home_runs"],
                    "batted_balls": game["batted_balls"],
                    "league_runs": league_runs,
                    "park_runs": park_runs,
                    "league_home_runs": league_hr,
                    "park_home_runs": park_hr,
                    **predicted,
                }
            )

        log.info("backtest_day", date=date.date().isoformat(), games=len(block))

    result = BacktestResult(games=pd.DataFrame(rows), refits=refits, skipped=skipped)
    log.info("backtest_complete", **{"summary": result.describe()})
    return result


def _game_outcomes(
    batted: pd.DataFrame, plate: pd.DataFrame, conditions: pd.DataFrame
) -> pd.DataFrame:
    """One row per game: what happened, and the conditions it happened in."""
    per_game = (
        batted.groupby("game_pk", observed=True)
        .agg(home_runs=("is_home_run", "sum"), batted_balls=("is_home_run", "size"))
        .reset_index()
    )
    runs = (
        plate.groupby("game_pk", observed=True)
        .agg(home=("home_score_after", "max"), away=("away_score_after", "max"))
        .reset_index()
    )
    runs["runs"] = runs["home"] + runs["away"]

    columns = [
        c
        for c in (
            "game_pk",
            "park_id",
            "official_date",
            "roof_state",
            "fc_carry_index",
            "fc_wind_cross_l_to_r_mph",
            "env_carry_index",
        )
        if c in conditions.columns
    ]
    merged = (
        per_game.merge(runs[["game_pk", "runs"]], on="game_pk", how="inner")
        .merge(conditions[columns], on="game_pk", how="inner")
        .dropna(subset=["park_id", "official_date"])
    )
    merged["official_date"] = pd.to_datetime(merged["official_date"])
    return merged.sort_values("official_date").reset_index(drop=True)


def _predict_game(
    park: str,
    carry: float,
    crosswind: float,
    tables: Any,
    predictors: Any,
    pool_index: np.ndarray,
    sims: int,
    lineup: Any = None,
    home_lineup: Any = None,
    away_lineup: Any = None,
) -> dict[str, float]:
    """Predict one game under forecast air and under neutral air.

    Home runs are analytic: the mean home run probability over a fixed sample
    of batted balls, times the balls a game produces. The simulator is not
    needed for this and would only add its own baserunning noise to a quantity
    the environment acts on directly.

    Runs are simulated, because a run depends on sequencing that no closed
    form captures.

    Both conditions are scored on the SAME balls and the SAME seed, so the
    difference between them is the air and nothing else.
    """
    h_lineup = home_lineup or lineup
    a_lineup = away_lineup or lineup
    if h_lineup is None:
        h_lineup = league_average_lineup()
    if a_lineup is None:
        a_lineup = league_average_lineup()

    forecast = condition_board(
        GameConditions(park, carry, crosswind, source="forecast"),
        tables,
        predictors,
    )
    neutral = condition_board(
        GameConditions(park, 100.0, 0.0, source="forecast"), tables, predictors
    )

    forecast_p = float(forecast.home_run_p[pool_index].mean())
    neutral_p = float(neutral.home_run_p[pool_index].mean())

    forecast_runs = simulate(forecast, tables, h_lineup, a_lineup, games=sims, seed=17).summary()
    neutral_runs = simulate(neutral, tables, h_lineup, a_lineup, games=sims, seed=17).summary()

    return {
        "forecast_home_run_rate": forecast_p,
        "neutral_home_run_rate": neutral_p,
        "forecast_runs": forecast_runs["runs_mean"],
        "neutral_runs": neutral_runs["runs_mean"],
        "forecast_simulated_home_runs": forecast_runs["home_runs_mean"],
        "neutral_simulated_home_runs": neutral_runs["home_runs_mean"],
    }
