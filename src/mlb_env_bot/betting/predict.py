"""Win probability for a game, from the simulator.

The L2 simulator already produces a distribution of runs for both sides. A win
probability is the share of simulated games the home side finished ahead, which
is a much weaker claim than it sounds: the simulator was built to measure how
conditions move a distribution, not to forecast a fixture.

WHAT IS AND IS NOT IN THE SIMULATION
------------------------------------
In: each club's batters resampled from their own contact, the starting
pitcher's repertoire, the park, the air, and the L1 component models. Under
endgame rules a starter is lifted near 84 pitches for one reliever, and a closer
takes a ninth-inning save.

Out: the real bullpen beyond that, pinch hitting, defensive substitution,
baserunner identity, injuries, rest, and who is actually starting tomorrow. Each of those moves a
game's outcome more than the weather does, and the last one alone is usually
the largest single input a handicapper has.

A probability from this is therefore an estimate of a distribution's shape, not
a forecast of a result. The slate therefore takes its win probability from
the walk-forward win model in `models/win.py`, which was scored against real
closing lines, and uses the simulator for run totals and carry.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.sim.engine import GameConditions, Lineup, simulate_game
from mlb_env_bot.sim.run import condition_board, lineup_from_ids

SIMULATIONS = 2000
"""Games simulated per prediction.

The standard error on a win probability from N simulations is about
sqrt(p(1-p)/N), so 2,000 gives roughly one percentage point. That is the
simulation's own noise and it is NOT the uncertainty that matters, which is the
model's out-of-sample error. It is set here only so the Monte Carlo error is
small enough to be ignored beside the model error.
"""


@dataclass(slots=True)
class GamePrediction:
    """A simulated game.

    Attributes:
        game_pk: The game, where it is a real one.
        home_win_probability: Share of simulations the home side won.
        monte_carlo_error: Standard error from the simulation count alone.
            Small, and not the number to size a bet on.
        home_runs_mean: Mean simulated runs, home side.
        away_runs_mean: Mean simulated runs, away side.
        simulations: How many games were run.
    """

    game_pk: int | None
    home_win_probability: float
    monte_carlo_error: float
    home_runs_mean: float
    away_runs_mean: float
    simulations: int
    total_runs_quantiles: dict[str, float] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"home {self.home_win_probability:.3f} "
            f"({self.home_runs_mean:.2f} to {self.away_runs_mean:.2f} runs, "
            f"{self.simulations:,} simulations)"
        )


def simulate_matchup(
    home: Lineup,
    away: Lineup,
    conditions: GameConditions,
    tables: Any,
    predictors: Any,
    *,
    simulations: int = SIMULATIONS,
    seed: int = 17,
    game_pk: int | None = None,
    endgame_rules: bool = True,
) -> GamePrediction:
    """Run the matchup and count how often the home side finished ahead.

    When ``endgame_rules=True``, official MLB rules apply (9th inning walk-offs,
    home skips 9th if leading, extra innings Manfred runner, no ties).
    """
    board = condition_board(conditions, tables, predictors)
    rng = np.random.default_rng(seed)

    home_wins = 0
    home_runs: list[int] = []
    away_runs: list[int] = []
    for _ in range(simulations):
        result = simulate_game(home, away, board, tables, rng, endgame_rules=endgame_rules)
        home_runs.append(result.home_runs_scored)
        away_runs.append(result.away_runs_scored)
        if result.home_runs_scored > result.away_runs_scored:
            home_wins += 1

    probability = home_wins / simulations
    return GamePrediction(
        game_pk=game_pk,
        home_win_probability=probability,
        monte_carlo_error=float(np.sqrt(max(probability * (1 - probability), 1e-9) / simulations)),
        home_runs_mean=float(np.mean(home_runs)),
        away_runs_mean=float(np.mean(away_runs)),
        simulations=simulations,
        total_runs_quantiles={
            name: float(np.quantile(np.asarray(home_runs) + np.asarray(away_runs), q))
            for name, q in (("p10", 0.10), ("p50", 0.50), ("p90", 0.90))
        },
    )


LINEUP_PLATE_COLUMNS = ("game_pk", "at_bat_index", "is_top_inning", "batter_id", "pitcher_id")
"""What :func:`lineups_for_game` reads from silver plate appearances."""

LINEUP_BATTED_COLUMNS = (
    "official_date",
    "batter_id",
    "bat_side",
    "batter_k_rate_prior",
    "batter_bb_rate_prior",
)
"""What :func:`lineups_for_game` reads from the gold batted-ball table."""


def lineups_for_game(
    game_pk: int, as_of: str, plate: pd.DataFrame, batted: pd.DataFrame
) -> tuple[Lineup, Lineup] | None:
    """The batters and pitchers who appeared, by side, rated only on games before ``as_of``.

    Who appeared is read from the game itself, which a pre-game prediction would
    not know; the backtest uses it so that the air is measured apart from lineup
    guessing. What each batter is rated on is not read from the game: handedness
    and the strikeout and walk priors come from his batted balls strictly before
    ``as_of``. Taking them from the whole table handed a June game the prior a
    batter carried into his last game of the season.

    The frames are passed in rather than read here, because a backtest asks for
    thousands of games and the store holds every season.

    Args:
        game_pk: The game.
        as_of: Cutoff, ISO date. Priors come from strictly earlier games.
        plate: Plate appearances, at least :data:`LINEUP_PLATE_COLUMNS`.
        batted: Batted balls, at least :data:`LINEUP_BATTED_COLUMNS`.

    Returns:
        ``(home, away)``, or None when either side shows fewer than five batters.
    """
    from mlb_env_bot.features.build import batting_sides

    game = plate[plate["game_pk"] == game_pk]
    if game.empty:
        return None
    if "at_bat_index" in game.columns:
        game = game.sort_values("at_bat_index", kind="stable")

    sides = batting_sides(game)
    batters = sides[sides["role"] == "batter"]
    home_ids = [int(x) for x in batters[batters["side"] == "home"]["player_id"].unique()][:9]
    away_ids = [int(x) for x in batters[batters["side"] == "away"]["player_id"].unique()][:9]
    if len(home_ids) < 5 or len(away_ids) < 5:
        return None

    pitchers = sides[sides["role"] == "pitcher"]
    home_pitchers = pitchers[pitchers["side"] == "home"]["player_id"].tolist()
    away_pitchers = pitchers[pitchers["side"] == "away"]["player_id"].tolist()

    hp_starter = int(home_pitchers[0]) if len(home_pitchers) else 0
    hp_bullpen = int(home_pitchers[1]) if len(home_pitchers) > 1 else hp_starter
    hp_closer = int(home_pitchers[-1]) if len(home_pitchers) > 2 else hp_bullpen

    ap_starter = int(away_pitchers[0]) if len(away_pitchers) else 0
    ap_bullpen = int(away_pitchers[1]) if len(away_pitchers) > 1 else ap_starter
    ap_closer = int(away_pitchers[-1]) if len(away_pitchers) > 2 else ap_bullpen

    earlier = prior_batted_balls(batted, home_ids + away_ids, as_of)
    return (
        lineup_from_ids(
            home_ids,
            hp_starter,
            earlier,
            bullpen_pitcher_id=hp_bullpen,
            closer_pitcher_id=hp_closer,
        ),
        lineup_from_ids(
            away_ids,
            ap_starter,
            earlier,
            bullpen_pitcher_id=ap_bullpen,
            closer_pitcher_id=ap_closer,
        ),
    )


def prior_batted_balls(batted: pd.DataFrame, batter_ids: list[int], as_of: str) -> pd.DataFrame:
    """These batters' batted balls from before ``as_of``, oldest first.

    Ordered so that the last row for each batter carries his latest prior,
    which is the row :func:`~mlb_env_bot.sim.run.lineup_from_ids` reads.
    """
    mine = batted[batted["batter_id"].isin(batter_ids)]
    when = pd.to_datetime(mine["official_date"])
    keep = when < pd.Timestamp(as_of)
    return (
        mine[keep]
        .assign(_when=when[keep])
        .sort_values("_when", kind="stable")
        .drop(columns="_when")
    )
