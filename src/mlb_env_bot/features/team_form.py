"""A club's record before a game, regressed toward .500.

A team's form is read from games on EARLIER DATES only. Timestamping by date
rather than first pitch keeps a suspended game, which is finished a day or
more after it started, from informing a game played before it ended.

Records are regressed toward .500 by adding ``REGRESSION_GAMES`` games of a
.500 team. The constant is stated rather than fitted: it is the size of the
regression that makes a team's record to date its best predictor of its rest-
of-season record, a long-standing result for MLB standings. .500 is not an
estimate; it is the league mean by construction.
"""

from datetime import datetime

import numpy as np
import pandas as pd

from mlb_env_bot.features.registry import feature
from mlb_env_bot.features.rolling import _before

REGRESSION_GAMES = 70.0


def _decided(games: pd.DataFrame) -> pd.DataFrame:
    """Games with a final score. A scheduled game is neither a win nor a loss."""
    return games[games["runs_for"].notna() & games["runs_against"].notna()]


@feature(
    key="team_win_pct_prior",
    entity="team",
    sources=("silver.games",),
    description="Win percentage on earlier dates, regressed toward .500.",
    required_columns=("runs_for", "runs_against"),
)
def team_win_pct_prior(games: pd.DataFrame, *, as_of: datetime) -> float:
    """One club's games, one row each, timestamped by date."""
    prior = _decided(_before(games, as_of))
    wins = float((prior["runs_for"] > prior["runs_against"]).sum()) if len(prior) else 0.0
    return (wins + 0.5 * REGRESSION_GAMES) / (len(prior) + REGRESSION_GAMES)


@feature(
    key="team_run_diff_prior",
    entity="team",
    sources=("silver.games",),
    description="Run differential per game on earlier dates, regressed toward zero.",
    required_columns=("runs_for", "runs_against"),
)
def team_run_diff_prior(games: pd.DataFrame, *, as_of: datetime) -> float:
    """Run differential per game, with the same regression as the record."""
    prior = _decided(_before(games, as_of))
    margin = float((prior["runs_for"] - prior["runs_against"]).sum()) if len(prior) else 0.0
    return margin / (len(prior) + REGRESSION_GAMES)


def team_games(games: pd.DataFrame) -> pd.DataFrame:
    """Two rows per game, one per club, timestamped at midnight UTC of its date."""
    base = games[
        [
            "game_pk",
            "season",
            "official_date",
            "home_team_id",
            "away_team_id",
            "home_runs_scored",
            "away_runs_scored",
        ]
    ]
    home = base.rename(
        columns={
            "home_team_id": "team_id",
            "home_runs_scored": "runs_for",
            "away_runs_scored": "runs_against",
        }
    ).drop(columns="away_team_id")
    away = base.rename(
        columns={
            "away_team_id": "team_id",
            "away_runs_scored": "runs_for",
            "home_runs_scored": "runs_against",
        }
    ).drop(columns="home_team_id")
    out = pd.concat([home, away], ignore_index=True)
    out["ts"] = pd.to_datetime(out["official_date"]).dt.tz_localize("UTC")
    return out


def team_form_table(games: pd.DataFrame) -> pd.DataFrame:
    """Both features for every club in every game, computed at once.

    Equal to calling the registered definitions with ``as_of`` at midnight of
    the game's date, within a season. Checked against them in the tests.
    """
    rows = team_games(games)
    decided = rows["runs_for"].notna() & rows["runs_against"].notna()
    rows["played"] = decided.astype(float)
    rows["won"] = ((rows["runs_for"] > rows["runs_against"]) & decided).astype(float)
    rows["margin"] = (rows["runs_for"] - rows["runs_against"]).where(decided, 0.0).astype(float)
    daily = (
        rows.groupby(["season", "team_id", "ts"], as_index=False)
        .agg(games=("played", "sum"), wins=("won", "sum"), margin=("margin", "sum"))
        .sort_values(["season", "team_id", "ts"])
    )
    grouped = daily.groupby(["season", "team_id"])
    daily["prior_games"] = grouped["games"].cumsum() - daily["games"]
    daily["prior_wins"] = grouped["wins"].cumsum() - daily["wins"]
    daily["prior_margin"] = grouped["margin"].cumsum() - daily["margin"]
    out = rows.merge(
        daily[["season", "team_id", "ts", "prior_games", "prior_wins", "prior_margin"]],
        on=["season", "team_id", "ts"],
    )
    out["team_win_pct_prior"] = (out["prior_wins"] + 0.5 * REGRESSION_GAMES) / (
        out["prior_games"] + REGRESSION_GAMES
    )
    out["team_run_diff_prior"] = out["prior_margin"] / (out["prior_games"] + REGRESSION_GAMES)
    out["team_prior_games"] = out["prior_games"].astype(np.int64)
    return out[
        ["game_pk", "team_id", "team_prior_games", "team_win_pct_prior", "team_run_diff_prior"]
    ]
