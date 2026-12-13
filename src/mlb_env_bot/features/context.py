"""Game context: the circumstances a performance happened in.

The feature store already carries the PHYSICAL conditions a game was played
in -- air, wind, light, geometry. This module adds the competitive ones, which
are what anyone actually asks about first: was this at home, was it a getaway
day, was the team facing elimination, is this the rubber game.

DERIVED, NOT FETCHED
--------------------
None of it needs a new request. A series is a run of consecutive games between
the same two clubs at the same park, which the schedule already implies, and a
club's position in that series is the record of the games before this one in
it. Deriving these keeps them consistent with the games actually archived
rather than with a separate feed that might disagree.

The one that is not derivable is a true postseason "Game 7", because this
season's archive is regular season only. What IS derivable, and is what the
question usually means, is the decisive game of a series -- the last one, with
the clubs level going into it. That is recorded as its own flag rather than
labelled "game 7", because calling a June rubber game a Game 7 would be a
small lie that compounds.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

MAX_SERIES_GAP_DAYS = 2
"""Largest gap, in days, that still counts as the same series.

Consecutive games are one day apart. A set interrupted by a single off day or
a rainout is two, and is still one series against the same club at the same
park. Three days apart is a separate visit.

A judgement call, stated rather than hidden, and the reason it is a constant
is that changing it changes what "game three of the series" means.
"""


@dataclass(slots=True)
class ContextReport:
    """What the context build produced."""

    games: int = 0
    series: int = 0
    decisive_games: int = 0

    def describe(self) -> str:
        """One-line human summary."""
        return f"{self.games:,} games in {self.series:,} series; {self.decisive_games:,} decisive"


def build_series(games: pd.DataFrame) -> pd.DataFrame:
    """Label every game with its series and position in it.

    A series is consecutive games between the same two clubs at the same park.
    Grouping on the unordered club pair means a home-and-home does not merge
    into one series, because the park changes.

    Args:
        games: Silver games, with team abbreviations and a park.

    Returns:
        ``game_pk`` plus the series columns.
    """
    needed = {
        "game_pk",
        "home_team_abbr",
        "away_team_abbr",
        "park_id",
        "official_date",
    }
    if games.empty or not needed <= set(games.columns):
        return pd.DataFrame(columns=["game_pk"])

    frame = games[sorted(needed)].dropna(subset=list(needed)).copy()
    frame["official_date"] = pd.to_datetime(frame["official_date"])
    frame["matchup"] = [
        "-".join(sorted((str(h), str(a))))
        for h, a in zip(frame["home_team_abbr"], frame["away_team_abbr"], strict=True)
    ]
    frame = frame.sort_values(["matchup", "park_id", "official_date", "game_pk"])

    gap = frame.groupby(["matchup", "park_id"], observed=True)["official_date"].diff().dt.days
    new_series = gap.isna() | (gap > MAX_SERIES_GAP_DAYS)
    frame["series_id"] = new_series.cumsum()

    grouped = frame.groupby("series_id", observed=True)
    frame["series_game_number"] = grouped.cumcount() + 1
    frame["series_length"] = grouped["game_pk"].transform("size")
    frame["is_series_opener"] = frame["series_game_number"] == 1
    frame["is_series_finale"] = frame["series_game_number"] == frame["series_length"]

    return frame[
        [
            "game_pk",
            "series_id",
            "series_game_number",
            "series_length",
            "is_series_opener",
            "is_series_finale",
        ]
    ]


def build_team_game_context(games: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """One row per club per game: where they were and how the series stood.

    Series position is the record BEFORE this game, which is the only version
    that is knowable when the game starts. Using the record including this game
    would make "leading the series" a description of the result.

    Args:
        games: Silver games.
        series: Output of :func:`build_series`.

    Returns:
        ``game_pk``, ``team_abbr`` and the context columns.
    """
    if games.empty or series.empty:
        return pd.DataFrame(columns=["game_pk", "team_abbr"])

    frame = games.merge(series, on="game_pk", how="inner")
    frame["official_date"] = pd.to_datetime(frame["official_date"])
    frame = frame.sort_values(["series_id", "series_game_number", "game_pk"])

    home_runs = pd.to_numeric(frame["home_runs_scored"], errors="coerce")
    away_runs = pd.to_numeric(frame["away_runs_scored"], errors="coerce")
    decided = home_runs.notna() & away_runs.notna()
    frame["home_won"] = np.where(decided, home_runs > away_runs, np.nan)

    rows: list[pd.DataFrame] = []
    for side, team_column, opponent_column in (
        ("home", "home_team_abbr", "away_team_abbr"),
        ("away", "away_team_abbr", "home_team_abbr"),
    ):
        block = pd.DataFrame(
            {
                "game_pk": frame["game_pk"],
                "team_abbr": frame[team_column],
                "opponent_abbr": frame[opponent_column],
                "home_away": side,
                "series_id": frame["series_id"],
                "series_game_number": frame["series_game_number"],
                "series_length": frame["series_length"],
                "is_series_opener": frame["is_series_opener"],
                "is_series_finale": frame["is_series_finale"],
                "official_date": frame["official_date"],
                "month": frame["official_date"].dt.month,
            }
        )
        won = frame["home_won"] if side == "home" else 1.0 - frame["home_won"]
        block["won"] = won
        rows.append(block)

    per_team = pd.concat(rows, ignore_index=True).sort_values(
        ["series_id", "team_abbr", "series_game_number"]
    )

    per_team["series_wins_before"] = (
        per_team.groupby(["series_id", "team_abbr"], observed=True)["won"]
        .transform(lambda s: s.fillna(0.0).cumsum().shift(fill_value=0.0))
        .astype(float)
    )
    per_team["series_losses_before"] = (
        per_team["series_game_number"] - 1 - per_team["series_wins_before"]
    )
    per_team["series_margin_before"] = (
        per_team["series_wins_before"] - per_team["series_losses_before"]
    )
    per_team["series_position"] = np.select(
        [
            per_team["series_game_number"] == 1,
            per_team["series_margin_before"] > 0,
            per_team["series_margin_before"] < 0,
        ],
        ["opener", "leading", "trailing"],
        default="level",
    )
    per_team["is_decider"] = (
        per_team["is_series_finale"]
        & (per_team["series_margin_before"] == 0)
        & (per_team["series_game_number"] > 1)
    )

    return per_team.drop(columns=["won", "official_date"])


def build_context(games: pd.DataFrame) -> tuple[pd.DataFrame, ContextReport]:
    """Derive every competitive context column.

    Returns:
        ``(per_team_game_context, report)``.
    """
    series = build_series(games)
    context = build_team_game_context(games, series)

    report = ContextReport(
        games=int(series["game_pk"].nunique()) if not series.empty else 0,
        series=int(series["series_id"].nunique()) if not series.empty else 0,
        decisive_games=int(context["is_decider"].sum()) if not context.empty else 0,
    )
    log.info("context_built", **{"summary": report.describe()})
    return context, report
