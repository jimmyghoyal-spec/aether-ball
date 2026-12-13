"""Competitive context: home and away, series position, the decisive game.

All derived from the schedule rather than fetched, so the tests are mostly
about the derivations being right at the edges -- a series split by a travel
day, a home-and-home, the first game of a set.
"""

import pandas as pd
import pytest

from mlb_env_bot.features.context import build_context, build_series


def _games(rows: list[dict[str, object]]) -> pd.DataFrame:
    """A games frame with the columns the context build needs."""
    frame = pd.DataFrame(rows)
    frame["game_pk"] = range(len(frame))
    for column, default in (("home_runs_scored", 4), ("away_runs_scored", 3)):
        if column not in frame.columns:
            frame[column] = default
    return frame


def test_consecutive_games_form_one_series() -> None:
    """Same clubs, same park, consecutive days."""
    games = _games(
        [
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": f"2026-05-0{d}",
            }
            for d in (1, 2, 3)
        ]
    )
    series = build_series(games)

    assert len(set(series["series_id"])) == 1
    assert list(series["series_game_number"]) == [1, 2, 3]
    assert list(series["is_series_finale"]) == [False, False, True]


def test_a_travel_day_does_not_split_a_series() -> None:
    """Clubs occasionally play a set either side of a rainout."""
    games = _games(
        [
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": d,
            }
            for d in ("2026-05-01", "2026-05-02", "2026-05-04")
        ]
    )
    assert len(set(build_series(games)["series_id"])) == 1


def test_a_long_gap_starts_a_new_series() -> None:
    """Three days apart is a separate visit, not one long set."""
    games = _games(
        [
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": d,
            }
            for d in ("2026-05-01", "2026-05-02", "2026-05-20")
        ]
    )
    assert build_series(games)["series_id"].nunique() == 2


def test_a_home_and_home_is_two_series() -> None:
    """The same two clubs at different parks are playing different sets.

    Keying on the club pair alone would merge them.
    """
    games = _games(
        [
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": "2026-05-01",
            },
            {
                "home_team_abbr": "BOS",
                "away_team_abbr": "NYY",
                "park_id": "fenway",
                "official_date": "2026-05-02",
            },
        ]
    )
    assert build_series(games)["series_id"].nunique() == 2


def test_series_position_excludes_the_current_result() -> None:
    """Otherwise "leading the series" describes the outcome, not the situation.

    Both clubs enter game one as the opener; the winner leads going into game
    two; and with the set level at 1-1, game three is the decider.
    """
    games = _games(
        [
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": "2026-05-01",
                "home_runs_scored": 5,
                "away_runs_scored": 2,
            },
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": "2026-05-02",
                "home_runs_scored": 1,
                "away_runs_scored": 6,
            },
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": "2026-05-03",
                "home_runs_scored": 3,
                "away_runs_scored": 2,
            },
        ]
    )
    context, _ = build_context(games)
    yankees = context[context["team_abbr"] == "NYY"].sort_values("series_game_number")

    assert list(yankees["series_position"]) == ["opener", "leading", "level"]
    assert list(yankees["is_decider"]) == [False, False, True]


def test_the_decider_needs_the_clubs_level() -> None:
    """A finale someone has already won is not a decisive game."""
    games = _games(
        [
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": f"2026-05-0{d}",
                "home_runs_scored": 5,
                "away_runs_scored": 1,
            }
            for d in (1, 2, 3)
        ]
    )
    context, _ = build_context(games)
    assert not context["is_decider"].any()


def test_both_clubs_get_a_row_with_the_right_side() -> None:
    """Home and away are opposite views of the same game."""
    games = _games(
        [
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": "2026-05-01",
            }
        ]
    )
    context, _ = build_context(games)

    sides = context.set_index("team_abbr")["home_away"].to_dict()
    assert sides == {"NYY": "home", "BOS": "away"}
    opponents = context.set_index("team_abbr")["opponent_abbr"].to_dict()
    assert opponents == {"NYY": "BOS", "BOS": "NYY"}


def test_an_empty_schedule_is_handled() -> None:
    """A build against nothing must not raise."""
    context, report = build_context(pd.DataFrame())
    assert context.empty
    assert report.games == 0


def test_a_game_with_no_score_is_not_scored_as_a_loss() -> None:
    """A postponed or unrecorded game must not count against a club."""
    games = _games(
        [
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": "2026-05-01",
                "home_runs_scored": None,
                "away_runs_scored": None,
            },
            {
                "home_team_abbr": "NYY",
                "away_team_abbr": "BOS",
                "park_id": "yankee",
                "official_date": "2026-05-02",
            },
        ]
    )
    context, _ = build_context(games)
    second = context[(context["team_abbr"] == "NYY") & (context["series_game_number"] == 2)]
    assert float(second["series_wins_before"].iloc[0]) == pytest.approx(0.0)
