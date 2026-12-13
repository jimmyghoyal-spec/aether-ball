"""Verify checks that first met seasons other than 2026.

Each was right about 2026 and wrong about something earlier, in the check
rather than the data. Each test pins the case the check must tolerate beside
the failure it exists to catch.
"""

import numpy as np
import pandas as pd

from mlb_env_bot.parse import verify


def _pitches(n: int, offset: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    speed = rng.uniform(80, 100, n).round(1)
    return pd.DataFrame(
        {
            "game_pk": 1,
            "at_bat_index": np.arange(n),
            "pitch_number": 1,
            "start_speed_mph": speed + offset,
            "sc_release_speed": speed,
        }
    )


def test_a_constant_speed_offset_is_two_definitions_not_a_bad_join() -> None:
    """2015-16: the feed sits 0.6 mph under Savant on every pitch."""
    assert verify._check_cross_source_speed(_pitches(20_000, offset=-0.6)).passed


def test_a_numbering_slip_still_fails_the_speed_check() -> None:
    """A slip shifts speeds by whole mph on a fraction of a percent of pitches."""
    pitches = _pitches(20_000)
    slipped = pitches.index[:40]
    pitches.loc[slipped, "start_speed_mph"] = pitches.loc[slipped, "sc_release_speed"] - 8.0
    assert not verify._check_cross_source_speed(pitches).passed


def test_a_thrown_intentional_ball_is_a_known_pair() -> None:
    pitches = pd.DataFrame(
        {
            "game_pk": [1, 1],
            "at_bat_index": [0, 0],
            "pitch_number": [1, 2],
            "call_code": ["I", "B"],
            "sc_description": ["intent_ball", "ball"],
        }
    )
    assert verify._check_cross_source_calls(pitches).passed


def test_a_day_flag_on_an_evening_game_is_not_a_solar_failure() -> None:
    """2020: a 'day' game at 7 pm in Phoenix, after sunset, is the flag's error."""
    games = pd.DataFrame(
        {
            "game_pk": [1, 2],
            "day_night": ["day", "day"],
            "first_pitch_utc": ["2020-08-01T19:10:00Z", "2020-09-26T02:00:00Z"],
            "timezone": ["America/New_York", "America/Phoenix"],
        }
    )
    pas = pd.DataFrame(
        {
            "game_pk": [1] * 150 + [2] * 70,
            "sun_is_daylight": [True] * 150 + [False] * 70,
        }
    )
    check = verify._check_daylight_agrees_with_schedule(pas, games)
    assert check.passed
    assert "1 games flagged day began later" in check.detail


def test_a_day_game_in_the_dark_still_fails() -> None:
    games = pd.DataFrame(
        {
            "game_pk": [1],
            "day_night": ["day"],
            "first_pitch_utc": ["2020-08-01T17:10:00Z"],
            "timezone": ["America/New_York"],
        }
    )
    pas = pd.DataFrame({"game_pk": [1] * 150, "sun_is_daylight": [True] * 100 + [False] * 50})
    assert not verify._check_daylight_agrees_with_schedule(pas, games).passed


def _league(levels: dict[int, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"season": season, "condition_key": "temp_f", "exit_velocity_mph": ev}
            for season, values in levels.items()
            for ev in values
        ]
    )


def test_exit_velocity_level_changing_between_seasons_is_not_weather() -> None:
    """Season means run 87.7 to 89.1 mph; within a season the bins stay flat."""
    league = _league({2017: [87.5, 87.8, 88.0], 2019: [88.9, 89.1, 89.3]})
    assert verify._check_exit_velocity_is_environment_blind(league).passed


def test_exit_velocity_moving_with_temperature_in_one_season_fails() -> None:
    league = _league({2026: [86.5, 88.0, 89.0]})
    assert not verify._check_exit_velocity_is_environment_blind(league).passed


def test_changing_clubs_between_seasons_is_not_an_identity_error() -> None:
    games = pd.DataFrame(
        {
            "batter_id": [7, 7, 8, 8],
            "game_pk": [1, 2, 1, 2],
            "season": [2024, 2025, 2024, 2025],
            "team_abbr": ["NYY", "BOS", "SEA", "SEA"],
        }
    )
    assert verify._check_player_team_is_stable(games).passed


def test_most_batters_on_two_clubs_in_one_season_fails() -> None:
    games = pd.DataFrame(
        {
            "batter_id": [7, 7, 8, 8],
            "game_pk": [1, 2, 1, 2],
            "season": [2025, 2025, 2025, 2025],
            "team_abbr": ["NYY", "BOS", "SEA", "OAK"],
        }
    )
    assert not verify._check_player_team_is_stable(games).passed


def test_the_team_check_refuses_without_a_season() -> None:
    games = pd.DataFrame({"batter_id": [7], "game_pk": [1], "team_abbr": ["NYY"]})
    assert not verify._check_player_team_is_stable(games).passed
