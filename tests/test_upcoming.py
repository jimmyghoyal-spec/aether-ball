"""Tests for predicting games that have not been played.

The parsing here sits between two things this project is strict about: an
external feed that omits fields without warning, and a physics path that must
never be handed a guessed value. So the tests concentrate on what happens when
the feed is incomplete -- a venue we do not know, a starter not yet named, a
forecast that does not reach the game.

No network. Every payload is a literal.
"""

from datetime import UTC, datetime

import pytest

from mlb_env_bot.betting.upcoming import (
    LINEUP_SIZE,
    SCHEDULE_HYDRATE,
    Matchup,
    UpcomingPrediction,
    _hour_index,
    conditions_from_forecast,
    parse_matchups,
)
from mlb_env_bot.reference.stadiums import load_stadiums


def _parks() -> dict[int, object]:
    """The real venue map, so a fixture venue id means what it says."""
    return {park.mlb_venue_id: park for park in load_stadiums() if park.mlb_venue_id is not None}


def _payload(**overrides: object) -> dict[str, object]:
    """One scheduled game, shaped like the Stats API's response."""
    game: dict[str, object] = {
        "gamePk": 800001,
        "officialDate": "2026-09-16",
        "gameDate": "2026-09-16T22:40:00Z",
        "status": {"detailedState": "Scheduled"},
        "venue": {"id": 5, "name": "Progressive Field"},
        "teams": {
            "home": {
                "team": {"abbreviation": "CLE"},
                "probablePitcher": {"id": 800048, "fullName": "Parker Messick"},
            },
            "away": {
                "team": {"abbreviation": "CWS"},
                "probablePitcher": {"id": 641743, "fullName": "Anthony Kay"},
            },
        },
    }
    game.update(overrides)
    return {"dates": [{"date": "2026-09-16", "games": [game]}]}


def test_the_schedule_is_hydrated_for_probable_pitchers() -> None:
    """Without the hydration the response names clubs and a park and no arm.

    The starter is the largest single input a handicapper has, and the
    endpoint omits it silently unless asked -- the same trap as the venues
    endpoint and the bearing.
    """
    assert "probablePitcher" in SCHEDULE_HYDRATE


def test_a_known_venue_resolves_to_a_park() -> None:
    """A venue in the stadium table carries its park id through."""
    (matchup,) = parse_matchups(_payload(), _parks())

    assert matchup.park_id == "progressive_field"
    assert matchup.label == "CWS @ CLE"
    assert matchup.starters_known
    assert matchup.home_pitcher_id == 800048


def test_an_unknown_venue_keeps_a_null_park_rather_than_a_guess() -> None:
    """A neutral site we have no record of cannot be simulated.

    It is still listed -- the game is real -- but with no park id, so nothing
    downstream can fly a ball through an elevation nobody sourced.
    """
    (matchup,) = parse_matchups(
        _payload(venue={"id": 99999, "name": "Estadio Alfredo Harp Helu"}), _parks()
    )

    assert matchup.park_id is None
    assert matchup.park_name == "Estadio Alfredo Harp Helu"


def test_an_unnamed_starter_is_null_not_substituted() -> None:
    """A probable pitcher that has not been announced stays absent."""
    payload = _payload()
    game = payload["dates"][0]["games"][0]  # type: ignore[index]
    del game["teams"]["home"]["probablePitcher"]

    (matchup,) = parse_matchups(payload, _parks())

    assert matchup.home_pitcher_id is None
    assert matchup.home_pitcher_name is None
    assert matchup.away_pitcher_id == 641743
    assert not matchup.starters_known


def test_a_missing_venue_block_does_not_raise() -> None:
    """A feed field that is absent rather than null still parses."""
    payload = _payload()
    game = payload["dates"][0]["games"][0]  # type: ignore[index]
    del game["venue"]

    (matchup,) = parse_matchups(payload, _parks())

    assert matchup.park_id is None
    assert matchup.game_pk == 800001


def test_an_empty_schedule_is_empty_not_an_error() -> None:
    """An off day returns no fixtures."""
    assert parse_matchups({"dates": []}, _parks()) == []
    assert parse_matchups({}, _parks()) == []


def test_the_nearest_forecast_hour_is_chosen() -> None:
    """First pitch at 22:40 takes the 23:00 hour, not the 22:00 one."""
    times = ["2026-09-16T21:00", "2026-09-16T22:00", "2026-09-16T23:00"]
    target = datetime(2026, 9, 16, 22, 40, tzinfo=UTC)

    assert _hour_index(times, target) == 2


def test_a_forecast_that_does_not_reach_the_game_is_refused() -> None:
    """Better no conditions than the wrong day's conditions.

    Reaching for the closest available hour would silently hand a game a
    forecast from two days earlier, and the output would look identical.
    """
    times = ["2026-09-14T18:00", "2026-09-14T19:00"]
    target = datetime(2026, 9, 16, 22, 40, tzinfo=UTC)

    assert _hour_index(times, target) is None


def test_an_unparseable_timestamp_is_skipped_not_fatal() -> None:
    """One bad stamp does not lose the rest of the forecast."""
    times = ["not-a-time", "2026-09-16T23:00"]
    target = datetime(2026, 9, 16, 22, 40, tzinfo=UTC)

    assert _hour_index(times, target) == 1


def test_no_hours_at_all_returns_none() -> None:
    """An empty forecast resolves to nothing rather than index zero."""
    assert _hour_index([], datetime(2026, 9, 16, 22, 40, tzinfo=UTC)) is None


def _prediction(probability: float, **kwargs: object) -> UpcomingPrediction:
    return UpcomingPrediction(
        matchup=Matchup(
            game_pk=800001,
            official_date="2026-09-16",
            first_pitch_utc="2026-09-16T22:40:00Z",
            status="Scheduled",
            park_id="progressive_field",
            park_name="Progressive Field",
            home_abbr="CLE",
            away_abbr="CWS",
            **kwargs,  # type: ignore[arg-type]
        ),
        home_win_probability=probability,
        monte_carlo_error=0.017,
        home_runs_mean=4.21,
        away_runs_mean=4.52,
        simulations=800,
        carry_index=95.9,
        conditions_source="live forecast",
    )


def test_the_favourite_follows_the_probability() -> None:
    """Above a half is the home club, below it the away one."""
    assert _prediction(0.62).favourite == "CLE"
    assert _prediction(0.38).favourite == "CWS"


def test_the_record_says_its_lineups_were_projected() -> None:
    """A reader must never take these for posted cards.

    The validation was run with the real lineups and still had no skill; these
    games are known less well than those were, and the flag is what says so.
    """
    payload = _prediction(0.52).as_dict()

    assert payload["projected_lineups"] is True
    assert payload["conditions_source"] == "live forecast"
    assert payload["home_win_probability"] + payload["away_win_probability"] == 1.0


def test_an_unpublished_starter_shows_in_the_record() -> None:
    """The consumer can tell a simulated arm from a named one."""
    assert _prediction(0.5, home_pitcher_id=None).as_dict()["starters_known"] is False
    assert (
        _prediction(0.5, home_pitcher_id=1, away_pitcher_id=2).as_dict()["starters_known"] is True
    )


def test_a_projected_lineup_is_nine_or_fewer() -> None:
    """The constant is the size of a batting order, not an arbitrary cap."""
    assert LINEUP_SIZE == 9


@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_win_probabilities_complement(probability: float) -> None:
    """Home and away always sum to one, including at the extremes."""
    payload = _prediction(probability).as_dict()
    assert payload["home_win_probability"] + payload["away_win_probability"] == 1.0


def _park(park_id: str) -> object:
    """One real park record, so elevation and bearing are the sourced ones."""
    return next(p for p in load_stadiums() if p.park_id == park_id)


def _hourly(**overrides: object) -> dict[str, object]:
    """A forecast response covering one evening."""
    payload: dict[str, object] = {
        "hourly": {
            "time": ["2026-09-16T22:00", "2026-09-16T23:00", "2026-09-17T00:00"],
            "temperature_2m": [72.0, 71.0, 70.0],
            "surface_pressure": [1002.0, 1002.1, 1002.2],
            "relative_humidity_2m": [55.0, 57.0, 60.0],
            "wind_speed_10m": [8.0, 8.0, 7.0],
            "wind_direction_10m": [200.0, 200.0, 200.0],
        }
    }
    hourly = payload["hourly"]
    assert isinstance(hourly, dict)
    hourly.update(overrides)
    return payload


def test_a_forecast_becomes_a_carry_index() -> None:
    """The whole physics path runs from a forecast hour to an index."""
    conditions, caveats = conditions_from_forecast(
        _park("progressive_field"), _hourly(), "2026-09-16T22:40:00Z"
    )

    assert conditions is not None
    assert conditions.carry_index is not None
    assert 85.0 < conditions.carry_index < 115.0
    assert conditions.source == "forecast"
    assert caveats == []


def test_a_retractable_roof_makes_the_prediction_conditional() -> None:
    """Nobody decides the roof until the day, so the caveat is mandatory.

    This is the Phase 11 rule: a pre-game flag at a retractable park cannot be
    unconditional, because the roof is shut by people for reasons no forecast
    contains.
    """
    _, caveats = conditions_from_forecast(_park("rogers_centre"), _hourly(), "2026-09-16T22:40:00Z")

    assert any("retractable" in c for c in caveats)


def test_a_fixed_roof_excludes_the_forecast_wind() -> None:
    """Open-Meteo answers for the sky above the building, not underneath it.

    This is the bug the closed-roof control group caught in Phase 8, and the
    forward path has to honour it too or a domed game carries an outdoor wind.
    """
    conditions, caveats = conditions_from_forecast(
        _park("tropicana_field"), _hourly(), "2026-09-16T22:40:00Z"
    )

    assert conditions is not None
    assert conditions.wind_cross_l_to_r_mph == 0.0
    assert any("fixed roof" in c for c in caveats)


def test_the_roof_vocabulary_matches_the_schema() -> None:
    """The constants are the table's own values, not a loose match.

    Testing for "dome" against a table that says `fixed_dome` silently fed
    the league's one fixed roof an outdoor wind, and nothing failed.
    """
    from typing import get_args

    from mlb_env_bot.betting.upcoming import FIXED_DOME, RETRACTABLE
    from mlb_env_bot.schemas import RoofType

    allowed = set(get_args(RoofType))
    assert FIXED_DOME in allowed
    assert RETRACTABLE in allowed


def test_a_missing_temperature_yields_no_conditions() -> None:
    """A gap in the forecast is a gap, never a default."""
    conditions, caveats = conditions_from_forecast(
        _park("progressive_field"),
        _hourly(temperature_2m=[None, None, None]),
        "2026-09-16T22:40:00Z",
    )

    assert conditions is None
    assert "missing temperature or pressure" in caveats[0]


def test_a_forecast_from_the_wrong_day_is_refused() -> None:
    """The archive-key collision this guard caught, pinned.

    Keying a live forecast by park and season alone made every date in a
    multi-day slate reuse the first one fetched, so day two silently read day
    one's hours. The output looked entirely normal.
    """
    conditions, caveats = conditions_from_forecast(
        _park("progressive_field"), _hourly(), "2026-09-18T22:40:00Z"
    )

    assert conditions is None
    assert "within 90 minutes" in caveats[0]
