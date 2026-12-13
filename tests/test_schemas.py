"""Schema behaviour: nulls are first-class, guesses have nowhere to live."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from mlb_env_bot.schemas import GameContext, Stadium, WeatherObservation


def test_stadium_allows_every_datum_to_be_null() -> None:
    """A park with nothing verified is a valid record.

    This is CLAUDE.md rule 1 made structural. If unverified fields were
    required, the only way to create the record would be to invent values.
    """
    park = Stadium(
        park_id="unknown_park",
        name="Unverified Park",
        todo_verify=("center_field_bearing_deg", "elevation_m", "latitude_deg"),
    )
    assert park.center_field_bearing_deg is None
    assert not park.is_verified("center_field_bearing_deg")


def test_stadium_marks_verified_fields() -> None:
    """A sourced value not in todo_verify reads as verified."""
    park = Stadium(park_id="p", name="P", elevation_m=1580.0, todo_verify=("surface",))
    assert park.is_verified("elevation_m")
    assert not park.is_verified("surface")


def test_stadium_rejects_out_of_range_bearing() -> None:
    """Bearings live in [0, 360)."""
    with pytest.raises(ValidationError):
        Stadium(park_id="p", name="P", center_field_bearing_deg=400.0)


def test_stadium_rejects_unknown_fields() -> None:
    """A typo'd column name fails loudly rather than being silently dropped."""
    with pytest.raises(ValidationError):
        Stadium(park_id="p", name="P", elevaton_m=100.0)


def test_weather_distinguishes_forecast_from_observation() -> None:
    """Backtests need forecast rows; grading on observations is fiction."""
    obs = WeatherObservation(
        park_id="p",
        observed_at_utc=datetime(2026, 7, 4, 23, 5, tzinfo=UTC),
        is_forecast=False,
        temp_f=84.0,
    )
    fc = WeatherObservation(
        park_id="p",
        observed_at_utc=datetime(2026, 7, 4, 23, 5, tzinfo=UTC),
        is_forecast=True,
        forecast_issued_at_utc=datetime(2026, 7, 4, 12, 0, tzinfo=UTC),
        temp_f=82.0,
    )
    assert not obs.is_forecast
    assert fc.is_forecast
    assert fc.forecast_issued_at_utc is not None


def test_weather_keeps_the_unparsed_string() -> None:
    """Unparseable weather strings are kept verbatim, never defaulted."""
    obs = WeatherObservation(
        park_id="p",
        observed_at_utc=datetime(2026, 7, 4, 23, 5, tzinfo=UTC),
        is_forecast=False,
        raw_weather_string="8 mph, L To R",
    )
    assert obs.raw_weather_string == "8 mph, L To R"
    assert obs.wind_speed_mph is None


def test_game_context_roof_state_may_be_null() -> None:
    """An unreported roof is null, never assumed open."""
    ctx = GameContext(
        game_pk=1,
        park_id="p",
        season=2026,
        game_date_local="2026-07-04",
        home_team_id=147,
        away_team_id=111,
        abs_regime="abs_challenge",
        todo_verify=("roof_state",),
    )
    assert ctx.roof_state is None


def test_records_are_immutable() -> None:
    """Records are frozen, so a downstream layer cannot quietly patch a datum."""
    park = Stadium(park_id="p", name="P")
    with pytest.raises(ValidationError):
        park.name = "Q"
