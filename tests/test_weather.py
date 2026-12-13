"""Open-Meteo ingest, parsing, and the physics computed from it (Phase 4).

Fixtures are one real August week at Coors Field and Fenway Park, chosen for
the altitude contrast: Open-Meteo reports them at 1582 m and 4 m, and the
station pressure difference between them is the whole elevation effect this
project exists to measure. No network in this suite.
"""

import gzip
import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from mlb_env_bot.config import Settings
from mlb_env_bot.ingest.open_meteo import (
    HOURLY_VARIABLES,
    OpenMeteoIngest,
    clamp_end_date,
)
from mlb_env_bot.parse import conditions
from mlb_env_bot.parse.conditions import (
    GAME_WINDOW_HOURS,
    _air_density,
    _circular_mean_deg,
    _resolve_wind,
    build_game_conditions,
)
from mlb_env_bot.parse.open_meteo import VARIABLE_COLUMNS, build_weather_bronze, parse_response
from mlb_env_bot.reference.stadiums import stadium_index

FIXTURES = Path(__file__).parent / "fixtures"


def _load(park: str, kind: str) -> dict[str, Any]:
    """Read one archived fixture."""
    return json.loads(gzip.decompress((FIXTURES / f"openmeteo_{park}_{kind}.json.gz").read_bytes()))


@pytest.fixture
def coors() -> dict[str, Any]:
    """A real week of Coors Field observations."""
    return _load("coors_field", "archive")


@pytest.fixture
def coors_forecast() -> dict[str, Any]:
    """The same week, as it was forecast."""
    return _load("coors_field", "forecast")


@pytest.fixture
def fenway() -> dict[str, Any]:
    """The same week at sea level."""
    return _load("fenway_park", "archive")


def test_station_and_sea_level_pressure_are_different_fields(coors: dict[str, Any]) -> None:
    """The single easiest way to erase the elevation effect.

    At Coors the two differ by about 160 hPa. Using the sea-level figure where
    station pressure belongs overstates air density by roughly 19%, and the
    result still looks like a perfectly reasonable number.
    """
    frame = parse_response(coors, "coors_field", is_forecast=False)
    station = frame["station_pressure_hpa"].mean()
    sea_level = frame["sea_level_pressure_hpa"].mean()
    assert sea_level - station > 130
    assert 820 < station < 870


def test_both_pressures_are_requested() -> None:
    """Both are fetched so the mistake is visible rather than possible."""
    assert "surface_pressure" in HOURLY_VARIABLES
    assert "pressure_msl" in HOURLY_VARIABLES


def test_density_from_sea_level_pressure_would_be_wrong(coors: dict[str, Any]) -> None:
    """Quantifies the trap, so nobody is tempted to use the handier field."""
    frame = parse_response(coors, "coors_field", is_forecast=False)
    row = frame.iloc[12]

    right, _ = _air_density(
        row["temp_f"], row["station_pressure_hpa"], row["relative_humidity_pct"]
    )
    wrong, _ = _air_density(
        row["temp_f"], row["sea_level_pressure_hpa"], row["relative_humidity_pct"]
    )
    assert right is not None
    assert wrong is not None
    assert wrong > right * 1.15


def test_coors_air_is_thinner_than_fenway(coors: dict[str, Any], fenway: dict[str, Any]) -> None:
    """The effect the whole project is built to measure, end to end."""

    def mean_density(payload: dict[str, Any], park: str) -> float:
        frame = parse_response(payload, park, is_forecast=False)
        values = [
            _air_density(r["temp_f"], r["station_pressure_hpa"], r["relative_humidity_pct"])[0]
            for r in frame.to_dict("records")
        ]
        present = [v for v in values if v is not None]
        return sum(present) / len(present)

    thin = mean_density(coors, "coors_field")
    dense = mean_density(fenway, "fenway_park")
    assert thin < dense
    assert (dense - thin) / dense > 0.12


def test_density_is_null_when_an_input_is_missing() -> None:
    """A missing input propagates. It is never defaulted to standard air."""
    assert _air_density(None, 1013.0, 50.0) == (None, "missing_input")
    assert _air_density(70.0, None, 50.0) == (None, "missing_input")
    assert _air_density(70.0, 1013.0, None) == (None, "missing_input")


def test_density_failure_is_reported_not_swallowed() -> None:
    """An unphysical input names itself rather than returning a plausible number."""
    density, reason = _air_density(70.0, 1013.0, 400.0)
    assert density is None
    assert reason is not None
    assert "fraction" in reason


def test_wind_needs_a_bearing() -> None:
    """Without the park's orientation the wind is an unsigned speed.

    Null, not zero: a zero would claim the wind had no out-or-in component,
    which is a measurement rather than an absence.
    """
    assert _resolve_wind(10.0, 180.0, None) == (None, None)


def test_wind_blowing_from_behind_home_plate_blows_out() -> None:
    """A wind out of the south at a park facing north blows to centre field."""
    out_to_cf, cross = _resolve_wind(10.0, 180.0, 0.0)
    assert out_to_cf is not None
    assert cross is not None
    assert out_to_cf == pytest.approx(10.0, abs=1e-6)
    assert cross == pytest.approx(0.0, abs=1e-6)


def test_wind_from_centre_field_blows_in() -> None:
    """The same wind at a park facing the other way blows the other way."""
    out_to_cf, _ = _resolve_wind(10.0, 0.0, 0.0)
    assert out_to_cf is not None
    assert out_to_cf == pytest.approx(-10.0, abs=1e-6)


def test_same_wind_opposite_effect_at_two_parks() -> None:
    """One weather reading, opposite consequences, purely from orientation.

    This is the signal that does not exist in any park-agnostic dataset.
    """
    parks = stadium_index()
    coors_bearing = parks["coors_field"].center_field_bearing_deg
    truist_bearing = parks["truist_park"].center_field_bearing_deg
    assert coors_bearing is not None
    assert truist_bearing is not None

    at_coors, _ = _resolve_wind(12.0, 0.0, coors_bearing)
    at_truist, _ = _resolve_wind(12.0, 0.0, truist_bearing)
    assert at_coors is not None
    assert at_truist is not None
    assert at_coors < 0 < at_truist


def test_bearings_average_as_vectors_not_numbers() -> None:
    """The arithmetic mean of 350 and 10 degrees is 180, pointing backwards."""
    mean = _circular_mean_deg(pd.Series([350.0, 10.0]))
    assert mean is not None
    assert mean == pytest.approx(0.0, abs=1e-6) or mean == pytest.approx(360.0, abs=1e-6)


def test_bearing_mean_handles_ordinary_cases() -> None:
    """Away from the wrap it matches the obvious answer."""
    mean = _circular_mean_deg(pd.Series([80.0, 100.0]))
    assert mean is not None
    assert mean == pytest.approx(90.0, abs=1e-6)


def test_opposing_bearings_have_no_mean() -> None:
    """Two exactly opposite bearings cancel, and that is reported as unknown."""
    assert _circular_mean_deg(pd.Series([0.0, 180.0])) is None
    assert _circular_mean_deg(pd.Series([], dtype=float)) is None


def test_every_variable_becomes_a_named_column(coors: dict[str, Any]) -> None:
    """Units live in the column name, per the project convention."""
    frame = parse_response(coors, "coors_field", is_forecast=False)
    for column in VARIABLE_COLUMNS.values():
        assert column in frame.columns
    assert "temp_f" in frame.columns
    assert "station_pressure_hpa" in frame.columns


def test_forecast_flag_is_carried(coors: dict[str, Any], coors_forecast: dict[str, Any]) -> None:
    """Observation and forecast must stay distinguishable on every row.

    A backtest that grades a pre-game prediction against the observation
    scores the model on information it did not have (CLAUDE.md).
    """
    observed = parse_response(coors, "coors_field", is_forecast=False)
    forecast = parse_response(coors_forecast, "coors_field", is_forecast=True)
    assert not observed["is_forecast"].any()
    assert forecast["is_forecast"].all()


def test_forecast_and_observation_actually_differ(
    coors: dict[str, Any], coors_forecast: dict[str, Any]
) -> None:
    """If they were identical the distinction would be decorative."""
    observed = parse_response(coors, "coors_field", is_forecast=False)
    forecast = parse_response(coors_forecast, "coors_field", is_forecast=True)
    gap = observed["temp_f"].to_numpy() - forecast["temp_f"].to_numpy()
    assert abs(gap).mean() > 0.1


def test_elevation_disagreement_is_flagged(coors: dict[str, Any]) -> None:
    """Open-Meteo echoes the elevation of the grid cell it used.

    That is an independent check on the stadium table, and a large gap means
    the coordinates point somewhere other than the park.
    """
    _frame, report = build_weather_bronze([("coors_field", coors, False)], {"coors_field": 1581.9})
    assert not report.elevation_gaps

    _frame, bad = build_weather_bronze([("coors_field", coors, False)], {"coors_field": 10.0})
    assert bad.elevation_gaps
    assert bad.elevation_gaps[0][0] == "coors_field"


def test_empty_response_is_survivable() -> None:
    """A park-season with no hours yields no rows, not an exception."""
    assert parse_response({"hourly": {}}, "x", is_forecast=False).empty
    frame, report = build_weather_bronze([])
    assert frame.empty
    assert report.rows == 0


def test_conditions_attach_at_first_pitch(coors: dict[str, Any]) -> None:
    """The hour containing first pitch is the one a pre-game view would have."""
    weather = parse_response(coors, "coors_field", is_forecast=False)
    games = pd.DataFrame(
        [
            {
                "game_pk": 1,
                "park_id": "coors_field",
                "season": 2026,
                "official_date": "2026-08-12",
                "first_pitch_utc": "2026-08-12T23:42:00.000Z",
            }
        ]
    )
    frame, report = build_game_conditions(games, weather, stadium_index())
    assert report.with_weather == 1
    row = frame.iloc[0]
    assert row["weather_hour_utc"].startswith("2026-08-12T23:00")
    assert row["minutes_past_the_hour"] == 42
    assert row["obs_air_density_kg_m3"] is not None
    assert 0.9 < row["obs_air_density_kg_m3"] < 1.05


def test_window_covers_the_game(coors: dict[str, Any]) -> None:
    """A game runs about three hours and the conditions move over it."""
    weather = parse_response(coors, "coors_field", is_forecast=False)
    games = pd.DataFrame(
        [
            {
                "game_pk": 1,
                "park_id": "coors_field",
                "season": 2026,
                "official_date": "2026-08-12",
                "first_pitch_utc": "2026-08-12T20:10:00.000Z",
            }
        ]
    )
    frame, _ = build_game_conditions(games, weather, stadium_index())
    row = frame.iloc[0]
    assert row["obs_window_hours"] == GAME_WINDOW_HOURS + 1
    assert row["obs_window_temp_f"] is not None


def test_missing_first_pitch_yields_null_weather(coors: dict[str, Any]) -> None:
    """Never the nearest hour to midnight."""
    weather = parse_response(coors, "coors_field", is_forecast=False)
    games = pd.DataFrame(
        [
            {
                "game_pk": 1,
                "park_id": "coors_field",
                "season": 2026,
                "official_date": "2026-08-12",
                "first_pitch_utc": None,
            }
        ]
    )
    frame, report = build_game_conditions(games, weather, stadium_index())
    assert report.missing_first_pitch == 1
    assert "obs_temp_f" not in frame.columns or pd.isna(frame.iloc[0].get("obs_temp_f"))


def test_park_with_no_weather_is_counted(coors: dict[str, Any]) -> None:
    """A game at a park nobody fetched carries nulls and is reported."""
    weather = parse_response(coors, "coors_field", is_forecast=False)
    games = pd.DataFrame(
        [
            {
                "game_pk": 1,
                "park_id": "field_of_dreams",
                "season": 2026,
                "official_date": "2026-08-12",
                "first_pitch_utc": "2026-08-12T23:42:00.000Z",
            }
        ]
    )
    _frame, report = build_game_conditions(games, weather, stadium_index())
    assert report.no_weather_row == 1


def _ingest(tmp_settings: Settings, handler) -> OpenMeteoIngest:
    """An ingest whose transport is a local handler, never the network."""
    http = httpx.Client(transport=httpx.MockTransport(handler))
    ingest = OpenMeteoIngest(tmp_settings, client=http)
    ingest.limiter.requests_per_second = 1000.0
    ingest.budget.requests_per_second = 1e6
    return ingest


def test_end_date_is_clamped_to_what_the_archive_holds() -> None:
    """Asking past the archive returns a 400 for the WHOLE request.

    A season's scheduled end runs past the reanalysis, and without clamping
    the months that were available are lost along with the days that were not.
    """
    assert clamp_end_date("2026-11-15", date(2026, 9, 14)) == "2026-09-14"
    assert clamp_end_date("2026-08-01", date(2026, 9, 14)) == "2026-08-01"
    assert clamp_end_date("not-a-date", date(2026, 9, 14)) == "not-a-date"


def test_a_park_season_is_archived_then_reused(
    tmp_settings: Settings, coors: dict[str, Any]
) -> None:
    """Historical weather is immutable, so a second read costs no request."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=coors)

    ingest = _ingest(tmp_settings, handler)
    first = ingest.fetch_park_season(
        "coors_field", 39.75, -104.99, 2026, "archive", "2026-08-10", "2026-08-16"
    )
    assert first.fetched
    assert first.hours == 168
    assert calls["n"] == 1

    second = ingest.fetch_park_season(
        "coors_field", 39.75, -104.99, 2026, "archive", "2026-08-10", "2026-08-16"
    )
    assert second.cached
    assert calls["n"] == 1
    ingest.close()


def test_a_park_without_coordinates_is_skipped_not_guessed(
    tmp_settings: Settings, coors: dict[str, Any]
) -> None:
    """CLAUDE.md rule 1: never fetch against a location nobody sourced.

    Those games then carry null weather rather than the weather of somewhere
    else, which is the honest outcome.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=coors)

    ingest = _ingest(tmp_settings, handler)
    summary = ingest.backfill(
        [("coors_field", 39.75, -104.99), ("mystery_park", None, None)],
        2026,
        "2026-08-10",
        "2026-08-16",
        kinds=("archive",),
    )
    assert summary.skipped_no_coordinates == 1
    assert summary.fetched == 1
    assert "skipped for want of coordinates" in summary.describe()
    ingest.close()


def test_a_client_error_is_not_retried(tmp_settings: Settings) -> None:
    """Open-Meteo answers a bad range with a 400 and a readable reason.

    Retrying it four times burns the rate limit before failing with the same
    message.
    """
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": True, "reason": "out of range"})

    ingest = _ingest(tmp_settings, handler)
    with pytest.raises(httpx.HTTPStatusError):
        ingest.fetch_park_season(
            "coors_field", 39.75, -104.99, 2026, "archive", "2026-08-10", "2026-08-16"
        )
    assert calls["n"] == 1
    ingest.close()


def test_both_endpoints_are_archived_separately(
    tmp_settings: Settings, coors: dict[str, Any]
) -> None:
    """Observation and forecast must not overwrite one another."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=coors)

    ingest = _ingest(tmp_settings, handler)
    ingest.backfill([("coors_field", 39.75, -104.99)], 2026, "2026-08-10", "2026-08-16")
    assert ingest.archive.exists("archive", "coors_field-2026", "2026")
    assert ingest.archive.exists("forecast", "coors_field-2026", "2026")
    ingest.close()


def _conditions_frame() -> pd.DataFrame:
    """Two games on the same hot, windy day, one of them under a roof."""
    return pd.DataFrame(
        {
            "game_pk": [1, 2],
            "park_id": ["open", "domed"],
            "roof_state": ["open_air", "retractable_closed"],
            "obs_temp_f": [88.0, 88.0],
            "obs_relative_humidity_pct": [40.0, 40.0],
            "obs_station_pressure_hpa": [1005.0, 1005.0],
            "obs_wind_speed_mph": [14.0, 14.0],
            "obs_wind_out_to_center_mph": [11.0, 11.0],
            "obs_wind_cross_l_to_r_mph": [-6.0, -6.0],
            "obs_air_density_kg_m3": [1.150, 1.150],
            "mlb_temp_f": [87.0, 72.0],
            "mlb_wind_speed_mph": [13.0, 0.0],
        }
    )


def test_closed_roof_excludes_the_wind() -> None:
    """A roof that is shut is a windbreak, and the features must say so.

    This is the control group. Before the correction, closed-roof games
    carried the outdoor wind and the xHR model could learn a wind effect from
    games where the roof had excluded the wind entirely.
    """
    out = conditions.apply_playing_environment(_conditions_frame())
    closed = out[out["roof_state"] == "retractable_closed"].iloc[0]

    assert closed["env_wind_out_to_center_mph"] == 0.0
    assert closed["env_wind_cross_l_to_r_mph"] == 0.0
    assert closed["env_wind_speed_mph"] == 0.0


def test_closed_roof_uses_the_reported_indoor_temperature() -> None:
    """Indoors is climate controlled, and MLB publishes what it was."""
    out = conditions.apply_playing_environment(_conditions_frame())
    closed = out[out["roof_state"] == "retractable_closed"].iloc[0]

    assert closed["env_temp_f"] == 72.0
    assert closed["obs_temp_f"] == 88.0


def test_indoor_air_is_denser_than_the_hot_air_outside() -> None:
    """Cooling the air from 88F to 72F must raise its density.

    The whole reason the correction matters: an uncorrected closed-roof game
    is handed thin summer air it never played in.
    """
    out = conditions.apply_playing_environment(_conditions_frame())
    closed = out[out["roof_state"] == "retractable_closed"].iloc[0]

    assert closed["env_air_density_kg_m3"] > closed["obs_air_density_kg_m3"]


def test_open_air_games_are_left_alone() -> None:
    """The correction must touch nothing it was not built for."""
    out = conditions.apply_playing_environment(_conditions_frame())
    open_air = out[out["roof_state"] == "open_air"].iloc[0]

    for column in (
        "temp_f",
        "wind_out_to_center_mph",
        "wind_cross_l_to_r_mph",
        "air_density_kg_m3",
    ):
        assert open_air[f"env_{column}"] == open_air[f"obs_{column}"]
    assert open_air["env_source"] == "outdoor_observed"


def test_observations_survive_the_correction() -> None:
    """``obs_`` is the outdoor record and stays exactly as measured.

    The project keeps sources separate rather than merging them. ``env_`` is a
    third view, and the outdoor reading has to remain auditable beside it.
    """
    frame = _conditions_frame()
    out = conditions.apply_playing_environment(frame)

    for column in [c for c in frame.columns if c.startswith("obs_")]:
        pd.testing.assert_series_equal(out[column], frame[column], check_names=False)


def test_substituted_indoor_humidity_is_flagged() -> None:
    """No indoor humidity is published, so the substitution is declared.

    Rule 1's spirit: the value used is visible, not quietly plausible.
    """
    out = conditions.apply_playing_environment(_conditions_frame())
    flag = out.set_index("roof_state")["env_indoor_humidity_assumed"]
    assert bool(flag["retractable_closed"])
    assert not bool(flag["open_air"])


def test_environment_applies_to_an_empty_frame() -> None:
    """An empty build must not raise."""
    assert conditions.apply_playing_environment(pd.DataFrame()).empty


def test_a_request_is_weighed_the_way_open_meteo_counts_it() -> None:
    """Ten variables over two weeks is one call; a season is about nineteen."""
    from mlb_env_bot.ingest.open_meteo import request_weight

    assert request_weight("2026-04-01", "2026-04-14", variables=10) == 1.0
    assert request_weight("2026-04-01", "2026-04-07", variables=4) == 1.0
    assert 17.0 < request_weight("2026-03-01", "2026-11-15") < 20.0


def test_a_rate_limited_request_waits_out_the_minute() -> None:
    """A 429 says try again in a minute; backing off from two seconds would not."""
    from tenacity import RetryCallState

    from mlb_env_bot.ingest.open_meteo import _backoff, _RateLimitedError, _RetryableError

    def after(exc: Exception) -> float:
        state = RetryCallState(retry_object=None, fn=None, args=(), kwargs={})  # type: ignore[arg-type]
        state.attempt_number = 1
        state.set_exception((type(exc), exc, None))
        return _backoff(state)

    assert after(_RateLimitedError("429")) >= 60.0
    assert after(_RetryableError("503")) < 10.0
