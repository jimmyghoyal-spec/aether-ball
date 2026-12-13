"""Solar geometry at the event grain (Phase 5).

The NOAA position algorithm itself is tested in test_physics.py. This suite
covers the boundary: feeding it park coordinates and event timestamps, and
turning the result into the columns and bins the catalog defines.
"""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from mlb_env_bot.parse.solar import (
    BATTERS_EYE_HALF_WIDTH_DEG,
    LOW_SUN_CEILING_DEG,
    MAX_SHADOW_RATIO,
    TWILIGHT_CEILING_DEG,
    attach_solar,
    daylight_state,
    park_geometry,
    shadow_length_ratio,
    sun_sector,
)
from mlb_env_bot.reference.stadiums import stadium_index


def test_daylight_state_bins() -> None:
    """Four buckets, matching the catalog's sun_altitude_deg dimension."""
    assert daylight_state(-5.0) == "night"
    assert daylight_state(0.0) == "night"
    assert daylight_state(TWILIGHT_CEILING_DEG - 0.1) == "twilight"
    assert daylight_state(LOW_SUN_CEILING_DEG - 0.1) == "low"
    assert daylight_state(LOW_SUN_CEILING_DEG + 0.1) == "high"
    assert daylight_state(None) is None


def test_sun_sector_bins() -> None:
    """Zero means the sun is straight down the batter's line of sight."""
    assert sun_sector(0.0) == "batters_eye"
    assert sun_sector(BATTERS_EYE_HALF_WIDTH_DEG) == "batters_eye"
    assert sun_sector(-BATTERS_EYE_HALF_WIDTH_DEG) == "batters_eye"
    assert sun_sector(90.0) == "first_base_side"
    assert sun_sector(-90.0) == "third_base_side"
    assert sun_sector(180.0) == "behind_batter"
    assert sun_sector(-180.0) == "behind_batter"
    assert sun_sector(None) is None


def test_shadow_ratio_is_pure_trigonometry() -> None:
    """At 45 degrees a structure casts a shadow as long as it is tall."""
    assert shadow_length_ratio(45.0) == pytest.approx(1.0, abs=1e-9)
    ratio_10 = shadow_length_ratio(10.0)
    assert ratio_10 is not None
    assert ratio_10 == pytest.approx(5.671, abs=0.01)


def test_shadow_ratio_is_null_below_the_horizon() -> None:
    """Everything is in shadow then, so the ratio means nothing."""
    assert shadow_length_ratio(0.0) is None
    assert shadow_length_ratio(-5.0) is None
    assert shadow_length_ratio(None) is None


def test_shadow_ratio_is_capped() -> None:
    """It runs to infinity at the horizon, which would poison any mean."""
    ratio = shadow_length_ratio(0.0001)
    assert ratio is not None
    assert ratio == MAX_SHADOW_RATIO


def test_shadow_state_is_not_computed() -> None:
    """Turning the ratio into a state needs rim height, which is not sourced.

    CLAUDE.md rule 1: the ratio is stored, because it is the factor a rim
    height would be multiplied by. The state is not invented from it.
    """
    from mlb_env_bot.parse import solar

    assert not hasattr(solar, "shadow_state")
    stadium = stadium_index()["fenway_park"]
    assert not hasattr(stadium, "rim_height_ft")


@pytest.fixture
def events() -> pd.DataFrame:
    """Three hours of a Coors Field evening, one event an hour."""
    start = datetime(2026, 8, 12, 23, 42, tzinfo=UTC)
    return pd.DataFrame(
        {
            "game_pk": [1, 1, 1, 1],
            "park_id": ["coors_field"] * 4,
            "start_time_utc": [(start + timedelta(hours=h)).isoformat() for h in range(4)],
        }
    )


def test_the_sun_moves_within_a_game(events: pd.DataFrame) -> None:
    """The entire reason this is computed per event rather than per game.

    A game-level value, like the scheduled day/night flag, is constant within
    a game and so cannot see the sun set during one.
    """
    out, report = attach_solar(events, stadium_index(), timestamp_column="start_time_utc")
    assert report.computed == 4

    altitudes = out["sun_altitude_deg"].tolist()
    assert altitudes == sorted(altitudes, reverse=True)
    assert altitudes[0] - altitudes[-1] > 25

    assert bool(out["sun_is_daylight"].iloc[0])
    assert not bool(out["sun_is_daylight"].iloc[-1])


def test_every_column_is_added(events: pd.DataFrame) -> None:
    """The full set, under the requested prefix."""
    out, _ = attach_solar(events, stadium_index(), timestamp_column="start_time_utc")
    for column in (
        "sun_altitude_deg",
        "sun_azimuth_deg",
        "sun_relative_to_cf_deg",
        "sun_daylight_state",
        "sun_sector",
        "sun_shadow_length_ratio",
        "sun_is_daylight",
    ):
        assert column in out.columns


def test_positions_are_solved_once_per_park_minute(events: pd.DataFrame) -> None:
    """The sun moves a quarter degree a minute, so finer resolution is noise."""
    doubled = pd.concat([events, events], ignore_index=True)
    out, report = attach_solar(doubled, stadium_index(), timestamp_column="start_time_utc")
    assert len(out) == 8
    assert report.unique_positions == 4


def test_a_park_without_coordinates_gets_nulls() -> None:
    """Never the sun's position somewhere else."""
    frame = pd.DataFrame(
        {
            "game_pk": [1],
            "park_id": ["estadio_alfredo_harp_helu"],
            "start_time_utc": ["2026-08-12T23:42:00Z"],
        }
    )
    out, report = attach_solar(frame, stadium_index(), timestamp_column="start_time_utc")
    assert report.computed == 0
    assert report.missing_coordinates == 1
    assert pd.isna(out["sun_altitude_deg"].iloc[0])


def test_a_park_without_a_bearing_still_gets_an_altitude() -> None:
    """Altitude needs only coordinates; the sector needs the park's axis too.

    A park with coordinates but no bearing therefore gets a position and a
    null sector, rather than losing both.
    """
    parks = stadium_index()
    target = next(
        (
            p
            for p in parks.values()
            if p.latitude_deg is not None and p.center_field_bearing_deg is None
        ),
        None,
    )
    if target is None:
        pytest.skip("every park with coordinates also has a bearing")

    frame = pd.DataFrame(
        {
            "game_pk": [1],
            "park_id": [target.park_id],
            "start_time_utc": ["2026-08-12T19:42:00Z"],
        }
    )
    out, report = attach_solar(frame, parks, timestamp_column="start_time_utc")
    assert report.missing_bearing == 1
    assert pd.notna(out["sun_altitude_deg"].iloc[0])
    assert pd.isna(out["sun_relative_to_cf_deg"].iloc[0])


def test_a_missing_timestamp_yields_nulls() -> None:
    """Never the sun's position at some default moment."""
    frame = pd.DataFrame({"game_pk": [1], "park_id": ["coors_field"], "start_time_utc": [None]})
    out, report = attach_solar(frame, stadium_index(), timestamp_column="start_time_utc")
    assert report.missing_timestamp == 1
    assert pd.isna(out["sun_altitude_deg"].iloc[0])


def test_empty_frame_is_survivable() -> None:
    """No events in, no events out."""
    out, report = attach_solar(pd.DataFrame(), stadium_index(), timestamp_column="start_time_utc")
    assert out.empty
    assert report.events == 0


def test_park_geometry_skips_parks_without_coordinates() -> None:
    """Absent, not defaulted to the middle of nowhere."""
    geometry = park_geometry(stadium_index())
    assert "coors_field" in geometry
    assert "estadio_alfredo_harp_helu" not in geometry
    assert geometry["coors_field"].center_field_bearing_deg is not None


def test_noon_sun_is_south_of_a_northern_park() -> None:
    """A basic orientation sanity check, independent of the algorithm."""
    frame = pd.DataFrame(
        {
            "game_pk": [1],
            "park_id": ["fenway_park"],
            "start_time_utc": ["2026-06-21T16:30:00Z"],
        }
    )
    out, _ = attach_solar(frame, stadium_index(), timestamp_column="start_time_utc")
    azimuth = float(out["sun_azimuth_deg"].iloc[0])
    altitude = float(out["sun_altitude_deg"].iloc[0])
    assert 120 < azimuth < 240
    assert altitude > 50
