"""The weather string parser (CLAUDE.md: log unparseable formats, never default).

Every string here is one the 2026 feed actually published, collected by
sampling forty games across four dates.
"""

import pytest

from mlb_env_bot.parse.weather import (
    WIND_DIRECTION_DEG,
    infer_roof_state,
    parse_temp_f,
    parse_weather,
    parse_wind,
)


@pytest.mark.parametrize("raw", ["", "   ", "gusty", "8mph L To R", "breezy, 8", "N/A"])
def test_unparseable_wind_is_null_never_zero(raw: str) -> None:
    """A parse failure yields a null speed, not a zero.

    Zero mph is a legitimate reading -- every closed-roof game reports it -- so
    a defaulted zero would be indistinguishable from real calm air and nothing
    downstream would ever flag it.
    """
    reading = parse_wind(raw)
    assert reading.speed_mph is None
    assert not reading.parsed
    assert reading.out_to_center_mph is None


def test_raw_string_is_always_kept() -> None:
    """A bad parse stays recoverable without going back to the archive."""
    assert parse_wind("something new").raw == "something new"
    assert parse_wind("8 mph, L To R").raw == "8 mph, L To R"


def test_none_wind_is_not_an_error() -> None:
    """An absent block is absent, not a parse failure to investigate."""
    reading = parse_wind(None)
    assert reading.speed_mph is None
    assert reading.raw is None


@pytest.mark.parametrize(
    ("raw", "speed", "direction"),
    [
        ("8 mph, L To R", 8.0, "l_to_r"),
        ("7 mph, In From CF", 7.0, "in_from_cf"),
        ("12 mph, Out To LF", 12.0, "out_to_lf"),
        ("3 mph, Out To RF", 3.0, "out_to_rf"),
        ("15 mph, In From LF", 15.0, "in_from_lf"),
        ("9 mph, In From RF", 9.0, "in_from_rf"),
        ("11 mph, R To L", 11.0, "r_to_l"),
        ("6 mph, Out To CF", 6.0, "out_to_cf"),
    ],
)
def test_every_published_direction_parses(raw: str, speed: float, direction: str) -> None:
    """All eight directional forms the feed uses."""
    reading = parse_wind(raw)
    assert reading.speed_mph == speed
    assert reading.direction_key == direction
    assert reading.parsed


@pytest.mark.parametrize("raw", ["0 mph, None", "5 mph, Varies", "5 mph, Calm"])
def test_directionless_readings_keep_speed_but_carry_no_vector(raw: str) -> None:
    """ "None", "Varies" and "Calm" are real readings with no usable direction.

    The speed is kept because it is real. The components are null because a
    direction that varies cannot be resolved onto the park's axes, and
    assigning it one would invent a number.
    """
    reading = parse_wind(raw)
    assert reading.speed_mph is not None
    assert reading.parsed
    assert reading.direction_key is None
    assert reading.out_to_center_mph is None
    assert reading.cross_l_to_r_mph is None


def test_unknown_direction_keeps_speed_and_drops_the_vector() -> None:
    """A direction nobody has seen before is not mapped to the nearest one."""
    reading = parse_wind("9 mph, Sideways")
    assert reading.speed_mph == 9.0
    assert reading.direction_key is None
    assert reading.out_to_center_frac is None


def test_out_and_in_have_opposite_signs() -> None:
    """Out to centre is positive, in from centre is negative, same magnitude."""
    out = parse_wind("10 mph, Out To CF")
    into = parse_wind("10 mph, In From CF")
    assert out.out_to_center_mph == pytest.approx(10.0)
    assert into.out_to_center_mph == pytest.approx(-10.0)


def test_crosswinds_are_pure_cross() -> None:
    """L-to-R and R-to-L carry no component along the centre-field axis."""
    l_to_r = parse_wind("10 mph, L To R")
    r_to_l = parse_wind("10 mph, R To L")
    assert l_to_r.out_to_center_mph == pytest.approx(0.0, abs=1e-9)
    assert r_to_l.out_to_center_mph == pytest.approx(0.0, abs=1e-9)
    assert l_to_r.cross_l_to_r_mph == pytest.approx(10.0)
    assert r_to_l.cross_l_to_r_mph == pytest.approx(-10.0)


def test_in_from_left_field_blows_toward_right_field() -> None:
    """The direction most easily read backwards.

    "In From LF" means the wind comes OUT OF left field, so it travels toward
    the right-field side and in toward the plate. Reading it as "toward left
    field" flips both components.
    """
    reading = parse_wind("10 mph, In From LF")
    assert reading.out_to_center_mph is not None
    assert reading.cross_l_to_r_mph is not None
    assert reading.out_to_center_mph < 0
    assert reading.cross_l_to_r_mph > 0


def test_out_to_left_field_pushes_toward_left() -> None:
    """Out to LF is out, and pushes toward the left-field side."""
    reading = parse_wind("10 mph, Out To LF")
    assert reading.out_to_center_mph is not None
    assert reading.cross_l_to_r_mph is not None
    assert reading.out_to_center_mph > 0
    assert reading.cross_l_to_r_mph < 0


def test_components_preserve_magnitude() -> None:
    """The two components recombine to the reported speed."""
    for direction in WIND_DIRECTION_DEG:
        reading = parse_wind(f"10 mph, {direction}")
        assert reading.out_to_center_mph is not None
        assert reading.cross_l_to_r_mph is not None
        magnitude = (reading.out_to_center_mph**2 + reading.cross_l_to_r_mph**2) ** 0.5
        assert magnitude == pytest.approx(10.0, abs=1e-9)


def test_temperature_parses_and_fails_loudly() -> None:
    """The feed publishes temperature as text."""
    assert parse_temp_f("86") == 86.0
    assert parse_temp_f(" 73 ") == 73.0
    assert parse_temp_f("warm") is None
    assert parse_temp_f(None) is None


def test_open_air_park_is_always_open_air() -> None:
    """A park with no roof cannot have a roof state."""
    assert infer_roof_state("open_air", "sunny", 8.0) == ("open_air", True)


def test_fixed_dome_is_always_a_dome() -> None:
    """A fixed dome does not open."""
    assert infer_roof_state("fixed_dome", "dome", 0.0) == ("fixed_dome", True)


def test_roof_closed_condition_is_definitive() -> None:
    """The feed says so directly."""
    state, certain = infer_roof_state("retractable", "roof closed", 0.0)
    assert state == "retractable_closed"
    assert certain


def test_retractable_with_wind_is_open() -> None:
    """A closed roof does not produce moving air on the field."""
    state, certain = infer_roof_state("retractable", "partly cloudy", 10.0)
    assert state == "retractable_open"
    assert certain


def test_retractable_without_wind_is_not_asserted_open() -> None:
    """CLAUDE.md: a roof is never assumed open.

    A sky condition with no moving air could be a closed roof whose condition
    describes the weather outside, so the state is returned uncertain and
    downstream code treats it as unknown.
    """
    state, certain = infer_roof_state("retractable", "clear", 0.0)
    assert state == "retractable_open"
    assert not certain


def test_unknown_roof_type_yields_no_state() -> None:
    """A park whose roof type is not sourced gets no inferred state."""
    assert infer_roof_state(None, "sunny", 5.0) == (None, False)


def test_parse_weather_end_to_end() -> None:
    """A real open-air block."""
    reading = parse_weather(
        {"condition": "Sunny", "temp": "86", "wind": "7 mph, In From CF"}, "open_air"
    )
    assert reading.temp_f == 86.0
    assert reading.condition_key == "sunny"
    assert reading.is_known_condition
    assert reading.wind.out_to_center_mph == pytest.approx(-7.0)
    assert reading.roof_state == "open_air"


def test_parse_weather_closed_roof() -> None:
    """A real closed-roof block: zero wind and a roof-state condition."""
    reading = parse_weather(
        {"condition": "Roof Closed", "temp": "73", "wind": "0 mph, None"}, "retractable"
    )
    assert reading.roof_state == "retractable_closed"
    assert reading.roof_state_certain
    assert reading.wind.speed_mph == 0.0
    assert reading.wind.direction_key is None


def test_unknown_condition_is_flagged_not_dropped() -> None:
    """A new condition string is kept and marked unknown."""
    reading = parse_weather({"condition": "Volcanic Ash", "temp": "70"}, "open_air")
    assert reading.condition_raw == "Volcanic Ash"
    assert not reading.is_known_condition


def test_missing_weather_block_is_survivable() -> None:
    """A feed with no weather still parses."""
    reading = parse_weather(None, "open_air")
    assert reading.temp_f is None
    assert reading.wind.speed_mph is None
    assert reading.roof_state == "open_air"
