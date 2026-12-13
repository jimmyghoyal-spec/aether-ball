"""Silver layer: reconstructed game state, ABS geometry, park joins."""

import gzip
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mlb_env_bot.parse.bronze import rows_from_feed
from mlb_env_bot.parse.silver import (
    ABS_ZONE_WIDTH_IN,
    build_games,
    build_pitches,
    build_plate_appearances,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def feed() -> dict[str, Any]:
    """A real, trimmed 2026 game feed."""
    return json.loads(gzip.decompress((FIXTURES / "gumbo_823672.json.gz").read_bytes()))


@pytest.fixture
def bronze(feed: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Bronze frames for the fixture game."""
    rows = rows_from_feed(feed)
    return {name: pd.DataFrame(values) for name, values in rows.items()}


@pytest.fixture
def plate_appearances(bronze: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Silver plate appearances."""
    return build_plate_appearances(bronze["plays"])


def test_games_join_the_park(bronze: dict[str, pd.DataFrame]) -> None:
    """venue_id becomes the project's own park_id, with its geometry attached."""
    frame, report = build_games(bronze["games"])
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["park_id"] == "target_field"
    assert row["center_field_bearing_deg"] is not None
    assert row["elevation_m"] is not None
    assert row["timezone"] == "America/Chicago"
    assert not report.unmatched_venues


def test_games_parse_weather(bronze: dict[str, pd.DataFrame]) -> None:
    """The raw wind string becomes park-relative components."""
    frame, _ = build_games(bronze["games"])
    row = frame.iloc[0]
    assert row["temp_f"] == 86.0
    assert row["wind_speed_mph"] == 7.0
    assert row["wind_direction_key"] == "in_from_cf"
    assert row["wind_out_to_center_mph"] == pytest.approx(-7.0)
    assert row["roof_state"] == "open_air"


def test_a_game_with_no_wind_string_parses_to_null_wind(
    bronze: dict[str, pd.DataFrame],
) -> None:
    """One 2022 game (662189) has no wind in the feed; a frame holds that as NaN."""
    mutated = bronze["games"].copy()
    mutated["weather_wind_raw"] = float("nan")
    frame, report = build_games(mutated)
    row = frame.iloc[0]
    assert pd.isna(row["wind_speed_mph"])
    assert row["temp_f"] == 86.0
    assert report.unparsed_wind == 0


def test_games_carry_the_abs_regime(bronze: dict[str, pd.DataFrame]) -> None:
    """2026 is the ABS regime; models train within regime, never across."""
    frame, _ = build_games(bronze["games"])
    assert frame.iloc[0]["abs_regime"] == "abs_challenge"


def test_unmatched_venue_is_reported_not_dropped(bronze: dict[str, pd.DataFrame]) -> None:
    """A venue missing from the stadium table yields a null park and a report."""
    mutated = bronze["games"].copy()
    mutated.loc[:, "venue_id"] = 999999
    frame, report = build_games(mutated)
    assert frame.iloc[0]["park_id"] is None
    assert 999999 in report.unmatched_venues


def test_half_innings_start_empty_with_nobody_out(plate_appearances: pd.DataFrame) -> None:
    """The reconstruction resets at every half inning."""
    first = (
        plate_appearances.sort_values("at_bat_index")
        .groupby(["inning", "half_inning"], as_index=False)
        .first()
    )
    for row in first.to_dict("records"):
        assert row["outs_before"] == 0
        assert row["base_state_before"] == "___"
        assert row["runners_on_before"] == 0


def test_state_before_is_not_the_state_after(plate_appearances: pd.DataFrame) -> None:
    """Using the end state would be a leak: it already contains the outcome."""
    frame = plate_appearances.sort_values(["inning", "half_inning", "at_bat_index"])
    rows = frame.to_dict("records")
    for prev, nxt in pairwise(rows):
        if (prev["inning"], prev["half_inning"]) != (nxt["inning"], nxt["half_inning"]):
            continue
        assert nxt["outs_before"] == prev["outs_after"]


def test_outs_before_never_reaches_three(plate_appearances: pd.DataFrame) -> None:
    """A plate appearance cannot begin with the side already retired."""
    assert plate_appearances["outs_before"].max() <= 2


def test_times_through_order_increments(plate_appearances: pd.DataFrame) -> None:
    """A well-established effect, tracked so it can be controlled for."""
    assert plate_appearances["times_through_order"].min() == 1
    repeats = plate_appearances[plate_appearances["times_through_order"] > 1]
    assert not repeats.empty
    for row in repeats.to_dict("records"):
        assert row["times_through_order"] >= 2


def test_score_margin_is_from_the_batting_side(plate_appearances: pd.DataFrame) -> None:
    """Margin is signed from the perspective of the club at the plate."""
    for row in plate_appearances.to_dict("records"):
        assert row["score_margin_before"] == (
            row["batting_score_before"] - row["fielding_score_before"]
        )


def test_handedness_matchup_is_built(plate_appearances: pd.DataFrame) -> None:
    """The interaction partner for crosswind and asymmetric geometry."""
    values = set(plate_appearances["handedness_matchup"].dropna())
    assert values
    assert values <= {"lhb_rhp", "lhb_lhp", "rhb_rhp", "rhb_lhp"}


def test_base_out_state_is_one_of_twenty_four(plate_appearances: pd.DataFrame) -> None:
    """Eight base states times three out counts."""
    states = set(plate_appearances["base_out_state_before"].dropna())
    assert states
    for state in states:
        bases, outs = state.rsplit("_", 1)
        assert len(bases) == 3
        assert outs in {"0out", "1out", "2out"}


def test_abs_zone_geometry(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """Pitches are placed against the 17-inch ABS rectangle."""
    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    located = frame[frame["in_abs_zone"].notna()]
    assert not located.empty

    half_width_ft = ABS_ZONE_WIDTH_IN / 2 / 12
    for row in located.to_dict("records"):
        expected = (
            abs(row["plate_x_ft"]) <= half_width_ft
            and row["strike_zone_bottom_ft"] <= row["plate_z_ft"] <= row["strike_zone_top_ft"]
        )
        assert bool(row["in_abs_zone"]) == expected


def test_zone_region_matches_the_catalog_bins(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """Region labels line up with the condition dimension in the catalog."""
    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    regions = set(frame["zone_region"].dropna())
    assert regions
    assert regions <= {"heart", "edge_top", "edge_bottom", "edge_side", "chase"}


def test_edge_distance_sign(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """Positive inside the zone, negative outside."""
    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    located = frame[frame["distance_from_zone_edge_in"].notna()]
    for row in located.to_dict("records"):
        assert (row["distance_from_zone_edge_in"] >= 0) == bool(row["in_abs_zone"])


def test_umpire_call_differs_from_published_call_when_overturned(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """The published call is the one that finally stood.

    Umpire accuracy computed from it would be post-challenge accuracy. The
    silver layer carries the call the umpire actually made.
    """
    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    overturned = frame[frame["challenge_overturned"].fillna(False).astype(bool)]
    assert not overturned.empty
    for row in overturned.to_dict("records"):
        assert row["umpire_call_code"] != row["call_code"]
        assert row["call_stood"] is False


def test_unchallenged_pitches_keep_their_call(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """Almost every pitch is unchallenged and needs no correction."""
    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    plain = frame[~frame["was_challenged"].astype(bool)]
    assert len(plain) > 100
    for row in plain.head(50).to_dict("records"):
        assert row["umpire_call_code"] == row["call_code"]
        assert row["call_stood"] is None


def test_challenges_remaining_runs_down_only_on_failure(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """A successful challenge is retained, so only failures consume it."""
    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    remaining = frame["challenges_remaining_batting"].dropna()
    assert not remaining.empty
    assert remaining.max() <= 2
    assert remaining.min() >= 0

    failed = frame[
        frame["was_challenged"].astype(bool) & (frame["challenge_overturned"] == False)  # noqa: E712
    ]
    assert len(failed) == 1


def test_speed_loss_is_positive(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """A pitch always slows down over sixty feet.

    Release-to-plate loss is the cleanest direct drag measurement available,
    because both ends are measured over a fixed distance.
    """
    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    losses = frame["speed_loss_mph"].dropna()
    assert not losses.empty
    assert losses.min() > 0
    assert losses.max() < 20


def test_pitch_carries_plate_appearance_context(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """Base-out state, margin and times through the order reach the pitch grain."""
    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    row = frame.iloc[0]
    assert row["base_out_state_before"] is not None
    assert row["times_through_order"] is not None
    assert row["batting_side"] in {"home", "away"}
    assert row["fielding_side"] in {"home", "away"}
    assert row["batting_side"] != row["fielding_side"]


def test_empty_inputs_are_survivable() -> None:
    """Empty frames in, empty frames out."""
    assert build_plate_appearances(pd.DataFrame()).empty
    assert build_pitches(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()).empty


def test_verify_checks_pass_on_the_fixture(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame, tmp_settings
) -> None:
    """The season-scale reconciliations hold on one game too."""
    import shutil

    from mlb_env_bot.parse.silver import build_silver
    from mlb_env_bot.parse.verify import verify
    from mlb_env_bot.reference.stadiums import stadium_csv_path
    from mlb_env_bot.storage import write_table

    shutil.copy(stadium_csv_path(), tmp_settings.reference / "stadiums.csv")

    for name in ("games", "plays", "pitches", "challenges"):
        write_table(bronze[name], "bronze", name, settings=tmp_settings)
    build_silver(bronze, tmp_settings, write=True)

    report = verify(tmp_settings)
    failures = [f"{c.name}: {c.detail} {c.offenders}" for c in report.failed]
    assert not failures, failures


def test_impossible_counts_are_flagged_not_corrected(
    bronze: dict[str, pd.DataFrame], plate_appearances: pd.DataFrame
) -> None:
    """The feed is occasionally inconsistent with itself, and that is recorded.

    One 2026 game records a walk with a final count of three balls and three
    strikes. Correcting it would invent a number nobody published, so the value
    is carried through with count_valid set False.
    """
    from mlb_env_bot.parse.silver import _count_is_valid

    assert _count_is_valid(3, 2) is True
    assert _count_is_valid(0, 0) is True
    assert _count_is_valid(0, 3) is False
    assert _count_is_valid(4, 0) is False
    assert _count_is_valid(None, 1) is None

    frame = build_pitches(bronze["pitches"], bronze["challenges"], plate_appearances)
    assert "count_valid" in frame.columns
    assert frame["count_valid"].all()


def test_statcast_join_uses_the_realigned_number() -> None:
    """Expected stats must land on the pitch they were computed from.

    Savant counts awarded calls in its pitch numbering and GUMBO omits them,
    so a join on Savant's own number attaches the wrong pitch's expected stats
    to everything after the first awarded call in a plate appearance.
    """
    from mlb_env_bot.parse.silver import join_statcast

    pitches = pd.DataFrame(
        {
            "game_pk": [1, 1, 1],
            "at_bat_index": [4, 4, 4],
            "pitch_number": [1, 2, 3],
            "start_speed_mph": [95.0, 88.0, 91.0],
        }
    )
    statcast = pd.DataFrame(
        {
            "game_pk": [1, 1, 1, 1],
            "at_bat_index": [4, 4, 4, 4],
            "at_bat_number": [5, 5, 5, 5],
            "pitch_number": [1, 2, 3, 4],
            "tracked_pitch_number": pd.array([1, None, 2, 3], dtype="Int64"),
            "is_automatic": [False, True, False, False],
            "arm_angle": [30.0, None, 31.0, 32.0],
            "estimated_woba_using_speedangle": [0.1, None, 0.2, 0.3],
        }
    )

    merged, stats = join_statcast(pitches, statcast)
    assert stats["matched"] == 3
    assert merged["statcast_matched"].all()
    assert stats["awarded_calls"] == 1
    assert list(merged["arm_angle"]) == [30.0, 31.0, 32.0]
    assert list(merged["estimated_woba_using_speedangle"]) == [0.1, 0.2, 0.3]


def test_statcast_absent_is_survivable() -> None:
    """Silver still builds with no Statcast archived; the columns are null."""
    from mlb_env_bot.parse.silver import STATCAST_CARRY, join_statcast

    pitches = pd.DataFrame({"game_pk": [1], "at_bat_index": [0], "pitch_number": [1]})
    merged, stats = join_statcast(pitches, pd.DataFrame())
    assert stats["matched"] == 0
    for column in STATCAST_CARRY:
        assert column in merged.columns
        assert merged[column].isna().all()


def test_spray_angle_separates_the_outfield() -> None:
    """The coordinate origin is validated by where the ball actually went.

    With this origin, left field sits near -29 degrees, centre near zero and
    right near +30, and deep balls straddle the plus-or-minus 45 degree foul
    lines. Those are measurements from the 2026 season, not assumptions.
    """
    from mlb_env_bot.parse.silver import HC_ORIGIN_X, HC_ORIGIN_Y, spray_angles

    hc_x = pd.Series([HC_ORIGIN_X, 71.8, 180.1], dtype="float64")
    hc_y = pd.Series([HC_ORIGIN_Y - 100, HC_ORIGIN_Y - 100, HC_ORIGIN_Y - 100])
    side = pd.Series(["R", "R", "R"], dtype="string")

    raw, _pull = spray_angles(hc_x, hc_y, side)
    assert raw.iloc[0] == pytest.approx(0.0, abs=0.1)
    assert raw.iloc[1] < -25
    assert raw.iloc[2] > 25


def test_spray_angle_pull_sign_unifies_handedness() -> None:
    """Positive must mean pulled for both sides.

    Unsigned, left-handed and right-handed pull average to roughly zero and the
    tendency disappears -- which is also what happens to the crosswind
    interaction if the two forms get mixed up.
    """
    from mlb_env_bot.parse.silver import HC_ORIGIN_X, HC_ORIGIN_Y, spray_angles

    to_right = pd.Series([180.0, 180.0])
    to_left = pd.Series([70.0, 70.0])
    y = pd.Series([HC_ORIGIN_Y - 100, HC_ORIGIN_Y - 100])
    sides = pd.Series(["L", "R"], dtype="string")

    raw_r, pull_r = spray_angles(to_right, y, sides)
    assert raw_r.iloc[0] == pytest.approx(raw_r.iloc[1])
    assert pull_r.iloc[0] > 0
    assert pull_r.iloc[1] < 0

    _raw_l, pull_l = spray_angles(to_left, y, sides)
    assert pull_l.iloc[0] < 0
    assert pull_l.iloc[1] > 0
    assert HC_ORIGIN_X > 0


def test_spray_angle_is_null_for_unknown_handedness() -> None:
    """Pull side is undefined without a batter side, and is not guessed."""
    from mlb_env_bot.parse.silver import spray_angles

    raw, pull = spray_angles(
        pd.Series([180.0]), pd.Series([100.0]), pd.Series([None], dtype="string")
    )
    assert pd.notna(raw.iloc[0])
    assert pd.isna(pull.iloc[0])
