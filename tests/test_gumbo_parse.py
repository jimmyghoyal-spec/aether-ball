"""GUMBO feed parsing (Phase 2).

The fixture is a trimmed copy of a real 2026 feed: every plate appearance
through the fourth inning, so all seven ABS challenges survive, plus a few
later batted balls. No network anywhere in this suite.
"""

import gzip
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from mlb_env_bot.parse import gumbo
from mlb_env_bot.parse.gumbo import CHALLENGE_ALLOTMENT

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def feed() -> dict[str, Any]:
    """A real, trimmed 2026 game feed."""
    return json.loads(gzip.decompress((FIXTURES / "gumbo_823672.json.gz").read_bytes()))


def test_game_row(feed: dict[str, Any]) -> None:
    """The game row carries identity, venue, timing and the ABS allotment."""
    row = gumbo.parse_game(feed)
    assert row["game_pk"] == 823672
    assert row["season"] == 2026
    assert row["venue_id"] == 3312
    assert row["day_night"] == "day"
    assert row["first_pitch_utc"] is not None
    assert row["abs_has_challenges"] is True


def test_weather_is_carried_raw_not_parsed(feed: dict[str, Any]) -> None:
    """Bronze is 1:1 with raw.

    Parsing weather in bronze would mean a fix to the wind parser required
    re-fetching a season instead of re-running a parse.
    """
    row = gumbo.parse_game(feed)
    assert row["weather_wind_raw"] == "7 mph, In From CF"
    assert row["weather_temp_raw"] == "86"
    assert "wind_speed_mph" not in row


def test_replay_review_is_separate_from_abs(feed: dict[str, Any]) -> None:
    """Two different allotments with different rules, kept in separate columns.

    ABS challenges start at two per club and are retained when successful.
    Replay reviews are a separate, smaller allotment. Merging them would put
    manager replay challenges into the ABS budget.
    """
    row = gumbo.parse_game(feed)
    for field in (
        "abs_home_remaining",
        "abs_away_remaining",
        "replay_home_remaining",
        "replay_away_remaining",
    ):
        assert row[field] is not None, field

    assert row["abs_away_remaining"] == 2
    assert row["replay_away_remaining"] != row["abs_away_remaining"]


def test_officials(feed: dict[str, Any]) -> None:
    """The crew, including the home-plate umpire the strike model needs."""
    rows = gumbo.parse_officials(feed)
    assert len(rows) == 4
    plate = next(r for r in rows if r["official_type"] == "Home Plate")
    assert plate["official_id"] is not None
    assert plate["official_name"]


def test_players_carry_the_abs_zone_bounds(feed: dict[str, Any]) -> None:
    """From 2026 the zone is a fraction of batter height, so heights matter.

    A bad roster height is a bad zone, and it shows up only in the top and
    bottom edge bins.
    """
    rows = gumbo.parse_players(feed)
    assert rows
    batters = [r for r in rows if r["strike_zone_top_ft"] is not None]
    assert batters
    for row in batters:
        assert row["strike_zone_top_ft"] > row["strike_zone_bottom_ft"]
        assert row["height_raw"]


def test_lineups_have_nine_starters_per_side(feed: dict[str, Any]) -> None:
    """Batting order plus bench and bullpen."""
    rows = gumbo.parse_lineups(feed)
    for side in ("home", "away"):
        starters = [r for r in rows if r["side"] == side and r["role"] == "starter"]
        assert len(starters) == 9
        assert sorted(r["batting_order_slot"] for r in starters) == list(range(1, 10))


def test_count_before_each_pitch_is_derived(feed: dict[str, Any]) -> None:
    """The feed publishes the count AFTER the pitch.

    A model of a swing decision needs the count the batter was looking at. The
    first pitch of every plate appearance must therefore be 0-0.
    """
    rows = gumbo.parse_pitches(feed)
    firsts = [r for r in rows if r["pitch_number"] == 1]
    assert firsts
    for row in firsts:
        assert row["balls_before"] == 0
        assert row["strikes_before"] == 0


def test_count_advances_monotonically_within_a_plate_appearance(feed: dict[str, Any]) -> None:
    """Each pitch's before-count is the previous pitch's after-count."""
    rows = gumbo.parse_pitches(feed)
    by_pa: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        by_pa.setdefault(row["at_bat_index"], []).append(row)

    for pitches in by_pa.values():
        ordered = sorted(pitches, key=lambda r: r["pitch_number"])
        for prev, nxt in pairwise(ordered):
            assert nxt["balls_before"] == prev["balls_after"]
            assert nxt["strikes_before"] == prev["strikes_after"]


def test_two_strike_foul_does_not_advance_the_count(feed: dict[str, Any]) -> None:
    """The derivation handles fouls because it reads the feed's own after-count."""
    rows = gumbo.parse_pitches(feed)
    fouls = [r for r in rows if r["call_code"] == "F" and r["strikes_before"] == 2]
    for row in fouls:
        assert row["strikes_after"] == 2


def test_pitch_tracking_is_captured(feed: dict[str, Any]) -> None:
    """Speed, spin, break, location and the zone bounds all survive."""
    rows = gumbo.parse_pitches(feed)
    tracked = [r for r in rows if r["start_speed_mph"] is not None]
    assert len(tracked) > 100
    sample = tracked[0]
    for field in (
        "start_speed_mph",
        "end_speed_mph",
        "plate_x_ft",
        "plate_z_ft",
        "strike_zone_top_ft",
        "strike_zone_bottom_ft",
        "spin_rate_rpm",
        "extension_ft",
        "plate_time_s",
        "break_vertical_induced_in",
    ):
        assert sample[field] is not None, field


def test_batted_balls_carry_hit_data(feed: dict[str, Any]) -> None:
    """Exit velocity and launch angle arrive on the pitch that was put in play."""
    rows = gumbo.parse_pitches(feed)
    in_play = [r for r in rows if r["launch_speed_mph"] is not None]
    assert in_play
    for row in in_play:
        assert row["launch_angle_deg"] is not None
        assert row["is_in_play"]


def test_zone_width_is_the_abs_rectangle(feed: dict[str, Any]) -> None:
    """17 inches wide, matching the 2026 rule in CLAUDE.md."""
    rows = gumbo.parse_pitches(feed)
    widths = {r["strike_zone_width_in"] for r in rows if r["strike_zone_width_in"]}
    assert widths == {17.0}


def test_every_challenge_is_found(feed: dict[str, Any]) -> None:
    """Seven challenges in this game, all with reviewType MJ."""
    rows = gumbo.parse_challenges(feed)
    assert len(rows) == 7
    assert {r["review_type"] for r in rows} == {gumbo.ABS_REVIEW_TYPE}


def test_original_call_is_recovered(feed: dict[str, Any]) -> None:
    """The feed publishes the call that finally stood, not the umpire's.

    Computing umpire accuracy from the published call measures post-challenge
    accuracy. An overturned ball-strike call is inverted to recover what was
    actually called on the field.
    """
    rows = gumbo.parse_challenges(feed)
    overturned = [r for r in rows if r["is_overturned"]]
    assert overturned
    for row in overturned:
        assert row["original_call_code"] != row["final_call_code"]
        assert {row["original_call_code"], row["final_call_code"]} == {"B", "C"}

    upheld = [r for r in rows if not r["is_overturned"]]
    for row in upheld:
        assert row["original_call_code"] == row["final_call_code"]


def test_challenge_state_reconciles_with_the_feed_totals(feed: dict[str, Any]) -> None:
    """The running state must land exactly on the feed's own end-of-game numbers.

    A successful challenge is retained, so only failures consume the
    allotment. That is why a catcher can challenge four times in one game.
    """
    rows = gumbo.parse_challenges(feed)
    game = gumbo.parse_game(feed)

    failures = {"home": 0, "away": 0}
    for row in rows:
        if not row["is_overturned"] and row["challenge_side"] in failures:
            failures[row["challenge_side"]] += 1

    assert failures["home"] == game["abs_home_used_failed"]
    assert failures["away"] == game["abs_away_used_failed"]
    assert CHALLENGE_ALLOTMENT - failures["home"] == game["abs_home_remaining"]
    assert CHALLENGE_ALLOTMENT - failures["away"] == game["abs_away_remaining"]


def test_challenger_role_matches_the_rule(feed: dict[str, Any]) -> None:
    """Only the batter, pitcher or catcher may challenge (CLAUDE.md)."""
    rows = gumbo.parse_challenges(feed)
    for row in rows:
        assert row["challenger_role"] in {"batting", "fielding"}
        assert row["challenger_player_id"] is not None


def test_remaining_before_never_exceeds_the_allotment(feed: dict[str, Any]) -> None:
    """Running state stays inside the two-challenge budget."""
    rows = gumbo.parse_challenges(feed)
    for row in rows:
        remaining = row["challenges_remaining_before"]
        assert remaining is not None
        assert 0 <= remaining <= CHALLENGE_ALLOTMENT


def test_non_abs_review_is_not_counted_as_a_challenge(feed: dict[str, Any]) -> None:
    """A replay review of a call on the field is a different allotment."""
    mutated = json.loads(json.dumps(feed))
    for play in mutated["liveData"]["plays"]["allPlays"]:
        for event in play.get("playEvents", []):
            if event.get("reviewDetails"):
                event["reviewDetails"]["reviewType"] = "R"
    assert gumbo.parse_challenges(mutated) == []


def test_runner_movements_are_captured(feed: dict[str, Any]) -> None:
    """Needed to rebuild the base-out state before each plate appearance."""
    rows = gumbo.parse_runners(feed)
    assert rows
    assert any(r["is_out"] for r in rows)
    assert any(r["end_base"] for r in rows)


def test_actions_capture_substitutions(feed: dict[str, Any]) -> None:
    """Substitutions are what make a lineup a moving target."""
    rows = gumbo.parse_actions(feed)
    assert rows
    assert all(not r.get("is_pitch") for r in rows)


def test_empty_feed_does_not_explode() -> None:
    """A feed with nothing in it yields empty tables, not an exception."""
    empty: dict[str, Any] = {"gamePk": 1, "gameData": {}, "liveData": {}}
    assert gumbo.parse_plays(empty) == []
    assert gumbo.parse_pitches(empty) == []
    assert gumbo.parse_challenges(empty) == []
    assert gumbo.parse_game(empty)["game_pk"] == 1


def test_play_level_challenges_are_found(feed: dict[str, Any]) -> None:
    """A challenge that ends the plate appearance is recorded on the PLAY.

    A called third strike or ball four that is challenged does not attach its
    review to the pitch event; it attaches to the play, and the challenged
    pitch is the last one. Walking only ``playEvents`` silently drops those,
    which across a season was about a third of all challenges. The season-wide
    reconciliation in parse/verify.py is what caught it.
    """
    mutated = json.loads(json.dumps(feed))
    plays = mutated["liveData"]["plays"]["allPlays"]

    moved = False
    for play in plays:
        for event in play.get("playEvents", []):
            if event.get("reviewDetails") and not moved:
                play["reviewDetails"] = event.pop("reviewDetails")
                moved = True
                break
        if moved:
            break
    assert moved, "fixture has no challenge to relocate"

    rows = gumbo.parse_challenges(mutated)
    assert len(rows) == 7

    relocated = [r for r in rows if r["recorded_on"] == "play"]
    assert len(relocated) == 1
    assert relocated[0]["ended_plate_appearance"]
    assert relocated[0]["pitch_number"] is not None
    assert relocated[0]["play_id"] is not None


def test_challenge_source_ordering(feed: dict[str, Any]) -> None:
    """Within a play, a play-level challenge comes after any pitch-level ones.

    The running challenge state depends on the order, so a play-level review
    that resolved the plate appearance must be walked last.
    """
    play = {
        "playEvents": [
            {"isPitch": True, "pitchNumber": 1, "reviewDetails": {"reviewType": "MJ"}},
            {"isPitch": True, "pitchNumber": 2},
        ],
        "reviewDetails": {"reviewType": "MJ", "isOverturned": False},
    }
    sources = gumbo._challenge_sources(play)
    assert len(sources) == 2
    assert sources[0][1]["pitchNumber"] == 1
    assert sources[1][0] is play["reviewDetails"]
    assert sources[1][1]["pitchNumber"] == 2


def test_a_club_out_of_challenges_gets_one_at_each_extra_inning() -> None:
    """Found in the 2026 data; see FIRST_EXTRA_INNING for the evidence."""
    from mlb_env_bot.parse.gumbo import CHALLENGE_ALLOTMENT, ChallengeLedger

    ledger = ChallengeLedger()
    ledger.advance_to(3)
    ledger.spend("home")
    ledger.advance_to(9)
    ledger.spend("home")
    assert ledger.remaining == {"home": 0, "away": CHALLENGE_ALLOTMENT}

    ledger.advance_to(10)
    assert ledger.remaining == {"home": 1, "away": CHALLENGE_ALLOTMENT}
    assert ledger.granted == {"home": 3, "away": CHALLENGE_ALLOTMENT}

    ledger.spend("home")
    ledger.advance_to(12)
    assert ledger.remaining["home"] == 1
    assert ledger.granted["home"] == 4


def test_a_club_with_a_challenge_in_hand_is_given_nothing_extra() -> None:
    from mlb_env_bot.parse.gumbo import ChallengeLedger

    ledger = ChallengeLedger()
    ledger.advance_to(5)
    ledger.spend("away")
    ledger.advance_to(13)
    assert ledger.remaining["away"] == 1
    assert ledger.granted["away"] == 2


def test_the_four_failure_game_never_challenges_from_nothing() -> None:
    """Game 824624: failures in the 3rd, 9th, 10th and 12th, one success in the 4th.

    A single third challenge from the tenth leaves the 12th-inning challenge made
    with none in hand; the ledger does not.
    """
    from mlb_env_bot.parse.gumbo import ChallengeLedger

    ledger = ChallengeLedger()
    before = []
    for inning, overturned in ((3, False), (4, True), (9, False), (10, False), (12, False)):
        ledger.advance_to(inning)
        before.append(ledger.remaining["away"])
        if not overturned:
            ledger.spend("away")
    assert before == [2, 1, 1, 1, 1]


def test_extras_alone_do_not_add_a_challenge(feed: dict[str, Any]) -> None:
    """A club that still holds its challenges in extras is given nothing more."""
    from mlb_env_bot.parse.gumbo import CHALLENGE_ALLOTMENT

    mutated = json.loads(json.dumps(feed))
    for play in mutated["liveData"]["plays"]["allPlays"]:
        play["about"]["inning"] = 10

    rows = gumbo.parse_challenges(mutated)
    assert rows
    assert all(r["challenge_allotment"] == CHALLENGE_ALLOTMENT for r in rows)
    assert max(r["challenges_remaining_before"] for r in rows) == CHALLENGE_ALLOTMENT
