"""GUMBO feed to bronze rows.

Bronze is 1:1 with raw (CLAUDE.md): this module flattens, it does not clean,
join or interpret. The only derived values here are ones that cannot be
recovered later without re-walking the feed in order:

  * the ball-strike count **before** each pitch
  * the ABS challenge's **original** call
  * running challenge state through the game

Everything else is carried across as published, unknown codes included, so a
vocabulary that changes mid-season shows up in the data rather than being
silently mapped to the nearest familiar value.
"""

from dataclasses import dataclass, field
from typing import Any

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

ABS_REVIEW_TYPE = "MJ"
"""The reviewType the feed uses for an ABS challenge.

Replay reviews of a call on the field use other values and live in
``gameData.review``, not here. Conflating them would put manager replay
challenges into the ABS challenge budget, which is a different allotment
with different rules.
"""


def _player_id(node: dict[str, Any] | None) -> int | None:
    """Extract a player id from a ``{id, fullName, link}`` node."""
    return (node or {}).get("id")


def _num(value: object) -> float | None:
    """Coerce a JSON number, treating anything else as absent."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def parse_game(payload: dict[str, Any]) -> dict[str, Any]:
    """One row describing the game itself.

    Weather is carried raw here. Parsing it is a silver-layer concern, so a
    fix to the wind parser does not require re-fetching a season.
    """
    game_data = payload.get("gameData", {}) or {}
    live = payload.get("liveData", {}) or {}
    game = game_data.get("game", {}) or {}
    dt = game_data.get("datetime", {}) or {}
    info = game_data.get("gameInfo", {}) or {}
    weather = game_data.get("weather", {}) or {}
    venue = game_data.get("venue", {}) or {}
    teams = game_data.get("teams", {}) or {}
    status = game_data.get("status", {}) or {}
    abs_block = game_data.get("absChallenges", {}) or {}
    review = game_data.get("review", {}) or {}
    visits = game_data.get("moundVisits", {}) or {}
    linescore = live.get("linescore", {}) or {}

    def side(block: dict[str, Any] | None, key: str) -> Any:
        return (block or {}).get(key)

    return {
        "game_pk": int(payload.get("gamePk") or game.get("pk") or 0),
        "game_guid": game.get("id"),
        "season": int(game.get("season") or 0) or None,
        "game_type": game.get("type"),
        "double_header": game.get("doubleHeader"),
        "game_number": game.get("gameNumber"),
        "official_date": dt.get("officialDate"),
        "original_date": dt.get("originalDate"),
        "game_datetime_utc": dt.get("dateTime"),
        "first_pitch_utc": info.get("firstPitch"),
        "day_night": dt.get("dayNight"),
        "status_detailed": status.get("detailedState"),
        "status_abstract": status.get("abstractGameState"),
        "attendance": info.get("attendance"),
        "duration_minutes": info.get("gameDurationMinutes"),
        "venue_id": venue.get("id"),
        "venue_name": venue.get("name"),
        "venue_roof_type": (venue.get("fieldInfo") or {}).get("roofType"),
        "venue_turf_type": (venue.get("fieldInfo") or {}).get("turfType"),
        "home_team_id": side(teams.get("home"), "id"),
        "away_team_id": side(teams.get("away"), "id"),
        "home_team_abbr": side(teams.get("home"), "abbreviation"),
        "away_team_abbr": side(teams.get("away"), "abbreviation"),
        "weather_condition_raw": weather.get("condition"),
        "weather_temp_raw": weather.get("temp"),
        "weather_wind_raw": weather.get("wind"),
        "abs_has_challenges": abs_block.get("hasChallenges"),
        "abs_home_used_successful": side(abs_block.get("home"), "usedSuccessful"),
        "abs_home_used_failed": side(abs_block.get("home"), "usedFailed"),
        "abs_home_remaining": side(abs_block.get("home"), "remaining"),
        "abs_away_used_successful": side(abs_block.get("away"), "usedSuccessful"),
        "abs_away_used_failed": side(abs_block.get("away"), "usedFailed"),
        "abs_away_remaining": side(abs_block.get("away"), "remaining"),
        "replay_home_used": side(review.get("home"), "used"),
        "replay_home_remaining": side(review.get("home"), "remaining"),
        "replay_away_used": side(review.get("away"), "used"),
        "replay_away_remaining": side(review.get("away"), "remaining"),
        "mound_visits_home_used": side(visits.get("home"), "used"),
        "mound_visits_away_used": side(visits.get("away"), "used"),
        "scheduled_innings": linescore.get("scheduledInnings"),
        "final_inning": linescore.get("currentInning"),
        "home_runs_scored": side(side(linescore.get("teams"), "home"), "runs"),
        "away_runs_scored": side(side(linescore.get("teams"), "away"), "runs"),
    }


def parse_officials(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per umpire.

    The home-plate umpire is the one that matters for the called-strike model;
    the rest are carried because a crew rotates and the base umpires identify
    the crew.
    """
    game_pk = int(payload.get("gamePk") or 0)
    box = (payload.get("liveData") or {}).get("boxscore") or {}
    rows: list[dict[str, Any]] = []
    for official in box.get("officials", []) or []:
        person = official.get("official") or {}
        rows.append(
            {
                "game_pk": game_pk,
                "official_type": official.get("officialType"),
                "official_id": person.get("id"),
                "official_name": person.get("fullName"),
            }
        )
    return rows


def parse_players(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per player appearing in the feed's player registry.

    ``strike_zone_top`` and ``strike_zone_bottom`` are the per-batter ABS zone
    bounds in feet. From 2026 those are derived from batter height, so a bad
    height in the roster is a bad zone, and it only shows up in the top and
    bottom edge bins.
    """
    game_pk = int(payload.get("gamePk") or 0)
    registry = (payload.get("gameData") or {}).get("players") or {}
    rows: list[dict[str, Any]] = []
    for player in registry.values():
        position = player.get("primaryPosition") or {}
        rows.append(
            {
                "game_pk": game_pk,
                "player_id": player.get("id"),
                "full_name": player.get("fullName"),
                "height_raw": player.get("height"),
                "weight_lb": player.get("weight"),
                "bat_side": (player.get("batSide") or {}).get("code"),
                "pitch_hand": (player.get("pitchHand") or {}).get("code"),
                "primary_position_code": position.get("code"),
                "primary_position_abbr": position.get("abbreviation"),
                "birth_date": player.get("birthDate"),
                "mlb_debut_date": player.get("mlbDebutDate"),
                "strike_zone_top_ft": _num(player.get("strikeZoneTop")),
                "strike_zone_bottom_ft": _num(player.get("strikeZoneBottom")),
            }
        )
    return rows


def parse_lineups(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per batting-order slot per side, plus bench and bullpen flags."""
    game_pk = int(payload.get("gamePk") or 0)
    box = (payload.get("liveData") or {}).get("boxscore") or {}
    rows: list[dict[str, Any]] = []

    for side in ("home", "away"):
        team_block = (box.get("teams") or {}).get(side) or {}
        team_id = (team_block.get("team") or {}).get("id")
        order = team_block.get("battingOrder") or []
        for slot, player_id in enumerate(order, start=1):
            rows.append(
                {
                    "game_pk": game_pk,
                    "side": side,
                    "team_id": team_id,
                    "batting_order_slot": slot,
                    "player_id": player_id,
                    "role": "starter",
                }
            )
        for role, key in (("bench", "bench"), ("bullpen", "bullpen")):
            for player_id in team_block.get(key) or []:
                rows.append(
                    {
                        "game_pk": game_pk,
                        "side": side,
                        "team_id": team_id,
                        "batting_order_slot": None,
                        "player_id": player_id,
                        "role": role,
                    }
                )
    return rows


def parse_plays(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per plate appearance."""
    game_pk = int(payload.get("gamePk") or 0)
    all_plays = ((payload.get("liveData") or {}).get("plays") or {}).get("allPlays") or []
    rows: list[dict[str, Any]] = []

    for play in all_plays:
        about = play.get("about") or {}
        result = play.get("result") or {}
        count = play.get("count") or {}
        matchup = play.get("matchup") or {}

        rows.append(
            {
                "game_pk": game_pk,
                "at_bat_index": about.get("atBatIndex", play.get("atBatIndex")),
                "inning": about.get("inning"),
                "half_inning": about.get("halfInning"),
                "is_top_inning": about.get("isTopInning"),
                "batter_id": _player_id(matchup.get("batter")),
                "pitcher_id": _player_id(matchup.get("pitcher")),
                "bat_side": (matchup.get("batSide") or {}).get("code"),
                "pitch_hand": (matchup.get("pitchHand") or {}).get("code"),
                "event": result.get("event"),
                "event_type": result.get("eventType"),
                "description": result.get("description"),
                "rbi": result.get("rbi"),
                "is_out": result.get("isOut"),
                "away_score_after": result.get("awayScore"),
                "home_score_after": result.get("homeScore"),
                "balls_end": count.get("balls"),
                "strikes_end": count.get("strikes"),
                "outs_end": count.get("outs"),
                "is_scoring_play": about.get("isScoringPlay"),
                "has_review": about.get("hasReview"),
                "is_complete": about.get("isComplete"),
                "start_time_utc": about.get("startTime"),
                "end_time_utc": about.get("endTime"),
                "post_on_first_id": _player_id(matchup.get("postOnFirst")),
                "post_on_second_id": _player_id(matchup.get("postOnSecond")),
                "post_on_third_id": _player_id(matchup.get("postOnThird")),
                "splits_menonbase": (matchup.get("splits") or {}).get("menOnBase"),
            }
        )
    return rows


def parse_pitches(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per pitch, with the count as it stood *before* the pitch.

    The feed publishes the count **after** each pitch. A model of a swing
    decision or a called strike needs the count the batter was actually
    looking at, and the difference is not recoverable downstream without
    walking the plate appearance in order, so it is derived here.
    """
    game_pk = int(payload.get("gamePk") or 0)
    all_plays = ((payload.get("liveData") or {}).get("plays") or {}).get("allPlays") or []
    rows: list[dict[str, Any]] = []

    for play in all_plays:
        about = play.get("about") or {}
        matchup = play.get("matchup") or {}
        at_bat_index = about.get("atBatIndex", play.get("atBatIndex"))

        balls_before = 0
        strikes_before = 0

        for event in play.get("playEvents") or []:
            if not event.get("isPitch"):
                continue

            details = event.get("details") or {}
            call = details.get("call") or {}
            pitch_type = details.get("type") or {}
            pitch_data = event.get("pitchData") or {}
            coords = pitch_data.get("coordinates") or {}
            breaks = pitch_data.get("breaks") or {}
            hit = event.get("hitData") or {}
            hit_coords = hit.get("coordinates") or {}
            after = event.get("count") or {}
            review = event.get("reviewDetails") or {}

            rows.append(
                {
                    "game_pk": game_pk,
                    "at_bat_index": at_bat_index,
                    "pitch_number": event.get("pitchNumber"),
                    "event_index": event.get("index"),
                    "play_id": event.get("playId"),
                    "inning": about.get("inning"),
                    "half_inning": about.get("halfInning"),
                    "batter_id": _player_id(matchup.get("batter")),
                    "pitcher_id": _player_id(matchup.get("pitcher")),
                    "bat_side": (matchup.get("batSide") or {}).get("code"),
                    "pitch_hand": (matchup.get("pitchHand") or {}).get("code"),
                    "balls_before": balls_before,
                    "strikes_before": strikes_before,
                    "balls_after": after.get("balls"),
                    "strikes_after": after.get("strikes"),
                    "outs_before": after.get("outs"),
                    "call_code": call.get("code"),
                    "call_description": call.get("description"),
                    "is_strike": details.get("isStrike"),
                    "is_ball": details.get("isBall"),
                    "is_in_play": details.get("isInPlay"),
                    "pitch_type_code": pitch_type.get("code"),
                    "pitch_type_description": pitch_type.get("description"),
                    "start_speed_mph": _num(pitch_data.get("startSpeed")),
                    "end_speed_mph": _num(pitch_data.get("endSpeed")),
                    "strike_zone_top_ft": _num(pitch_data.get("strikeZoneTop")),
                    "strike_zone_bottom_ft": _num(pitch_data.get("strikeZoneBottom")),
                    "strike_zone_width_in": _num(pitch_data.get("strikeZoneWidth")),
                    "strike_zone_depth_in": _num(pitch_data.get("strikeZoneDepth")),
                    "plate_x_ft": _num(coords.get("pX")),
                    "plate_z_ft": _num(coords.get("pZ")),
                    "release_pos_x_ft": _num(coords.get("x0")),
                    "release_pos_y_ft": _num(coords.get("y0")),
                    "release_pos_z_ft": _num(coords.get("z0")),
                    "vx0": _num(coords.get("vX0")),
                    "vy0": _num(coords.get("vY0")),
                    "vz0": _num(coords.get("vZ0")),
                    "ax": _num(coords.get("aX")),
                    "ay": _num(coords.get("aY")),
                    "az": _num(coords.get("aZ")),
                    "pfx_x_in": _num(coords.get("pfxX")),
                    "pfx_z_in": _num(coords.get("pfxZ")),
                    "break_angle": _num(breaks.get("breakAngle")),
                    "break_length": _num(breaks.get("breakLength")),
                    "break_vertical_in": _num(breaks.get("breakVertical")),
                    "break_vertical_induced_in": _num(breaks.get("breakVerticalInduced")),
                    "break_horizontal_in": _num(breaks.get("breakHorizontal")),
                    "spin_rate_rpm": _num(breaks.get("spinRate")),
                    "spin_direction_deg": _num(breaks.get("spinDirection")),
                    "zone": pitch_data.get("zone"),
                    "type_confidence": _num(pitch_data.get("typeConfidence")),
                    "plate_time_s": _num(pitch_data.get("plateTime")),
                    "extension_ft": _num(pitch_data.get("extension")),
                    "launch_speed_mph": _num(hit.get("launchSpeed")),
                    "launch_angle_deg": _num(hit.get("launchAngle")),
                    "total_distance_ft": _num(hit.get("totalDistance")),
                    "hit_trajectory": hit.get("trajectory"),
                    "hit_hardness": hit.get("hardness"),
                    "hit_location": hit.get("location"),
                    "hit_coord_x": _num(hit_coords.get("coordX")),
                    "hit_coord_y": _num(hit_coords.get("coordY")),
                    "was_challenged": bool(review),
                    "challenge_overturned": review.get("isOverturned"),
                    "start_time_utc": event.get("startTime"),
                    "end_time_utc": event.get("endTime"),
                }
            )

            balls_before = after.get("balls", balls_before)
            strikes_before = after.get("strikes", strikes_before)

    return rows


CHALLENGE_ALLOTMENT = 2
"""Challenges each club starts a game with.

A successful challenge is retained, so only failures consume the allotment.
Remaining is therefore ``allotment - failures``, not ``allotment - attempts``,
and a club can challenge far more than twice in a game -- the test fixture has
one catcher challenging four times.
"""

FIRST_EXTRA_INNING = 10
"""The first inning in which a club that has run out is given another challenge.

The rule is not in the summary this project started from and not stated in the
feed; it was found in the 2026 data, twice. First: 34 club-games recorded three
failed challenges, every one past the ninth, so extras grant something. Then,
with the season complete: one club (game 824624) failed four, in the 3rd, 9th,
10th and 12th, which a single third challenge from the tenth cannot produce.

Replaying all 10,557 challenges of 2026 under three readings:

* both clubs get one more at the tenth -- 1 challenge made with none left;
* a club with none left gets one at the start of each extra inning -- 0;
* both clubs get one more at the start of every extra inning -- 0.

The ledger encodes the second, the narrowest reading the season does not
contradict. No club failed twice in one extra inning, which the second forbids
and the third allows, but that is weak evidence; the season cannot separate the
two. The feed's own ``remaining`` field is ``max(0, 2 - failures)`` and reflects
neither.
"""


@dataclass(slots=True)
class ChallengeLedger:
    """The ABS challenges each club holds through one game.

    Each club starts with :data:`CHALLENGE_ALLOTMENT`. A failed challenge spends
    one and an overturned one is kept. At the start of every extra inning a club
    with none left is given one. Call :meth:`advance_to` with each play's inning
    before reading or spending, so grants land in order.

    Attributes:
        remaining: Challenges in hand, by side. Negative only if the data shows a
            challenge made from nothing, which verify reports.
        granted: Challenges given so far, by side: the allotment plus any
            extra-inning grants.
        inning: The inning the ledger has reached.
    """

    remaining: dict[str, int] = field(
        default_factory=lambda: {"home": CHALLENGE_ALLOTMENT, "away": CHALLENGE_ALLOTMENT}
    )
    granted: dict[str, int] = field(
        default_factory=lambda: {"home": CHALLENGE_ALLOTMENT, "away": CHALLENGE_ALLOTMENT}
    )
    inning: int = 1

    def advance_to(self, inning: int | None) -> None:
        """Move to an inning, granting a challenge to any club out of them at each extra one."""
        if inning is None:
            return
        while self.inning < int(inning):
            self.inning += 1
            if self.inning < FIRST_EXTRA_INNING:
                continue
            for side, held in self.remaining.items():
                if held <= 0:
                    self.remaining[side] = 1
                    self.granted[side] += 1

    def spend(self, side: str) -> None:
        """Record a failed challenge by one side."""
        if side in self.remaining:
            self.remaining[side] -= 1


_CALL_INVERSE: dict[str, str] = {"B": "C", "C": "B"}


def _challenge_sources(
    play: dict[str, Any],
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Every challenge on one play, paired with the pitch it was made on.

    A challenge lives in one of two places, and missing the second one silently
    drops roughly a third of them:

    * on the **pitch event**, when play continued afterwards
    * on the **play**, when the challenge resolved the plate appearance -- a
      called third strike, or ball four. There the challenged pitch is the last
      pitch of the play, and ``result.description`` says so in words.

    Returns:
        ``(reviewDetails, pitch_event_or_None)`` in the order they happened,
        pitch-event challenges first and the play-level one last.
    """
    pitches = [e for e in play.get("playEvents") or [] if e.get("isPitch")]
    out: list[tuple[dict[str, Any], dict[str, Any] | None]] = []

    for event in pitches:
        review = event.get("reviewDetails")
        if review:
            out.append((review, event))

    play_review = play.get("reviewDetails")
    if play_review:
        out.append((play_review, pitches[-1] if pitches else None))

    return out


def parse_challenges(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per ABS challenge, with the state that preceded it.

    Three things here are not in the feed and cannot be recovered later
    without walking the game in order:

    * **the original call.** The feed publishes the call as it finally stood.
      A challenge that was upheld shows the corrected call, so computing an
      umpire's raw accuracy from the published call measures post-challenge
      accuracy instead. The original is recovered by inverting an overturned
      ball-strike call.
    * **challenges remaining before the challenge.** The feed gives only the
      end-of-game totals. A batter deciding whether to challenge is acting on
      the state at that moment.
    * **which side challenged.** Recorded as a team id, mapped to the batting
      or fielding side, since that is how the decision is actually framed.

    Returns:
        One row per challenge, in game order.
    """
    game_pk = int(payload.get("gamePk") or 0)
    game_data = payload.get("gameData") or {}
    teams = game_data.get("teams") or {}
    home_id = (teams.get("home") or {}).get("id")
    away_id = (teams.get("away") or {}).get("id")
    all_plays = ((payload.get("liveData") or {}).get("plays") or {}).get("allPlays") or []

    ledger = ChallengeLedger()
    rows: list[dict[str, Any]] = []

    for play in all_plays:
        about = play.get("about") or {}
        matchup = play.get("matchup") or {}
        is_top = about.get("isTopInning")
        ledger.advance_to(about.get("inning"))

        for review, source_event in _challenge_sources(play):
            if review.get("reviewType") != ABS_REVIEW_TYPE:
                log.info(
                    "review_not_abs",
                    game_pk=game_pk,
                    review_type=review.get("reviewType"),
                )
                continue

            event = source_event or {}
            details = event.get("details") or {}
            call = details.get("call") or {}
            final_code = call.get("code")
            overturned = bool(review.get("isOverturned"))

            if not overturned:
                original_code: str | None = final_code
            elif final_code in _CALL_INVERSE:
                original_code = _CALL_INVERSE[final_code]
            else:
                original_code = None
                log.warning(
                    "challenge_call_not_invertible",
                    game_pk=game_pk,
                    final_code=final_code,
                )

            team_id = review.get("challengeTeamId")
            if team_id == home_id:
                side = "home"
            elif team_id == away_id:
                side = "away"
            else:
                side = "unknown"
                log.warning("challenge_team_unrecognised", game_pk=game_pk, team_id=team_id)

            batting_side = "away" if is_top else "home"
            challenger_role = (
                "unknown"
                if side == "unknown"
                else "batting"
                if side == batting_side
                else "fielding"
            )

            known = side != "unknown"
            remaining_before = ledger.remaining[side] if known else None
            allotment = ledger.granted[side] if known else None

            pitch_data = event.get("pitchData") or {}
            coords = pitch_data.get("coordinates") or {}

            rows.append(
                {
                    "game_pk": game_pk,
                    "at_bat_index": about.get("atBatIndex", play.get("atBatIndex")),
                    "pitch_number": event.get("pitchNumber"),
                    "play_id": event.get("playId"),
                    "recorded_on": "play" if play.get("reviewDetails") is review else "pitch",
                    "ended_plate_appearance": play.get("reviewDetails") is review,
                    "inning": about.get("inning"),
                    "half_inning": about.get("halfInning"),
                    "challenge_team_id": team_id,
                    "challenge_side": side,
                    "challenger_role": challenger_role,
                    "challenger_player_id": _player_id(review.get("player")),
                    "challenger_player_name": (review.get("player") or {}).get("fullName"),
                    "batter_id": _player_id(matchup.get("batter")),
                    "pitcher_id": _player_id(matchup.get("pitcher")),
                    "review_type": review.get("reviewType"),
                    "is_overturned": overturned,
                    "in_progress": review.get("inProgress"),
                    "final_call_code": final_code,
                    "final_call_description": call.get("description"),
                    "original_call_code": original_code,
                    "challenges_remaining_before": remaining_before,
                    "challenge_allotment": allotment,
                    "plate_x_ft": _num(coords.get("pX")),
                    "plate_z_ft": _num(coords.get("pZ")),
                    "strike_zone_top_ft": _num(pitch_data.get("strikeZoneTop")),
                    "strike_zone_bottom_ft": _num(pitch_data.get("strikeZoneBottom")),
                    "start_time_utc": event.get("startTime"),
                }
            )

            if known and not overturned:
                ledger.spend(side)

    return rows


def parse_runners(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per baserunner movement.

    Needed to reconstruct the base-out state before each plate appearance,
    which is a tracked condition in its own right and a required control on
    anything split by leverage.
    """
    game_pk = int(payload.get("gamePk") or 0)
    all_plays = ((payload.get("liveData") or {}).get("plays") or {}).get("allPlays") or []
    rows: list[dict[str, Any]] = []

    for play in all_plays:
        about = play.get("about") or {}
        at_bat_index = about.get("atBatIndex", play.get("atBatIndex"))
        for runner in play.get("runners") or []:
            movement = runner.get("movement") or {}
            details = runner.get("details") or {}
            rows.append(
                {
                    "game_pk": game_pk,
                    "at_bat_index": at_bat_index,
                    "inning": about.get("inning"),
                    "half_inning": about.get("halfInning"),
                    "runner_id": _player_id(details.get("runner")),
                    "origin_base": movement.get("originBase"),
                    "start_base": movement.get("start"),
                    "end_base": movement.get("end"),
                    "out_base": movement.get("outBase"),
                    "is_out": movement.get("isOut"),
                    "out_number": movement.get("outNumber"),
                    "event": details.get("event"),
                    "event_type": details.get("eventType"),
                    "movement_reason": details.get("movementReason"),
                    "is_scoring_event": details.get("isScoringEvent"),
                    "rbi": details.get("rbi"),
                    "earned": details.get("earned"),
                    "responsible_pitcher_id": _player_id(details.get("responsiblePitcher")),
                    "play_index": details.get("playIndex"),
                }
            )
    return rows


def parse_actions(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per non-pitch play event: substitutions, mound visits, stepoffs.

    Substitutions are what make a lineup a moving target, and mound visits are
    a pace-of-play lever that interacts with challenge usage late in games.
    """
    game_pk = int(payload.get("gamePk") or 0)
    all_plays = ((payload.get("liveData") or {}).get("plays") or {}).get("allPlays") or []
    rows: list[dict[str, Any]] = []

    for play in all_plays:
        about = play.get("about") or {}
        for event in play.get("playEvents") or []:
            if event.get("isPitch"):
                continue
            details = event.get("details") or {}
            rows.append(
                {
                    "game_pk": game_pk,
                    "at_bat_index": about.get("atBatIndex", play.get("atBatIndex")),
                    "event_index": event.get("index"),
                    "inning": about.get("inning"),
                    "half_inning": about.get("halfInning"),
                    "event_kind": event.get("type"),
                    "event_type": details.get("eventType"),
                    "description": details.get("description"),
                    "is_substitution": event.get("isSubstitution"),
                    "player_id": _player_id(event.get("player")),
                    "replaced_player_id": _player_id(event.get("replacedPlayer")),
                    "position_code": (event.get("position") or {}).get("code"),
                    "batting_order": event.get("battingOrder"),
                    "start_time_utc": event.get("startTime"),
                }
            )
    return rows
