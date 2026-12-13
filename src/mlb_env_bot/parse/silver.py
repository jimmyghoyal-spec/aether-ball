"""Bronze to silver: cleaned, typed, joined, IDs normalised.

Silver is where the feed becomes usable:

  * weather strings become components, roof state becomes a category
  * ``venue_id`` becomes the project's own ``park_id``
  * game state the feed publishes only as an end-state is reconstructed --
    the base-out state and score *before* each plate appearance, times through
    the order, and challenges remaining before each pitch
  * pitch location is placed against the ABS rectangle

Everything derived here is recomputable from bronze, so a mistake is a rerun.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.parse.conditions import (
    ConditionsReport,
    apply_playing_environment,
    attach_carry,
    build_game_conditions,
)
from mlb_env_bot.parse.gumbo import ChallengeLedger
from mlb_env_bot.parse.solar import SolarReport, attach_solar
from mlb_env_bot.parse.weather import parse_weather
from mlb_env_bot.reference.stadiums import load_stadiums, stadium_index
from mlb_env_bot.storage import clear_table, read_table, write_table, write_table_part

log = get_logger(__name__)

ABS_ZONE_WIDTH_IN = 17.0
"""The ABS rectangle is 17 inches wide at the plate midpoint (CLAUDE.md)."""

INCHES_PER_FOOT = 12.0


@dataclass(slots=True)
class SilverReport:
    """What a silver build produced."""

    rows: dict[str, int] = field(default_factory=dict)
    unmatched_venues: list[int] = field(default_factory=list)
    unparsed_wind: int = 0
    uncertain_roof: int = 0
    statcast: dict[str, int] = field(default_factory=dict)
    conditions: ConditionsReport | None = None
    solar: dict[str, SolarReport] = field(default_factory=dict)
    carry: dict[str, int] = field(default_factory=dict)
    written: dict[str, str] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line human summary."""
        parts = ", ".join(f"{k} {v:,}" for k, v in sorted(self.rows.items()))
        tail = ""
        if self.statcast:
            matched = self.statcast.get("matched", 0)
            total = self.statcast.get("pitches", 0) or 1
            tail = f"; statcast joined {matched:,}/{total:,} ({matched / total * 100:.1f}%)"
        weather = ""
        if self.conditions is not None:
            c = self.conditions
            weather = (
                f"; conditions {c.with_weather:,}/{c.games:,} with weather, "
                f"{c.with_wind_vector:,} with a park-relative wind"
            )
        sun = ""
        if self.solar:
            positioned = sum(r.computed for r in self.solar.values())
            daylight = sum(r.daylight for r in self.solar.values())
            sun = f"; solar {positioned:,} events positioned, {daylight:,} in daylight"
        flight = f"; carry indexed for {self.carry.get('obs', 0):,} games" if self.carry else ""
        return (
            f"{parts}{flight}; {self.unparsed_wind} unparsed wind, "
            f"{self.uncertain_roof} uncertain roof, "
            f"{len(set(self.unmatched_venues))} unmatched venues{tail}{weather}{sun}"
        )


def _text(value: Any) -> str | None:
    """A raw feed string, or None where the frame holds a missing value.

    A string column with a gap comes out of a DataFrame as NaN, which is a float,
    and the weather parser rightly expects a string or nothing.
    """
    return value if isinstance(value, str) else None


def build_games(
    bronze_games: pd.DataFrame, settings: Settings | None = None
) -> tuple[pd.DataFrame, SilverReport]:
    """Clean the game table: parse weather, derive roof state, join the park.

    Args:
        bronze_games: The bronze games table.
        settings: Settings override.

    Returns:
        ``(frame, report)``.
    """
    report = SilverReport()
    if bronze_games.empty:
        return pd.DataFrame(), report

    stadiums = load_stadiums(settings=settings)
    by_venue = {s.mlb_venue_id: s for s in stadiums if s.mlb_venue_id is not None}

    rows: list[dict[str, Any]] = []
    for record in bronze_games.to_dict(orient="records"):
        venue_id = record.get("venue_id")
        park = by_venue.get(int(venue_id)) if pd.notna(venue_id) else None
        if park is None and pd.notna(venue_id):
            report.unmatched_venues.append(int(venue_id))

        reading = parse_weather(
            {
                "condition": _text(record.get("weather_condition_raw")),
                "temp": _text(record.get("weather_temp_raw")),
                "wind": _text(record.get("weather_wind_raw")),
            },
            park.roof_type if park else None,
            game_pk=record.get("game_pk"),
        )
        if reading.wind.raw and not reading.wind.parsed:
            report.unparsed_wind += 1
        if reading.roof_state is not None and not reading.roof_state_certain:
            report.uncertain_roof += 1

        season = record.get("season")
        rows.append(
            {
                "game_pk": record.get("game_pk"),
                "season": season,
                "game_type": record.get("game_type"),
                "official_date": record.get("official_date"),
                "first_pitch_utc": record.get("first_pitch_utc") or record.get("game_datetime_utc"),
                "day_night": record.get("day_night"),
                "status_detailed": record.get("status_detailed"),
                "park_id": park.park_id if park else None,
                "venue_id": venue_id,
                "venue_name": record.get("venue_name"),
                "timezone": park.timezone if park else None,
                "latitude_deg": park.latitude_deg if park else None,
                "longitude_deg": park.longitude_deg if park else None,
                "elevation_m": park.elevation_m if park else None,
                "center_field_bearing_deg": (park.center_field_bearing_deg if park else None),
                "surface": park.surface if park else None,
                "home_team_id": record.get("home_team_id"),
                "away_team_id": record.get("away_team_id"),
                "home_team_abbr": record.get("home_team_abbr"),
                "away_team_abbr": record.get("away_team_abbr"),
                "home_runs_scored": record.get("home_runs_scored"),
                "away_runs_scored": record.get("away_runs_scored"),
                "attendance": record.get("attendance"),
                "duration_minutes": record.get("duration_minutes"),
                "weather_condition": reading.condition_key,
                "weather_condition_raw": reading.condition_raw,
                "weather_condition_known": reading.is_known_condition,
                "temp_f": reading.temp_f,
                "wind_speed_mph": reading.wind.speed_mph,
                "wind_direction_key": reading.wind.direction_key,
                "wind_out_to_center_mph": reading.wind.out_to_center_mph,
                "wind_cross_l_to_r_mph": reading.wind.cross_l_to_r_mph,
                "wind_raw": reading.wind.raw,
                "wind_parsed": reading.wind.parsed,
                "roof_state": reading.roof_state,
                "roof_state_certain": reading.roof_state_certain,
                "abs_regime": (
                    "abs_challenge"
                    if season and int(season) >= get_settings().abs_regime_start_season
                    else "pre_abs"
                ),
                "abs_home_remaining_end": record.get("abs_home_remaining"),
                "abs_away_remaining_end": record.get("abs_away_remaining"),
                "abs_home_used_failed": record.get("abs_home_used_failed"),
                "abs_away_used_failed": record.get("abs_away_used_failed"),
            }
        )

    frame = pd.DataFrame(rows)
    report.rows["games"] = len(frame)
    return frame, report


_BASE_FIELDS = ("post_on_first_id", "post_on_second_id", "post_on_third_id")


def build_plate_appearances(bronze_plays: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the state each plate appearance *started* from.

    The feed publishes the state a plate appearance ended in. A model of what
    happened during it needs the state it began with, and the two differ by
    exactly the event being modelled -- using the end state is a textbook leak.

    Derived here:
        * bases occupied and outs before the plate appearance
        * score before, and the batting team's margin
        * times the batter has faced this pitcher in this game
    """
    if bronze_plays.empty:
        return pd.DataFrame()

    plays = bronze_plays.sort_values(["game_pk", "at_bat_index"]).to_dict(orient="records")
    out: list[dict[str, Any]] = []

    state_key: tuple[Any, ...] | None = None
    on_first: Any = None
    on_second: Any = None
    on_third: Any = None
    outs_before = 0
    home_score = away_score = 0
    faced: dict[tuple[Any, Any, Any], int] = {}

    for play in plays:
        half_key = (play.get("game_pk"), play.get("inning"), play.get("half_inning"))
        if half_key != state_key:
            state_key = half_key
            on_first = on_second = on_third = None
            outs_before = 0

        if play.get("game_pk") != (out[-1]["game_pk"] if out else None):
            home_score = away_score = 0
            faced = {}

        is_top = bool(play.get("is_top_inning"))
        batting_is_home = not is_top
        batter_score_before = home_score if batting_is_home else away_score
        fielding_score_before = away_score if batting_is_home else home_score

        matchup_key = (play.get("game_pk"), play.get("batter_id"), play.get("pitcher_id"))
        times_through = faced.get(matchup_key, 0) + 1
        faced[matchup_key] = times_through

        out.append(
            {
                "game_pk": play.get("game_pk"),
                "at_bat_index": play.get("at_bat_index"),
                "inning": play.get("inning"),
                "half_inning": play.get("half_inning"),
                "is_top_inning": is_top,
                "batting_side": "away" if is_top else "home",
                "batter_id": play.get("batter_id"),
                "pitcher_id": play.get("pitcher_id"),
                "bat_side": play.get("bat_side"),
                "pitch_hand": play.get("pitch_hand"),
                "handedness_matchup": _handedness(play.get("bat_side"), play.get("pitch_hand")),
                "event": play.get("event"),
                "event_type": play.get("event_type"),
                "rbi": play.get("rbi"),
                "is_out": play.get("is_out"),
                "on_first_before": on_first,
                "on_second_before": on_second,
                "on_third_before": on_third,
                "runners_on_before": sum(
                    1 for b in (on_first, on_second, on_third) if b is not None
                ),
                "base_state_before": _base_state(on_first, on_second, on_third),
                "outs_before": outs_before,
                "base_out_state_before": (
                    f"{_base_state(on_first, on_second, on_third)}_{outs_before}out"
                ),
                "batting_score_before": batter_score_before,
                "fielding_score_before": fielding_score_before,
                "score_margin_before": batter_score_before - fielding_score_before,
                "times_through_order": times_through,
                "balls_end": play.get("balls_end"),
                "strikes_end": play.get("strikes_end"),
                "outs_after": play.get("outs_end"),
                "home_score_after": play.get("home_score_after"),
                "away_score_after": play.get("away_score_after"),
                "start_time_utc": play.get("start_time_utc"),
                "end_time_utc": play.get("end_time_utc"),
            }
        )

        on_first = play.get("post_on_first_id")
        on_second = play.get("post_on_second_id")
        on_third = play.get("post_on_third_id")
        on_first = None if pd.isna(on_first) else on_first
        on_second = None if pd.isna(on_second) else on_second
        on_third = None if pd.isna(on_third) else on_third
        outs_before = int(play.get("outs_end") or 0)
        home_score = int(play.get("home_score_after") or home_score)
        away_score = int(play.get("away_score_after") or away_score)

    return pd.DataFrame(out)


def _base_state(first: Any, second: Any, third: Any) -> str:
    """Three-character occupancy code, e.g. ``1_3`` for first and third."""
    return "".join(
        [
            "1" if first is not None else "_",
            "2" if second is not None else "_",
            "3" if third is not None else "_",
        ]
    )


def _handedness(bat: Any, pitch: Any) -> str | None:
    """``lhb_rhp`` style matchup key, or None if either side is unknown."""
    if not bat or not pitch:
        return None
    return f"{str(bat).lower()}hb_{str(pitch).lower()}hp"


def build_pitches(
    bronze_pitches: pd.DataFrame,
    bronze_challenges: pd.DataFrame,
    plate_appearances: pd.DataFrame,
) -> pd.DataFrame:
    """Pitch-level silver: ABS zone geometry plus challenge state before the pitch.

    Two derivations that only work by walking the game in order:

    * **challenges remaining, per side, before this pitch.** The feed gives
      end-of-game totals. A batter deciding whether to challenge an edge call
      is acting on the state at that moment, and a club with none left has to
      accept the call.
    * **the call as the umpire made it.** The published call is the one that
      finally stood. On a challenged pitch that was overturned, the umpire's
      own call was the opposite, and using the published one measures
      post-challenge accuracy.

    Args:
        bronze_pitches: The bronze pitches table.
        bronze_challenges: The bronze challenges table.
        plate_appearances: Silver plate appearances, for game-state context.

    Returns:
        The silver pitch table.
    """
    if bronze_pitches.empty:
        return pd.DataFrame()

    overturned_by_play: dict[Any, bool] = {}
    original_by_play: dict[Any, Any] = {}
    challenge_side_by_play: dict[Any, Any] = {}
    if not bronze_challenges.empty:
        for row in bronze_challenges.to_dict(orient="records"):
            key = row.get("play_id")
            if key is None:
                continue
            overturned_by_play[key] = bool(row.get("is_overturned"))
            original_by_play[key] = row.get("original_call_code")
            challenge_side_by_play[key] = row.get("challenge_side")

    pa_context = {}
    if not plate_appearances.empty:
        for row in plate_appearances.to_dict(orient="records"):
            pa_context[(row["game_pk"], row["at_bat_index"])] = row

    frame = bronze_pitches.sort_values(["game_pk", "at_bat_index", "pitch_number"]).to_dict(
        orient="records"
    )

    out: list[dict[str, Any]] = []
    current_game: Any = None
    ledger = ChallengeLedger()

    for pitch in frame:
        game_pk = pitch.get("game_pk")
        if game_pk != current_game:
            current_game = game_pk
            ledger = ChallengeLedger()
        ledger.advance_to(pitch.get("inning"))

        context = pa_context.get((game_pk, pitch.get("at_bat_index")), {})
        batting_side = context.get("batting_side")
        fielding_side = (
            "home" if batting_side == "away" else "away" if batting_side == "home" else None
        )

        play_id = pitch.get("play_id")
        was_challenged = bool(overturned_by_play) and play_id in overturned_by_play
        overturned = overturned_by_play.get(play_id)
        umpire_call = original_by_play.get(play_id) if was_challenged else pitch.get("call_code")

        plate_x = pitch.get("plate_x_ft")
        plate_z = pitch.get("plate_z_ft")
        zone_top = pitch.get("strike_zone_top_ft")
        zone_bottom = pitch.get("strike_zone_bottom_ft")
        half_width_ft = ABS_ZONE_WIDTH_IN / 2.0 / INCHES_PER_FOOT

        in_zone = _in_abs_zone(plate_x, plate_z, zone_top, zone_bottom, half_width_ft)
        edge_in = _distance_from_zone_edge_in(
            plate_x, plate_z, zone_top, zone_bottom, half_width_ft
        )

        out.append(
            {
                **{
                    k: pitch.get(k)
                    for k in (
                        "game_pk",
                        "at_bat_index",
                        "pitch_number",
                        "play_id",
                        "inning",
                        "half_inning",
                        "batter_id",
                        "pitcher_id",
                        "bat_side",
                        "pitch_hand",
                        "balls_before",
                        "strikes_before",
                        "outs_before",
                        "call_code",
                        "call_description",
                        "is_strike",
                        "is_ball",
                        "is_in_play",
                        "pitch_type_code",
                        "pitch_type_description",
                        "start_speed_mph",
                        "end_speed_mph",
                        "plate_x_ft",
                        "plate_z_ft",
                        "strike_zone_top_ft",
                        "strike_zone_bottom_ft",
                        "release_pos_x_ft",
                        "release_pos_z_ft",
                        "extension_ft",
                        "spin_rate_rpm",
                        "spin_direction_deg",
                        "break_vertical_induced_in",
                        "break_horizontal_in",
                        "plate_time_s",
                        "zone",
                        "launch_speed_mph",
                        "launch_angle_deg",
                        "total_distance_ft",
                        "hit_trajectory",
                        "hit_coord_x",
                        "hit_coord_y",
                        "start_time_utc",
                    )
                },
                "count_before": f"{pitch.get('balls_before')}-{pitch.get('strikes_before')}",
                "count_valid": _count_is_valid(
                    pitch.get("balls_before"), pitch.get("strikes_before")
                ),
                "batting_side": batting_side,
                "fielding_side": fielding_side,
                "times_through_order": context.get("times_through_order"),
                "base_out_state_before": context.get("base_out_state_before"),
                "score_margin_before": context.get("score_margin_before"),
                "handedness_matchup": context.get("handedness_matchup"),
                "speed_loss_mph": _speed_loss(
                    pitch.get("start_speed_mph"), pitch.get("end_speed_mph")
                ),
                "in_abs_zone": in_zone,
                "distance_from_zone_edge_in": edge_in,
                "zone_region": _zone_region(
                    plate_x, plate_z, zone_top, zone_bottom, half_width_ft, edge_in
                ),
                "challenges_remaining_batting": (
                    None if batting_side is None else ledger.remaining[batting_side]
                ),
                "challenges_remaining_fielding": (
                    None if fielding_side is None else ledger.remaining[fielding_side]
                ),
                "was_challenged": was_challenged,
                "challenge_overturned": overturned,
                "challenge_side": challenge_side_by_play.get(play_id),
                "umpire_call_code": umpire_call,
                "call_stood": (None if not was_challenged else not bool(overturned)),
            }
        )

        if was_challenged and overturned is False:
            side = challenge_side_by_play.get(play_id)
            if side is not None:
                ledger.spend(side)

    return pd.DataFrame(out)


def _count_is_valid(balls: Any, strikes: Any) -> bool | None:
    """Whether the count is one a batter can actually face.

    Three strikes or four balls ends the plate appearance, so a pitch thrown
    at 0-3 means the feed's own count disagrees with its own outcome.
    """
    if balls is None or strikes is None or pd.isna(balls) or pd.isna(strikes):
        return None
    return bool(0 <= int(balls) <= 3 and 0 <= int(strikes) <= 2)


def _speed_loss(start: Any, end: Any) -> float | None:
    """Release-to-plate speed loss, mph.

    Both ends are measured over a fixed distance, which makes this the
    cleanest direct drag measurement in the dataset and a good validation
    target for the physics engine.
    """
    if start is None or end is None or pd.isna(start) or pd.isna(end):
        return None
    return float(start) - float(end)


def _in_abs_zone(
    plate_x: Any, plate_z: Any, top: Any, bottom: Any, half_width_ft: float
) -> bool | None:
    """Whether the ball's centre is inside the ABS rectangle.

    Centre-based, with no ball-radius buffer. Whether the published rule
    buffers by the ball radius is a Phase 9 question; this column states a
    geometry that is unambiguous, and the buffered variant is derivable from
    ``distance_from_zone_edge_in``.
    """
    values = (plate_x, plate_z, top, bottom)
    if any(v is None or pd.isna(v) for v in values):
        return None
    return bool(
        abs(float(plate_x)) <= half_width_ft and float(bottom) <= float(plate_z) <= float(top)
    )


def _distance_from_zone_edge_in(
    plate_x: Any, plate_z: Any, top: Any, bottom: Any, half_width_ft: float
) -> float | None:
    """Signed distance from the nearest zone edge, inches. Positive is inside."""
    values = (plate_x, plate_z, top, bottom)
    if any(v is None or pd.isna(v) for v in values):
        return None

    horizontal = half_width_ft - abs(float(plate_x))
    vertical = min(float(top) - float(plate_z), float(plate_z) - float(bottom))
    return round(min(horizontal, vertical) * INCHES_PER_FOOT, 3)


def _zone_region(
    plate_x: Any, plate_z: Any, top: Any, bottom: Any, half_width_ft: float, edge_in: Any
) -> str | None:
    """Which part of the zone the pitch is in, matching the catalog's bins.

    The edge band is one ball radius, about 1.45 inches, either side of a
    boundary. Challenge and framing effects live entirely in the edge bins;
    whole-zone accuracy is dominated by easy calls.
    """
    if edge_in is None or any(v is None or pd.isna(v) for v in (plate_x, plate_z, top, bottom)):
        return None

    ball_radius_in = 1.45
    if edge_in > ball_radius_in:
        return "heart"
    if edge_in < -ball_radius_in:
        return "chase"

    horizontal_slack = half_width_ft - abs(float(plate_x))
    top_slack = float(top) - float(plate_z)
    bottom_slack = float(plate_z) - float(bottom)
    nearest = min(horizontal_slack, top_slack, bottom_slack)
    if nearest == horizontal_slack:
        return "edge_side"
    return "edge_top" if nearest == top_slack else "edge_bottom"


DISENGAGEMENT_KINDS: tuple[str, ...] = ("pickoff", "stepoff", "no_pitch")
"""Non-pitch events where the pitcher interrupts his own delivery.

These live in `bronze.actions` already -- `parse_actions` keeps every playEvent
that is not a pitch -- but they arrive with a null `event_type`, because the
feed only types one when it RESOLVES a play. A pickoff throw that nobody was
out on is typed as nothing at all, which is why a query on `event_type` finds
about a hundred of them in a season and a query on `event_kind` finds nine
thousand.

Base is parsed out of the description ("Pickoff Attempt 1B"), which is the only
place it appears.
"""


def build_disengagements(bronze_actions: pd.DataFrame) -> pd.DataFrame:
    """Pickoffs, step-offs and other interruptions, typed and given a base.

    Derived from bronze rather than re-parsed from raw: the rows are already
    there and complete. What they lack is a usable shape.

    NOT merged into `pitches`. They are not pitches, and adding them would
    corrupt every per-pitch denominator in the project -- swing rate, called
    strike rate, the lot.
    """
    if bronze_actions.empty or "event_kind" not in bronze_actions.columns:
        return pd.DataFrame()

    frame = bronze_actions[bronze_actions["event_kind"].isin(DISENGAGEMENT_KINDS)].copy()
    if frame.empty:
        return frame

    description = frame["description"].fillna("").astype(str)
    base = description.str.extract(r"(\d)B\b", expand=False)
    frame["base"] = pd.to_numeric(base, errors="coerce").astype("Int64")
    frame["kind"] = frame["event_kind"].astype(str)

    keep = [
        c
        for c in (
            "game_pk",
            "at_bat_index",
            "event_index",
            "inning",
            "half_inning",
            "kind",
            "base",
            "player_id",
            "description",
            "start_time_utc",
        )
        if c in frame.columns
    ]
    out = frame[keep].reset_index(drop=True)
    log.info(
        "disengagements_built",
        rows=len(out),
        pickoffs=int((out["kind"] == "pickoff").sum()),
        stepoffs=int((out["kind"] == "stepoff").sum()),
        with_base=int(out["base"].notna().sum()),
    )
    return out


SILVER_TABLES: tuple[str, ...] = (
    "games",
    "plate_appearances",
    "pitches",
    "challenges",
    "game_conditions",
    "disengagements",
)

STATCAST_CARRY: tuple[str, ...] = (
    "estimated_ba_using_speedangle",
    "estimated_slg_using_speedangle",
    "estimated_woba_using_speedangle",
    "woba_value",
    "woba_denom",
    "babip_value",
    "iso_value",
    "launch_speed_angle",
    "hyper_speed",
    "hc_x",
    "hc_y",
    "bb_type",
    "bat_speed",
    "swing_length",
    "attack_angle",
    "attack_direction",
    "swing_path_tilt",
    "if_fielding_alignment",
    "of_fielding_alignment",
    "fielder_2",
    "delta_run_exp",
    "delta_home_win_exp",
    "delta_pitcher_run_exp",
    "home_win_exp",
    "arm_angle",
    "effective_speed",
    "pitcher_days_since_prev_game",
    "batter_days_since_prev_game",
    "events",
    "description",
    "pitch_name",
    "release_speed",
)

STATCAST_JOIN_KEYS: tuple[str, ...] = ("game_pk", "at_bat_index", "pitch_number")

STATCAST_READ_COLUMNS: tuple[str, ...] = (
    "game_pk",
    "at_bat_index",
    "at_bat_number",
    "pitch_number",
    "tracked_pitch_number",
    "is_automatic",
    *STATCAST_CARRY,
)
"""Columns the silver join reads back from bronze.

Bronze keeps all 110 columns, because bronze is 1:1 with raw and a column
nobody wants today may be the one that matters in Phase 8. Silver reads only
what it carries forward.
"""

HC_ORIGIN_X = 125.42
HC_ORIGIN_Y = 198.27


def spray_angles(
    hc_x: pd.Series, hc_y: pd.Series, bat_side: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Horizontal angle off the bat, in two forms.

    Returns both because they answer different questions and mixing them up
    destroys the signal either way:

    ``spray_angle_deg``
        Signed toward the right-field side, positive to the right. This is the
        one that pairs with wind, because a crosswind pushes toward one side of
        the park regardless of who is batting.

    ``spray_angle_pull_deg``
        Signed toward the batter's pull side, positive when pulled. This is the
        one that pairs with batter tendency. Unsigned, left-handed and
        right-handed pull average to roughly zero and the tendency disappears.

    Args:
        hc_x: Statcast hit coordinate, x.
        hc_y: Statcast hit coordinate, y.
        bat_side: Batter handedness, ``L`` or ``R``.

    Returns:
        ``(spray_angle_deg, spray_angle_pull_deg)``.
    """
    x = pd.to_numeric(hc_x, errors="coerce")
    y = pd.to_numeric(hc_y, errors="coerce")
    raw = pd.Series(
        np.degrees(np.arctan2(x - HC_ORIGIN_X, HC_ORIGIN_Y - y)),
        index=x.index,
        dtype="Float64",
    )

    side = bat_side.astype("string")
    pull = raw.where(side == "L", -raw)
    pull = pull.where(side.isin(["L", "R"]))
    return raw, pull


def join_statcast(
    pitches: pd.DataFrame, statcast: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach Statcast columns to the silver pitch table.

    The join is on the REALIGNED pitch number, not Savant's own. Savant emits
    a row for every awarded call -- four per intentional walk, one per
    pitch-clock violation -- and counts them in ``pitch_number``, while GUMBO
    emits none. From the first awarded call in a plate appearance the two
    numberings diverge, and joining on Savant's number attaches the wrong
    pitch's expected stats to everything after it.

    Args:
        pitches: Silver pitches.
        statcast: Bronze Statcast, already carrying ``tracked_pitch_number``.

    Returns:
        ``(frame, stats)`` where stats reports join coverage.
    """
    if pitches.empty:
        return pitches, {}
    if statcast.empty:
        log.warning("statcast_absent", detail="pitches carry no expected stats")
        blank = pitches.copy()
        for column in STATCAST_CARRY:
            blank[column] = None
        blank["statcast_matched"] = False
        return blank, {"pitches": len(pitches), "matched": 0, "statcast_rows": 0}

    tracked = statcast[statcast["tracked_pitch_number"].notna()].copy()
    tracked["pitch_number"] = tracked["tracked_pitch_number"].astype("int64")
    tracked["at_bat_index"] = tracked["at_bat_index"].astype("int64")
    tracked["game_pk"] = tracked["game_pk"].astype("int64")

    carry = [c for c in STATCAST_CARRY if c in tracked.columns]
    right = tracked[[*STATCAST_JOIN_KEYS, *carry]].rename(
        columns={c: f"sc_{c}" for c in ("events", "description", "pitch_name", "release_speed")}
    )

    duplicates = int(right.duplicated(list(STATCAST_JOIN_KEYS)).sum())
    if duplicates:
        log.error("statcast_duplicate_keys", count=duplicates)
        right = right.drop_duplicates(list(STATCAST_JOIN_KEYS))

    right = right.assign(statcast_matched=True)
    merged = pitches.merge(right, on=list(STATCAST_JOIN_KEYS), how="left")
    merged["statcast_matched"] = merged["statcast_matched"].fillna(False).astype(bool)

    if "hc_x" in merged.columns and "bat_side" in merged.columns:
        merged["spray_angle_deg"], merged["spray_angle_pull_deg"] = spray_angles(
            merged["hc_x"], merged["hc_y"], merged["bat_side"]
        )

    probe = "estimated_woba_using_speedangle"
    matched = int(merged["statcast_matched"].sum())
    stats = {
        "pitches": len(pitches),
        "statcast_rows": len(statcast),
        "awarded_calls": int(statcast["is_automatic"].astype(bool).sum()),
        "matched": matched,
        "unmatched": len(pitches) - matched,
        "with_expected": int(merged[probe].notna().sum()) if probe in merged else 0,
        "duplicate_keys": duplicates,
    }
    log.info("statcast_joined", **stats)
    return merged, stats


def build_silver(
    bronze: dict[str, pd.DataFrame] | None = None,
    settings: Settings | None = None,
    *,
    write: bool = True,
) -> tuple[SilverReport, dict[str, pd.DataFrame]]:
    """Build every silver table from bronze.

    Args:
        bronze: Bronze frames, or None to read them from disk.
        settings: Settings override.
        write: Write Parquet. Off for a dry run.

    Returns:
        ``(report, frames)``.
    """
    resolved = settings or get_settings()

    source = bronze or {
        name: read_table("bronze", name, resolved)
        for name in ("games", "plays", "pitches", "challenges", "actions")
    }

    games, report = build_games(source.get("games", pd.DataFrame()), resolved)
    plate_appearances = build_plate_appearances(source.get("plays", pd.DataFrame()))
    pitches = build_pitches(
        source.get("pitches", pd.DataFrame()),
        source.get("challenges", pd.DataFrame()),
        plate_appearances,
    )

    statcast = source.get("statcast")
    if statcast is None:
        statcast = read_table("bronze", "statcast", resolved, columns=STATCAST_READ_COLUMNS)
    pitches, report.statcast = join_statcast(pitches, statcast)
    challenges = _enrich_challenges(source.get("challenges", pd.DataFrame()), games)

    weather = source.get("weather")
    if weather is None:
        weather = read_table("bronze", "weather", resolved)
    parks = stadium_index(settings=resolved)
    conditions, report.conditions = build_game_conditions(games, weather, parks)

    park_by_game = games[["game_pk", "park_id"]]
    if not plate_appearances.empty:
        plate_appearances = plate_appearances.merge(park_by_game, on="game_pk", how="left")
        plate_appearances, report.solar["plate_appearances"] = attach_solar(
            plate_appearances, parks, timestamp_column="start_time_utc"
        )
    if not pitches.empty:
        pitches = pitches.merge(park_by_game, on="game_pk", how="left")
        pitches, report.solar["pitches"] = attach_solar(
            pitches, parks, timestamp_column="start_time_utc"
        )
    if not conditions.empty:
        conditions, report.solar["game_conditions"] = attach_solar(
            conditions, parks, timestamp_column="first_pitch_utc"
        )
        conditions = apply_playing_environment(conditions, report.conditions)
        conditions, report.carry = attach_carry(conditions)

    frames = {
        "games": games,
        "plate_appearances": plate_appearances,
        "pitches": pitches,
        "challenges": challenges,
        "game_conditions": conditions,
        "disengagements": build_disengagements(source.get("actions", pd.DataFrame())),
    }

    for name, frame in frames.items():
        report.rows[name] = len(frame)
        if write and not frame.empty:
            path = write_table(frame, "silver", name, settings=resolved)
            report.written[name] = str(path)

    log.info("silver_built", **report.rows)
    return report, frames


SILVER_TABLES = (
    "games",
    "plate_appearances",
    "pitches",
    "challenges",
    "game_conditions",
    "disengagements",
)


def build_silver_by_season(
    settings: Settings | None = None, *, write: bool = True
) -> dict[int, SilverReport]:
    """Build silver one season at a time, one file per season per table.

    Everything silver does happens within a season: rebuilding game state,
    joining Statcast, attaching weather. Building all seasons at once held
    every pitch of every season in memory at the same moment, about 5.6 GB a
    season at peak, which does not fit six seasons on this machine.
    """
    resolved = settings or get_settings()
    listed = read_table("bronze", "games", resolved, columns=("DISTINCT season",))
    seasons = sorted(int(x) for x in listed["season"].dropna()) if not listed.empty else []
    if write:
        for name in SILVER_TABLES:
            clear_table("silver", name, resolved)
    reports: dict[int, SilverReport] = {}
    for season in seasons:
        games = read_table("bronze", "games", resolved, where=f"season = {season}")
        ids = ", ".join(str(int(x)) for x in games["game_pk"])
        in_season = f"game_pk IN ({ids})"
        bronze = {
            "games": games,
            **{
                name: read_table("bronze", name, resolved, where=in_season)
                for name in ("plays", "pitches", "challenges", "actions")
            },
            "statcast": read_table(
                "bronze", "statcast", resolved, columns=STATCAST_READ_COLUMNS, where=in_season
            ),
            "weather": read_table(
                "bronze", "weather", resolved, where=f"year(valid_time_utc) = {season}"
            ),
        }
        report, frames = build_silver(bronze, resolved, write=False)
        if write:
            for name, frame in frames.items():
                if not frame.empty:
                    write_table_part(frame, "silver", name, str(season), resolved)
                    report.written[name] = name
        reports[season] = report
        log.info("silver_season_built", season=season, **report.rows)
    return reports


def _enrich_challenges(challenges: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Attach park and date context to each challenge."""
    if challenges.empty:
        return challenges
    if games.empty:
        return challenges.copy()

    context = games[["game_pk", "park_id", "official_date", "season", "roof_state"]]
    return challenges.merge(context, on="game_pk", how="left")
