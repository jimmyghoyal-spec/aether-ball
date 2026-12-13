"""Build the gold feature store from silver.

TWO IMPLEMENTATIONS OF THE SAME THING
-------------------------------------
``rolling.py`` holds the *definition* of every rolling feature: one function
per feature, each taking ``as_of``, each registered and therefore each covered
by the leakage suite. Those functions are the specification.

This module holds the *implementation*. Calling a definition once per entity
per game would be quadratic -- 170,000 plate appearances against a filter over
the whole season -- so the aggregates are computed by expanding sums over
games in time order and shifted back by one game.

That shift is the entire leak-prevention mechanism, and the two paths must
agree. ``parse/verify.py`` checks a sample of entities against the registered
definitions; if the fast path ever drifts, the definitions win and the check
fails.

WHY THE SHIFT IS BY GAME AND NOT BY EVENT
-----------------------------------------
Shifting by one event would leave the rest of the same game in the window: the
third plate appearance of a game would see the first two. Those have not
happened at the moment a pre-game prediction is made, so the window closes at
the previous game's end, not at the previous plate appearance.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.features import stat_lines
from mlb_env_bot.features.directional_carry import attach_directional_carry
from mlb_env_bot.features.rolling import (
    AT_BAT_EXCLUSIONS,
    MIN_EVENTS_DEFAULT,
    ON_BASE_EVENTS,
    TOTAL_BASES,
)
from mlb_env_bot.features.splits import (
    BATTED_BALL_STATS,
    SplitReport,
    build_condition_splits,
    build_league_splits,
)
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.storage import clear_table, read_table, write_table, write_table_part

log = get_logger(__name__)


@dataclass(slots=True)
class GoldReport:
    """What a gold build produced."""

    rows: dict[str, int] = field(default_factory=dict)
    written: dict[str, str] = field(default_factory=dict)
    feature_coverage: dict[str, float] = field(default_factory=dict)
    splits: SplitReport | None = None

    def describe(self) -> str:
        """One-line human summary."""
        parts = ", ".join(f"{k} {v:,}" for k, v in sorted(self.rows.items()))
        tail = f"; {self.splits.describe()}" if self.splits else ""
        return (parts or "nothing built") + tail


def _attach(
    frame: pd.DataFrame,
    order: pd.DataFrame,
    on: str | list[str] = "game_pk",
    how: str = "inner",
) -> pd.DataFrame:
    """Join context, letting the joined table win on any shared column.

    Silver already carries ``park_id`` on plate appearances, so a plain merge
    produces park_id_x and park_id_y and the next line reaches for a column
    that no longer exists. Dropping the duplicates first keeps one source of
    truth for each.

    Args:
        frame: Left side.
        order: Right side, which wins on shared columns.
        on: Join key or keys.
        how: Merge kind. Use ``left`` where a missing right row must not drop
            the left one -- a pitch with no rolling prior is still a pitch.
    """
    keys = [on] if isinstance(on, str) else list(on)
    overlap = [c for c in order.columns if c not in keys and c in frame.columns]
    return frame.drop(columns=overlap).merge(order, on=keys, how=how)  # type: ignore[arg-type]


def _expanding_prior(
    events: pd.DataFrame,
    entity_column: str,
    game_column: str,
    order_column: str,
    numerators: dict[str, pd.Series],
    appearances: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Prior totals per entity-game, excluding the game itself.

    Aggregates to the entity-game grain, orders the games by first pitch, takes
    a cumulative sum, then shifts it back one game. What lands on a game is
    therefore everything that entity did in every EARLIER game and nothing from
    this one.

    Args:
        events: Event rows.
        entity_column: Column identifying the entity.
        game_column: Column identifying the game.
        order_column: Timestamp that orders games.
        numerators: Name to a per-row series to be summed.
        appearances: Entity-games that must get a row even with no events,
            such as a batter who put nothing in play. Without them that game
            has no prior at all rather than the prior from his earlier games.

    Returns:
        One row per entity-game, carrying ``prior_<name>`` and ``prior_events``.
    """
    frame = events[[entity_column, game_column, order_column]].copy()
    for name, series in numerators.items():
        frame[name] = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy()
    frame["_events"] = 1.0
    if appearances is not None and not appearances.empty:
        padding = appearances[[entity_column, game_column, order_column]].drop_duplicates()
        for name in [*numerators.keys(), "_events"]:
            padding = padding.assign(**{name: 0.0})
        frame = pd.concat([frame, padding], ignore_index=True)

    per_game = (
        frame.groupby([entity_column, game_column, order_column], dropna=False)
        .sum(numeric_only=True)
        .reset_index()
        .sort_values([entity_column, order_column, game_column])
    )

    columns = [*numerators.keys(), "_events"]
    grouped = per_game.groupby(entity_column, dropna=False)[columns]
    prior = grouped.cumsum() - per_game[columns]

    out = per_game[[entity_column, game_column]].copy()
    for name in numerators:
        out[f"prior_{name}"] = prior[name].to_numpy()
    out["prior_events"] = prior["_events"].to_numpy()
    return out


def _safe_rate(
    numerator: pd.Series, denominator: pd.Series, minimum: int = MIN_EVENTS_DEFAULT
) -> pd.Series:
    """A rate, null where there is not enough behind it.

    Mirrors ``rolling._rate``: below the threshold the answer is unknown, not
    zero. A zero would claim the batter had been measured.
    """
    rate = numerator / denominator.where(denominator > 0)
    return rate.where(denominator >= minimum).astype("Float64")


def build_batter_game(
    plate_appearances: pd.DataFrame, pitches: pd.DataFrame, games: pd.DataFrame
) -> pd.DataFrame:
    """One row per batter-game, carrying only what was known before it.

    Every column here is an expanding aggregate over that batter's EARLIER
    games. Nothing from the game itself is in scope, which is what makes the
    row usable as a model input for that game.
    """
    if plate_appearances.empty or games.empty:
        return pd.DataFrame()

    order = games[["game_pk", "first_pitch_utc", "official_date", "season", "park_id"]]
    pa = _attach(plate_appearances, order)
    pa = pa[pa["batter_id"].notna() & pa["first_pitch_utc"].notna()]
    outcomes = pa["event_type"].astype("string")

    counts = _expanding_prior(
        pa,
        "batter_id",
        "game_pk",
        "first_pitch_utc",
        {
            "on_base": outcomes.isin(ON_BASE_EVENTS).astype(float),
            "strikeout": outcomes.isin({"strikeout", "strikeout_double_play"}).astype(float),
            "walk": outcomes.isin({"walk", "intent_walk"}).astype(float),
            "home_run": (outcomes == "home_run").astype(float),
            "at_bat": (~outcomes.isin(AT_BAT_EXCLUSIONS)).astype(float),
            "total_bases": outcomes.map(TOTAL_BASES).fillna(0).astype(float),
        },
    )

    out = counts.rename(columns={"prior_events": "batter_prior_pa"})
    out["batter_obp_prior"] = _safe_rate(out["prior_on_base"], out["batter_prior_pa"])
    out["batter_k_rate_prior"] = _safe_rate(out["prior_strikeout"], out["batter_prior_pa"])
    out["batter_bb_rate_prior"] = _safe_rate(out["prior_walk"], out["batter_prior_pa"])
    out["batter_hr_rate_prior"] = _safe_rate(out["prior_home_run"], out["batter_prior_pa"])
    out["batter_slg_prior"] = _safe_rate(out["prior_total_bases"], out["prior_at_bat"])

    contact = _batted_ball_priors(pitches, order, "batter_id", "batter")
    if not contact.empty:
        out = out.merge(contact, on=["batter_id", "game_pk"], how="left")

    return out.drop(columns=[c for c in out.columns if c.startswith("prior_")])


def _batted_ball_priors(
    pitches: pd.DataFrame, order: pd.DataFrame, entity_column: str, prefix: str
) -> pd.DataFrame:
    """Prior contact-quality aggregates for one entity type."""
    if pitches.empty:
        return pd.DataFrame()

    wanted = [
        entity_column,
        "game_pk",
        "launch_speed_mph",
        "launch_angle_deg",
        "launch_speed_angle",
        "estimated_woba_using_speedangle",
        "start_speed_mph",
    ]
    available = [c for c in wanted if c in pitches.columns]
    frame = _attach(pitches[available], order[["game_pk", "first_pitch_utc"]])
    frame = frame[frame[entity_column].notna()]

    batted = frame[frame["launch_speed_mph"].notna()] if "launch_speed_mph" in frame else frame
    numerators: dict[str, pd.Series] = {}
    if "launch_speed_mph" in batted:
        numerators["exit_velocity"] = batted["launch_speed_mph"]
    if "launch_angle_deg" in batted:
        numerators["launch_angle"] = batted["launch_angle_deg"]
    if "launch_speed_angle" in batted:
        numerators["barrel"] = (
            pd.to_numeric(batted["launch_speed_angle"], errors="coerce") >= 6
        ).astype(float)
    if "estimated_woba_using_speedangle" in batted:
        numerators["xwoba"] = batted["estimated_woba_using_speedangle"]

    if batted.empty or not numerators:
        return pd.DataFrame()

    counts = _expanding_prior(
        batted,
        entity_column,
        "game_pk",
        "first_pitch_utc",
        numerators,
        appearances=frame[[entity_column, "game_pk", "first_pitch_utc"]],
    )
    denominator = counts["prior_events"]
    out = counts[[entity_column, "game_pk"]].copy()
    out[f"{prefix}_prior_batted_balls"] = denominator
    for name, column in (
        ("exit_velocity", f"{prefix}_exit_velocity_prior"),
        ("launch_angle", f"{prefix}_launch_angle_prior"),
        ("barrel", f"{prefix}_barrel_rate_prior"),
        ("xwoba", f"{prefix}_xwoba_prior"),
    ):
        if f"prior_{name}" in counts.columns:
            out[column] = _safe_rate(counts[f"prior_{name}"], denominator)
    return out


def build_pitcher_game(
    plate_appearances: pd.DataFrame, pitches: pd.DataFrame, games: pd.DataFrame
) -> pd.DataFrame:
    """One row per pitcher-game, carrying only what was known before it."""
    if plate_appearances.empty or games.empty:
        return pd.DataFrame()

    order = games[["game_pk", "first_pitch_utc"]]
    pa = _attach(plate_appearances, order)
    pa = pa[pa["pitcher_id"].notna() & pa["first_pitch_utc"].notna()]
    outcomes = pa["event_type"].astype("string")

    counts = _expanding_prior(
        pa,
        "pitcher_id",
        "game_pk",
        "first_pitch_utc",
        {
            "strikeout": outcomes.isin({"strikeout", "strikeout_double_play"}).astype(float),
            "walk": outcomes.isin({"walk", "intent_walk"}).astype(float),
            "home_run": (outcomes == "home_run").astype(float),
        },
    )
    out = counts.rename(columns={"prior_events": "pitcher_prior_batters"})
    out["pitcher_k_rate_prior"] = _safe_rate(out["prior_strikeout"], out["pitcher_prior_batters"])
    out["pitcher_bb_rate_prior"] = _safe_rate(out["prior_walk"], out["pitcher_prior_batters"])
    out["pitcher_hr_rate_prior"] = _safe_rate(out["prior_home_run"], out["pitcher_prior_batters"])

    contact = _batted_ball_priors(pitches, order, "pitcher_id", "pitcher")
    if not contact.empty:
        out = out.merge(contact, on=["pitcher_id", "game_pk"], how="left")

    return out.drop(columns=[c for c in out.columns if c.startswith("prior_")])


def build_park_game(
    plate_appearances: pd.DataFrame, conditions: pd.DataFrame, games: pd.DataFrame
) -> pd.DataFrame:
    """One row per park-game, carrying only what that park had done before."""
    if plate_appearances.empty or games.empty:
        return pd.DataFrame()

    order = games[["game_pk", "first_pitch_utc", "park_id"]]
    pa = _attach(plate_appearances, order)
    pa = pa[pa["park_id"].notna() & pa["first_pitch_utc"].notna()]
    outcomes = pa["event_type"].astype("string")

    counts = _expanding_prior(
        pa,
        "park_id",
        "game_pk",
        "first_pitch_utc",
        {"home_run": (outcomes == "home_run").astype(float)},
    )
    out = counts.rename(columns={"prior_events": "park_prior_pa"})
    out["park_hr_rate_prior"] = _safe_rate(out["prior_home_run"], out["park_prior_pa"], 200)

    if not conditions.empty and "obs_carry_index" in conditions.columns:
        carry = _attach(conditions, order)
        carry = carry[carry["park_id"].notna()]
        carry_counts = _expanding_prior(
            carry,
            "park_id",
            "game_pk",
            "first_pitch_utc",
            {"carry": carry["obs_carry_index"]},
        )
        carry_counts["park_carry_index_prior"] = _safe_rate(
            carry_counts["prior_carry"], carry_counts["prior_events"], 10
        )
        out = out.merge(
            carry_counts[["park_id", "game_pk", "park_carry_index_prior"]],
            on=["park_id", "game_pk"],
            how="left",
        )

    return out.drop(columns=[c for c in out.columns if c.startswith("prior_")])


def build_batted_ball(
    pitches: pd.DataFrame,
    conditions: pd.DataFrame,
    batter_game: pd.DataFrame,
    pitcher_game: pd.DataFrame,
    park_game: pd.DataFrame,
) -> pd.DataFrame:
    """The training grain for the home run model: one row per batted ball.

    Carries three kinds of column, and the distinction matters:

    * **What happened.** Exit velocity, launch angle, the outcome. Measured at
      contact, so upstream of every atmospheric effect.
    * **The conditions.** Air density, park-relative wind, carry index, solar
      geometry. Contemporaneous with the game and known before it in forecast
      form.
    * **What was known beforehand.** Rolling batter, pitcher and park features,
      every one of them an expanding aggregate over earlier games only.

    Environment enters here, at the component-model grain, and nowhere else.
    A game-level multiplier applied later would be the design violation
    CLAUDE.md exists to prevent.
    """
    if pitches.empty:
        return pd.DataFrame()

    batted = pitches[pitches["launch_speed_mph"].notna()].copy()
    if batted.empty:
        return pd.DataFrame()

    keep = [
        c
        for c in (
            "game_pk",
            "at_bat_index",
            "pitch_number",
            "batter_id",
            "pitcher_id",
            "bat_side",
            "pitch_hand",
            "handedness_matchup",
            "inning",
            "half_inning",
            "launch_speed_mph",
            "launch_angle_deg",
            "total_distance_ft",
            "hit_trajectory",
            "launch_speed_angle",
            "spray_angle_deg",
            "spray_angle_pull_deg",
            "estimated_woba_using_speedangle",
            "estimated_ba_using_speedangle",
            "estimated_slg_using_speedangle",
            "if_fielding_alignment",
            "of_fielding_alignment",
            "sc_events",
            "times_through_order",
            "base_out_state_before",
            "score_margin_before",
            "count_before",
            "sun_altitude_deg",
            "sun_relative_to_cf_deg",
            "sun_daylight_state",
            "sun_sector",
        )
        if c in batted.columns
    ]
    out = batted[keep].copy()
    out["is_home_run"] = (out["sc_events"] == "home_run") if "sc_events" in out else False
    out["is_field_out"] = (
        out["sc_events"].isin(BATTER_RETIRED_EVENTS) if "sc_events" in out else False
    )

    condition_columns = [
        c
        for c in (
            "game_pk",
            "park_id",
            "season",
            "official_date",
            "first_pitch_utc",
            "obs_air_density_kg_m3",
            "obs_wind_out_to_center_mph",
            "obs_wind_cross_l_to_r_mph",
            "obs_temp_f",
            "obs_carry_index",
            "fc_air_density_kg_m3",
            "fc_wind_out_to_center_mph",
            "fc_carry_index",
            "env_air_density_kg_m3",
            "env_wind_out_to_center_mph",
            "env_wind_cross_l_to_r_mph",
            "env_temp_f",
            "env_carry_index",
            "env_source",
            "env_roof_closed",
            "roof_state",
            "elevation_m",
            "surface",
            "sun_shadow_length_ratio",
        )
        if c in conditions.columns
    ]
    if condition_columns:
        out = out.merge(conditions[condition_columns], on="game_pk", how="left")

    if not batter_game.empty:
        out = out.merge(batter_game, on=["batter_id", "game_pk"], how="left")
    if not pitcher_game.empty:
        out = out.merge(pitcher_game, on=["pitcher_id", "game_pk"], how="left")
    if not park_game.empty and "park_id" in out.columns:
        out = out.merge(park_game, on=["park_id", "game_pk"], how="left")

    return out


BATTER_RETIRED_EVENTS: frozenset[str] = frozenset(
    {
        "field_out",
        "force_out",
        "grounded_into_double_play",
        "double_play",
        "sac_fly",
        "sac_fly_double_play",
        "sac_bunt",
        "fielders_choice_out",
        "triple_play",
    }
)
"""Outcomes where the batter was retired on a ball in play.

``fielders_choice`` is deliberately absent: the batter reached, and someone
else was put out. ``field_error`` likewise -- the batter reached, and the
defence is the reason. Both would otherwise be scored as fielding successes.
"""

TAKEN_CALLS: frozenset[str] = frozenset({"B", "C", "*B"})
"""Call codes where the batter did not offer.

Ball, called strike, and ball in the dirt. A hit by pitch is excluded: the
umpire never judged the location, so it is not a called-strike decision.
"""

SWING_CALLS: frozenset[str] = frozenset({"F", "S", "X", "D", "E", "T", "W", "L", "M", "O"})
"""Call codes where the batter offered."""

WHIFF_CALLS: frozenset[str] = frozenset({"S", "W", "M"})
"""Swings that missed: swinging strike, blocked swinging strike, missed bunt.

Foul tip is NOT here. A foul tip is contact -- the ball changed direction --
and counting it as a whiff would understate contact rate on exactly the
pitches that are hardest to square up.
"""


def batting_sides(plate_appearances: pd.DataFrame) -> pd.DataFrame:
    """Which side each batter and pitcher was on, per game.

    Derived from the events rather than from the roster. A batter who comes to
    the plate in the top of an inning is on the away side, by the rules of the
    game -- there is no join to get wrong and no lookup to miss.

    The roster route was tried first and was wrong. Lineup rows cover only
    84.5% of batter-games, because pinch hitters and September call-ups are
    not in the posted lineup, and a missing side silently fell through to the
    opposing team. It put 89% of batters on more than one team across the
    season, some on five.

    Returns:
        ``game_pk``, ``player_id``, ``role`` (``batter`` or ``pitcher``) and
        ``side``.
    """
    if plate_appearances.empty or "is_top_inning" not in plate_appearances.columns:
        return pd.DataFrame(columns=["game_pk", "player_id", "role", "side"])

    top = plate_appearances["is_top_inning"].astype("boolean").fillna(False)
    batters = pd.DataFrame(
        {
            "game_pk": plate_appearances["game_pk"],
            "player_id": plate_appearances["batter_id"],
            "role": "batter",
            "side": np.where(top, "away", "home"),
        }
    )
    pitchers = pd.DataFrame(
        {
            "game_pk": plate_appearances["game_pk"],
            "player_id": plate_appearances["pitcher_id"],
            "role": "pitcher",
            "side": np.where(top, "home", "away"),
        }
    )
    both = pd.concat([batters, pitchers], ignore_index=True)
    return both.dropna(subset=["player_id"]).drop_duplicates(
        subset=["game_pk", "player_id", "role"]
    )


def attach_identity(
    frame: pd.DataFrame,
    players: pd.DataFrame,
    sides: pd.DataFrame,
    games: pd.DataFrame,
    id_column: str,
    role: str,
) -> pd.DataFrame:
    """Attach a player's name and the team they played for that game.

    The rolling tables are keyed on numeric ids, which is right for joining
    and useless for looking anything up. Nobody searches for batter 592450.

    Name comes from the game's own roster rather than a season-wide lookup, so
    a player traded mid-season is named correctly in both halves. Team comes
    from the side he actually appeared on, derived in :func:`batting_sides`.

    Where the side cannot be determined the team is left NULL rather than
    guessed, per rule 1: a wrong team is worse than a missing one, because a
    search filtered on it would quietly return the wrong rows.
    """
    if frame.empty or players.empty:
        return frame

    named = players[["game_pk", "player_id", "full_name"]].drop_duplicates(
        subset=["game_pk", "player_id"]
    )
    out = frame.merge(
        named.rename(columns={"player_id": id_column, "full_name": "player_name"}),
        on=["game_pk", id_column],
        how="left",
    )

    if sides.empty or games.empty:
        return out

    mine = sides[sides["role"] == role][["game_pk", "player_id", "side"]]
    out = out.merge(
        mine.rename(columns={"player_id": id_column}),
        on=["game_pk", id_column],
        how="left",
    )
    out = out.merge(
        games[["game_pk", "home_team_abbr", "away_team_abbr"]],
        on="game_pk",
        how="left",
    )
    team = pd.Series(pd.NA, index=out.index, dtype="object")
    team[out["side"] == "home"] = out.loc[out["side"] == "home", "home_team_abbr"]
    team[out["side"] == "away"] = out.loc[out["side"] == "away", "away_team_abbr"]
    out["team_abbr"] = team
    return out.drop(columns=["side", "home_team_abbr", "away_team_abbr"])


def build_pitch_event(
    pitches: pd.DataFrame,
    conditions: pd.DataFrame,
    batter_game: pd.DataFrame,
    pitcher_game: pd.DataFrame,
) -> pd.DataFrame:
    """One row per pitch, carrying what two component models need.

    The called-strike model reads the pitches the batter took; the contact
    model reads the ones he offered at. Both want the same location, movement,
    count and condition columns, so they share one table rather than two that
    could drift apart.

    **The target is the umpire's ORIGINAL call, not the call that stood.** The
    feed publishes the post-challenge call, and in 2026 that is a different
    quantity: a model trained on it measures the challenge system rather than
    the umpire. Phase 2 recovered the original into ``umpire_call_code`` for
    exactly this reason.
    """
    if pitches.empty:
        return pd.DataFrame()

    keep = [
        c
        for c in (
            "game_pk",
            "at_bat_index",
            "pitch_number",
            "batter_id",
            "pitcher_id",
            "bat_side",
            "pitch_hand",
            "handedness_matchup",
            "inning",
            "half_inning",
            "plate_x_ft",
            "plate_z_ft",
            "strike_zone_top_ft",
            "strike_zone_bottom_ft",
            "in_abs_zone",
            "distance_from_zone_edge_in",
            "zone_region",
            "zone",
            "start_speed_mph",
            "spin_rate_rpm",
            "break_vertical_induced_in",
            "break_horizontal_in",
            "release_pos_x_ft",
            "release_pos_z_ft",
            "extension_ft",
            "pitch_type_code",
            "umpire_call_code",
            "call_code",
            "call_stood",
            "balls_before",
            "strikes_before",
            "count_before",
            "count_valid",
            "times_through_order",
            "base_out_state_before",
            "score_margin_before",
            "challenges_remaining_batting",
            "challenges_remaining_fielding",
            "sun_altitude_deg",
            "sun_relative_to_cf_deg",
            "sun_daylight_state",
            "sun_sector",
            "launch_speed_mph",
            "sc_events",
            "launch_angle_deg",
            "spray_angle_deg",
            "spray_angle_pull_deg",
            "launch_speed_angle",
            "woba_value",
            "woba_denom",
            "estimated_woba_using_speedangle",
            "delta_run_exp",
            "sc_description",
        )
        if c in pitches.columns
    ]
    out = pitches[keep].copy()

    out["location_plane"] = "statcast_reported"

    call = out["umpire_call_code"] if "umpire_call_code" in out else out["call_code"]
    out["is_taken"] = call.isin(TAKEN_CALLS)
    out["is_swing"] = call.isin(SWING_CALLS)
    out["is_called_strike"] = call == "C"
    out["is_contact"] = out["is_swing"] & ~call.isin(WHIFF_CALLS)

    condition_columns = [
        c
        for c in (
            "game_pk",
            "park_id",
            "season",
            "official_date",
            "first_pitch_utc",
            "env_air_density_kg_m3",
            "env_wind_out_to_center_mph",
            "env_wind_cross_l_to_r_mph",
            "env_temp_f",
            "env_carry_index",
            "env_roof_closed",
            "roof_state",
            "elevation_m",
            "surface",
            "sun_shadow_length_ratio",
        )
        if c in conditions.columns
    ]
    if condition_columns:
        out = _attach(out, conditions[condition_columns], on="game_pk")

    if not batter_game.empty:
        batters = batter_game.rename(
            columns={"player_name": "batter_name", "team_abbr": "batter_team_abbr"}
        )
        out = _attach(out, batters, on=["batter_id", "game_pk"], how="left")
    if not pitcher_game.empty:
        pitchers = pitcher_game.rename(
            columns={"player_name": "pitcher_name", "team_abbr": "pitcher_team_abbr"}
        )
        out = _attach(out, pitchers, on=["pitcher_id", "game_pk"], how="left")

    if "season" in out.columns:
        start = get_settings().abs_regime_start_season
        out["abs_era"] = (pd.to_numeric(out["season"], errors="coerce") >= start).astype(float)
    return out


def build_batter_season(
    plate_appearances: pd.DataFrame,
    games: pd.DataFrame,
    players: pd.DataFrame,
    sides: pd.DataFrame,
) -> pd.DataFrame:
    """One row per batter per season: the line someone looks up.

    Every other batter table in the store is per game, because that is the
    grain a rolling feature needs. It is the wrong grain for a person: asking
    for Sam Huff returns him sixty-nine times, once for each game, which reads
    as duplicate data rather than as a season.

    This is the table a lookup should open on. It carries the full slash line
    rather than the model's inputs, because "how is he hitting" is answered in
    hits and walks, not in barrel rate.
    """
    if plate_appearances.empty or games.empty:
        return pd.DataFrame()

    dated = plate_appearances.merge(games[["game_pk", "season"]], on="game_pk", how="left")
    lines = stat_lines.batter_lines(dated, ["batter_id", "season"])

    counts = (
        dated.groupby(["batter_id", "season"], observed=True)["game_pk"]
        .nunique()
        .rename("games")
        .reset_index()
    )
    lines = lines.merge(counts, on=["batter_id", "season"], how="left")

    named = players[["game_pk", "player_id", "full_name"]].drop_duplicates(
        subset=["game_pk", "player_id"]
    )
    identity = (
        dated[["game_pk", "batter_id"]]
        .merge(
            named.rename(columns={"player_id": "batter_id", "full_name": "player_name"}),
            on=["game_pk", "batter_id"],
            how="left",
        )
        .dropna(subset=["player_name"])
        .groupby("batter_id", observed=True)["player_name"]
        .agg(lambda s: s.value_counts().index[0])
        .reset_index()
    )
    lines = lines.merge(identity, on="batter_id", how="left")

    if not sides.empty and not games.empty:
        teams = _season_team(dated, sides, games)
        lines = lines.merge(teams, on=["batter_id", "season"], how="left")

    leading = ["player_name", "team_abbr", "season", "games"]
    ordered = [c for c in leading if c in lines.columns]
    return lines[ordered + [c for c in lines.columns if c not in ordered]]


def _season_team(dated: pd.DataFrame, sides: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The club a batter appeared for most in a season.

    Most rather than last, so a September call-up traded in August is listed
    where he actually played.
    """
    batters = sides[sides["role"] == "batter"][["game_pk", "player_id", "side"]]
    joined = (
        dated[["game_pk", "batter_id", "season"]]
        .merge(
            batters.rename(columns={"player_id": "batter_id"}),
            on=["game_pk", "batter_id"],
            how="left",
        )
        .merge(
            games[["game_pk", "home_team_abbr", "away_team_abbr"]],
            on="game_pk",
            how="left",
        )
    )
    team = pd.Series(pd.NA, index=joined.index, dtype="object")
    team[joined["side"] == "home"] = joined.loc[joined["side"] == "home", "home_team_abbr"]
    team[joined["side"] == "away"] = joined.loc[joined["side"] == "away", "away_team_abbr"]
    joined["team_abbr"] = team

    return (
        joined.dropna(subset=["team_abbr"])
        .groupby(["batter_id", "season"], observed=True)["team_abbr"]
        .agg(lambda s: s.value_counts().index[0])
        .reset_index()
    )


PRIOR_PITCH_COLUMNS: tuple[str, ...] = (
    "game_pk",
    "batter_id",
    "pitcher_id",
    "launch_speed_mph",
    "launch_angle_deg",
    "launch_speed_angle",
    "estimated_woba_using_speedangle",
)
"""The only pitch columns the career priors read.

A season of silver pitches is about a hundred columns; the priors need seven.
Reading the narrow slice across every season and the wide one a season at a
time is what keeps the build's memory flat as seasons are added.
"""


def _build_pitch_grain_by_season(
    games: pd.DataFrame,
    conditions: pd.DataFrame,
    batter_game: pd.DataFrame,
    pitcher_game: pd.DataFrame,
    park_game: pd.DataFrame,
    report: GoldReport,
    settings: Settings,
    *,
    write: bool,
) -> tuple[pd.DataFrame, int]:
    """Build batted_ball and pitch_event one season at a time.

    Each season's wide pitches are read, turned into both tables against the
    career priors, written as that season's file and released before the next
    season is read.

    Returns:
        ``(batted_ball over every season, pitch_event row count)``.
    """
    if write:
        clear_table("gold", "batted_ball", settings)
        clear_table("gold", "pitch_event", settings)

    years = pd.to_numeric(games["season"], errors="coerce")
    batted_parts: list[pd.DataFrame] = []
    pitch_rows = 0
    for season in sorted(int(y) for y in years.dropna().unique()):
        ids = ", ".join(str(int(pk)) for pk in games.loc[years == season, "game_pk"])
        pitches = read_table("silver", "pitches", settings, where=f"game_pk IN ({ids})")
        if pitches.empty:
            continue
        batted = attach_directional_carry(
            build_batted_ball(pitches, conditions, batter_game, pitcher_game, park_game)
        )
        pitch_event = build_pitch_event(pitches, conditions, batter_game, pitcher_game)
        del pitches
        for name, frame in (("batted_ball", batted), ("pitch_event", pitch_event)):
            if write and not frame.empty:
                path = write_table_part(frame, "gold", name, str(season), settings)
                report.written[name] = str(path)
        pitch_rows += len(pitch_event)
        batted_parts.append(batted)
        log.info("gold_season_built", season=season, batted=len(batted), pitches=len(pitch_event))
        del pitch_event

    batted_ball = pd.concat(batted_parts, ignore_index=True) if batted_parts else pd.DataFrame()
    return batted_ball, pitch_rows


def build_gold(
    settings: Settings | None = None, *, write: bool = True
) -> tuple[GoldReport, dict[str, pd.DataFrame]]:
    """Build every gold table from silver.

    The per-entity priors are career-to-date, so they are computed once over
    every season from a narrow slice of the pitches. The two pitch-grain
    tables are then built one season at a time against those priors and
    written as one file per season, which bounds memory by a season rather
    than by the archive.

    Args:
        settings: Settings override.
        write: Write Parquet. Off for a dry run.

    Returns:
        ``(report, frames)``. ``pitch_event`` is written but not returned,
        because holding every season of it at once is what this avoids.
    """
    resolved = settings or get_settings()
    report = GoldReport()

    games = read_table("silver", "games", resolved)
    plate_appearances = read_table("silver", "plate_appearances", resolved)
    conditions = read_table("silver", "game_conditions", resolved)
    narrow = read_table("silver", "pitches", resolved, columns=PRIOR_PITCH_COLUMNS)

    if not plate_appearances.empty and "park_id" not in plate_appearances.columns:
        plate_appearances = plate_appearances.merge(
            games[["game_pk", "park_id"]], on="game_pk", how="left"
        )

    batter_game = build_batter_game(plate_appearances, narrow, games)
    pitcher_game = build_pitcher_game(plate_appearances, narrow, games)
    del narrow

    players = read_table(
        "bronze", "players", resolved, columns=("game_pk", "player_id", "full_name")
    )
    sides = batting_sides(plate_appearances)
    batter_game = attach_identity(batter_game, players, sides, games, "batter_id", "batter")
    pitcher_game = attach_identity(pitcher_game, players, sides, games, "pitcher_id", "pitcher")
    park_game = build_park_game(plate_appearances, conditions, games)
    batter_season = build_batter_season(plate_appearances, games, players, sides)
    del plate_appearances, players, sides

    batted_ball, pitch_rows = _build_pitch_grain_by_season(
        games, conditions, batter_game, pitcher_game, park_game, report, resolved, write=write
    )
    report.rows["batted_ball"] = len(batted_ball)
    report.rows["pitch_event"] = pitch_rows

    splits, split_report = build_condition_splits(batted_ball, "batter_id", BATTED_BALL_STATS)
    report.splits = split_report
    league_splits, _ = build_league_splits(batted_ball, BATTED_BALL_STATS)

    frames = {
        "batter_condition_split": splits,
        "league_condition_split": league_splits,
        "batter_game": batter_game,
        "pitcher_game": pitcher_game,
        "park_game": park_game,
        "batter_season": batter_season,
        "game_conditions": conditions,
    }

    for name, frame in frames.items():
        report.rows[name] = len(frame)
        if write and not frame.empty:
            path = write_table(frame, "gold", name, settings=resolved)
            report.written[name] = str(path)

    frames["batted_ball"] = batted_ball
    if not batted_ball.empty:
        for column in ("batter_obp_prior", "pitcher_k_rate_prior", "obs_carry_index"):
            if column in batted_ball.columns:
                report.feature_coverage[column] = float(batted_ball[column].notna().mean())

    log.info("gold_built", **report.rows)
    return report, frames
