"""The frame every player split is computed from.

One row per plate appearance, carrying who batted, what happened, the physical
conditions and the competitive context. Assembled once here so the split
engine, the anomaly screen and the dashboard all read the same thing.
"""

from typing import Final

import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.features.build import batting_sides
from mlb_env_bot.features.context import build_context
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.storage import read_table

log = get_logger(__name__)

CONDITION_COLUMNS: Final[dict[str, str]] = {
    "temp_f": "env_temp_f",
    "air_density_kg_m3": "env_air_density_kg_m3",
    "wind_out_mph": "env_wind_out_to_center_mph",
    "wind_cross_mph": "env_wind_cross_l_to_r_mph",
    "elevation_m": "elevation_m",
    "roof_state": "roof_state",
    "surface": "surface",
    "sun_altitude_deg": "sun_altitude_deg",
    "home_away": "home_away",
    "series_game_number": "series_game_number",
    "series_position": "series_position",
    "is_decider": "is_decider_key",
    "month": "month",
    "day_night": "day_night",
    "handedness_matchup": "handedness_matchup",
    "times_through_order": "times_through_order",
    "base_out_state": "base_out_state_before",
    "score_margin": "score_margin_before",
    "inning": "inning",
}
"""Condition key to the column that holds its values.

Every one of these is either on the plate appearance already, on the game, or
derived without a request. A condition the catalog declares but that has no
column here is simply not offered, rather than filled with a default.
"""


def build_player_events(settings: Settings | None = None) -> pd.DataFrame:
    """Plate appearances with conditions and context attached.

    Returns:
        One row per plate appearance.

    Raises:
        ValueError: If silver has not been built.
    """
    resolved = settings or get_settings()
    plate = read_table("silver", "plate_appearances", resolved)
    games = read_table("silver", "games", resolved)
    conditions = read_table("silver", "game_conditions", resolved)
    if plate.empty or games.empty:
        msg = "silver is empty; run `envbot parse silver` first"
        raise ValueError(msg)

    context, _ = build_context(games)

    sides = batting_sides(plate)
    batters = sides[sides["role"] == "batter"][["game_pk", "player_id", "side"]]

    events = plate.merge(
        batters.rename(columns={"player_id": "batter_id"}),
        on=["game_pk", "batter_id"],
        how="left",
    )
    events = events.merge(
        games[["game_pk", "home_team_abbr", "away_team_abbr", "day_night", "season"]],
        on="game_pk",
        how="left",
        suffixes=("", "_game"),
    )
    away = events["away_team_abbr"].astype(object).where(events["side"] == "away", None)
    events["team_abbr"] = (
        events["home_team_abbr"].astype(object).where(events["side"] == "home", away)
    )

    events = events.merge(
        context.drop(columns=["series_length", "is_series_opener"], errors="ignore"),
        on=["game_pk", "team_abbr"],
        how="left",
    )
    events["is_decider_key"] = events["is_decider"].map({True: "decider", False: "not_decider"})

    condition_columns = [
        c
        for c in (
            "game_pk",
            "env_temp_f",
            "env_air_density_kg_m3",
            "env_wind_out_to_center_mph",
            "env_wind_cross_l_to_r_mph",
            "elevation_m",
            "roof_state",
            "surface",
            "env_carry_index",
        )
        if c in conditions.columns
    ]
    if condition_columns:
        events = events.merge(conditions[condition_columns], on="game_pk", how="left")

    log.info(
        "player_events_built",
        rows=len(events),
        with_team=int(events["team_abbr"].notna().sum()),
        with_conditions=int(events.get("env_temp_f", pd.Series(dtype=float)).notna().sum()),
    )
    return events
