"""Explicit column schema for Baseball Savant exports.

CLAUDE.md: *dtypes are inconsistent across seasons; always specify an explicit
schema.* The inconsistency is not hypothetical and it is not only across
seasons -- it happens across *days*. ``zone`` arrives as int64 on a day where
every pitch was tracked and float64 on a day where one was not, because pandas
widens an integer column the moment a null appears. Concatenate those two days
and the dtype depends on which day came first.

Every column below is therefore pinned to a pandas **nullable** dtype, so a
column holds the same type whether or not a given day happens to contain a
null. Nothing is inferred.

Columns absent from a response are added as all-null rather than silently
missing, and columns the export gains are kept with a warning rather than
dropped -- a new Statcast field is information, not noise.
"""

from typing import Final

KEYS: Final[dict[str, str]] = {
    "game_pk": "Int64",
    "game_date": "string",
    "game_year": "Int64",
    "game_type": "string",
    "at_bat_number": "Int64",
    "pitch_number": "Int64",
}

PEOPLE: Final[dict[str, str]] = {
    "player_name": "string",
    "batter": "Int64",
    "pitcher": "Int64",
    "stand": "string",
    "p_throws": "string",
    "home_team": "string",
    "away_team": "string",
    "age_bat": "Int64",
    "age_pit": "Int64",
    "fielder_2": "Int64",
    "fielder_3": "Int64",
    "fielder_4": "Int64",
    "fielder_5": "Int64",
    "fielder_6": "Int64",
    "fielder_7": "Int64",
    "fielder_8": "Int64",
    "fielder_9": "Int64",
}

OUTCOME: Final[dict[str, str]] = {
    "pitch_type": "string",
    "pitch_name": "string",
    "events": "string",
    "description": "string",
    "des": "string",
    "type": "string",
    "zone": "Int64",
    "bb_type": "string",
    "hit_location": "Int64",
}

TRACKING: Final[dict[str, str]] = {
    "release_speed": "Float64",
    "release_pos_x": "Float64",
    "release_pos_y": "Float64",
    "release_pos_z": "Float64",
    "release_spin_rate": "Float64",
    "release_extension": "Float64",
    "effective_speed": "Float64",
    "spin_axis": "Float64",
    "arm_angle": "Float64",
    "pfx_x": "Float64",
    "pfx_z": "Float64",
    "plate_x": "Float64",
    "plate_z": "Float64",
    "vx0": "Float64",
    "vy0": "Float64",
    "vz0": "Float64",
    "ax": "Float64",
    "ay": "Float64",
    "az": "Float64",
    "sz_top": "Float64",
    "sz_bot": "Float64",
    "api_break_z_with_gravity": "Float64",
    "api_break_x_arm": "Float64",
    "api_break_x_batter_in": "Float64",
}

BATTED_BALL: Final[dict[str, str]] = {
    "launch_speed": "Float64",
    "launch_angle": "Float64",
    "hit_distance_sc": "Float64",
    "launch_speed_angle": "Int64",
    "hyper_speed": "Float64",
    "hc_x": "Float64",
    "hc_y": "Float64",
}

BAT_TRACKING: Final[dict[str, str]] = {
    "bat_speed": "Float64",
    "swing_length": "Float64",
    "attack_angle": "Float64",
    "attack_direction": "Float64",
    "swing_path_tilt": "Float64",
    "intercept_ball_minus_batter_pos_x_inches": "Float64",
    "intercept_ball_minus_batter_pos_y_inches": "Float64",
    "miss_distance": "Float64",
}

EXPECTED: Final[dict[str, str]] = {
    "estimated_ba_using_speedangle": "Float64",
    "estimated_slg_using_speedangle": "Float64",
    "estimated_woba_using_speedangle": "Float64",
    "woba_value": "Float64",
    "woba_denom": "Float64",
    "babip_value": "Float64",
    "iso_value": "Float64",
}

STATE: Final[dict[str, str]] = {
    "balls": "Int64",
    "strikes": "Int64",
    "outs_when_up": "Int64",
    "inning": "Int64",
    "inning_topbot": "string",
    "on_1b": "Int64",
    "on_2b": "Int64",
    "on_3b": "Int64",
    "home_score": "Int64",
    "away_score": "Int64",
    "bat_score": "Int64",
    "fld_score": "Int64",
    "post_home_score": "Int64",
    "post_away_score": "Int64",
    "post_bat_score": "Int64",
    "post_fld_score": "Int64",
    "home_score_diff": "Int64",
    "bat_score_diff": "Int64",
    "n_thruorder_pitcher": "Int64",
    "n_priorpa_thisgame_player_at_bat": "Int64",
    "if_fielding_alignment": "string",
    "of_fielding_alignment": "string",
}

LEVERAGE: Final[dict[str, str]] = {
    "delta_home_win_exp": "Float64",
    "delta_run_exp": "Float64",
    "delta_pitcher_run_exp": "Float64",
    "home_win_exp": "Float64",
    "bat_win_exp": "Float64",
}

REST: Final[dict[str, str]] = {
    "pitcher_days_since_prev_game": "Int64",
    "batter_days_since_prev_game": "Int64",
    "pitcher_days_until_next_game": "Int64",
    "batter_days_until_next_game": "Int64",
}

STATCAST_SCHEMA: Final[dict[str, str]] = {
    **KEYS,
    **PEOPLE,
    **OUTCOME,
    **TRACKING,
    **BATTED_BALL,
    **BAT_TRACKING,
    **EXPECTED,
    **STATE,
    **LEVERAGE,
    **REST,
}

DEPRECATED_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "spin_dir",
        "spin_rate_deprecated",
        "break_angle_deprecated",
        "break_length_deprecated",
        "tfs_deprecated",
        "tfs_zulu_deprecated",
        "umpire",
        "sv_id",
        "age_pit_legacy",
        "age_bat_legacy",
    }
)
"""Columns the export still emits but no longer populates.

All of these were empty for every pitch of the 2026 season. ``umpire`` and
``sv_id`` are the ones worth knowing about: ``umpire`` looks like it would
save a join to the GUMBO officials table and does not, and ``sv_id`` looks
like a stable pitch identifier that would make the join to GUMBO trivial.
Neither carries a value.
"""

AUTOMATIC_DESCRIPTIONS: Final[frozenset[str]] = frozenset(
    {
        "automatic_ball",
        "automatic_strike",
    }
)
"""Descriptions for calls that were awarded rather than thrown.

Savant emits a row for each of these -- four per intentional walk, one per
pitch-clock violation -- and GUMBO emits none. They carry no tracking data,
and because Savant counts them in ``pitch_number`` they shift its numbering
out of step with GUMBO's for the rest of that plate appearance. Removing them
and renumbering is what makes the two sources join exactly.
"""
