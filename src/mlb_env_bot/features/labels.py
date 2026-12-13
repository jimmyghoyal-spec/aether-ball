"""Human names for machine columns.

The feature store names things for joining: ``batter_slg_prior``,
``env_carry_index``, ``k_rate``. That is right for code and wrong for a screen,
where it reads as jargon and makes a reader guess whether ``prior`` means
something statistical.

Every label here resolves through the statistic catalog where one exists, so
the dashboard and the generated documentation cannot drift apart. Only the
columns the catalog does not describe -- the engineering ones -- are named
locally.
"""

from functools import lru_cache
from typing import Any, Final

from mlb_env_bot.features.catalog import CATALOG

STAT_LABELS: Final[dict[str, str]] = {
    "prior_pa": "Plate appearances (entering the game)",
    "prior_batted_balls": "Batted balls (entering the game)",
    "pa": "Plate appearances",
    "ab": "At bats",
    "h": "Hits",
    "singles": "Singles",
    "doubles": "Doubles",
    "triples": "Triples",
    "hr": "Home runs",
    "bb": "Walks",
    "hbp": "Hit by pitch",
    "so": "Strikeouts",
    "sf": "Sacrifice flies",
    "sac": "Sacrifice bunts",
    "rbi": "Runs batted in",
    "tb": "Total bases",
    "avg": "Batting average",
    "obp": "On-base percentage",
    "slg": "Slugging",
    "ops": "OPS",
    "iso": "Isolated power",
    "babip": "Average on balls in play",
    "bb_rate": "Walk rate",
    "k_rate": "Strikeout rate",
    "hr_rate": "Home run rate",
    "barrel_rate": "Barrel rate",
    "exit_velocity_mph": "Exit velocity",
    "launch_angle_deg": "Launch angle",
    "xwoba": "Expected wOBA",
    "distance_ft": "Batted-ball distance",
}
"""Display names for the statistics this project computes itself."""

COLUMN_LABELS: Final[dict[str, str]] = {
    "player_name": "Player",
    "team_abbr": "Team",
    "opponent_abbr": "Opponent",
    "park_id": "Park",
    "official_date": "Date",
    "season": "Season",
    "game_pk": "Game",
    "batter_id": "Batter id",
    "pitcher_id": "Pitcher id",
    "home_away": "Home or away",
    "series_game_number": "Game in series",
    "series_position": "Series position",
    "is_decider": "Decisive game",
    "month": "Month",
    "day_night": "Day or night",
    "env_carry_index": "Carry index",
    "env_temp_f": "Temperature",
    "env_air_density_kg_m3": "Air density",
    "env_wind_out_to_center_mph": "Wind out to centre",
    "env_wind_cross_l_to_r_mph": "Crosswind",
    "elevation_m": "Elevation",
    "roof_state": "Roof",
    "surface": "Surface",
    "sun_altitude_deg": "Sun altitude",
    "handedness_matchup": "Handedness",
    "times_through_order": "Times through order",
    "base_out_state_before": "Base-out state",
    "score_margin_before": "Score margin",
    "inning": "Inning",
    "batted_balls": "Batted balls",
    "denominator": "Sample size",
    "small_sample": "Small sample",
}
"""Display names for identity, context and engineering columns."""

SUFFIXES: Final[tuple[tuple[str, str], ...]] = (
    ("_prior", " (entering the game)"),
    ("_before", " (before the play)"),
)
"""How a column's suffix modifies its meaning.

``batter_slg_prior`` is not slugging; it is slugging as it stood BEFORE this
game, which is the whole point of a leak-free rolling feature. Dropping the
suffix silently would hide the distinction that makes the column trustworthy.
"""

PREFIXES: Final[tuple[tuple[str, str], ...]] = (
    ("batter_", ""),
    ("pitcher_", "Pitcher "),
    ("baseline_", "Baseline "),
    ("delta_", "Change in "),
    ("obs_", "Observed "),
    ("fc_", "Forecast "),
    ("env_", ""),
)


@lru_cache(maxsize=1)
def _catalog_labels() -> dict[str, str]:
    """Statistic key to catalog name, so the two cannot drift."""
    return {stat.key: stat.name for stat in CATALOG.stats}


def label_for(column: str) -> str:
    """A readable name for a feature-store column.

    Resolution order: an explicit column label, then the catalog, then the
    project's own statistic names, then a prefix-and-suffix decomposition, and
    finally a tidied version of the column itself. The last case is a fallback
    rather than a failure -- a new column should still render.

    Args:
        column: The column name.

    Returns:
        A display label.
    """
    if column in COLUMN_LABELS:
        return COLUMN_LABELS[column]

    catalog = _catalog_labels()
    if column in catalog:
        return catalog[column]
    if column in STAT_LABELS:
        return STAT_LABELS[column]

    stem, suffix_label = column, ""
    for suffix, text in SUFFIXES:
        if stem.endswith(suffix):
            stem, suffix_label = stem[: -len(suffix)], text
            break

    prefix_label = ""
    for prefix, text in PREFIXES:
        if stem.startswith(prefix):
            stem, prefix_label = stem[len(prefix) :], text
            break

    base = catalog.get(stem) or STAT_LABELS.get(stem) or COLUMN_LABELS.get(stem)
    if base is None:
        base = stem.replace("_", " ").strip().capitalize()

    return f"{prefix_label}{base}{suffix_label}".strip()


def labels_for(columns: list[str]) -> dict[str, str]:
    """Labels for a set of columns, keyed by column."""
    return {column: label_for(column) for column in columns}


@lru_cache(maxsize=1)
def condition_labels() -> dict[str, dict[str, Any]]:
    """Every condition and its bins, in display form.

    Returns:
        ``{condition_key: {"label": ..., "bins": {bin_key: bin_label}}}``.
    """
    return {
        condition.key: {
            "label": condition.name,
            "definition": condition.definition,
            "bins": {b.key: b.label for b in condition.bins},
        }
        for condition in CATALOG.conditions
    }
