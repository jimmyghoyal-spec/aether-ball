"""Conditional splits: every tracked statistic under every condition bin.

This is what the catalog exists to produce, and what the project is for. A
league-wide on-base percentage is available anywhere; on-base percentage for
this batter, in this park, with the wind blowing in at 12 mph, measured
against that same batter's rate in that same park, is not.

WHAT A ROW IS
-------------
One entity, one season, one condition dimension, one bin. It carries the
conditional value, the baseline it is measured against, the signed delta, and
the denominator that says whether to believe any of it.

THE BASELINE IS THE POINT
-------------------------
Compare a hot-weather home run rate to the league average and you have
measured summer, the parks that are warm in summer, and the rosters that play
in them. The policies in the catalog name a baseline per pairing, and
``entity_park_season`` -- the same batter, the same park -- is the default for
environmental splits because it differences out talent and geometry at once.

SMALL SAMPLES ARE LABELLED, NEVER HIDDEN
----------------------------------------
A cell below its policy's minimum still appears, carrying ``small_sample``.
Dropping it would quietly turn a sparse condition into a missing one.
"""

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from mlb_env_bot.features.catalog import CATALOG
from mlb_env_bot.features.catalog_types import Baseline, Condition
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class SplitReport:
    """What a split build produced."""

    rows: int = 0
    dimensions: int = 0
    entities: int = 0
    small_sample_rows: int = 0
    skipped_dimensions: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """One-line human summary."""
        skipped = (
            f", {len(self.skipped_dimensions)} dimensions unavailable"
            if self.skipped_dimensions
            else ""
        )
        return (
            f"{self.rows:,} cells over {self.dimensions} condition dimensions "
            f"and {self.entities:,} entities; "
            f"{self.small_sample_rows:,} labelled small-sample{skipped}"
        )


def assign_bin(values: pd.Series, condition: Condition) -> pd.Series:
    """Label each value with the catalog bin it falls in.

    Numeric bins are half-open, lower inclusive and upper exclusive, so a value
    exactly on a boundary lands in exactly one bin. Categorical bins match on
    the bin key directly.

    Returns:
        A string series of bin keys, null where the value is missing or falls
        outside every bin.
    """
    if not condition.bins:
        return pd.Series(pd.NA, index=values.index, dtype="string")

    numeric_bins = [b for b in condition.bins if b.lower is not None or b.upper is not None]
    if not numeric_bins:
        keys = {b.key for b in condition.bins}
        text = values.astype("string").str.lower().str.replace(" ", "_", regex=False)
        return text.where(text.isin(keys)).astype("string")

    numbers = pd.to_numeric(values, errors="coerce")
    out = pd.Series(pd.NA, index=values.index, dtype="string")
    for b in numeric_bins:
        lower = -float("inf") if b.lower is None else float(b.lower)
        upper = float("inf") if b.upper is None else float(b.upper)
        out = out.mask((numbers >= lower) & (numbers < upper), b.key)
    return out


CONDITION_COLUMNS: dict[str, str] = {
    "temp_f": "obs_temp_f",
    "relative_humidity_pct": "obs_relative_humidity_pct",
    "dew_point_f": "obs_dew_point_f",
    "station_pressure_inhg": "obs_station_pressure_hpa",
    "air_density_kg_m3": "obs_air_density_kg_m3",
    "wind_out_mph": "obs_wind_out_to_center_mph",
    "wind_cross_mph": "obs_wind_cross_l_to_r_mph",
    "wind_speed_mph": "obs_wind_speed_mph",
    "elevation_m": "elevation_m",
    "roof_state": "roof_state",
    "sun_altitude_deg": "sun_altitude_deg",
    "sun_relative_to_cf_deg": "sun_relative_to_cf_deg",
    "handedness_matchup": "handedness_matchup",
    "times_through_order": "times_through_order",
    "fielding_alignment": "if_fielding_alignment",
}

BATTED_BALL_STATS: dict[str, str] = {
    "hr_rate": "is_home_run",
    "barrel_rate": "_is_barrel",
    "exit_velocity_mph": "launch_speed_mph",
    "launch_angle_deg": "launch_angle_deg",
    "xwoba": "estimated_woba_using_speedangle",
    "distance_ft": "total_distance_ft",
}


def _baseline_keys(baseline: Baseline, entity_column: str) -> list[str]:
    """Columns that define the comparison group for a baseline.

    This is the whole design. Grouping by nothing compares a cell to the
    league and confounds it with park and roster; grouping by entity and park
    differences both out and leaves the conditions.
    """
    if baseline is Baseline.LEAGUE_SEASON:
        return ["season"]
    if baseline is Baseline.ENTITY_SEASON:
        return [entity_column, "season"]
    if baseline is Baseline.PARK_SEASON:
        return ["park_id", "season"]
    if baseline is Baseline.ENTITY_PARK_SEASON:
        return [entity_column, "park_id", "season"]
    return [entity_column, "park_id", "season"]


def _policies_for(stat_family: str) -> dict[str, Any]:
    """The policy governing each condition dimension, for one stat family.

    A dimension appears in several policies -- temperature is split for
    batting rates, for counting stats and for park factors -- and each names
    its own baseline. Taking whichever policy happened to be last would attach
    a league baseline to a batter-level split, which is exactly the confounding
    the baselines exist to prevent. The family being computed picks the policy.
    """
    out: dict[str, Any] = {}
    for policy in CATALOG.policies:
        if stat_family not in policy.stat_families:
            continue
        for key in policy.condition_keys:
            out.setdefault(key, policy)
    return out


def build_condition_splits(
    events: pd.DataFrame,
    entity_column: str,
    stat_columns: dict[str, str],
    minimum: int = 25,
    stat_family: str = "batted_ball",
) -> tuple[pd.DataFrame, SplitReport]:
    """Split every statistic by every computable condition dimension.

    Args:
        events: Batted-ball grain rows carrying the statistics and the
            condition values.
        entity_column: Column identifying the entity, e.g. ``batter_id``.
        stat_columns: Statistic name to the column holding its per-event value.
        minimum: Denominator below which a cell is labelled small-sample.
            Labelled, not dropped.
        stat_family: Catalog family being computed, which selects the policy
            and therefore the baseline for each dimension.

    Returns:
        ``(frame, report)``. One row per entity, season, dimension and bin.
    """
    report = SplitReport()
    if events.empty:
        return pd.DataFrame(), report

    frame = events.copy()
    if "launch_speed_angle" in frame.columns:
        frame["_is_barrel"] = (
            pd.to_numeric(frame["launch_speed_angle"], errors="coerce") >= 6
        ).astype(float)
    if "is_home_run" in frame.columns:
        frame["is_home_run"] = frame["is_home_run"].astype(float)

    available = {k: v for k, v in stat_columns.items() if v in frame.columns}
    policy_by_dimension = _policies_for(stat_family)

    blocks: list[pd.DataFrame] = []
    for dimension_key, column in CONDITION_COLUMNS.items():
        if column not in frame.columns:
            report.skipped_dimensions.append(dimension_key)
            continue
        try:
            condition = CATALOG.condition(dimension_key)
        except KeyError:
            report.skipped_dimensions.append(dimension_key)
            continue

        bins = assign_bin(frame[column], condition)
        if bins.isna().all():
            report.skipped_dimensions.append(dimension_key)
            continue

        policy = policy_by_dimension.get(dimension_key)
        baseline = policy.baseline if policy else Baseline.ENTITY_PARK_SEASON
        threshold = policy.min_denominator if policy else minimum

        block = frame.assign(bin_key=bins)
        block = block[block["bin_key"].notna()]
        if block.empty:
            continue

        group = [g for g in _baseline_keys(baseline, entity_column) if g in block.columns]
        cell_keys = [*dict.fromkeys([*group, "bin_key"])]

        cell = (
            block.groupby(cell_keys, dropna=False, observed=True)
            .agg(
                denominator=(entity_column, "size"),
                **{name: (col, "mean") for name, col in available.items()},
            )
            .reset_index()
        )
        reference = (
            block.groupby(group, dropna=False, observed=True)
            .agg(
                baseline_denominator=(entity_column, "size"),
                **{f"baseline_{name}": (col, "mean") for name, col in available.items()},
            )
            .reset_index()
        )

        cell = cell.merge(reference, on=group, how="left")
        for name in available:
            cell[f"delta_{name}"] = cell[name] - cell[f"baseline_{name}"]

        cell["condition_key"] = dimension_key
        cell["baseline"] = baseline.value
        cell["min_denominator"] = threshold
        cell["small_sample"] = cell["denominator"] < threshold
        blocks.append(cell)
        report.dimensions += 1

    if not blocks:
        return pd.DataFrame(), report

    out = pd.concat(blocks, ignore_index=True)
    report.rows = len(out)
    report.entities = int(out[entity_column].nunique())
    report.small_sample_rows = int(out["small_sample"].sum())
    log.info("splits_built", rows=report.rows, dimensions=report.dimensions)
    return out, report


def build_league_splits(
    events: pd.DataFrame, stat_columns: dict[str, str]
) -> tuple[pd.DataFrame, SplitReport]:
    """Every statistic by condition bin, pooled across the whole league.

    The entity-grain splits are the ones a model consumes, and they are thin
    by construction: one batter, one park, one bin. This table is the one a
    person reads. Pooling gives it the denominator to show a shape, at the cost
    of confounding everything the entity-level baselines remove.

    Both are kept because they answer different questions. Neither substitutes
    for the other: the pooled view can show an effect that is really the
    schedule, and the entity view can be too thin to show anything at all.
    """
    report = SplitReport()
    if events.empty:
        return pd.DataFrame(), report

    frame = events.copy()
    if "launch_speed_angle" in frame.columns:
        frame["_is_barrel"] = (
            pd.to_numeric(frame["launch_speed_angle"], errors="coerce") >= 6
        ).astype(float)
    if "is_home_run" in frame.columns:
        frame["is_home_run"] = frame["is_home_run"].astype(float)

    available = {k: v for k, v in stat_columns.items() if v in frame.columns}
    blocks: list[pd.DataFrame] = []

    for dimension_key, column in CONDITION_COLUMNS.items():
        if column not in frame.columns:
            continue
        try:
            condition = CATALOG.condition(dimension_key)
        except KeyError:
            continue

        bins = assign_bin(frame[column], condition)
        if bins.isna().all():
            continue

        block = frame.assign(bin_key=bins)
        block = block[block["bin_key"].notna()]
        if block.empty:
            continue

        cell = (
            block.groupby(["season", "bin_key"], dropna=False, observed=True)
            .agg(
                denominator=("bin_key", "size"),
                **{name: (col, "mean") for name, col in available.items()},
            )
            .reset_index()
        )
        overall = (
            block.groupby("season", dropna=False, observed=True)
            .agg(**{f"baseline_{name}": (col, "mean") for name, col in available.items()})
            .reset_index()
        )
        cell = cell.merge(overall, on="season", how="left")
        for name in available:
            cell[f"delta_{name}"] = cell[name] - cell[f"baseline_{name}"]

        cell["condition_key"] = dimension_key
        cell["baseline"] = Baseline.LEAGUE_SEASON.value
        cell["bin_order"] = cell["bin_key"].map({b.key: i for i, b in enumerate(condition.bins)})
        blocks.append(cell)
        report.dimensions += 1

    if not blocks:
        return pd.DataFrame(), report

    out = pd.concat(blocks, ignore_index=True).sort_values(["condition_key", "bin_order"])
    report.rows = len(out)
    log.info("league_splits_built", rows=report.rows, dimensions=report.dimensions)
    return out, report
