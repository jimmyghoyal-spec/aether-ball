"""How a player performs under a given circumstance, and when that is notable.

Two jobs. The first is descriptive: take the ordinary baseball statistics and
cut them by a condition -- home and away, high altitude, the decisive game of a
series, hot weather. The second is inferential and much harder: decide which of
those splits is worth anyone's attention.

WHY THE SECOND JOB IS HARD
--------------------------
There are roughly 650 batters, 20 conditions with several bins each, and a
dozen statistics. That is on the order of a hundred thousand comparisons. At
the conventional five percent, **five thousand of them come back "significant"
on a season where nothing whatsoever is true**.

This is the exact failure mode that produces "player X is a .400 hitter in day
games" as though it meant something. Almost every such claim in circulation is
one of those five thousand.

So a raw p-value is useless here and is not used. Three things are done
instead:

* **A binomial or normal model of the split's own noise**, so a .400 average
  over 20 at bats is understood to be ordinary and the same average over 200 is
  not.
* **A false discovery rate correction** across every comparison made, so the
  reported set has a stated expected proportion of false flags rather than an
  unstated one.
* **The expected count is reported alongside the observed count**, always, in
  the same style as the Phase 11 residual detector.

A flag here means "this survived a correction applied to a hundred thousand
comparisons", which is a much stronger statement than "p < 0.05" and a much
rarer one.
"""

from dataclasses import dataclass, field
from math import erfc, sqrt

import numpy as np
import pandas as pd

from mlb_env_bot.features.catalog import CATALOG
from mlb_env_bot.features.splits import assign_bin
from mlb_env_bot.features.stat_lines import aggregate, prepare
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

MIN_SPLIT_PA = 40
"""Plate appearances a split needs before it is tested at all.

Below this the interval is so wide that nothing can clear the correction, and
including them only inflates the comparison count and weakens every other
test. It is a power floor, not a significance threshold.
"""

FDR_Q = 0.05
"""Target false discovery rate.

Benjamini-Hochberg, so the expected PROPORTION of false flags among those
reported is controlled, rather than the probability of any false flag at all.
The second would be far too strict here and would report nothing; the first is
the honest instrument for a screen.
"""

RATE_STATS: tuple[str, ...] = ("avg", "obp", "slg", "k_rate", "bb_rate")
"""Statistics the anomaly screen tests.

Rates rather than counts: a counting stat differs across a split mostly
because the split has more plate appearances in it, which is not a finding.

OPS is deliberately absent. It is the sum of two correlated rates, so its
sampling variance needs their covariance, and a screen that guessed at that
would report whatever the guess implied. It is computed and displayed -- it is
the number people want to read -- but it is not tested.
"""

DISPLAY_STATS: tuple[str, ...] = (*RATE_STATS, "ops")
"""What a split shows, which is a superset of what it tests."""


@dataclass(slots=True)
class SplitReport:
    """Every split computed, and which of them are notable.

    Attributes:
        splits: One row per player, condition, bin and statistic.
        flagged: The subset that survived the correction.
        comparisons: How many tests were performed.
        expected_false: How many flags chance alone would produce.
    """

    splits: pd.DataFrame
    flagged: pd.DataFrame
    comparisons: int
    expected_false: float
    conditions: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """One-line human summary, with the budget attached."""
        return (
            f"{self.comparisons:,} comparisons across {len(self.conditions)} "
            f"conditions; {len(self.flagged)} flagged at a {FDR_Q:.0%} false "
            f"discovery rate, of which about {self.expected_false:.0f} are "
            "expected to be false"
        )


def _condition_values(
    events: pd.DataFrame, condition_key: str, column_map: dict[str, str]
) -> pd.Series | None:
    """The raw values a condition is binned from, or None if unavailable."""
    column = column_map.get(condition_key)
    if column is None or column not in events.columns:
        return None
    return events[column]


def build_splits(
    events: pd.DataFrame,
    column_map: dict[str, str],
    *,
    entity: str = "batter_id",
    min_pa: int = MIN_SPLIT_PA,
    stats: tuple[str, ...] = RATE_STATS,
) -> pd.DataFrame:
    """Compute every player-by-condition split.

    Args:
        events: Plate appearances joined to conditions and context.
        column_map: Condition key to the column holding its values.
        entity: Player identifier column.
        min_pa: Plate appearances a split needs to be kept.
        stats: Statistics to split.

    Returns:
        One row per player, condition, bin and statistic, with the player's own
        overall value as the baseline.
    """
    prepared = prepare(events)
    overall = aggregate(prepared, [entity]).set_index(entity)

    rows: list[pd.DataFrame] = []
    for condition in CATALOG.conditions:
        values = _condition_values(prepared, condition.key, column_map)
        if values is None:
            continue
        bins = assign_bin(values, condition)
        if bins.isna().all():
            continue

        block = prepared.assign(_bin=bins).dropna(subset=["_bin"])
        if block.empty:
            continue

        split = aggregate(block, [entity, "_bin"])
        split = split[split["pa"] >= min_pa]
        if split.empty:
            continue

        for stat in stats:
            if stat not in split.columns:
                continue
            frame = split[[entity, "_bin", "pa", "ab", stat]].copy()
            frame["condition_key"] = condition.key
            frame["stat"] = stat
            frame["value"] = frame[stat]
            frame["baseline"] = frame[entity].map(overall[stat])
            frame["baseline_pa"] = frame[entity].map(overall["pa"])
            frame["baseline_tb_variance"] = frame[entity].map(overall["tb_variance"])
            rows.append(frame.drop(columns=[stat]).rename(columns={"_bin": "bin_key"}))

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _z_scores(splits: pd.DataFrame) -> pd.Series:
    """How far each split sits from the player's own overall rate, in sigma.

    A binomial model of the split's own sampling noise. The baseline is treated
    as fixed, which slightly overstates the evidence for players with short
    seasons; the alternative is a two-sample test whose extra width would make
    an already conservative screen report almost nothing.

    Slugging is not bounded by one, so its variance is not p(1-p). It gets a
    normal approximation from the observed spread instead, which is why the
    two are handled separately rather than with one formula that is wrong for
    half the statistics.
    """
    baseline = splits["baseline"].to_numpy(dtype=float)
    value = splits["value"].to_numpy(dtype=float)
    denominator = np.where(
        splits["stat"].isin(["k_rate", "bb_rate"]).to_numpy(),
        splits["pa"].to_numpy(dtype=float),
        splits["ab"].to_numpy(dtype=float),
    )

    bounded = splits["stat"].isin(["avg", "obp", "k_rate", "bb_rate"]).to_numpy()
    measured = splits["baseline_tb_variance"].to_numpy(dtype=float)
    variance = np.where(
        bounded,
        np.clip(baseline * (1.0 - baseline), 1e-9, None),
        np.clip(measured, 1e-9, None),
    )
    standard_error = np.sqrt(variance / np.clip(denominator, 1, None))
    return pd.Series(
        (value - baseline) / np.where(standard_error > 0, standard_error, np.nan),
        index=splits.index,
    )


def benjamini_hochberg(p_values: np.ndarray, q: float = FDR_Q) -> np.ndarray:
    """Which tests survive a false discovery rate correction.

    Controls the expected PROPORTION of false flags among those reported,
    rather than the probability of any false flag at all. With a hundred
    thousand comparisons the second would report nothing; the first is the
    right instrument for a screen whose output is "worth a look".

    Args:
        p_values: One per comparison.
        q: Target false discovery rate.

    Returns:
        Boolean mask of the tests that survive.
    """
    n = len(p_values)
    if n == 0:
        return np.zeros(0, dtype=bool)

    order = np.argsort(p_values)
    ranked = p_values[order]
    thresholds = q * np.arange(1, n + 1) / n
    passing = ranked <= thresholds

    survivors = np.zeros(n, dtype=bool)
    if passing.any():
        cutoff = int(np.max(np.flatnonzero(passing)))
        survivors[order[: cutoff + 1]] = True
    return survivors


def detect(
    events: pd.DataFrame,
    column_map: dict[str, str],
    *,
    entity: str = "batter_id",
    min_pa: int = MIN_SPLIT_PA,
    q: float = FDR_Q,
) -> SplitReport:
    """Find players whose performance genuinely differs under a circumstance.

    The count of flags is meaningless without the count chance would produce,
    so both are always reported. See the module docstring for why a raw
    p-value is not used.
    """
    splits = build_splits(events, column_map, entity=entity, min_pa=min_pa)
    if splits.empty:
        return SplitReport(splits, splits, 0, 0.0, [])

    splits = splits.dropna(subset=["value", "baseline"]).reset_index(drop=True)
    splits["z"] = _z_scores(splits)
    splits = splits.dropna(subset=["z"]).reset_index(drop=True)

    splits["p_value"] = [erfc(abs(z) / sqrt(2)) for z in splits["z"]]
    survivors = benjamini_hochberg(splits["p_value"].to_numpy(), q)
    splits["flagged"] = survivors

    flagged = splits[survivors].sort_values("p_value").reset_index(drop=True)
    report = SplitReport(
        splits=splits,
        flagged=flagged,
        comparisons=len(splits),
        expected_false=q * len(flagged),
        conditions=sorted(splits["condition_key"].unique()),
    )
    log.info("player_splits_detected", **{"summary": report.describe()})
    return report
