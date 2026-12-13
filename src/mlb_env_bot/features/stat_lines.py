"""The statistics a person actually asks for.

The feature store grew from the physics outward, so what it carried first were
the quantities a carry model needs: exit velocity, launch angle, barrel rate,
expected wOBA. Those are the right inputs and they are not what anyone means
by "how is he hitting".

This module computes the slash line and the counting stats from plate
appearances, under the standard definitions, so that a split can be expressed
in the terms the question was asked in.

THE DEFINITIONS ARE THE POINT
-----------------------------
Batting average, on-base percentage and slugging each treat walks, sacrifices
and hit batsmen differently, and getting one wrong produces a number that looks
right and is not. They are written out here rather than approximated:

    AB   plate appearances, less walks, hit batsmen and sacrifices
    AVG  hits / at bats
    OBP  (hits + walks + hit by pitch) / (AB + walks + HBP + sacrifice flies)
    SLG  total bases / at bats
    OPS  OBP + SLG

Note the asymmetry that catches people: a sacrifice BUNT is excluded from the
on-base denominator and a sacrifice FLY is not.
"""

from typing import Final

import pandas as pd

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

SINGLE: Final = "single"
DOUBLE: Final = "double"
TRIPLE: Final = "triple"
HOME_RUN: Final = "home_run"

HIT_EVENTS: Final[frozenset[str]] = frozenset({SINGLE, DOUBLE, TRIPLE, HOME_RUN})

WALK_EVENTS: Final[frozenset[str]] = frozenset({"walk", "intent_walk"})
"""An intentional walk is still a time on base and still not an at bat."""

HBP_EVENTS: Final[frozenset[str]] = frozenset({"hit_by_pitch"})
SAC_FLY_EVENTS: Final[frozenset[str]] = frozenset({"sac_fly", "sac_fly_double_play"})
SAC_BUNT_EVENTS: Final[frozenset[str]] = frozenset({"sac_bunt", "sac_bunt_double_play"})

STRIKEOUT_EVENTS: Final[frozenset[str]] = frozenset({"strikeout", "strikeout_double_play"})

INTERFERENCE_EVENTS: Final[frozenset[str]] = frozenset({"catcher_interf", "batter_interference"})
"""Neither an at bat nor an on-base opportunity. Rare and easy to miscount."""

NON_PLATE_APPEARANCE: Final[frozenset[str]] = frozenset(
    {
        "caught_stealing_2b",
        "caught_stealing_3b",
        "caught_stealing_home",
        "pickoff_1b",
        "pickoff_2b",
        "pickoff_3b",
        "pickoff_caught_stealing_2b",
        "pickoff_caught_stealing_3b",
        "pickoff_caught_stealing_home",
        "stolen_base_2b",
        "stolen_base_3b",
        "stolen_base_home",
        "wild_pitch",
        "passed_ball",
        "balk",
        "other_advance",
        "game_advisory",
        "runner_double_play",
        "defensive_indiff",
    }
)
"""Events that end a half inning or advance a runner without ending a turn.

A caught stealing that ends an inning leaves the batter's plate appearance
unfinished; counting it as an out would charge him for it.
"""

TOTAL_BASES: Final[dict[str, int]] = {SINGLE: 1, DOUBLE: 2, TRIPLE: 3, HOME_RUN: 4}

COUNTING_STATS: Final[tuple[str, ...]] = (
    "pa",
    "ab",
    "h",
    "singles",
    "doubles",
    "triples",
    "hr",
    "bb",
    "hbp",
    "so",
    "sf",
    "sac",
    "rbi",
    "tb",
)

RATE_STATS: Final[tuple[str, ...]] = (
    "avg",
    "obp",
    "slg",
    "ops",
    "iso",
    "bb_rate",
    "k_rate",
    "babip",
)


def _flags(events: pd.Series) -> pd.DataFrame:
    """One boolean column per outcome class, from the event type."""
    return pd.DataFrame(
        {
            "is_pa": ~events.isin(NON_PLATE_APPEARANCE),
            "is_hit": events.isin(HIT_EVENTS),
            "is_single": events == SINGLE,
            "is_double": events == DOUBLE,
            "is_triple": events == TRIPLE,
            "is_hr": events == HOME_RUN,
            "is_bb": events.isin(WALK_EVENTS),
            "is_hbp": events.isin(HBP_EVENTS),
            "is_so": events.isin(STRIKEOUT_EVENTS),
            "is_sf": events.isin(SAC_FLY_EVENTS),
            "is_sac": events.isin(SAC_BUNT_EVENTS),
            "is_interference": events.isin(INTERFERENCE_EVENTS),
            "bases": events.map(TOTAL_BASES).fillna(0).astype(int),
            "bases_squared": (events.map(TOTAL_BASES).fillna(0) ** 2).astype(int),
        },
        index=events.index,
    )


def prepare(plate_appearances: pd.DataFrame) -> pd.DataFrame:
    """Attach outcome flags to plate appearances, ready to aggregate.

    Args:
        plate_appearances: Silver plate appearances, with ``event_type``.

    Returns:
        The frame with one boolean column per outcome class.

    Raises:
        ValueError: If the event column is absent.
    """
    if "event_type" not in plate_appearances.columns:
        msg = "plate appearances lack 'event_type'"
        raise ValueError(msg)

    events = plate_appearances["event_type"].astype("string").fillna("")
    return pd.concat([plate_appearances, _flags(events)], axis=1)


def aggregate(prepared: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Aggregate prepared plate appearances into a stat line.

    Args:
        prepared: Output of :func:`prepare`.
        by: Grouping columns.

    Returns:
        Counting stats and the slash line, one row per group.
    """
    if prepared.empty:
        return pd.DataFrame(columns=[*by, *COUNTING_STATS, *RATE_STATS])

    grouped = prepared.groupby(by, observed=True)
    out = grouped.agg(
        pa=("is_pa", "sum"),
        h=("is_hit", "sum"),
        singles=("is_single", "sum"),
        doubles=("is_double", "sum"),
        triples=("is_triple", "sum"),
        hr=("is_hr", "sum"),
        bb=("is_bb", "sum"),
        hbp=("is_hbp", "sum"),
        so=("is_so", "sum"),
        sf=("is_sf", "sum"),
        sac=("is_sac", "sum"),
        interference=("is_interference", "sum"),
        tb=("bases", "sum"),
        tb_squared=("bases_squared", "sum"),
        rbi=("rbi", "sum"),
    ).reset_index()

    out["ab"] = out["pa"] - out["bb"] - out["hbp"] - out["sf"] - out["sac"] - out["interference"]

    on_base = out["h"] + out["bb"] + out["hbp"]
    on_base_chances = out["ab"] + out["bb"] + out["hbp"] + out["sf"]

    out["avg"] = _ratio(out["h"], out["ab"])
    out["obp"] = _ratio(on_base, on_base_chances)
    out["slg"] = _ratio(out["tb"], out["ab"])
    out["ops"] = out["obp"] + out["slg"]
    out["iso"] = out["slg"] - out["avg"]
    out["bb_rate"] = _ratio(out["bb"], out["pa"])
    out["k_rate"] = _ratio(out["so"], out["pa"])
    out["babip"] = _ratio(out["h"] - out["hr"], out["ab"] - out["so"] - out["hr"] + out["sf"])

    mean_bases = _ratio(out["tb"], out["ab"])
    out["tb_variance"] = (_ratio(out["tb_squared"], out["ab"]) - mean_bases**2).clip(lower=0.0)

    return out.drop(columns=["interference", "tb_squared"])


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """A rate, or null where the denominator is empty.

    Null rather than zero. A batter with no at bats has an undefined average,
    and a zero would be averaged into a split as though he had failed.
    """
    return (numerator / denominator.where(denominator > 0)).astype(float)


def batter_lines(plate_appearances: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Slash line and counting stats per batter, over any grouping."""
    prepared = prepare(plate_appearances)
    lines = aggregate(prepared, by or ["batter_id"])
    log.info("stat_lines_built", rows=len(lines), grouped_by=by or ["batter_id"])
    return lines
