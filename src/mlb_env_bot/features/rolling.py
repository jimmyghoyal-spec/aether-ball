"""Rolling entity features, computed strictly as of an instant.

CLAUDE.md rule 3: every feature function takes ``as_of`` and uses only data
timestamped strictly before it. Registering a function here is what places it
under tests/test_leakage.py, so the decorator is the entry fee rather than a
convenience.

Every function in this module has the same shape:

    fn(events, *, as_of) -> float | None

``events`` is a frame of one entity's own events -- plate appearances for a
batter, pitches for a pitcher -- carrying a ``ts`` column. The function filters
to ``ts < as_of``, strictly, and aggregates what is left. A game starting at
exactly ``as_of`` has not happened yet.

Returning None is normal and is not a failure. A batter's first plate
appearance of the season has no prior history, and a null says so. A zero
would claim he had been measured and found to have no walks.
"""

from datetime import datetime

import pandas as pd

from mlb_env_bot.features.registry import feature

MIN_EVENTS_DEFAULT = 25
"""Below this many prior events a rate is returned as None.

Not a significance test. A rate over five plate appearances is a real number
that means almost nothing, and shipping it invites a model to fit noise early
in a season. The threshold is stated so it can be argued with.
"""


def _before(events: pd.DataFrame, as_of: datetime, timestamp: str = "ts") -> pd.DataFrame:
    """Rows strictly before ``as_of``.

    Strictly. A fence-post error here is the most common real leak: a game
    that starts at the instant being predicted has not been played.
    """
    if events.empty or timestamp not in events.columns:
        return events.iloc[0:0]
    stamps = pd.to_datetime(events[timestamp], utc=True, errors="coerce")
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")
    return events[stamps < cutoff]


def _rate(numerator: float, denominator: float, minimum: int) -> float | None:
    """A rate, or None when there is not enough behind it to mean anything."""
    if denominator < minimum or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


CONTACT_MARKER = "launch_speed_mph"
"""The column that says a pitch was actually put in play.

Contact-quality features are means over BATTED BALLS, and the set has to be
defined by one column rather than by whichever column is being averaged.
Expected wOBA in particular is populated on strikeouts and walks too -- it is
a plate-appearance value, not a batted-ball one -- so averaging every row that
carries it silently mixes in outcomes where no ball was hit.
"""


def _mean_of(events: pd.DataFrame, as_of: datetime, column: str, minimum: int) -> float | None:
    """Mean of one column over prior events, or None."""
    prior = _before(events, as_of)
    if column not in prior.columns:
        return None
    values = pd.to_numeric(prior[column], errors="coerce").dropna()
    if len(values) < minimum:
        return None
    return float(values.mean())


def _batted_balls_before(events: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """Prior events on which a ball was actually put in play."""
    prior = _before(events, as_of)
    if CONTACT_MARKER not in prior.columns:
        return prior.iloc[0:0]
    return prior[prior[CONTACT_MARKER].notna()]


def _mean_over_contact(
    events: pd.DataFrame, as_of: datetime, column: str, minimum: int
) -> float | None:
    """Mean of one column over prior batted balls, or None."""
    batted = _batted_balls_before(events, as_of)
    if column not in batted.columns:
        return None
    values = pd.to_numeric(batted[column], errors="coerce")
    if len(values) < minimum:
        return None
    filled = values.fillna(0.0)
    return float(filled.sum() / len(values))


def _share_where(
    events: pd.DataFrame, as_of: datetime, column: str, wanted: set[str], minimum: int
) -> float | None:
    """Share of prior events whose column holds one of ``wanted``."""
    prior = _before(events, as_of)
    if column not in prior.columns:
        return None
    values = prior[column].astype("string").dropna()
    return _rate(float(values.isin(wanted).sum()), float(len(values)), minimum)


ON_BASE_EVENTS = {"single", "double", "triple", "home_run", "walk", "intent_walk", "hit_by_pitch"}
HIT_EVENTS = {"single", "double", "triple", "home_run"}
AT_BAT_EXCLUSIONS = {"walk", "intent_walk", "hit_by_pitch", "sac_fly", "sac_bunt", "catcher_interf"}
TOTAL_BASES = {"single": 1, "double": 2, "triple": 3, "home_run": 4}


@feature(
    key="batter_prior_pa",
    entity="batter",
    sources=("silver.plate_appearances",),
    description="Plate appearances this batter had taken before this instant.",
    required_columns=("event_type",),
)
def batter_prior_pa(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """How much history there is. The denominator behind every rate below."""
    return float(len(_before(events, as_of)))


@feature(
    key="batter_obp_prior",
    entity="batter",
    sources=("silver.plate_appearances",),
    description="On-base percentage over this batter's prior plate appearances.",
    required_columns=("event_type",),
    nullable=True,
)
def batter_obp_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """On-base rate before this instant.

    Denominator is plate appearances rather than the official at-bats plus
    walks plus hit-by-pitch plus sacrifice flies. The difference is sacrifice
    bunts and catcher's interference, a fraction of a percent, and the simpler
    denominator is the one the feature store can compute without a second pass.
    """
    prior = _before(events, as_of)
    if "event_type" not in prior.columns:
        return None
    outcomes = prior["event_type"].astype("string")
    return _rate(
        float(outcomes.isin(ON_BASE_EVENTS).sum()), float(len(outcomes)), MIN_EVENTS_DEFAULT
    )


@feature(
    key="batter_k_rate_prior",
    entity="batter",
    sources=("silver.plate_appearances",),
    description="Strikeout rate over this batter's prior plate appearances.",
    required_columns=("event_type",),
    nullable=True,
)
def batter_k_rate_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Strikeout rate before this instant."""
    return _share_where(
        events, as_of, "event_type", {"strikeout", "strikeout_double_play"}, MIN_EVENTS_DEFAULT
    )


@feature(
    key="batter_bb_rate_prior",
    entity="batter",
    sources=("silver.plate_appearances",),
    description="Walk rate over this batter's prior plate appearances.",
    required_columns=("event_type",),
    nullable=True,
)
def batter_bb_rate_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Walk rate before this instant. Intentional walks included."""
    return _share_where(events, as_of, "event_type", {"walk", "intent_walk"}, MIN_EVENTS_DEFAULT)


@feature(
    key="batter_hr_rate_prior",
    entity="batter",
    sources=("silver.plate_appearances",),
    description="Home run rate over this batter's prior plate appearances.",
    required_columns=("event_type",),
    nullable=True,
)
def batter_hr_rate_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Home run rate before this instant. The target's own base rate."""
    return _share_where(events, as_of, "event_type", {"home_run"}, MIN_EVENTS_DEFAULT)


@feature(
    key="batter_slg_prior",
    entity="batter",
    sources=("silver.plate_appearances",),
    description="Slugging over this batter's prior at-bats.",
    required_columns=("event_type",),
    nullable=True,
)
def batter_slg_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Total bases per at-bat before this instant."""
    prior = _before(events, as_of)
    if "event_type" not in prior.columns:
        return None
    outcomes = prior["event_type"].astype("string").dropna()
    at_bats = outcomes[~outcomes.isin(AT_BAT_EXCLUSIONS)]
    bases = float(outcomes.map(TOTAL_BASES).fillna(0).sum())
    return _rate(bases, float(len(at_bats)), MIN_EVENTS_DEFAULT)


@feature(
    key="batter_exit_velocity_prior",
    entity="batter",
    sources=("silver.pitches",),
    description="Mean exit velocity over this batter's prior batted balls.",
    required_columns=("launch_speed_mph",),
    nullable=True,
)
def batter_exit_velocity_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Mean exit velocity before this instant.

    Measured at contact, so it is upstream of every atmospheric effect. If this
    ever correlates with air density in a fitted model, that is a leak or a
    calibration artefact, not physics.
    """
    return _mean_over_contact(events, as_of, "launch_speed_mph", MIN_EVENTS_DEFAULT)


@feature(
    key="batter_launch_angle_prior",
    entity="batter",
    sources=("silver.pitches",),
    description="Mean launch angle over this batter's prior batted balls.",
    required_columns=("launch_angle_deg", "launch_speed_mph"),
    nullable=True,
)
def batter_launch_angle_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Mean launch angle before this instant."""
    return _mean_over_contact(events, as_of, "launch_angle_deg", MIN_EVENTS_DEFAULT)


@feature(
    key="batter_barrel_rate_prior",
    entity="batter",
    sources=("silver.pitches",),
    description="Share of this batter's prior batted balls Statcast called barrels.",
    required_columns=("launch_speed_angle", "launch_speed_mph"),
    nullable=True,
)
def batter_barrel_rate_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Barrel rate before this instant.

    Savant publishes the classification directly as ``launch_speed_angle``,
    where 6 is a barrel, so the band definition never has to be reimplemented.
    """
    batted = _batted_balls_before(events, as_of)
    if "launch_speed_angle" not in batted.columns:
        return None
    values = pd.to_numeric(batted["launch_speed_angle"], errors="coerce")
    return _rate(float((values >= 6).sum()), float(len(values)), MIN_EVENTS_DEFAULT)


@feature(
    key="batter_xwoba_prior",
    entity="batter",
    sources=("silver.pitches",),
    description="Mean expected wOBA over this batter's prior batted balls.",
    required_columns=("estimated_woba_using_speedangle", "launch_speed_mph"),
    nullable=True,
)
def batter_xwoba_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Mean expected wOBA on contact before this instant.

    Savant's expected stats know exit velocity and launch angle and nothing
    about the air the ball flew through, which is exactly what makes
    actual-minus-expected an environmental residual rather than a circular one.
    """
    return _mean_over_contact(events, as_of, "estimated_woba_using_speedangle", MIN_EVENTS_DEFAULT)


@feature(
    key="pitcher_prior_batters",
    entity="pitcher",
    sources=("silver.plate_appearances",),
    description="Batters this pitcher had faced before this instant.",
    required_columns=("event_type",),
)
def pitcher_prior_batters(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """How much history there is behind the pitcher rates."""
    return float(len(_before(events, as_of)))


@feature(
    key="pitcher_k_rate_prior",
    entity="pitcher",
    sources=("silver.plate_appearances",),
    description="Strikeout rate over batters this pitcher had faced.",
    required_columns=("event_type",),
    nullable=True,
)
def pitcher_k_rate_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Strikeout rate before this instant."""
    return _share_where(
        events, as_of, "event_type", {"strikeout", "strikeout_double_play"}, MIN_EVENTS_DEFAULT
    )


@feature(
    key="pitcher_hr_rate_prior",
    entity="pitcher",
    sources=("silver.plate_appearances",),
    description="Home run rate over batters this pitcher had faced.",
    required_columns=("event_type",),
    nullable=True,
)
def pitcher_hr_rate_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Home run rate allowed before this instant.

    The pitcher-side carry signal. Home runs allowed is the most
    environment-sensitive thing a pitcher line contains.
    """
    return _share_where(events, as_of, "event_type", {"home_run"}, MIN_EVENTS_DEFAULT)


@feature(
    key="pitcher_exit_velocity_prior",
    entity="pitcher",
    sources=("silver.pitches",),
    description="Mean exit velocity this pitcher had allowed.",
    required_columns=("launch_speed_mph",),
    nullable=True,
)
def pitcher_exit_velocity_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Mean exit velocity allowed before this instant."""
    return _mean_over_contact(events, as_of, "launch_speed_mph", MIN_EVENTS_DEFAULT)


@feature(
    key="pitcher_release_speed_prior",
    entity="pitcher",
    sources=("silver.pitches",),
    description="Mean release speed over this pitcher's prior pitches.",
    required_columns=("start_speed_mph",),
    nullable=True,
)
def pitcher_release_speed_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Mean release speed before this instant. A fatigue and stuff proxy."""
    return _mean_of(events, as_of, "start_speed_mph", MIN_EVENTS_DEFAULT)


@feature(
    key="park_hr_rate_prior",
    entity="park",
    sources=("silver.plate_appearances",),
    description="Home run rate at this park before this instant.",
    required_columns=("event_type",),
    nullable=True,
)
def park_hr_rate_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Home run rate at the park before this instant.

    A raw park rate, not a park factor: it still carries whoever happened to
    play there. Residualising it against the environment is Phase 11's job.
    """
    return _share_where(events, as_of, "event_type", {"home_run"}, 200)


@feature(
    key="park_carry_index_prior",
    entity="park",
    sources=("silver.game_conditions",),
    description="Mean carry index at this park before this instant.",
    required_columns=("obs_carry_index",),
    nullable=True,
)
def park_carry_index_prior(events: pd.DataFrame, *, as_of: datetime) -> float | None:
    """Mean carry index at the park before this instant.

    Should sit near 100 by construction once a park has played enough games,
    since the index is normalised against the park's own season. Drifting away
    from it early in a season is the expanding window filling up, not a signal.
    """
    return _mean_of(events, as_of, "obs_carry_index", 10)
