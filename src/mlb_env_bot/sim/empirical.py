"""Empirical pools and transition tables the simulator draws from.

The component models in L1 answer conditional questions -- given this batted
ball, will it leave the yard; given this swing, will it connect. A simulator
needs more than that. It needs to produce the batted ball in the first place,
decide whether the batter offered, and move runners once the ball is hit.

None of that is modelled. It is RESAMPLED from what actually happened.

Why resampling rather than a generative model
---------------------------------------------
A fitted distribution over exit velocity, launch angle and spray angle would
carry its own error, and that error would be larger than the environmental
effects this project exists to measure -- a few percentage points on home run
probability. Inventing a generative model to study a small effect is a good
way to measure the generative model instead.

Resampling has no such error. Drawing a real batted ball preserves the joint
distribution of exit velocity, launch angle and spray angle exactly, including
the correlations a parametric fit would smooth away, and it never produces a
ball nobody hit.

It also gives the counterfactual this project is built around. Take the same
struck ball and fly it through a different night's air: everything about the
contact is held fixed by construction, and only the environment moves. That is
precisely the experiment, and it falls out of the design rather than having to
be arranged.

What is resampled, and what is modelled
---------------------------------------
    resampled      pitches from a pitcher's repertoire
                   batted balls from a batter's contact
                   swing decisions, by count and location
                   fair/foul, by count
                   hit type, given the ball was not fielded
                   baserunner advancement, by state and event

    modelled (L1)  called strike, given a taken pitch
                   contact, given a swing
                   home run, given a batted ball   <- environment enters here
                   field out, given a ball in play

Environment enters through the L1 models and nowhere else. No table in this
module is conditioned on weather, and none may be: a resampling pool built
per-condition would apply the environment twice, once in the pool and once in
the model, which is exactly the game-level multiplier CLAUDE.md forbids.
"""

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

SWING_CALLS: frozenset[str] = frozenset({"F", "S", "X", "D", "E", "T", "W", "L", "M", "O"})
CONTACT_CALLS: frozenset[str] = frozenset({"F", "X", "D", "E", "T", "L"})
FAIR_CALLS: frozenset[str] = frozenset({"X", "D", "E"})

HIT_EVENTS: tuple[str, ...] = ("single", "double", "triple")

MIN_POOL = 25
"""Below this, an entity's own pool is too thin and the league pool is used.

A batter with nine batted balls resampled into a full season would repeat the
same nine outcomes hundreds of times, and the simulated distribution would
carry his sample noise as if it were his talent.
"""


@dataclass(slots=True)
class Pool:
    """A resampling pool with a league-wide fallback.

    Attributes:
        by_entity: Row indices per entity id.
        league: Row indices for everyone.
        frame: The rows themselves.
        min_rows: Below this an entity falls back to the league pool.
    """

    by_entity: dict[Any, np.ndarray]
    league: np.ndarray
    frame: pd.DataFrame
    min_rows: int = MIN_POOL

    def draw_index(self, entity: Any, rng: np.random.Generator) -> int:
        """Draw one row POSITION, or from the league pool if too thin."""
        candidates = self.by_entity.get(entity)
        if candidates is None or len(candidates) < self.min_rows:
            candidates = self.league
        return int(rng.choice(candidates))

    def draw(self, entity: Any, rng: np.random.Generator) -> pd.Series:
        """Draw one row for an entity, or from the league if too thin."""
        return self.frame.iloc[self.draw_index(entity, rng)]

    def draw_many(self, entity: Any, n: int, rng: np.random.Generator) -> pd.DataFrame:
        """Draw ``n`` rows at once, which is far cheaper than ``n`` draws."""
        candidates = self.by_entity.get(entity)
        if candidates is None or len(candidates) < self.min_rows:
            candidates = self.league
        return self.frame.iloc[rng.choice(candidates, size=n)]

    @property
    def coverage(self) -> int:
        """How many entities have a pool of their own."""
        return sum(1 for v in self.by_entity.values() if len(v) >= self.min_rows)


def build_pool(frame: pd.DataFrame, entity_column: str, min_rows: int = MIN_POOL) -> Pool:
    """Index a frame by entity for resampling.

    Positions are stored rather than copies, so a season of pitches costs one
    array of indices per pitcher instead of one frame each.
    """
    reset = frame.reset_index(drop=True)
    by_entity = {
        entity: group.to_numpy()
        for entity, group in reset.groupby(entity_column, observed=True).groups.items()
    }
    return Pool(
        by_entity=by_entity,
        league=np.arange(len(reset)),
        frame=reset,
        min_rows=min_rows,
    )


@dataclass(slots=True)
class RateTable:
    """A probability looked up by key, with a global fallback.

    Attributes:
        rates: Probability per key.
        counts: Sample size behind each key.
        fallback: Used where a key is unseen or too thin.
        min_count: Below this the fallback is used instead.
    """

    rates: dict[Any, float]
    counts: dict[Any, int]
    fallback: float
    min_count: int = 30

    def get(self, key: Any) -> float:
        """The rate for one key, falling back where evidence is thin."""
        if self.counts.get(key, 0) < self.min_count:
            return self.fallback
        return self.rates[key]


def build_rate_table(
    frame: pd.DataFrame, keys: list[str], outcome: str, min_count: int = 30
) -> RateTable:
    """Tabulate ``outcome`` by ``keys``.

    Args:
        frame: Rows to tabulate.
        keys: Grouping columns.
        outcome: Boolean column being averaged.
        min_count: Below this a cell falls back to the global rate.

    Returns:
        The table, with the global rate as its fallback.
    """
    grouped = frame.groupby(keys, observed=True)[outcome].agg(["mean", "size"])
    return RateTable(
        rates={k: float(v) for k, v in grouped["mean"].items()},
        counts={k: int(v) for k, v in grouped["size"].items()},
        fallback=float(frame[outcome].mean()),
        min_count=min_count,
    )


@dataclass(slots=True)
class TransitionTable:
    """Where the runners end up, and how many score.

    Keyed by ``(base_out_state_before, event_type)``. Each entry holds the
    observed outcomes and their frequencies, and one is drawn.

    Derived rather than coded. Writing down the baserunning rules by hand
    would mean inventing the probability that a runner goes first to third,
    which varies by event, by park and by who is running. The season already
    answers it.
    """

    outcomes: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
    fallback: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def draw(self, state: str, event: str, rng: np.random.Generator) -> tuple[str, int]:
        """Draw an outcome for one plate appearance.

        Returns:
            ``(base_out_state_after, runs_scored)``. The state is
            ``"inning_over"`` where the third out was recorded.
        """
        entry = self.outcomes.get((state, event)) or self.fallback.get(event)
        if entry is None:
            return _advance_out(state), 0
        options, weights = entry
        chosen = options[rng.choice(len(options), p=weights)]
        after, runs = chosen.split("|")
        return after, int(runs)


STATE_PATTERN = re.compile(r"^(?P<bases>[_\d]{4})(?P<outs>\d)out$")
"""Base-out states look like ``____0out``, ``1_3_2out``, ``123_1out``.

Four characters of base occupancy, then the out count. Parsed rather than
sliced blindly so a change in the silver format fails loudly here instead of
silently producing states the transition table has never seen.
"""


def parse_state(state: str) -> tuple[str, int] | None:
    """Split a base-out state into occupancy and outs, or None if malformed."""
    match = STATE_PATTERN.match(state)
    if match is None:
        return None
    return match.group("bases"), int(match.group("outs"))


def _advance_out(state: str) -> str:
    """Add one out to a state, ending the inning at three."""
    parsed = parse_state(state)
    if parsed is None:
        return "inning_over"
    bases, outs = parsed
    if outs >= 2:
        return "inning_over"
    return f"{bases}{outs + 1}out"


def build_transition_table(plate_appearances: pd.DataFrame, min_count: int = 20) -> TransitionTable:
    """Learn baserunning from consecutive plate appearances.

    The feed publishes the state each plate appearance BEGAN in, never the
    state it produced. The state after one plate appearance is therefore the
    state before the next one in the same half inning, and the last plate
    appearance of a half inning ends it.

    Runs scored are read from the batting side's score, which moves only on
    the plate appearance that drove them in.

    Args:
        plate_appearances: Silver plate appearances.
        min_count: Cells below this fall back to the event's overall
            distribution across all states.

    Returns:
        The fitted table.
    """
    frame = plate_appearances.sort_values(
        ["game_pk", "inning", "is_top_inning", "at_bat_index"]
    ).copy()

    half = ["game_pk", "inning", "is_top_inning"]
    grouped = frame.groupby(half, observed=True)
    frame["state_after"] = grouped["base_out_state_before"].shift(-1)
    frame["state_after"] = frame["state_after"].fillna("inning_over")

    frame["runs"] = grouped["batting_score_before"].shift(-1) - frame["batting_score_before"]
    last = frame["state_after"] == "inning_over"
    frame.loc[last, "runs"] = frame.loc[last, "rbi"].fillna(0)
    frame["runs"] = frame["runs"].fillna(0).clip(lower=0).astype(int)

    usable = frame.dropna(subset=["base_out_state_before", "event_type"])
    usable = usable[usable["runs"] <= 4]
    usable["outcome"] = usable["state_after"].astype(str) + "|" + usable["runs"].astype(str)

    outcomes: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for (state, event), block in usable.groupby(
        ["base_out_state_before", "event_type"], observed=True
    ):
        if len(block) < min_count:
            continue
        counts = block["outcome"].value_counts()
        outcomes[(str(state), str(event))] = (
            counts.index.to_numpy(),
            (counts / counts.sum()).to_numpy(),
        )

    fallback: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for event, block in usable.groupby("event_type", observed=True):
        counts = block["outcome"].value_counts()
        fallback[str(event)] = (
            counts.index.to_numpy(),
            (counts / counts.sum()).to_numpy(),
        )

    log.info(
        "transition_table_built",
        cells=len(outcomes),
        events=len(fallback),
        plate_appearances=len(usable),
    )
    return TransitionTable(outcomes=outcomes, fallback=fallback)


@dataclass(slots=True)
class ContextPool:
    """A resampling pool keyed by entity AND situation, with two fallbacks.

    Built because a flat pool gets the sequence wrong. What a pitcher throws
    depends on the count -- 3-0 is a strike over the plate, 0-2 is a slider in
    the dirt -- and drawing uniformly from his season hands every count the
    same location distribution.

    The swing rate is already conditioned on the count, so a uniform pitch
    draw makes the joint distribution inconsistent: an 0-2 pitch gets the
    chase-pitch swing rate applied to an average-location pitch. Strikeouts
    and walks both inflate, because plate appearances end in the count instead
    of in play.

    Three levels, each falling through when the evidence is thin:

        (entity, context)   this pitcher, this count
        (context,)          any pitcher, this count
        league              anything

    Attributes:
        by_pair: Row indices per ``(entity, context)``.
        by_context: Row indices per context, across all entities.
        league: Row indices for everything.
        frame: The rows themselves.
        min_rows: Below this a level falls through to the next.
    """

    by_pair: dict[Any, np.ndarray]
    by_context: dict[Any, np.ndarray]
    league: np.ndarray
    frame: pd.DataFrame
    min_rows: int = MIN_POOL

    def draw_index(self, entity: Any, context: Any, rng: np.random.Generator) -> int:
        """Draw one row POSITION for an entity in a situation.

        Returns a position rather than the row because the model probability
        for every row in the pool is precomputed once, and a position is what
        indexes into it. Materialising the row would cost more than the rest
        of the plate appearance put together.
        """
        candidates = self.by_pair.get((entity, context))
        if candidates is None or len(candidates) < self.min_rows:
            candidates = self.by_context.get(context)
        if candidates is None or len(candidates) < self.min_rows:
            candidates = self.league
        return int(rng.choice(candidates))

    def draw(self, entity: Any, context: Any, rng: np.random.Generator) -> pd.Series:
        """Draw one row for an entity in a situation."""
        return self.frame.iloc[self.draw_index(entity, context, rng)]

    @property
    def coverage(self) -> int:
        """How many entity-context pairs have a pool of their own."""
        return sum(1 for v in self.by_pair.values() if len(v) >= self.min_rows)


def build_context_pool(
    frame: pd.DataFrame,
    entity_column: str,
    context_columns: list[str],
    min_rows: int = MIN_POOL,
) -> ContextPool:
    """Index a frame by entity and situation for resampling."""
    reset = frame.reset_index(drop=True)
    context = (
        reset[context_columns].astype("object").agg(tuple, axis=1)
        if len(context_columns) > 1
        else reset[context_columns[0]]
    )
    reset = reset.assign(_context=context)

    return ContextPool(
        by_pair={
            key: group.to_numpy()
            for key, group in reset.groupby(
                [entity_column, "_context"], observed=True
            ).groups.items()
        },
        by_context={
            key: group.to_numpy()
            for key, group in reset.groupby("_context", observed=True).groups.items()
        },
        league=np.arange(len(reset)),
        frame=reset,
        min_rows=min_rows,
    )
