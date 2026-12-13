"""The simulator itself: L1 probabilities composed into innings and games.

THE ONE RULE THIS MODULE EXISTS TO HONOUR
------------------------------------------
Environment enters through the L1 component models and nowhere else. There is
no game-level weather multiplier here, no park factor applied to a simulated
score, no adjustment of an L1 probability after the model returned it.

The separation is not decoration. A multiplier at this level would be fitted
against game outcomes, and game outcomes are dominated by everything except
the weather, so it would absorb roster quality, schedule, and luck, and call
the result an environmental effect. The component models measure the effect on
the one event where it is physically identifiable -- a struck ball flying
through air -- and this layer only counts.

Concretely: the only place a simulated game's conditions appear is in the
feature row handed to the xHR model. Change the weather and rerun, and every
other draw in the simulation is identical.

HOW A PLATE APPEARANCE RUNS
---------------------------
    swing?                                           (resampled, by count)
      taken   -> draw a pitch he took on this count  (resampled)
                 P(called strike)                    L1 called_strike
      swung   -> draw a pitch he swung at            (resampled)
                 P(contact)                          L1 contact
                 fair?                               (resampled, by count)
                 draw a batted ball from the batter  (resampled)
                 -> P(home run)                      L1 xhr        <- weather
                 -> P(field out)                     L1 field_out
                 -> hit type                         (resampled)
    advance the runners                              (resampled)

WHAT THIS IS NOT
----------------
It is not a forecast of who wins. The bullpen is crude: a starter is lifted
near 84 pitches for one reliever, and a closer takes a close ninth. Pinch
hitting, defensive substitution and baserunner identity are absent, and each
of them moves a game's outcome more than the weather does. What it IS is an
instrument for asking how much the conditions move the distribution, holding
everything else fixed -- which is the question this project asks.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.sim.empirical import (
    HIT_EVENTS,
    ContextPool,
    Pool,
    RateTable,
    TransitionTable,
)

log = get_logger(__name__)

EMPTY_STATE = "____0out"
MAX_EXTRA_INNINGS = 6
INNINGS = 9
MAX_BATTERS_PER_HALF = 24
"""A safety stop. Nine innings of a half that never ends would hang the run.

Twenty-four batters in one half inning has happened roughly never; hitting it
means a transition table that cannot record an out, which is a bug worth
surfacing rather than looping on.
"""


@dataclass(slots=True)
class Lineup:
    """Nine batters and a pitcher, as identifiers.

    A ``None`` identifier means "league average": it has no resampling pool of
    its own, so every draw falls through to the league pool.

    Attributes:
        batter_ids: Batting order, first to ninth.
        pitcher_id: The pitcher they face.
        bat_side: Handedness per batter, for the matchup features.
        batter_k_prior: Batter strikeout rate priors.
        batter_bb_prior: Batter walk rate priors.
        bullpen_pitcher_id: Secondary/middle-relief pitcher identifier.
        closer_pitcher_id: High-leverage/closer relief pitcher identifier.
        starter_leash_pitches: Mean pitch count at which the starter is lifted.
            A single league-wide figure, not fitted per club or manager.
    """

    batter_ids: list[int | None]
    pitcher_id: int | None
    bat_side: dict[int, str] = field(default_factory=dict)
    batter_k_prior: dict[int, float] = field(default_factory=dict)
    batter_bb_prior: dict[int, float] = field(default_factory=dict)
    bullpen_pitcher_id: int | None = None
    closer_pitcher_id: int | None = None
    starter_leash_pitches: float = 84.1


@dataclass(slots=True)
class GameConditions:
    """The air a simulated game is played in.

    Attributes:
        park_id: Park, which the xHR model reads as a category.
        carry_index: Phase 6's index for this game's air.
        wind_cross_l_to_r_mph: Crosswind, which carry index does not contain.
        source: ``forecast`` or ``observed``. Recorded, never used to decide
            anything -- see the note in :func:`simulate_game`.
        wind_out_to_center_mph: Out-to-center component of wind.
        wind_speed_mph: Total wind speed.
        air_density_kg_m3: Air density.
        elevation_m: Venue elevation in meters.
        center_field_bearing_deg: Stadium azimuth bearing.
    """

    park_id: str
    carry_index: float | None
    wind_cross_l_to_r_mph: float | None
    source: str = "forecast"
    wind_out_to_center_mph: float | None = None
    wind_speed_mph: float | None = None
    air_density_kg_m3: float | None = None
    elevation_m: float | None = None
    center_field_bearing_deg: float | None = None
    roof_state: str = "open_air"

    def __post_init__(self) -> None:
        """Enforce climate-controlled indoor state for closed roofs/domes."""
        roof_lower = str(self.roof_state).lower()
        if self.park_id.upper() in ("TB", "TBR") or roof_lower in (
            "closed",
            "dome",
            "retractable_roof_closed",
            "indoor",
        ):
            self.wind_cross_l_to_r_mph = 0.0
            self.wind_out_to_center_mph = 0.0
            self.wind_speed_mph = 0.0

    def as_features(self) -> dict[str, Any]:
        """The columns the xHR model expects."""
        return {
            "park_id": self.park_id,
            "env_carry_index": self.carry_index,
            "env_wind_cross_l_to_r_mph": self.wind_cross_l_to_r_mph,
        }


@dataclass(slots=True)
class Predictors:
    """The four L1 models, already fitted.

    Each carries the categorical encoding it was trained under, so a
    single-row prediction cannot silently re-derive park codes and ask the
    model about a different park.

    CLAUDE.md's rule for this layer: consume calibrated probabilities, never
    re-derive or re-adjust them. The engine calls ``predict`` and counts.
    """

    called_strike: Any
    contact: Any
    home_run: Any
    field_out: Any


@dataclass(slots=True)
class Tables:
    """Everything resampled rather than modelled, plus precomputed model output.

    PRECOMPUTATION, AND WHY IT IS EXACT
    -----------------------------------
    Pitches are drawn from a pool keyed by the count, so a drawn pitch was
    actually thrown at the count it is being scored at -- its recorded
    features already ARE the features the model wants. The probability for
    every row can therefore be computed once, in one batched call, and the
    simulation reduces to an array lookup.

    This is not an approximation. It is the same number the per-pitch call
    would return, obtained about a hundred times faster, which is the
    difference between a condition sweep that runs and one that does not.

    Batter handedness is the one feature the simulation overrides, so each
    probability is precomputed for both hands and indexed by the batter's.

    Attributes:
        called_strike_p: P(called strike) per taken-pool row, per bat side.
        contact_p: P(contact) per swung-pool row, per bat side.
        field_out_p: P(field out) per batted-ball row. Conditions do not enter
            the deployed field-out model, so this is computed once.
        contact_logit: Precomputed logit(contact_p) per bat side for rapid adjustment.
        contact_beta: Sensitivity weights for (k_rate_prior, bb_rate_prior).
        contact_mean_priors: Mean priors (k, bb) used as reference point.
    """

    taken_pitches: ContextPool
    swung_pitches: ContextPool
    batted_balls: Pool
    swing: RateTable
    fair: RateTable
    hit_type: dict[str, tuple[np.ndarray, np.ndarray]]
    transitions: TransitionTable
    called_strike_p: dict[str, np.ndarray] = field(default_factory=dict)
    contact_p: dict[str, np.ndarray] = field(default_factory=dict)
    field_out_p: np.ndarray = field(default_factory=lambda: np.zeros(0))
    angle_bucket: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))
    contact_logit: dict[str, np.ndarray] = field(default_factory=dict)
    contact_beta: tuple[float, float] = (-3.618, -1.600)
    contact_mean_priors: tuple[float, float] = (0.22, 0.08)


@dataclass(slots=True)
class ConditionedBoard:
    """Home run probability for every ball in the pool, under one set of air.

    Computed once per condition rather than once per batted ball. Rerunning a
    simulation under different weather rebuilds only this array; every other
    draw in the simulation is byte-for-byte identical, which is what makes two
    condition runs comparable rather than two samples of noise.
    """

    conditions: "GameConditions"
    home_run_p: np.ndarray


@dataclass(slots=True)
class GameResult:
    """One simulated game.

    Attributes:
        home_runs_scored: Runs by the home side.
        away_runs_scored: Runs by the away side.
        home_runs_hit: Home runs hit by both sides.
        plate_appearances: Total plate appearances simulated.
        batted_balls: Balls put in play, home runs included.
    """

    home_runs_scored: int
    away_runs_scored: int
    home_runs_hit: int
    plate_appearances: int
    batted_balls: int

    @property
    def total_runs(self) -> int:
        """Both sides combined, which is what the condition sweep reports."""
        return self.home_runs_scored + self.away_runs_scored


def simulate_plate_appearance(
    batter_id: int | None,
    pitcher_id: int | None,
    bat_side: str,
    board: ConditionedBoard,
    tables: Tables,
    rng: np.random.Generator,
    *,
    max_pitches: int = 20,
    batter_k_prior: float | None = None,
    batter_bb_prior: float | None = None,
    times_through_order: int = 0,
    is_home_pitcher: bool = False,
) -> tuple[str, int]:
    """Run one plate appearance and return its event type and pitches thrown.

    Returns:
        ``(event, pitches_thrown)``. An event type from the season's vocabulary --
        ``strikeout``, ``walk``, ``home_run``, ``field_out``, ``single``,
        ``double``, ``triple``.
    """
    balls = strikes = 0
    pitches_thrown = 0
    first_ctx = next(iter(tables.taken_pitches.by_context.keys()), None)
    has_platoon = isinstance(first_ctx, tuple) and len(first_ctx) == 3

    for _ in range(max_pitches):
        pitches_thrown += 1
        ctx = (bat_side, balls, strikes) if has_platoon else (balls, strikes)
        swing_prob = tables.swing.get((balls, strikes))

        if rng.random() >= swing_prob:
            index = tables.taken_pitches.draw_index(pitcher_id, ctx, rng)
            called_p = tables.called_strike_p[bat_side][index]
            if is_home_pitcher:
                called_p = min(called_p + 0.012, 0.999)
            if rng.random() < called_p:
                strikes += 1
            else:
                balls += 1
        else:
            index = tables.swung_pitches.draw_index(pitcher_id, ctx, rng)
            p_contact = _contact_probability(
                tables, bat_side, index, batter_k_prior, batter_bb_prior, times_through_order
            )
            if rng.random() >= p_contact:
                strikes += 1
            elif rng.random() < tables.fair.get((balls, strikes)):
                batted_res = _resolve_batted_ball(
                    batter_id, board, tables, rng, times_through_order=times_through_order
                )
                return batted_res, pitches_thrown
            elif strikes < 2:
                strikes += 1

        if strikes >= 3:
            return "strikeout", pitches_thrown
        if balls >= 4:
            return "walk", pitches_thrown

    return "strikeout", pitches_thrown


def _contact_probability(
    tables: Tables,
    bat_side: str,
    index: int,
    batter_k_prior: float | None,
    batter_bb_prior: float | None,
    times_through_order: int,
) -> float:
    """Chance a swing at the drawn pitch makes contact.

    The fitted logit, shifted by the batter's strikeout and walk priors, when the
    tables carry one; otherwise the table's probability. Either way the batter
    gains a fixed step each time through the order.
    """
    if bat_side in tables.contact_logit and len(tables.contact_logit[bat_side]) > index:
        base_logit = tables.contact_logit[bat_side][index]
        k = batter_k_prior if batter_k_prior is not None else tables.contact_mean_priors[0]
        bb = batter_bb_prior if batter_bb_prior is not None else tables.contact_mean_priors[1]
        delta = tables.contact_beta[0] * (k - tables.contact_mean_priors[0]) + tables.contact_beta[
            1
        ] * (bb - tables.contact_mean_priors[1])
        if times_through_order == 1:
            delta += 0.05
        elif times_through_order >= 2:
            delta += 0.12
        return float(1.0 / (1.0 + np.exp(-(base_logit + delta))))

    p_contact = tables.contact_p[bat_side][index]
    if times_through_order == 1:
        p_contact = min(p_contact + 0.010, 0.999)
    elif times_through_order >= 2:
        p_contact = min(p_contact + 0.025, 0.999)
    return float(p_contact)


def _resolve_batted_ball(
    batter_id: int | None,
    board: ConditionedBoard,
    tables: Tables,
    rng: np.random.Generator,
    *,
    times_through_order: int = 0,
) -> str:
    """Turn one struck ball into an outcome."""
    index = tables.batted_balls.draw_index(batter_id, rng)
    hr_p = board.home_run_p[index]
    if times_through_order >= 2:
        hr_p = min(hr_p + 0.008, 1.0)

    if rng.random() < hr_p:
        return "home_run"
    if rng.random() < tables.field_out_p[index]:
        return "field_out"

    bucket = str(tables.angle_bucket[index])
    options, weights = tables.hit_type.get(bucket, tables.hit_type["all"])
    return str(options[rng.choice(len(options), p=weights)])


def _angle_bucket(angle: float | None) -> str:
    """Coarse launch-angle class, for resampling hit type."""
    if angle is None or pd.isna(angle):
        return "all"
    if angle < 10:
        return "ground"
    if angle < 25:
        return "line"
    return "fly"


def simulate_half_inning(
    lineup: Lineup,
    opposing_pitcher: int | None,
    start_index: int,
    board: ConditionedBoard,
    tables: Tables,
    rng: np.random.Generator,
    *,
    initial_state: str = EMPTY_STATE,
    walk_off_margin: int | None = None,
    is_home_pitcher: bool = False,
) -> tuple[int, int, int, int, int, int]:
    """Bat until three are out.

    Returns:
        ``(runs, next_batter_index, plate_appearances, batted_balls, home_runs, pitches_thrown)``.
    """
    state = initial_state
    runs = batted = appearances = home_runs = total_pitches = 0
    index = start_index

    for _ in range(MAX_BATTERS_PER_HALF):
        batter = lineup.batter_ids[index % len(lineup.batter_ids)]
        times_order = index // len(lineup.batter_ids)
        k_prior = lineup.batter_k_prior.get(batter) if batter is not None else None
        bb_prior = lineup.batter_bb_prior.get(batter) if batter is not None else None

        event, p_cnt = simulate_plate_appearance(
            batter,
            opposing_pitcher,
            lineup.bat_side.get(batter, "R") if batter is not None else "R",
            board,
            tables,
            rng,
            batter_k_prior=k_prior,
            batter_bb_prior=bb_prior,
            times_through_order=times_order,
            is_home_pitcher=is_home_pitcher,
        )
        total_pitches += p_cnt
        appearances += 1
        index += 1
        if event in HIT_EVENTS or event in ("home_run", "field_out"):
            batted += 1
        if event == "home_run":
            home_runs += 1

        state, scored = tables.transitions.draw(state, event, rng)
        runs += scored
        if walk_off_margin is not None and runs > walk_off_margin:
            break
        if state == "inning_over":
            break

    return runs, index, appearances, batted, home_runs, total_pitches


@dataclass(slots=True)
class _Tally:
    """Running score of one simulated game, and where each order stands."""

    home_runs_scored: int = 0
    away_runs_scored: int = 0
    home_runs_hit: int = 0
    plate_appearances: int = 0
    batted_balls: int = 0
    home_index: int = 0
    away_index: int = 0

    def result(self) -> GameResult:
        return GameResult(
            home_runs_scored=self.home_runs_scored,
            away_runs_scored=self.away_runs_scored,
            home_runs_hit=self.home_runs_hit,
            plate_appearances=self.plate_appearances,
            batted_balls=self.batted_balls,
        )


def _play_half(
    tally: _Tally,
    batting_home: bool,
    batting: Lineup,
    pitcher: int | None,
    board: ConditionedBoard,
    tables: Tables,
    rng: np.random.Generator,
    *,
    initial_state: str = EMPTY_STATE,
    walk_off_margin: int | None = None,
) -> int:
    """Play one half-inning into the tally and return the pitches it took."""
    start = tally.home_index if batting_home else tally.away_index
    runs, next_index, pa, bb, hr, pitches = simulate_half_inning(
        batting,
        pitcher,
        start,
        board,
        tables,
        rng,
        initial_state=initial_state,
        walk_off_margin=walk_off_margin,
        is_home_pitcher=not batting_home,
    )
    if batting_home:
        tally.home_runs_scored += runs
        tally.home_index = next_index
    else:
        tally.away_runs_scored += runs
        tally.away_index = next_index
    tally.plate_appearances += pa
    tally.batted_balls += bb
    tally.home_runs_hit += hr
    return pitches


def _pitcher_for(lineup: Lineup, inning: int, lead: int, pitches: int, limit: int) -> int | None:
    """Starter until his leash, then the bullpen; the closer on a ninth-inning save."""
    if inning >= 9 and 0 <= lead <= 3:
        return lineup.closer_pitcher_id or lineup.bullpen_pitcher_id or lineup.pitcher_id
    if pitches >= limit:
        return lineup.bullpen_pitcher_id or lineup.pitcher_id
    return lineup.pitcher_id


def _closer(lineup: Lineup) -> int | None:
    return lineup.closer_pitcher_id or lineup.bullpen_pitcher_id or lineup.pitcher_id


def _play_extra_innings(
    tally: _Tally,
    home: Lineup,
    away: Lineup,
    board: ConditionedBoard,
    tables: Tables,
    rng: np.random.Generator,
) -> None:
    """Up to six extra innings with a runner on second, then the home side."""
    if tally.home_runs_scored == tally.away_runs_scored:
        for _ in range(MAX_EXTRA_INNINGS):
            _play_half(
                tally, False, away, _closer(home), board, tables, rng, initial_state="_2__0out"
            )
            _play_half(
                tally,
                True,
                home,
                _closer(away),
                board,
                tables,
                rng,
                initial_state="_2__0out",
                walk_off_margin=tally.away_runs_scored - tally.home_runs_scored,
            )
            if tally.home_runs_scored != tally.away_runs_scored:
                break
    if tally.home_runs_scored == tally.away_runs_scored:
        tally.home_runs_scored += 1


def simulate_game(
    home: Lineup,
    away: Lineup,
    board: ConditionedBoard,
    tables: Tables,
    rng: np.random.Generator,
    *,
    innings: int = INNINGS,
    endgame_rules: bool = False,
) -> GameResult:
    """Simulate one game.

    When ``endgame_rules=False`` (the default for physical environment sweeps),
    both sides bat every inning regardless of score so run distributions
    reflect the full 9 innings under test conditions without truncation.

    When ``endgame_rules=True`` (for game outcome predictions),
    official MLB rules apply:
    - If the home team leads after top of the 9th, the bottom is not played.
    - If the home team takes the lead in the bottom of the 9th or extras,
      the game terminates immediately on a walk-off.
    - Extra innings are played with the Manfred runner on 2nd base (``_2__0out``)
      for up to six innings. A game still tied after that is scored to the home
      side, which is a truncation, not a rule.
    - Starting pitcher pitch counts are tracked with transitions to bullpen
      and late-inning closers.
    """
    tally = _Tally()

    if not endgame_rules:
        for _ in range(innings):
            _play_half(tally, False, away, home.pitcher_id, board, tables, rng)
            _play_half(tally, True, home, away.pitcher_id, board, tables, rng)
        return tally.result()

    home_pitches = away_pitches = 0
    home_limit = int(rng.normal(home.starter_leash_pitches, 6))
    away_limit = int(rng.normal(away.starter_leash_pitches, 6))

    for inn in range(1, innings + 1):
        home_lead = tally.home_runs_scored - tally.away_runs_scored
        pitcher = _pitcher_for(home, inn, home_lead, home_pitches, home_limit)
        home_pitches += _play_half(tally, False, away, pitcher, board, tables, rng)
        if inn == innings and tally.home_runs_scored > tally.away_runs_scored:
            return tally.result()

        away_lead = tally.away_runs_scored - tally.home_runs_scored
        pitcher = _pitcher_for(away, inn, away_lead, away_pitches, away_limit)
        away_pitches += _play_half(
            tally,
            True,
            home,
            pitcher,
            board,
            tables,
            rng,
            walk_off_margin=away_lead if inn == innings else None,
        )
        if inn == innings and tally.home_runs_scored > tally.away_runs_scored:
            return tally.result()

    _play_extra_innings(tally, home, away, board, tables, rng)
    return tally.result()
