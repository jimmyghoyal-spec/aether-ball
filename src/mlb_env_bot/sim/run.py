"""Assemble the simulator and run it.

Builds the resampling tables from silver and gold, refits the four L1 models
on the history available before the date being simulated, and runs the Monte
Carlo.

THE WALK-FORWARD RULE APPLIES HERE TOO
--------------------------------------
A simulator that composes models fitted on the whole season, then simulates a
game from the middle of it, has handed those models the game they are
predicting. Every component is therefore fitted on data strictly before the
simulated date, and every resampling pool is filtered the same way.

That is stricter than it sounds. The batted-ball pool a batter is resampled
from must also stop at the cutoff, or the simulation draws balls he had not
yet hit.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.features.directional_carry import _carry_ft, _flight_cache
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.models.called_strike import CALLED_STRIKE
from mlb_env_bot.models.component import Component, FittedModel, fit_final
from mlb_env_bot.models.contact import CONTACT
from mlb_env_bot.models.field_out import FIELD_OUT
from mlb_env_bot.models.xhr import XHR
from mlb_env_bot.physics.carry import carry_index, standard_carry_ft
from mlb_env_bot.physics.wind import resolve_to_ball_frame
from mlb_env_bot.sim.empirical import (
    CONTACT_CALLS,
    FAIR_CALLS,
    build_context_pool,
    build_pool,
    build_rate_table,
    build_transition_table,
)
from mlb_env_bot.sim.engine import (
    ConditionedBoard,
    GameConditions,
    GameResult,
    Lineup,
    Predictors,
    Tables,
    _angle_bucket,
    simulate_game,
)
from mlb_env_bot.storage import read_table

log = get_logger(__name__)


@dataclass(slots=True)
class SimulationReport:
    """What a Monte Carlo run produced.

    Attributes:
        games: How many games were simulated.
        as_of: The cutoff every model and pool was built before.
        total_runs: Combined runs per game.
        home_runs: Home runs hit per game.
        plate_appearances: Plate appearances per game.
    """

    games: int
    as_of: str
    total_runs: np.ndarray
    home_runs: np.ndarray
    plate_appearances: np.ndarray

    def summary(self) -> dict[str, float]:
        """Mean and spread of the quantities worth comparing."""
        return {
            "runs_mean": float(np.mean(self.total_runs)),
            "runs_sd": float(np.std(self.total_runs)),
            "runs_p10": float(np.percentile(self.total_runs, 10)),
            "runs_p90": float(np.percentile(self.total_runs, 90)),
            "home_runs_mean": float(np.mean(self.home_runs)),
            "plate_appearances_mean": float(np.mean(self.plate_appearances)),
        }

    def describe(self) -> str:
        """One-line human summary."""
        s = self.summary()
        return (
            f"{self.games:,} games: {s['runs_mean']:.2f} runs "
            f"(sd {s['runs_sd']:.2f}, p10-p90 {s['runs_p10']:.0f}-{s['runs_p90']:.0f}), "
            f"{s['home_runs_mean']:.2f} home runs, "
            f"{s['plate_appearances_mean']:.1f} plate appearances"
        )


def _predictor(component: Component, frame: pd.DataFrame) -> FittedModel:
    """Fit one component's deployed rung.

    The returned model carries the categorical encoding it was trained under.
    Without that, predicting a single row re-derives the park codes from that
    one row and the model is asked about whichever park happened to sort
    first -- silently, and with a perfectly plausible number coming back.
    """
    return fit_final(frame, component.specification(component.deployed), component)


SIM_HISTORY_DAYS = 365
"""How far back the simulator's pools and refits reach.

The simulator was built and validated on one season of history, and its pools
are per pitcher and per batter: a pitcher's repertoire from five years ago is
not the one he throws now. So it reads the year before the cutoff, which keeps
it in the regime it was measured in however many seasons the store holds.
The models scored in the ladders are trained on every season; this window is
only the simulator's.
"""


def build_tables(
    as_of: str, settings: Settings | None = None
) -> tuple[Tables, Predictors, dict[str, int]]:
    """Build every resampling pool and fit every model, all before ``as_of``.

    Args:
        as_of: ISO date. Everything used is strictly earlier than this.
        settings: Settings override.

    Returns:
        ``(tables, predictors, counts)``.

    Raises:
        ValueError: If nothing precedes the cutoff.
    """
    resolved = settings or get_settings()
    cutoff = pd.Timestamp(as_of)
    floor = cutoff - pd.Timedelta(days=SIM_HISTORY_DAYS)
    window = (
        f"CAST(official_date AS DATE) >= DATE '{floor.date()}' "
        f"AND CAST(official_date AS DATE) < DATE '{cutoff.date()}'"
    )

    pitch_event = read_table("gold", "pitch_event", resolved, where=window)
    batted_ball = read_table("gold", "batted_ball", resolved, where=window)
    games = read_table("silver", "games", resolved, where=window)
    ids = ", ".join(str(int(pk)) for pk in games["game_pk"]) if not games.empty else ""
    plate_appearances = (
        read_table("silver", "plate_appearances", resolved, where=f"game_pk IN ({ids})")
        if ids
        else pd.DataFrame()
    )
    if not plate_appearances.empty:
        plate_appearances = plate_appearances.merge(
            games[["game_pk", "official_date"]], on="game_pk", how="left"
        )

    if pitch_event.empty or batted_ball.empty:
        msg = f"nothing in the feature store before {as_of}"
        raise ValueError(msg)

    swings = pitch_event[pitch_event["is_swing"]].copy()
    taken = pitch_event[pitch_event["is_taken"]]

    pitch_event = pitch_event.copy()
    pitch_event["swung"] = pitch_event["is_swing"]
    swing = build_rate_table(pitch_event, ["balls_before", "strikes_before"], "swung")

    swings["fair"] = swings["call_code"].isin(FAIR_CALLS)
    contacted = swings[swings["call_code"].isin(CONTACT_CALLS)]
    fair = build_rate_table(contacted, ["balls_before", "strikes_before"], "fair")

    tables = Tables(
        taken_pitches=build_context_pool(
            taken, "pitcher_id", ["bat_side", "balls_before", "strikes_before"]
        ),
        swung_pitches=build_context_pool(
            swings, "pitcher_id", ["bat_side", "balls_before", "strikes_before"]
        ),
        batted_balls=build_pool(batted_ball, "batter_id"),
        swing=swing,
        fair=fair,
        hit_type=_hit_type_table(batted_ball),
        transitions=build_transition_table(plate_appearances),
    )

    predictors = Predictors(
        called_strike=_predictor(CALLED_STRIKE, taken.dropna(subset=["plate_x_ft"])),
        contact=_predictor(CONTACT, swings.dropna(subset=["plate_x_ft"])),
        home_run=_predictor(
            XHR, batted_ball.dropna(subset=["launch_speed_mph", "launch_angle_deg"])
        ),
        field_out=_predictor(
            FIELD_OUT,
            batted_ball[~batted_ball["is_home_run"]].dropna(
                subset=["launch_speed_mph", "launch_angle_deg"]
            ),
        ),
    )

    _precompute(tables, predictors)

    counts = {
        "pitches": len(pitch_event),
        "batted_balls": len(batted_ball),
        "plate_appearances": len(plate_appearances),
        "taken_pitch_pools": tables.taken_pitches.coverage,
        "swung_pitch_pools": tables.swung_pitches.coverage,
        "batters_with_own_pool": tables.batted_balls.coverage,
    }
    log.info("simulator_built", as_of=as_of, **counts)
    return tables, predictors, counts


BAT_SIDES: tuple[str, ...] = ("L", "R")


def _precompute(tables: Tables, predictors: Predictors) -> None:
    """Score every row in every pool once, up front.

    Each pitch pool is keyed by the count, so a drawn pitch was thrown at the
    count it will be scored at and its own recorded features are already the
    ones the model wants. Scoring the pool in one batched call therefore
    returns exactly the numbers a per-pitch call would, about a hundred times
    faster.

    Handedness is the one feature the simulation overrides, so both hands are
    scored and the batter's selects between them.
    """
    swung_frame = tables.swung_pitches.frame
    mean_k = (
        float(swung_frame["batter_k_rate_prior"].dropna().mean())
        if "batter_k_rate_prior" in swung_frame.columns
        and swung_frame["batter_k_rate_prior"].notna().any()
        else 0.22
    )
    mean_bb = (
        float(swung_frame["batter_bb_rate_prior"].dropna().mean())
        if "batter_bb_rate_prior" in swung_frame.columns
        and swung_frame["batter_bb_rate_prior"].notna().any()
        else 0.08
    )
    tables.contact_mean_priors = (mean_k, mean_bb)
    tables.contact_beta = (-3.618, -1.600)

    for side in BAT_SIDES:
        taken = tables.taken_pitches.frame.assign(bat_side=side)
        tables.called_strike_p[side] = predictors.called_strike.predict(taken)

        swung = swung_frame.assign(bat_side=side)
        swung["handedness_matchup"] = side + "v" + swung["pitch_hand"].astype(str)
        swung_neutral = swung.copy()
        swung_neutral["batter_k_rate_prior"] = mean_k
        swung_neutral["batter_bb_rate_prior"] = mean_bb
        p = np.clip(predictors.contact.predict(swung_neutral), 1e-4, 1.0 - 1e-4)
        tables.contact_p[side] = p
        tables.contact_logit[side] = np.log(p / (1.0 - p))

    balls = tables.batted_balls.frame
    tables.field_out_p = predictors.field_out.predict(balls)
    tables.angle_bucket = balls["launch_angle_deg"].map(_angle_bucket).to_numpy()


def condition_board(
    conditions: GameConditions, tables: Tables, predictors: Predictors
) -> ConditionedBoard:
    """Home run probability for every ball in the pool, under one night's air.

    THE ONLY THING A CHANGE OF WEATHER TOUCHES. Rebuild this array, rerun with
    the same seed, and every pitch drawn, every swing taken and every ball
    struck is identical -- the difference between the two runs is the
    environment and nothing else.
    """
    balls = tables.batted_balls.frame
    features = balls.assign(**conditions.as_features())

    out_wind = conditions.wind_out_to_center_mph
    cross_wind = conditions.wind_cross_l_to_r_mph
    density = conditions.air_density_kg_m3
    elevation = conditions.elevation_m

    if (
        out_wind is not None
        and cross_wind is not None
        and density is not None
        and elevation is not None
    ):
        cache = _flight_cache()
        std_carry = standard_carry_ft(float(elevation))

        angles = np.arange(-45, 46)
        dir_carries: dict[int, float] = {}
        dir_alongs: dict[int, float] = {}
        for ang in angles:
            ball = resolve_to_ball_frame(float(out_wind), float(cross_wind), float(ang))
            dist = _carry_ft(float(density), ball.along_m_s, ball.across_m_s, cache)
            dir_carries[int(ang)] = (
                carry_index(dist, std_carry)
                if np.isfinite(dist)
                else (conditions.carry_index or 100.0)
            )
            dir_alongs[int(ang)] = float(ball.along_m_s)

        sprays = balls["spray_angle_deg"].fillna(0).round().clip(-45, 45).astype(int)
        features["directional_carry_index"] = sprays.map(dir_carries).fillna(
            conditions.carry_index or 100.0
        )
        features["wind_along_path_mph"] = sprays.map(dir_alongs).fillna(0.0)
    elif "directional_carry_index" not in features.columns:
        features["directional_carry_index"] = conditions.carry_index or 100.0
        features["wind_along_path_mph"] = 0.0

    return ConditionedBoard(conditions=conditions, home_run_p=predictors.home_run.predict(features))


def _hit_type_table(
    batted_ball: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Which hit a ball becomes, given it was not fielded.

    Binned by launch angle, because a line drive that falls in and a fly ball
    that falls in do not produce the same hit, and a simulator that drew both
    from one pool would turn ground balls into triples.
    """
    hits = batted_ball[~batted_ball["is_home_run"] & ~batted_ball["is_field_out"]].copy()
    hits = hits[hits["sc_events"].isin(("single", "double", "triple"))]

    table: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    hits["bucket"] = hits["launch_angle_deg"].map(_angle_bucket)
    for bucket, block in hits.groupby("bucket", observed=True):
        counts = block["sc_events"].value_counts()
        table[str(bucket)] = (counts.index.to_numpy(), (counts / counts.sum()).to_numpy())

    counts = hits["sc_events"].value_counts()
    table["all"] = (counts.index.to_numpy(), (counts / counts.sum()).to_numpy())
    return table


def league_average_lineup(n: int = 9) -> Lineup:
    """Nine batters who hit at the league average, facing an average pitcher.

    Used by the condition sweep and the baseline tests, where conditioning on
    individual players would introduce selection: sweeping nine Aaron Judges
    selects extreme fly balls; sweeping the nine players with the most swings
    selects durable contact hitters: across 2026 the nine most-used batters
    carry a home run rate of 2.65% against a league 4.47%, so a sweep built on
    them would measure the environment against an unrepresentative offence and
    understate every rate by roughly 40%.

    A ``None`` identifier has no pool of its own, so every draw falls through
    to the league pool. That reproduces league-average offence exactly rather
    than approximately, because the league pool IS the league.
    """
    return Lineup(batter_ids=[None] * n, pitcher_id=None, bat_side={})


def lineup_from_ids(
    batter_ids: list[int],
    pitcher_id: int,
    batted_ball: pd.DataFrame,
    bullpen_pitcher_id: int | None = None,
    closer_pitcher_id: int | None = None,
) -> Lineup:
    """A specific matchup, with handedness and priors taken from what each batter did.

    A batter with too few batted balls of his own falls through to the league
    pool inside :class:`~mlb_env_bot.sim.empirical.Pool`, so a September
    call-up does not get a season simulated from nine swings.
    """
    sides = (
        batted_ball.dropna(subset=["bat_side"])
        .groupby("batter_id", observed=True)["bat_side"]
        .first()
        .to_dict()
    )
    k_priors = (
        batted_ball.dropna(subset=["batter_k_rate_prior"])
        .groupby("batter_id", observed=True)["batter_k_rate_prior"]
        .last()
        .to_dict()
        if "batter_k_rate_prior" in batted_ball.columns
        else {}
    )
    bb_priors = (
        batted_ball.dropna(subset=["batter_bb_rate_prior"])
        .groupby("batter_id", observed=True)["batter_bb_rate_prior"]
        .last()
        .to_dict()
        if "batter_bb_rate_prior" in batted_ball.columns
        else {}
    )
    return Lineup(
        batter_ids=list(batter_ids),
        pitcher_id=pitcher_id,
        bat_side={int(str(k)): str(v) for k, v in sides.items()},
        batter_k_prior={
            int(str(k)): float(v) for k, v in k_priors.items() if int(str(k)) in batter_ids
        },
        batter_bb_prior={
            int(str(k)): float(v) for k, v in bb_priors.items() if int(str(k)) in batter_ids
        },
        bullpen_pitcher_id=bullpen_pitcher_id,
        closer_pitcher_id=closer_pitcher_id,
    )


def simulate(
    board: ConditionedBoard,
    tables: Tables,
    home: Lineup,
    away: Lineup,
    *,
    games: int = 500,
    as_of: str = "",
    seed: int = 17,
) -> SimulationReport:
    """Run the Monte Carlo.

    Args:
        board: The air every simulated game is played in, already scored.
        tables: Resampling pools.
        home: Home lineup.
        away: Away lineup.
        games: How many games to simulate.
        as_of: Recorded in the report.
        seed: Seeded so a run is reproducible, and so two condition sweeps
            draw the SAME pitches and batted balls. Without that the
            difference between them would be mostly sampling noise.

    Returns:
        The report.
    """
    rng = np.random.default_rng(seed)
    results: list[GameResult] = [
        simulate_game(home, away, board, tables, rng) for _ in range(games)
    ]

    return SimulationReport(
        games=games,
        as_of=as_of,
        total_runs=np.array([r.total_runs for r in results]),
        home_runs=np.array([r.home_runs_hit for r in results]),
        plate_appearances=np.array([r.plate_appearances for r in results]),
    )


CARRY_SWEEP: tuple[float, ...] = (92.0, 96.0, 100.0, 104.0, 108.0)
"""The observed range of the carry index, from Phase 6.

Roughly 91 to 108 across 2026. The ends are extreme days, not typical ones --
a park's own game-to-game spread is closer to four points -- so a sweep across
the whole range answers "how much could the air matter" rather than "how much
does it usually".
"""


def sweep_conditions(
    park_id: str,
    tables: Tables,
    predictors: Predictors,
    home: Lineup,
    away: Lineup,
    *,
    carries: tuple[float, ...] = CARRY_SWEEP,
    games: int = 2000,
    seed: int = 17,
) -> pd.DataFrame:
    """Simulate the same matchup across a range of air, and report the spread.

    Every run uses the SAME seed, so the pitches drawn, the swings taken and
    the balls struck are identical across rows. The only thing that differs is
    the home run probability attached to each struck ball. Without that the
    differences between rows would be mostly sampling noise, and with 2,000
    games the noise on runs is about 0.1 -- comparable to the effect being
    measured.

    Args:
        park_id: Park to simulate in.
        tables: Resampling pools.
        predictors: The fitted L1 models.
        home: Home lineup.
        away: Away lineup.
        carries: Carry index values to sweep.
        games: Games per condition.
        seed: Shared across every row, deliberately.

    Returns:
        One row per condition.
    """
    rows = []
    for carry in carries:
        board = condition_board(GameConditions(park_id, carry, 0.0), tables, predictors)
        summary = simulate(board, tables, home, away, games=games, seed=seed).summary()
        rows.append(
            {
                "park_id": park_id,
                "carry_index": carry,
                "mean_home_run_probability": float(board.home_run_p.mean()),
                "runs": summary["runs_mean"],
                "runs_sd": summary["runs_sd"],
                "home_runs": summary["home_runs_mean"],
                "plate_appearances": summary["plate_appearances_mean"],
            }
        )

    frame = pd.DataFrame(rows)
    base = frame[frame["carry_index"] == 100.0]
    reference = float(base["runs"].iloc[0]) if len(base) else float(frame["runs"].mean())
    frame["runs_vs_neutral"] = frame["runs"] - reference
    return frame
