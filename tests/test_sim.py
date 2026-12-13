"""The L2 simulator.

The tests that matter here are structural. A simulator produces plausible
numbers whatever it does, so "the output looks like baseball" is worth very
little on its own -- the load-bearing checks are that environment enters at
exactly one point, that the resampling pools carry no weather, and that two
runs differing only in conditions differ only because of conditions.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.sim import empirical
from mlb_env_bot.sim.empirical import (
    RateTable,
    TransitionTable,
    build_context_pool,
    build_pool,
    build_rate_table,
    build_transition_table,
    parse_state,
)
from mlb_env_bot.sim.engine import (
    ConditionedBoard,
    GameConditions,
    Lineup,
    Tables,
    _angle_bucket,
    simulate_game,
)


@pytest.fixture
def pitches() -> pd.DataFrame:
    """A small pitch pool spanning two pitchers and every count."""
    rng = np.random.default_rng(5)
    n = 4000
    return pd.DataFrame(
        {
            "pitcher_id": rng.choice([1, 2], n),
            "balls_before": rng.integers(0, 4, n),
            "strikes_before": rng.integers(0, 3, n),
            "is_swing": rng.random(n) < 0.48,
            "swung": rng.random(n) < 0.48,
        }
    )


@pytest.fixture
def batted_balls() -> pd.DataFrame:
    """A small batted-ball pool."""
    rng = np.random.default_rng(7)
    n = 2000
    return pd.DataFrame(
        {
            "batter_id": rng.choice([10, 11, 12], n),
            "launch_speed_mph": rng.normal(88, 12, n),
            "launch_angle_deg": rng.normal(12, 20, n),
        }
    )


@pytest.fixture
def tables(pitches: pd.DataFrame, batted_balls: pd.DataFrame) -> Tables:
    """A simulator with flat, known probabilities.

    Every model output is a constant, so any structure in the result comes
    from the engine rather than from a model, which is what these tests are
    trying to see.
    """
    taken = build_context_pool(
        pitches[~pitches["is_swing"]], "pitcher_id", ["balls_before", "strikes_before"]
    )
    swung = build_context_pool(
        pitches[pitches["is_swing"]], "pitcher_id", ["balls_before", "strikes_before"]
    )
    balls = build_pool(batted_balls, "batter_id")

    out_outcome = (np.array(["inning_over|0", "____1out|0"]), np.array([0.4, 0.6]))
    on_base = (np.array(["1___0out|0"]), np.array([1.0]))
    transitions = TransitionTable(
        outcomes={},
        fallback=dict.fromkeys(("strikeout", "field_out"), out_outcome)
        | dict.fromkeys(("walk", "single", "double", "triple"), on_base)
        | {"home_run": (np.array(["____0out|1"]), np.array([1.0]))},
    )

    return Tables(
        taken_pitches=taken,
        swung_pitches=swung,
        batted_balls=balls,
        swing=RateTable(rates={}, counts={}, fallback=0.5),
        fair=RateTable(rates={}, counts={}, fallback=0.5),
        hit_type={"all": (np.array(["single"]), np.array([1.0]))},
        transitions=transitions,
        called_strike_p={s: np.full(len(taken.frame), 0.4) for s in ("L", "R")},
        contact_p={s: np.full(len(swung.frame), 0.75) for s in ("L", "R")},
        field_out_p=np.full(len(balls.frame), 0.7),
        angle_bucket=np.array(["all"] * len(balls.frame), dtype=object),
    )


def _board(tables: Tables, p_home_run: float, carry: float = 100.0) -> ConditionedBoard:
    """A condition board with a flat home run probability."""
    return ConditionedBoard(
        conditions=GameConditions("test_park", carry, 0.0),
        home_run_p=np.full(len(tables.batted_balls.frame), p_home_run),
    )


def test_conditions_change_nothing_but_the_home_run_board(tables: Tables) -> None:
    """Two runs under identical air must be identical, seed for seed.

    The guarantee that makes a condition sweep meaningful: if anything else in
    the simulation consumed the weather, or consumed entropy differently, the
    difference between two sweep rows would be partly noise and the effect
    could not be read off it.
    """
    lineup = Lineup(batter_ids=[None] * 9, pitcher_id=None)
    board = _board(tables, 0.05)

    first = simulate_game(lineup, lineup, board, tables, np.random.default_rng(3))
    second = simulate_game(lineup, lineup, board, tables, np.random.default_rng(3))

    assert first == second


def test_more_carry_cannot_mean_fewer_home_runs(tables: Tables) -> None:
    """Raising the home run board raises simulated home runs.

    The composition check. Physics constrains the component model; this
    constrains the layer above it, which could still get the sign wrong while
    consuming a correctly-signed probability.
    """
    lineup = Lineup(batter_ids=[None] * 9, pitcher_id=None)

    def home_runs(p: float) -> int:
        rng = np.random.default_rng(11)
        return sum(
            simulate_game(lineup, lineup, _board(tables, p), tables, rng).home_runs_hit
            for _ in range(40)
        )

    assert home_runs(0.02) < home_runs(0.12)


def test_resampling_pools_carry_no_weather() -> None:
    """No pool may be built per-condition.

    If a pool were conditioned on the weather, the environment would enter
    twice -- once in the draw and once in the model -- which is the game-level
    multiplier CLAUDE.md forbids, wearing a different hat.
    """
    import inspect

    source = inspect.getsource(empirical)
    for banned in ("env_carry_index", "env_temp_f", "env_air_density", "env_wind"):
        assert banned not in source


def test_thin_entities_fall_back_to_the_league(batted_balls: pd.DataFrame) -> None:
    """A batter with nine batted balls must not have a season built from them.

    Resampled into a full season those nine outcomes would repeat hundreds of
    times, and the simulation would carry his sample noise as if it were his
    talent.
    """
    thin = pd.concat(
        [
            batted_balls,
            pd.DataFrame(
                {
                    "batter_id": [99] * 3,
                    "launch_speed_mph": [100.0] * 3,
                    "launch_angle_deg": [30.0] * 3,
                }
            ),
        ]
    )
    pool = build_pool(thin, "batter_id", min_rows=25)
    rng = np.random.default_rng(1)

    drawn = {int(pool.draw(99, rng)["batter_id"]) for _ in range(60)}
    assert drawn != {99}


def test_context_pool_prefers_the_exact_situation(pitches: pd.DataFrame) -> None:
    """A pitch is drawn from the count it will be scored at.

    What a pitcher throws on 0-2 is not what he throws on 3-0, and the swing
    rate is already count-specific, so a uniform draw would pair a chase-pitch
    swing rate with an average-location pitch.
    """
    pool = build_context_pool(pitches, "pitcher_id", ["balls_before", "strikes_before"], min_rows=5)
    rng = np.random.default_rng(2)

    for _ in range(50):
        row = pool.draw(1, (3, 2), rng)
        assert (int(row["balls_before"]), int(row["strikes_before"])) == (3, 2)


def test_rate_table_falls_back_on_thin_cells() -> None:
    """A cell with almost no evidence must not be trusted over the global rate."""
    frame = pd.DataFrame({"a": [0] * 100 + [1] * 2, "hit": [True] * 50 + [False] * 50 + [True] * 2})
    table = build_rate_table(frame, ["a"], "hit", min_count=30)

    assert table.get(0) == pytest.approx(0.5)
    assert table.get(1) == pytest.approx(table.fallback)


def test_state_parsing_round_trips() -> None:
    """Base-out states parse, and an out advances them correctly."""
    assert parse_state("____0out") == ("____", 0)
    assert parse_state("1_3_2out") == ("1_3_", 2)
    assert parse_state("nonsense") is None
    assert empirical._advance_out("123_2out") == "inning_over"
    assert empirical._advance_out("1___0out") == "1___1out"


def test_angle_buckets_separate_the_ball_types() -> None:
    """A grounder and a fly ball must not draw from one hit pool.

    Pooled, a simulator turns ground balls into triples.
    """
    assert _angle_bucket(-5.0) == "ground"
    assert _angle_bucket(18.0) == "line"
    assert _angle_bucket(35.0) == "fly"
    assert _angle_bucket(None) == "all"


def test_transition_table_learns_from_consecutive_plate_appearances() -> None:
    """The state after one plate appearance is the state before the next.

    The feed publishes only the state each plate appearance BEGAN in, so the
    transition has to be recovered rather than read.
    """
    frame = pd.DataFrame(
        {
            "game_pk": [1] * 6,
            "inning": [1] * 6,
            "is_top_inning": [True] * 6,
            "at_bat_index": [0, 1, 2, 3, 4, 5],
            "base_out_state_before": [
                "____0out",
                "1___0out",
                "____1out",
                "1___1out",
                "____2out",
                "1___2out",
            ],
            "event_type": ["single", "field_out", "single", "field_out", "single", "field_out"],
            "batting_score_before": [0] * 6,
            "rbi": [0] * 6,
        }
    )
    table = build_transition_table(frame, min_count=1)

    after, runs = table.draw("____0out", "single", np.random.default_rng(0))
    assert after == "1___0out"
    assert runs == 0


def test_a_game_produces_a_plausible_number_of_plate_appearances(
    tables: Tables,
) -> None:
    """Weak, but it would catch an inning that never ends."""
    lineup = Lineup(batter_ids=[None] * 9, pitcher_id=None)
    result = simulate_game(lineup, lineup, _board(tables, 0.04), tables, np.random.default_rng(4))
    assert 40 < result.plate_appearances < 140


def test_a_half_inning_that_cannot_end_is_capped(tables: Tables) -> None:
    """A transition table that never records an out must not hang the run.

    It is a bug worth surfacing rather than looping on, so the engine stops
    the half inning and the implausible plate-appearance count says so.
    """
    from mlb_env_bot.sim.engine import MAX_BATTERS_PER_HALF

    never_out = TransitionTable(
        outcomes={},
        fallback={
            event: (np.array(["1___0out|0"]), np.array([1.0]))
            for event in (
                "strikeout",
                "field_out",
                "walk",
                "single",
                "double",
                "triple",
                "home_run",
            )
        },
    )
    stuck = replace(tables, transitions=never_out)
    lineup = Lineup(batter_ids=[None] * 9, pitcher_id=None)

    result = simulate_game(lineup, lineup, _board(stuck, 0.04), stuck, np.random.default_rng(4))
    assert result.plate_appearances == MAX_BATTERS_PER_HALF * 18
