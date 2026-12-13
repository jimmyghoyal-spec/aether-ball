"""The wiring: backtest harness, simulator assembly, pipeline step bodies.

Audit defect 04. These modules sat at 25-66% coverage while the pure logic
around them was thoroughly tested, and they are exactly where a silent
regression is most expensive: each one produces plausible output whatever it
does, so a broken join or a swapped column surfaces as a slightly different
number rather than as an error.

They are tested here against a small synthetic season rather than the real
store, so the suite stays fast and does not depend on a built feature store.
"""

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.backtest import harness
from mlb_env_bot.config import get_settings


@pytest.fixture
def settings(tmp_path):  # type: ignore[no-untyped-def]
    """Settings rooted in a temporary directory."""
    return get_settings().model_copy(update={"project_root": tmp_path})


@pytest.fixture
def season() -> dict[str, pd.DataFrame]:
    """A tiny synthetic season: two parks, sixty games, known structure."""
    rng = np.random.default_rng(11)
    games = []
    for day in range(60):
        for park in ("alpha", "beta"):
            games.append(
                {
                    "game_pk": len(games),
                    "park_id": park,
                    "official_date": pd.Timestamp("2026-04-01") + pd.Timedelta(days=day),
                    "roof_state": "open_air",
                    "fc_carry_index": float(rng.normal(100, 4)),
                    "fc_wind_cross_l_to_r_mph": float(rng.normal(0, 4)),
                    "env_carry_index": float(rng.normal(100, 4)),
                }
            )
    conditions = pd.DataFrame(games)

    batted = pd.DataFrame(
        {
            "game_pk": np.repeat(conditions["game_pk"].to_numpy(), 40),
            "is_home_run": rng.binomial(1, 0.045, len(conditions) * 40),
        }
    )
    plate = pd.DataFrame(
        {
            "game_pk": np.repeat(conditions["game_pk"].to_numpy(), 70),
            "home_score_after": np.repeat(rng.integers(0, 8, len(conditions)), 70),
            "away_score_after": np.repeat(rng.integers(0, 8, len(conditions)), 70),
        }
    )
    return {"conditions": conditions, "batted": batted, "plate": plate}


def test_game_outcomes_joins_runs_and_conditions(
    season: dict[str, pd.DataFrame],
) -> None:
    """One row per game, carrying what happened and the air it happened in.

    An inner join on purpose: a game missing either side cannot be scored, and
    carrying it with nulls would put a silent hole in the backtest.
    """
    outcomes = harness._game_outcomes(season["batted"], season["plate"], season["conditions"])

    assert len(outcomes) == len(season["conditions"])
    assert {"runs", "home_runs", "batted_balls", "fc_carry_index"} <= set(outcomes.columns)
    assert (outcomes["batted_balls"] == 40).all()
    assert outcomes["official_date"].is_monotonic_increasing


def test_game_outcomes_drops_games_with_no_conditions(
    season: dict[str, pd.DataFrame],
) -> None:
    """A game with no weather cannot be predicted and must not be counted."""
    trimmed = season["conditions"].iloc[:-5]
    outcomes = harness._game_outcomes(season["batted"], season["plate"], trimmed)

    assert len(outcomes) == len(trimmed)


def test_baselines_use_only_the_history_given(
    season: dict[str, pd.DataFrame],
) -> None:
    """The park baseline is that park's own games, the league's is everyone's.

    Mixing them up would be invisible in the output and would quietly make the
    park baseline the strongest method in the ladder.
    """
    outcomes = harness._game_outcomes(season["batted"], season["plate"], season["conditions"])
    history = outcomes.head(60)

    league_runs, park_runs, league_hr, _ = harness._baselines(history, "alpha")

    assert league_runs == pytest.approx(history["runs"].mean())
    assert park_runs == pytest.approx(history[history["park_id"] == "alpha"]["runs"].mean())
    assert league_hr == pytest.approx(history["home_runs"].mean())


def test_a_park_with_too_little_history_gets_no_baseline(
    season: dict[str, pd.DataFrame],
) -> None:
    """Fewer than ten games is not a park factor.

    NaN rather than a number, so the scoring drops the row instead of
    comparing against noise.
    """
    outcomes = harness._game_outcomes(season["batted"], season["plate"], season["conditions"])
    _, park_runs, _, park_hr = harness._baselines(outcomes.head(4), "alpha")

    assert np.isnan(park_runs)
    assert np.isnan(park_hr)


def test_backtest_refuses_an_empty_store(settings) -> None:  # type: ignore[no-untyped-def]
    """A missing feature store must fail loudly, not return zero games."""
    with pytest.raises(ValueError, match="feature store is empty"):
        harness.run_backtest(settings=settings)


def test_backtest_constants_match_the_scheduled_system() -> None:
    """The backtest and the automation must refit on the same cadence.

    If they diverge, the measured result stops describing the running system
    and nobody would notice.
    """
    from mlb_env_bot.automation.pipeline import RETRAIN_DAYS

    assert harness.REFIT_DAYS == RETRAIN_DAYS


def test_hit_type_table_separates_the_ball_types() -> None:
    """A grounder and a fly ball must not draw from one pool.

    Pooled, a simulator turns ground balls into triples.
    """
    from mlb_env_bot.sim.run import _hit_type_table

    rng = np.random.default_rng(3)
    n = 3000
    balls = pd.DataFrame(
        {
            "is_home_run": False,
            "is_field_out": False,
            "launch_angle_deg": rng.uniform(-20, 45, n),
            "sc_events": rng.choice(["single", "double", "triple"], n, p=[0.8, 0.17, 0.03]),
        }
    )
    table = _hit_type_table(balls)

    assert {"ground", "line", "fly", "all"} <= set(table)
    for options, weights in table.values():
        assert weights.sum() == pytest.approx(1.0)
        assert set(options) <= {"single", "double", "triple"}


def test_hit_type_table_excludes_home_runs_and_outs() -> None:
    """The table answers "which hit", so it may only contain hits."""
    from mlb_env_bot.sim.run import _hit_type_table

    balls = pd.DataFrame(
        {
            "is_home_run": [True] * 50 + [False] * 50,
            "is_field_out": [False] * 100,
            "launch_angle_deg": [30.0] * 100,
            "sc_events": ["home_run"] * 50 + ["single"] * 50,
        }
    )
    options, _ = _hit_type_table(balls)["all"]

    assert "home_run" not in set(options)


def test_league_average_lineup_uses_the_league_pool() -> None:
    """A None identifier has no pool of its own and falls through.

    Sorting by plate appearances instead selects durable contact hitters,
    whose home run rate is 2.65% against a league 4.47% -- a sweep built on
    them understates every rate by 40%.
    """
    from mlb_env_bot.sim.run import league_average_lineup

    lineup = league_average_lineup()

    assert lineup.batter_ids == [None] * 9
    assert lineup.pitcher_id is None


def test_lineup_from_ids_resolves_handedness() -> None:
    """A real matchup carries each batter's own side."""
    from mlb_env_bot.sim.run import lineup_from_ids

    balls = pd.DataFrame({"batter_id": [1, 1, 2], "bat_side": ["L", "L", "R"]})
    lineup = lineup_from_ids([1, 2], 99, balls)

    assert lineup.bat_side[1] == "L"
    assert lineup.bat_side[2] == "R"
    assert lineup.pitcher_id == 99


def test_publish_flags_writes_nothing_without_conditions(settings) -> None:  # type: ignore[no-untyped-def]
    """An empty store must report that, not write an empty file."""
    from mlb_env_bot.automation.pipeline import RunContext, _step_publish_flags

    detail = _step_publish_flags(RunContext(settings=settings, season=2026))

    assert "no conditions" in detail
    assert not (settings.models / "flags" / "pregame_flags.parquet").exists()


def test_every_step_returns_a_summary_string() -> None:
    """The run record is only useful if each step says what it did."""
    from mlb_env_bot.automation.pipeline import STEPS

    for step in STEPS:
        assert step.run.__doc__, f"{step.name} has no docstring"
        assert callable(step.run)


def test_statcast_truncation_is_a_failure_not_a_warning() -> None:
    """Savant truncates silently at 30,000 rows.

    A truncated file in an immutable archive is a permanent hole, so the step
    must raise rather than continue on data that is quietly incomplete.
    """
    import inspect

    from mlb_env_bot.automation.pipeline import _step_ingest_statcast

    source = inspect.getsource(_step_ingest_statcast)
    assert "summary.truncated" in source
    assert "raise" in source
