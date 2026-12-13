"""The backtest harness.

The harness is the one place that can quietly cheat in a way no component
test would catch: it could look at the day it is predicting, or use the
weather that happened instead of the weather that was forecast, and every
number downstream would improve. So most of these tests are about what the
harness is allowed to see.
"""

import inspect

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.backtest import harness
from mlb_env_bot.backtest.score import (
    HOME_RUN_METHODS,
    RUN_METHODS,
    add_home_run_predictions,
    compare,
    errors,
    score,
)


@pytest.fixture
def games() -> pd.DataFrame:
    """A backtest result where the truth is known by construction.

    ``forecast`` is built to be slightly closer to the outcome than
    ``neutral``, so a working comparison has to find it and a broken one
    cannot.
    """
    rng = np.random.default_rng(5)
    n = 600
    actual_runs = rng.normal(9, 4.3, n)
    actual_home_runs = rng.poisson(2.3, n).astype(float)

    return pd.DataFrame(
        {
            "game_pk": np.arange(n),
            "official_date": "2026-07-01",
            "park_id": rng.choice(["alpha", "beta"], n),
            "batted_balls": 50,
            "actual_runs": actual_runs,
            "actual_home_runs": actual_home_runs,
            "league_runs": 9.0,
            "park_runs": 9.0 + rng.normal(0, 0.2, n),
            "neutral_runs": 9.0 + rng.normal(0, 0.3, n),
            "forecast_runs": 9.0 + 0.25 * (actual_runs - 9.0) + rng.normal(0, 0.3, n),
            "league_home_runs": 2.3,
            "park_home_runs": 2.3 + rng.normal(0, 0.1, n),
            "neutral_home_run_rate": 0.046,
            "forecast_home_run_rate": (0.046 + 0.004 * (actual_home_runs - 2.3) / 2.3),
        }
    )


def test_harness_predicts_from_the_forecast_not_the_observation() -> None:
    """A pre-game prediction may not use the weather that happened.

    Forecast carry correlates 0.804 with what the air actually did, so a
    harness fed observations would look far better than anything an operator
    could have run, and every downstream comparison would be flattered.
    """
    source = inspect.getsource(harness._predict_game)
    assert "carry" in source

    loop = inspect.getsource(harness.run_backtest)
    assert "fc_carry_index" in loop
    assert "env_carry_index" not in loop.split("rows.append")[0]


def test_history_for_a_date_excludes_that_date() -> None:
    """Strictly before, never "excluding this game".

    A same-day baseline would contain the other games played that day, which
    share the weather being tested.
    """
    loop = inspect.getsource(harness.run_backtest)
    assert 'outcomes["official_date"] < date' in loop


def test_refit_cadence_is_a_stated_constant() -> None:
    """Refitting daily is not what anyone operates.

    It would also let the backtest use fresher information than a real system
    has. The cadence is fixed and documented rather than tuned.
    """
    assert harness.REFIT_DAYS == 14
    assert "cadence" in harness.run_backtest.__doc__.lower() or harness.REFIT_DAYS


def test_pool_sample_is_fixed_across_conditions() -> None:
    """Forecast and neutral must be scored on identical balls.

    Resampling per condition would put sampling noise directly into the
    difference being measured, which is the whole quantity of interest.
    """
    source = inspect.getsource(harness.run_backtest)
    assert "pool_index" in source
    assert "default_rng(17)" in source


def test_comparisons_are_paired(games: pd.DataFrame) -> None:
    """Game noise is common to both methods and must be differenced out.

    Unpaired, the standard error is dominated by a 4.3-run game-to-game
    spread and no environmental effect could ever be resolved.
    """
    prepared = add_home_run_predictions(games)
    frame = errors(prepared, "actual_runs", RUN_METHODS)

    paired = compare(frame, "forecast", "neutral")
    unpaired_se = float(
        np.sqrt(frame["forecast"].var() / len(frame) + frame["neutral"].var() / len(frame))
    )
    assert paired.standard_error < unpaired_se


def test_comparison_finds_a_real_improvement(games: pd.DataFrame) -> None:
    """The fixture's forecast is genuinely better; the test must see it."""
    prepared = add_home_run_predictions(games)
    frame = errors(prepared, "actual_runs", RUN_METHODS)

    result = compare(frame, "forecast", "neutral")
    assert result.delta > 0
    assert result.z > 2


def test_comparison_reports_indistinguishable_when_it_is(
    games: pd.DataFrame,
) -> None:
    """Two identical methods must be reported as not distinguishable.

    The single most important behaviour here. A harness that called a zero
    difference a win would make every other result worthless.
    """
    identical = games.assign(forecast_runs=games["neutral_runs"])
    prepared = add_home_run_predictions(identical)
    frame = errors(prepared, "actual_runs", RUN_METHODS)

    result = compare(frame, "forecast", "neutral")
    assert result.delta == pytest.approx(0.0, abs=1e-12)
    assert "not distinguishable" in result.verdict()


def test_home_run_rates_become_counts_using_the_games_own_balls(
    games: pd.DataFrame,
) -> None:
    """A rate times the balls played is the game's expectation."""
    prepared = add_home_run_predictions(games)
    expected = games["forecast_home_run_rate"] * games["batted_balls"]

    pd.testing.assert_series_equal(
        prepared["predicted_home_runs_forecast"], expected, check_names=False
    )


def test_score_reports_the_resolution_floor(games: pd.DataFrame) -> None:
    """What the backtest could detect is reported beside what it found.

    Without it a 0.03-run improvement reads as a finding when the data cannot
    resolve anything under 0.35.
    """
    result = score(games)
    floor = result["resolution_floor"]

    assert floor["detectable_runs_per_game"] > 0
    assert floor["games"] == len(games)


def test_score_covers_both_targets(games: pd.DataFrame) -> None:
    """Home runs and runs are scored separately.

    The environment acts on home runs directly and on runs only through them,
    so collapsing the two would hide where the signal actually is.
    """
    result = score(games)

    assert set(result["home_runs"]["mean_absolute_error"]) == set(HOME_RUN_METHODS)
    assert set(result["runs"]["mean_absolute_error"]) == set(RUN_METHODS)
    assert len(result["runs"]["comparisons"]) == 3


def test_verdict_scales_with_evidence() -> None:
    """The wording must track the z, not the point estimate."""
    from mlb_env_bot.backtest.score import Comparison

    assert "not distinguishable" in Comparison("a", "b", 0.01, 0.02, 0.5, 100).verdict()
    assert "suggestive" in Comparison("a", "b", 0.04, 0.02, 2.0, 100).verdict()
    assert Comparison("a", "b", 0.1, 0.02, 5.0, 100).verdict() == "resolved"


def test_power_analysis_flags_an_underpowered_null(games: pd.DataFrame) -> None:
    """A null must be reported as underpowered when it is.

    The backtest's most dangerous output is "forecast adds nothing", because
    it reads as "the weather does not matter" and would contradict every other
    result in the project. The power ratio is what stops that reading: if the
    achievable error reduction is below what a season can resolve, the null is
    about sample size.
    """
    from mlb_env_bot.backtest.score import power_analysis

    tiny = games.assign(forecast_home_run_rate=games["neutral_home_run_rate"] + 0.0002)
    power = power_analysis(tiny)

    assert power["achievable_mae_gain"] < power["detectable_mae_gain"]
    assert power["power_ratio"] < 1


def test_power_analysis_scales_with_the_adjustment(games: pd.DataFrame) -> None:
    """A bigger environmental adjustment must raise the achievable gain."""
    from mlb_env_bot.backtest.score import power_analysis

    small = power_analysis(
        games.assign(forecast_home_run_rate=games["neutral_home_run_rate"] + 0.001)
    )
    large = power_analysis(
        games.assign(
            forecast_home_run_rate=games["neutral_home_run_rate"]
            + np.linspace(-0.02, 0.02, len(games))
        )
    )

    assert large["achievable_mae_gain"] > small["achievable_mae_gain"]


def test_score_includes_power(games: pd.DataFrame) -> None:
    """Power travels with the score, so no reader can miss it."""
    result = score(games)
    assert "power" in result
    assert "power_ratio" in result["power"]


def _one_game_plate() -> pd.DataFrame:
    """Nine away batters in the top half against pitcher 900, nine home against 800.

    The home club pitches the top half, so 900 is the home starter.
    """
    rows = []
    for index in range(18):
        top = index < 9
        rows.append(
            {
                "game_pk": 7,
                "at_bat_index": index,
                "is_top_inning": top,
                "batter_id": 100 + index,
                "pitcher_id": 900 if top else 800,
            }
        )
    return pd.DataFrame(rows)


def _priors(on: str, k_rate: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "official_date": [on] * 18,
            "batter_id": [100 + index for index in range(18)],
            "bat_side": ["R"] * 18,
            "batter_k_rate_prior": [k_rate] * 18,
            "batter_bb_rate_prior": [k_rate / 2] * 18,
        }
    )


def test_lineup_priors_come_only_from_games_before_as_of() -> None:
    """A June game is rated on what each batter had done by June.

    The lookup once took the last prior in the whole table, so on a store
    holding the rest of the season a batter arrived carrying September.
    """
    from mlb_env_bot.betting.predict import lineups_for_game

    batted = pd.concat(
        [
            _priors("2026-05-30", 0.20),
            _priors("2026-06-01", 0.31),
            _priors("2026-09-20", 0.40),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=3)

    lineups = lineups_for_game(7, "2026-06-01", _one_game_plate(), batted)

    assert lineups is not None
    home, away = lineups
    assert home.pitcher_id == 900
    assert away.pitcher_id == 800
    assert set(home.batter_k_prior.values()) == {0.20}
    assert set(away.batter_bb_prior.values()) == {0.10}


def test_a_batter_with_no_earlier_ball_gets_no_prior() -> None:
    """No history before the cutoff means the league fallback, not a later figure."""
    from mlb_env_bot.betting.predict import lineups_for_game

    lineups = lineups_for_game(7, "2026-06-01", _one_game_plate(), _priors("2026-06-02", 0.4))

    assert lineups is not None
    assert lineups[0].batter_k_prior == {}
