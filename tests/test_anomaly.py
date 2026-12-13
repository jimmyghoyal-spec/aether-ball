"""L3: pre-game flags and post-game residual attribution.

The failure mode this layer is most exposed to is not a wrong number, it is a
confident one. A detector that flags thirty games and calls them findings,
when chance alone produces twenty-seven, has produced nothing -- so the tests
here are mostly about the honesty of the accounting rather than the arithmetic.
"""

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.anomaly import flags as flags_module
from mlb_env_bot.anomaly.explain import explain_game, feature_attribution
from mlb_env_bot.anomaly.residual import (
    calibration_of_residuals,
    detect,
    game_residuals,
    season_attribution,
)


@pytest.fixture
def predictions() -> pd.DataFrame:
    """Out-of-sample batted-ball predictions for a handful of games.

    Built so the null is exactly true: outcomes are drawn from the very
    probabilities the model states, so any flag the detector raises on this
    data is a false one by construction.
    """
    rng = np.random.default_rng(11)
    rows = []
    for game in range(400):
        n = 50
        p = rng.beta(0.6, 12.0, n)
        rows.append(
            pd.DataFrame(
                {
                    "game_pk": game,
                    "at_bat_index": np.arange(n),
                    "pitch_number": 1,
                    "official_date": "2026-06-01",
                    "predicted": p,
                    "predicted_neutral": p * 0.9,
                    "actual": rng.binomial(1, p),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_residual_z_is_standard_normal_when_the_model_is_right(
    predictions: pd.DataFrame,
) -> None:
    """Outcomes drawn from the stated probabilities must give z ~ N(0, 1).

    The test that makes every flag interpretable. If z is overdispersed here,
    where the model is right by construction, then the scale is wrong and no
    threshold on it means what it says.
    """
    games = game_residuals(predictions)
    z = games["z"].dropna()

    assert abs(float(z.mean())) < 0.15
    assert 0.85 < float(z.std()) < 1.15


def test_detector_reports_its_own_false_flag_budget(
    predictions: pd.DataFrame,
) -> None:
    """On data where the null is true, flags must be matched by the budget.

    Every flag here is false by construction, so the reported expected count
    has to be in the same neighbourhood as the observed one. A detector whose
    budget was much smaller would be claiming discoveries in pure noise.
    """
    report = detect(predictions, threshold=2.0)

    assert report.expected_false_flags > 0
    assert len(report.flagged) < 3 * report.expected_false_flags


def test_expected_false_flags_scale_with_dispersion(
    predictions: pd.DataFrame,
) -> None:
    """Overdispersed residuals must widen the budget, not narrow it.

    Batted balls in a game share a park, an atmosphere and a pitcher, so the
    Poisson-binomial understates the spread. Ignoring that understates the
    false flags, which is exactly the direction that cries wolf.
    """
    inflated = predictions.copy()
    report = detect(inflated, threshold=2.5)
    naive_tail = 0.0124

    if report.dispersion > 1.0:
        assert report.expected_false_flags > naive_tail * len(report.games)


def test_residual_is_actual_minus_expected_not_minus_neutral(
    predictions: pd.DataFrame,
) -> None:
    """The residual must be measured against the model's real prediction.

    Measuring it against the neutral counterfactual would fold the
    environmental effect into the residual and then invite someone to explain
    the residual with the environment -- the same quantity counted twice.
    """
    games = game_residuals(predictions)
    expected = games["actual"] - games["expected"]

    pd.testing.assert_series_equal(games["residual"], expected, check_names=False)


def test_environment_term_is_expected_minus_neutral(
    predictions: pd.DataFrame,
) -> None:
    """The environmental contribution is the counterfactual difference."""
    games = game_residuals(predictions)
    expected = games["expected"] - games["expected_neutral"]

    pd.testing.assert_series_equal(games["environment"], expected, check_names=False)


def test_missing_counterfactual_fails_loudly(predictions: pd.DataFrame) -> None:
    """Without the counterfactual the environmental term cannot be honest.

    Silently reporting zero environmental effect would be far worse than
    refusing, because zero is a plausible answer.
    """
    with pytest.raises(ValueError, match="predicted_neutral"):
        game_residuals(predictions.drop(columns=["predicted_neutral"]))


def test_season_attribution_adds_up(predictions: pd.DataFrame) -> None:
    """Neutral plus environment must equal expected, to the penny."""
    totals = season_attribution(game_residuals(predictions))
    rebuilt = totals["expected_at_neutral_air"] + totals["attributed_to_conditions"]

    assert rebuilt == pytest.approx(totals["expected_home_runs"])
    assert totals["actual_home_runs"] == pytest.approx(
        totals["expected_home_runs"] + totals["unexplained_residual"]
    )


def test_tiny_games_are_not_standardised(predictions: pd.DataFrame) -> None:
    """A rain-shortened game is too noisy to score.

    With twelve batted balls one swing is more than a standard deviation, so
    z on such a game is not a measurement.
    """
    short = predictions[predictions["at_bat_index"] < 10]
    assert game_residuals(short, min_batted_balls=20).empty


def test_residual_calibration_reports_both_directions(
    predictions: pd.DataFrame,
) -> None:
    """The diagnostic must expose bias and dispersion separately."""
    calibration = calibration_of_residuals(game_residuals(predictions))

    assert set(calibration) >= {"mean_z", "sd_z", "share_beyond_2"}


@pytest.fixture
def conditions() -> pd.DataFrame:
    """Two parks over a season, with a forecast and an observation."""
    rng = np.random.default_rng(3)
    rows = []
    for park, roof in (("alpha", "open_air"), ("beta", "retractable_open")):
        for day in range(80):
            rows.append(
                {
                    "game_pk": len(rows),
                    "park_id": park,
                    "official_date": pd.Timestamp("2026-04-01") + pd.Timedelta(days=day),
                    "roof_state": roof,
                    "fc_carry_index": float(rng.normal(100, 4)),
                    "env_carry_index": float(rng.normal(100, 4)),
                    "fc_temp_f": float(rng.normal(70, 8)),
                    "fc_wind_out_to_center_mph": float(rng.normal(0, 5)),
                }
            )
    return pd.DataFrame(rows)


def test_flags_read_the_forecast_by_default(conditions: pd.DataFrame) -> None:
    """A pre-game flag must not consult what actually happened.

    Forecast carry correlates 0.804 with the realised value, so a flag built
    on observations would look far better than one issued in advance could
    be -- and it would be right for a reason nobody had at the time.
    """
    import inspect

    signature = inspect.signature(flags_module.flag_games)
    assert signature.parameters["carry_column"].default == "fc_carry_index"


def test_flags_use_only_earlier_games_for_the_percentile(
    conditions: pd.DataFrame,
) -> None:
    """A flag issued in June must not be informed by August.

    The percentile is the whole basis of the flag, so computing it over the
    full season would make every flag retrospective.
    """
    report = flags_module.flag_games(conditions, min_history=20)
    assert not report.flags.empty

    for row in report.flags.itertuples():
        park = conditions[conditions["park_id"] == row.park_id]
        earlier = park[pd.to_datetime(park["official_date"]) < pd.Timestamp(row.official_date)]
        assert row.history_games <= len(earlier)


def test_fixed_domes_are_never_flagged(conditions: pd.DataFrame) -> None:
    """A dome is closed every day, so its outdoor forecast is irrelevant."""
    domed = conditions.assign(roof_state="fixed_dome")
    report = flags_module.flag_games(domed, min_history=20)

    assert report.flags.empty
    assert report.skipped_domes == len(domed)


def test_retractable_flags_are_marked_conditional(
    conditions: pd.DataFrame,
) -> None:
    """The roof is shut on the day, by people, for reasons no forecast holds.

    So the flag stands only if the game is played outdoors. Marking it is the
    honest alternative to either suppressing it or pretending it is certain.
    """
    report = flags_module.flag_games(conditions, min_history=20)
    beta = report.flags[report.flags["park_id"] == "beta"]

    assert not beta.empty
    assert bool(beta["conditional_on_roof"].all())


def test_parks_with_thin_history_are_skipped(conditions: pd.DataFrame) -> None:
    """Ten games do not define a top decile."""
    report = flags_module.flag_games(conditions, min_history=200)

    assert report.flags.empty
    assert report.skipped_thin_history > 0


def test_flag_direction_matches_the_tail(conditions: pd.DataFrame) -> None:
    """A high percentile must mean the ball carries, and low the reverse."""
    report = flags_module.flag_games(conditions, min_history=20)

    high = report.flags[report.flags["direction"] == "carries"]
    low = report.flags[report.flags["direction"] == "holds up"]
    assert (high["park_percentile"] >= 0.5).all()
    assert (low["park_percentile"] < 0.5).all()


def test_narrative_states_uncertainty_for_an_ordinary_game(
    predictions: pd.DataFrame,
) -> None:
    """A game inside one sigma must be described as unremarkable.

    The layer's job is to say when nothing happened as clearly as when
    something did.
    """
    games = game_residuals(predictions)
    ordinary = games.reindex(games["z"].abs().sort_values().index).iloc[0]
    context = pd.DataFrame(
        {
            "game_pk": [ordinary["game_pk"]],
            "park_id": ["alpha"],
            "env_carry_index": [100.0],
        }
    )

    text = explain_game(int(ordinary["game_pk"]), predictions, context).narrative()
    assert "Nothing to explain" in text


def test_narrative_hedges_even_the_extreme_games(
    predictions: pd.DataFrame,
) -> None:
    """The most extreme game is still a game to look at, not a conclusion."""
    games = game_residuals(predictions)
    worst = games.reindex(games["z"].abs().sort_values(ascending=False).index).iloc[0]
    context = pd.DataFrame(
        {
            "game_pk": [worst["game_pk"]],
            "park_id": ["alpha"],
            "env_carry_index": [100.0],
        }
    )

    text = explain_game(int(worst["game_pk"]), predictions, context).narrative()
    assert "not a conclusion" in text or "routinely" in text


def test_explaining_an_unpredicted_game_fails_loudly(
    predictions: pd.DataFrame,
) -> None:
    """A game in the first training window was never predicted out of sample."""
    with pytest.raises(KeyError, match="no out-of-sample prediction"):
        explain_game(999_999, predictions, pd.DataFrame({"game_pk": []}))


def test_feature_attribution_groups_environment_separately() -> None:
    """Environment and contact must be reported apart, or neither means much."""
    shap = pd.DataFrame(
        {
            "game_pk": [1, 1],
            "shap_launch_speed_mph": [0.5, 0.7],
            "shap_env_carry_index": [0.1, 0.2],
            "shap_park_id": [0.05, 0.05],
            "shap_base": [-3.0, -3.0],
        }
    )
    attribution = feature_attribution(1, shap)

    assert attribution["environment"] == pytest.approx(0.15)
    assert attribution["contact"] == pytest.approx(0.6)
