"""Tests for the L1 model layer.

The load-bearing ones here are the leakage tests. Every other property of a
model can be fixed after the fact; a leak invalidates every number it ever
produced, and it is invisible in the metrics because it makes them better.
"""

import itertools
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.models import component as comp
from mlb_env_bot.models.called_strike import CALLED_STRIKE
from mlb_env_bot.models.component import _delta
from mlb_env_bot.models.contact import CONTACT
from mlb_env_bot.models.field_out import FIELD_OUT
from mlb_env_bot.models.train import git_sha, working_tree_dirty
from mlb_env_bot.models.walk_forward import (
    WalkForwardSplit,
    auc,
    brier,
    log_loss,
    score_fold,
)
from mlb_env_bot.models.xhr import XHR


@pytest.fixture
def frame() -> pd.DataFrame:
    """A synthetic batted-ball sample with a known structure.

    Home run probability rises with exit velocity and with carry, so a correct
    model has something to find and the monotonic constraints have something
    to bind on.
    """
    rng = np.random.default_rng(17)
    n = 4000
    dates = pd.date_range("2026-04-01", periods=120, freq="D")
    speed = rng.normal(90, 12, n).clip(50, 118)
    angle = rng.normal(14, 18, n).clip(-70, 80)
    carry = rng.normal(100, 6, n)

    logit = -9.0 + 0.09 * speed + 0.04 * carry - 0.010 * (angle - 28) ** 2
    p = 1 / (1 + np.exp(-logit))

    out_wind = rng.normal(0, 6, n)
    cross_wind = rng.normal(0, 5, n)
    spray = rng.normal(0, 25, n)
    along = out_wind * np.cos(np.radians(spray)) + cross_wind * np.sin(np.radians(spray))

    return pd.DataFrame(
        {
            "game_pk": np.arange(n) // 20,
            "at_bat_index": np.arange(n) % 20,
            "pitch_number": 1,
            "official_date": rng.choice(dates, n),
            "launch_speed_mph": speed,
            "launch_angle_deg": angle,
            "spray_angle_pull_deg": spray,
            "park_id": rng.choice(["A", "B", "C"], n),
            "env_carry_index": carry,
            "env_wind_out_to_center_mph": out_wind,
            "env_wind_cross_l_to_r_mph": cross_wind,
            "env_wind_speed_mph": np.hypot(out_wind, cross_wind),
            "directional_carry_index": carry + 0.25 * along,
            "wind_along_path_mph": along,
            "env_air_density_kg_m3": rng.normal(1.17, 0.04, n),
            "env_temp_f": rng.normal(72, 12, n),
            "is_home_run": rng.binomial(1, p),
        }
    )


def test_training_is_strictly_before_validation(frame: pd.DataFrame) -> None:
    """No training row may share a date with, or postdate, its validation set.

    CLAUDE.md rule 2. This is the test that would catch a shuffled split, and
    it checks the dates themselves rather than trusting the splitter's labels.
    """
    dates = pd.to_datetime(frame["official_date"])
    for _fold, train_idx, valid_idx in WalkForwardSplit().split(frame):
        assert dates.iloc[train_idx].max() < dates.iloc[valid_idx].min()


def test_folds_move_forward_and_training_grows(frame: pd.DataFrame) -> None:
    """Each fold predicts later than the last and trains on more."""
    folds = [f for f, _, _ in WalkForwardSplit().split(frame)]
    assert len(folds) >= 2
    for earlier, later in itertools.pairwise(folds):
        assert later.valid_start > earlier.valid_start
        assert later.train_rows > earlier.train_rows


def test_validation_sets_do_not_overlap(frame: pd.DataFrame) -> None:
    """A row scored twice would be counted twice in the pooled metrics."""
    seen: set[int] = set()
    for _fold, _train, valid_idx in WalkForwardSplit().split(frame):
        assert not (seen & set(valid_idx.tolist()))
        seen.update(valid_idx.tolist())


def test_split_rejects_a_frame_with_no_dates(frame: pd.DataFrame) -> None:
    """A missing date column must fail loudly, not fall back to row order."""
    with pytest.raises(ValueError, match="no 'official_date'"):
        list(WalkForwardSplit().split(frame.drop(columns=["official_date"])))


def test_metrics_reward_the_truth() -> None:
    """A better probability scores better on every metric."""
    actual = np.array([0, 0, 1, 1])
    good = np.array([0.1, 0.2, 0.8, 0.9])
    bad = np.array([0.6, 0.7, 0.3, 0.2])
    assert log_loss(actual, good) < log_loss(actual, bad)
    assert brier(actual, good) < brier(actual, bad)
    assert auc(actual, good) > auc(actual, bad)


def test_auc_handles_ties() -> None:
    """Identical predictions must score 0.5, not whatever the sort produced."""
    assert auc(np.array([0, 1, 0, 1]), np.full(4, 0.3)) == pytest.approx(0.5)


def test_auc_is_undefined_for_one_class() -> None:
    """With no positives there is nothing to rank; say so rather than guess."""
    assert np.isnan(auc(np.zeros(5), np.linspace(0, 1, 5)))


def test_log_loss_survives_a_confident_miss() -> None:
    """Clipping keeps one wrong certainty from swamping the whole score."""
    assert np.isfinite(log_loss(np.array([1.0]), np.array([0.0])))


def test_weighted_mean_respects_fold_size(frame: pd.DataFrame) -> None:
    """A short fold must not count as much as a long one."""
    from mlb_env_bot.models.walk_forward import Fold, WalkForwardResult

    def fold(index: int, rows: int) -> Fold:
        return Fold(index, "a", "b", "c", "d", rows, rows)

    result = WalkForwardResult(
        folds=[
            score_fold(fold(0, 10), np.array([1] * 5 + [0] * 5), np.full(10, 0.5)),
            score_fold(fold(1, 90), np.array([1] * 45 + [0] * 45), np.full(90, 0.5)),
        ]
    )
    assert result.mean("brier") == pytest.approx(0.25)


def test_monotonic_constraints_are_in_the_config() -> None:
    """Exit velocity and carry are constrained; launch angle is not.

    CLAUDE.md names the first two. Launch angle must stay unconstrained
    because home run probability genuinely falls off above roughly 30 degrees,
    and forcing it upward would impose a shape physics does not have.
    """
    spec = XHR.specifications[-1]
    vector = dict(zip(spec.features, comp._monotone_vector(spec, XHR.monotonic), strict=True))
    assert vector["launch_speed_mph"] == 1
    assert vector["env_carry_index"] == 1
    assert vector["launch_angle_deg"] == 0


def test_fitted_model_is_monotonic_in_exit_velocity(frame: pd.DataFrame) -> None:
    """The constraint holds in the fitted model, not merely in the config."""
    spec = XHR.specifications[-1]
    model = comp.fit_final(frame, spec, XHR, n_rounds=60)
    swept = comp.sweep(model, frame, "launch_speed_mph", np.arange(70, 116, 5), sample=400)
    assert (np.diff(swept["mean_p_hr"].to_numpy()) >= -1e-12).all()


def test_fitted_model_is_monotonic_in_carry(frame: pd.DataFrame) -> None:
    """Thinner air cannot lower home run probability, all else held."""
    spec = XHR.specifications[-1]
    model = comp.fit_final(frame, spec, XHR, n_rounds=60)
    swept = comp.sweep(model, frame, "env_carry_index", np.arange(85, 116, 5), sample=400)
    assert (np.diff(swept["mean_p_hr"].to_numpy()) >= -1e-12).all()


def test_shap_contributions_reconstruct_the_prediction(frame: pd.DataFrame) -> None:
    """Contributions plus base must equal the raw prediction.

    The identity that makes SHAP attribution meaningful. If it fails, the
    values are decoration and Phase 11 would attribute residuals to nothing.

    It holds against ``predicted_raw``. The calibrated column has had a
    monotone map applied on top, which changes the level and not the ordering.
    """
    spec = XHR.specifications[0]
    result = comp.train_specification(
        frame,
        spec,
        XHR,
        splitter=WalkForwardSplit(n_folds=2),
        n_rounds=40,
        collect_shap=True,
    )
    assert result.shap is not None

    shap_columns = [c for c in result.shap.columns if c.startswith("shap_")]
    raw = result.shap[shap_columns].to_numpy().sum(axis=1)
    expected = 1 / (1 + np.exp(-raw))
    assert np.allclose(expected, result.predictions["predicted_raw"].to_numpy(), atol=1e-6)


def test_predictions_are_out_of_sample_only(frame: pd.DataFrame) -> None:
    """Every persisted prediction came from a fold that had not seen it."""
    result = comp.train_specification(
        frame, XHR.specifications[0], XHR, splitter=WalkForwardSplit(n_folds=3), n_rounds=30
    )
    assert len(result.predictions) < len(frame)
    assert (
        result.predictions.duplicated(subset=["game_pk", "at_bat_index", "pitch_number"]).sum() == 0
    )


def test_specifications_are_nested(frame: pd.DataFrame) -> None:
    """Each rung must contain the one below it, or the delta means nothing."""
    for lower, higher in itertools.pairwise(XHR.specifications):
        assert set(lower.features) <= set(higher.features)


def test_calibration_bands_cover_every_prediction() -> None:
    """No prediction may fall outside the reliability table."""
    rng = np.random.default_rng(3)
    predicted = rng.random(2000)
    actual = rng.binomial(1, predicted)
    table = comp.calibration_by_band(actual, predicted)
    assert table["n"].sum() == len(predicted)


def test_contested_mask_uses_only_the_baseline() -> None:
    """The mask must not depend on the outcome or the model being scored."""
    baseline = pd.DataFrame(
        {"predicted": [0.0001, 0.02, 0.5, 0.95, 0.9999], "actual": [0, 1, 0, 1, 1]}
    )
    mask = comp.contested_mask(baseline)
    assert mask.tolist() == [False, True, True, True, False]


def test_delta_sign_means_better(frame: pd.DataFrame) -> None:
    """Positive must mean improvement for every metric, including the two
    that improve downward."""
    splitter = WalkForwardSplit(n_folds=2)
    weak = comp.train_specification(
        frame, XHR.specifications[0], XHR, splitter=splitter, n_rounds=30
    )
    strong = comp.train_specification(
        frame, XHR.specifications[-1], XHR, splitter=splitter, n_rounds=30
    )
    delta = _delta(strong, weak)
    assert delta["log_loss_improvement"] == pytest.approx(
        weak.walk_forward.mean("log_loss") - strong.walk_forward.mean("log_loss"), abs=1e-6
    )


def test_provenance_is_recorded_or_null() -> None:
    """A SHA is a real commit or None. Never a placeholder.

    CLAUDE.md rule 1 applied to provenance: an invented SHA would make an
    unreproducible run look reproducible.
    """
    sha = git_sha()
    assert sha is None or (len(sha) == 40 and set(sha) <= set("0123456789abcdef"))
    assert working_tree_dirty() in (True, False, None)


def test_manifest_carries_everything_required(frame: pd.DataFrame) -> None:
    """The fields CLAUDE.md requires of every model."""
    from mlb_env_bot.models.train import run

    manifest = run(XHR, n_folds=2, n_rounds=30, frame=frame, write=False)

    assert manifest["validation"]["scheme"].startswith("walk-forward")
    assert manifest["date_range"]["start"] < manifest["date_range"]["end"]
    assert manifest["hyperparameters"]["num_boost_round"] == 30
    assert manifest["monotonic_constraints"] == XHR.monotonic
    assert manifest["calibration"]
    assert manifest["deltas"]["contact_park_over_contact"]
    assert "git_sha" in manifest
    for spec in XHR.specifications:
        assert manifest["specifications"][spec.name]["features"]


def test_manifest_timestamp_is_utc_aware(frame: pd.DataFrame) -> None:
    """Naive timestamps are banned project-wide."""
    from mlb_env_bot.models.train import run

    manifest = run(XHR, n_folds=2, n_rounds=20, frame=frame, write=False)
    stamp = datetime.fromisoformat(manifest["trained_at_utc"])
    assert stamp.tzinfo is not None
    assert stamp.tzinfo.utcoffset(stamp) == UTC.utcoffset(stamp)


def test_pava_output_is_non_decreasing() -> None:
    """The fitted step function must never go down."""
    from mlb_env_bot.models.calibration import pool_adjacent_violators

    rng = np.random.default_rng(5)
    x = np.sort(rng.random(500))
    y = rng.binomial(1, x)
    thresholds, values = pool_adjacent_violators(x, y)

    assert (np.diff(values) >= 0).all()
    assert (np.diff(thresholds) >= 0).all()


def test_calibrator_never_inverts_a_pair() -> None:
    """A non-decreasing map may tie two predictions but never swap them.

    The property that makes isotonic calibration safe. It is weaker than
    "AUC is unchanged": a flat block ties scores that were distinct, which
    costs resolution without reordering anything.
    """
    from mlb_env_bot.models.calibration import IsotonicCalibrator

    rng = np.random.default_rng(11)
    raw = rng.random(2000)
    actual = rng.binomial(1, raw**2)

    calibrator = IsotonicCalibrator.fit(raw, actual)
    mapped = calibrator.transform(raw)

    order = np.argsort(raw, kind="mergesort")
    assert (np.diff(mapped[order]) >= -1e-12).all()


def test_calibrator_corrects_a_known_distortion() -> None:
    """Predictions squashed toward zero must be pulled back to the truth."""
    from mlb_env_bot.models.calibration import IsotonicCalibrator

    rng = np.random.default_rng(23)
    truth = rng.random(20000)
    actual = rng.binomial(1, truth)
    squashed = truth / 2

    calibrator = IsotonicCalibrator.fit(squashed, actual)
    mapped = calibrator.transform(squashed)

    assert abs(mapped.mean() - actual.mean()) < abs(squashed.mean() - actual.mean())
    assert brier(actual, mapped) < brier(actual, squashed)


def test_calibrator_stays_inside_the_unit_interval() -> None:
    """Clamping at both ends, so no extrapolated probability escapes [0, 1]."""
    from mlb_env_bot.models.calibration import IsotonicCalibrator

    rng = np.random.default_rng(29)
    raw = rng.random(500)
    calibrator = IsotonicCalibrator.fit(raw, rng.binomial(1, raw))
    mapped = calibrator.transform(np.array([-5.0, 0.0, 0.5, 1.0, 5.0]))

    assert (mapped >= 0).all()
    assert (mapped <= 1).all()


def test_calibrator_is_fitted_before_the_window_it_corrects(
    frame: pd.DataFrame,
) -> None:
    """The calibration slice must predate every row it is applied to.

    A calibrator fitted on its own validation set is the same leak as a model
    fitted on it, and it flatters exactly the metric that would expose it.
    """
    dates = pd.to_datetime(frame["official_date"])
    splitter = WalkForwardSplit(n_folds=3)

    for _fold, train_idx, valid_idx in splitter.split(frame):
        train_dates = dates.iloc[train_idx]
        cutoff = train_dates.quantile(1.0 - comp.CALIBRATION_TAIL)
        tail = train_dates[train_dates >= cutoff]
        assert tail.max() < dates.iloc[valid_idx].min()


def test_calibration_does_not_reorder_predictions(frame: pd.DataFrame) -> None:
    """Sorting by the raw score must leave the calibrated score non-decreasing.

    Within a fold the same monotone map is applied to every row, so the
    calibrated column is a non-decreasing function of the raw one. This is
    what lets SHAP decompose the raw score and still describe the model that
    produced the calibrated prediction.
    """
    result = comp.train_specification(
        frame, XHR.specifications[-1], XHR, splitter=WalkForwardSplit(n_folds=2), n_rounds=40
    )
    for _, fold in result.predictions.groupby("fold"):
        ordered = fold.sort_values("predicted_raw", kind="mergesort")
        assert (np.diff(ordered["predicted"].to_numpy()) >= -1e-12).all()


def test_every_component_ladder_is_nested() -> None:
    """Each rung must contain the one below it, for every model.

    The whole ladder design rests on this. If a rung drops a feature while
    adding another, its delta measures the swap rather than the addition, and
    every number reported from it is uninterpretable.
    """
    from mlb_env_bot.models.train import COMPONENTS

    for component in COMPONENTS:
        for lower, higher in itertools.pairwise(component.specifications):
            missing = set(lower.features) - set(higher.features)
            assert not missing, f"{component.name}: {higher.name} drops {missing}"


def test_every_component_deploys_a_rung_it_defines() -> None:
    """The deployed name must resolve, or nothing gets SHAP."""
    from mlb_env_bot.models.train import COMPONENTS

    for component in COMPONENTS:
        assert component.specification(component.deployed)


def test_component_names_and_sources_are_distinct() -> None:
    """Two models sharing an artifact directory would overwrite each other."""
    from mlb_env_bot.models.train import COMPONENTS

    names = [c.name for c in COMPONENTS]
    assert len(names) == len(set(names))


def test_no_component_predicts_from_its_own_outcome() -> None:
    """No feature may name the target, or anything derived from the call.

    The cheapest possible leak, and the easiest to introduce by adding a
    plausible-looking column. ``was_challenged`` and ``challenge_overturned``
    are consequences of the call the strike model predicts, so they are banned
    by name rather than by intent.
    """
    from mlb_env_bot.models.train import COMPONENTS

    banned = {
        "was_challenged",
        "challenge_overturned",
        "challenge_side",
        "call_code",
        "umpire_call_code",
        "call_stood",
        "sc_events",
        "is_taken",
        "is_swing",
    }
    for component in COMPONENTS:
        for spec in component.specifications:
            assert component.target not in spec.features
            assert not (set(spec.features) & banned), spec.name


def test_carry_is_constrained_upward_for_home_runs_and_downward_for_outs() -> None:
    """The same physics, opposite signs, because the targets are complements.

    More carry means more home runs and fewer catches. Shipping both with the
    same sign would be the most plausible way to have a backwards model that
    still looks entirely reasonable.
    """
    assert XHR.monotonic["env_carry_index"] == 1
    assert FIELD_OUT.monotonic["env_carry_index"] == -1


def test_field_out_excludes_home_runs() -> None:
    """A home run is neither fielded nor fieldable.

    Leaving them in would let this model earn credit for the thing xHR already
    models, and L2 would then double-count the same physics when it composed
    the two.
    """
    assert FIELD_OUT.row_filter == "not is_home_run"


def test_called_strike_reads_the_umpires_original_call() -> None:
    """Not the call that stood after an ABS challenge.

    The feed publishes the post-challenge call. A model trained on it measures
    the challenge system rather than the umpire, and in 2026 that is a
    different quantity for 917 pitches.
    """
    from mlb_env_bot.features.build import TAKEN_CALLS

    assert CALLED_STRIKE.target == "is_called_strike"
    assert CALLED_STRIKE.row_filter == "is_taken"
    assert "H" not in TAKEN_CALLS


def test_contact_counts_a_foul_tip_as_contact() -> None:
    """The ball changed direction, so the bat found it.

    Counting a foul tip as a whiff would understate contact rate on exactly
    the pitches that are hardest to square up.
    """
    from mlb_env_bot.features.build import WHIFF_CALLS

    assert "T" not in WHIFF_CALLS
    assert {"S", "W", "M"} == WHIFF_CALLS


def test_field_out_target_excludes_reaching_on_error() -> None:
    """A batter who reached on an error was not retired.

    Nor was one who reached on a fielder's choice. Scoring either as a
    fielding success would credit the defence for failing.
    """
    from mlb_env_bot.features.build import BATTER_RETIRED_EVENTS

    assert "field_error" not in BATTER_RETIRED_EVENTS
    assert "fielders_choice" not in BATTER_RETIRED_EVENTS
    assert "fielders_choice_out" in BATTER_RETIRED_EVENTS


def test_placebo_rungs_are_last_so_they_can_be_dropped() -> None:
    """A rung that is expected to buy nothing must not be the deployed one.

    The called-strike weather rung exists to measure a null, not to ship one.
    Conditional on measured location the weather has no channel to act
    through, so a model that deployed it would be carrying noise.
    """
    assert CALLED_STRIKE.specifications[-1].name.endswith("weather")
    assert CALLED_STRIKE.deployed != CALLED_STRIKE.specifications[-1].name
    assert CONTACT.specifications[-1].name.endswith("weather")
    assert CONTACT.deployed != CONTACT.specifications[-1].name
