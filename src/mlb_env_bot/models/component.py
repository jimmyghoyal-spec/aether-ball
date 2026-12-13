"""The shared machinery every L1 component model is built from.

Four models sit in this layer -- xHR, called strike, contact and field out --
and they differ only in what they read and what they predict. Everything that
makes a result trustworthy is identical across them, so it lives here once:
the walk-forward folds, the nested baseline ladder, the forward-fitted
isotonic calibration, the contested-subset reporting, the monotonic
constraints and the training manifest.

A model that skipped any of those would look like the others in the CLI and
mean something weaker. Defining a component is therefore a matter of stating
its grain, its target and its ladder; it cannot opt out of the validation.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.models.calibration import IsotonicCalibrator
from mlb_env_bot.models.walk_forward import (
    WalkForwardResult,
    WalkForwardSplit,
    score_fold,
)

log = get_logger(__name__)

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 17,
    "deterministic": True,
    "num_threads": 4,
}
"""Deliberately conservative, and shared by every component.

Large leaves and heavy regularisation, because the effects being measured are
a few percentage points and a model free to carve the feature space finely
will find larger ones that are not there.
"""

N_ROUNDS = 400

CALIBRATION_TAIL = 0.25
"""Share of each training window held back to fit the calibrator.

Split by DATE, not at random: the calibration slice is the most recent quarter
of the training window, so the map is fitted on the period closest to what it
will be applied to and still strictly earlier than it.
"""

CONTESTED_BOUNDS: tuple[float, float] = (0.01, 0.99)
"""Where the outcome is genuinely in doubt, by the baseline model's reckoning.

Pooled metrics on a lopsided target measure the easy majority. Eighty-three
percent of batted balls are obviously not home runs; most pitches well outside
the zone are obviously balls. A model earns a flattering score by getting
those right, which is true and is not skill.

So every headline number is reported twice: once over the whole grain, and
once over the contested subset. The mask comes from the FIRST rung of the
ladder only -- never from the model being scored, never from the outcome -- so
every rung is judged on exactly the same rows.
"""

CALIBRATION_BANDS: tuple[float, ...] = (0.0, 0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0)
"""Fixed probability bands for the reliability check.

Deciles are required and are reported, but on a rare target they are
degenerate: most sit at a predicted probability near zero and the whole usable
range is compressed into the last one. These bands spread that out.

Unlike the contested subset, this is computed over every row and selects on
nothing, so the gaps it reports are real miscalibration rather than an
artifact of conditioning.
"""


@dataclass(slots=True)
class Specification:
    """One rung of a baseline ladder.

    Attributes:
        name: Short identifier.
        features: Columns the model sees.
        description: What this rung adds and why.
        categorical: Features to treat as categories rather than numbers.
    """

    name: str
    features: tuple[str, ...]
    description: str
    categorical: tuple[str, ...] = ()

    def categorical_present(self) -> list[str]:
        """Declared categoricals that this rung actually carries."""
        return [c for c in self.categorical if c in self.features]


@dataclass(slots=True)
class Component:
    """One L1 component model: a grain, a target, and a ladder over it.

    Attributes:
        name: Artifact directory name.
        source_table: Gold table holding the grain.
        target: Binary column being predicted.
        specifications: The ladder, from floor upward. Each rung must contain
            the one below it, or its delta means nothing.
        deployed: Which rung is deployed and carries SHAP.
        monotonic: Constraints physics demands, as LightGBM expects them.
        key_columns: Identifiers carried alongside each prediction.
        date_column: Column ordering the walk-forward folds.
        description: What the model answers, in one line.
        row_filter: Optional predicate narrowing the source table to the grain.
        required_columns: Columns a row must have to be modelled at all.
    """

    name: str
    source_table: str
    target: str
    specifications: tuple[Specification, ...]
    deployed: str
    description: str
    monotonic: dict[str, int] = field(default_factory=dict)
    key_columns: tuple[str, ...] = ("game_pk", "at_bat_index", "pitch_number")
    date_column: str = "official_date"
    row_filter: str | None = None
    required_columns: tuple[str, ...] = ()
    environment_rung: str | None = None
    """The rung that adds the environment, if this component has one.

    Naming it lets the ladder run a test the aggregate delta cannot: whether
    the gain from that rung is CONCENTRATED where the environment was unusual.
    A feature can improve a model by being a useful covariate rather than by
    describing a mechanism, and only the concentration tells those apart.
    """

    environment_column: str = "env_carry_index"
    environment_neutral: float = 100.0

    directional_rung: str | None = None
    """A second concentration test, on a different quantity.

    Directional carry makes its own falsifiable prediction, and it is not the
    one the carry index makes. Resolving the wind onto a ball's heading can
    only matter when there IS wind -- in calm air the directional index and
    the centre-field one are identical by construction, so the gain there must
    be zero. Splitting on unusual CARRY would not test that, because a park
    can sit far from an index of 100 on a still day through air density alone.
    """

    directional_column: str = "env_wind_speed_mph"
    directional_neutral: float = 0.0
    directional_threshold: float = 6.0
    counterfactual: dict[str, float] = field(default_factory=dict)
    """Feature values defining "neutral conditions", if the model has any.

    When set, every fold also scores its validation rows with these features
    overridden, and the second prediction is persisted beside the first. The
    difference between them is what the conditions were worth on that
    particular ball -- computed inside the fold that made the prediction, so
    it inherits the same walk-forward guarantee and costs no extra fitting.

    L3 subtracts one from the other to say how many home runs the air was
    worth in a game. Doing that later, by refitting, would risk using a
    different model from the one that made the prediction.
    """

    def specification(self, name: str) -> Specification:
        """One rung by name.

        Raises:
            KeyError: If no rung carries that name.
        """
        for spec in self.specifications:
            if spec.name == name:
                return spec
        msg = f"{self.name} has no specification {name!r}"
        raise KeyError(msg)

    @property
    def baseline(self) -> Specification:
        """The floor of the ladder, which defines the contested subset."""
        return self.specifications[0]


@dataclass(slots=True)
class SpecificationResult:
    """Walk-forward outcome for one rung."""

    specification: Specification
    walk_forward: WalkForwardResult
    calibration: pd.DataFrame
    predictions: pd.DataFrame
    shap: pd.DataFrame | None = None
    feature_gain: dict[str, float] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line human summary."""
        return f"{self.specification.name:<22} {self.walk_forward.describe()}"


@dataclass(slots=True)
class FittedModel:
    """A booster plus the categorical encoding it was trained under.

    LightGBM sees a category as an integer code, and pandas assigns codes from
    whatever categories happen to be present in the frame it is given. Predict
    on a single row and ``park_id`` gets code 0 whatever park it names -- so a
    model trained with Coors at 0 and Wrigley at 2 is silently asked about
    Coors when handed Wrigley.

    Nothing about that fails. The prediction comes back a plausible number and
    the park effect is quietly scrambled. Pinning the training dtypes and
    reapplying them is the only thing standing between inference and that.

    Attributes:
        booster: The trained model.
        specification: The rung it was fitted on.
        categories: Training dtype per categorical feature.
    """

    booster: Any
    specification: Specification
    categories: dict[str, pd.CategoricalDtype] = field(default_factory=dict)

    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Build the model matrix for new rows under the training encoding."""
        return _prepare(
            frame.reindex(columns=list(self.specification.features)),
            self.specification,
            self.categories,
        )

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Probabilities for new rows."""
        return np.asarray(self.booster.predict(self.prepare(frame)), dtype=float)


def _prepare(
    frame: pd.DataFrame,
    specification: Specification,
    categories: dict[str, pd.CategoricalDtype] | None = None,
) -> pd.DataFrame:
    """Select and type the model matrix.

    Categoricals are declared so LightGBM splits them as categories rather
    than as whatever integer codes happen to fall out, which would impose an
    ordering on parks that does not exist.
    """
    matrix = frame[list(specification.features)].copy()
    for column in specification.categorical_present():
        dtype = (categories or {}).get(column)
        matrix[column] = (
            matrix[column].astype(dtype) if dtype is not None else matrix[column].astype("category")
        )
    for column in matrix.columns:
        if column not in specification.categorical_present():
            matrix[column] = pd.to_numeric(matrix[column], errors="coerce")
    return matrix


def _monotone_vector(specification: Specification, monotonic: dict[str, int]) -> list[int]:
    """Constraint per feature, in the order the model sees them."""
    return [monotonic.get(feature, 0) for feature in specification.features]


def calibration_table(actual: np.ndarray, predicted: np.ndarray, deciles: int = 10) -> pd.DataFrame:
    """Reliability by predicted-probability decile.

    CLAUDE.md requires this with every model. A model can rank well and still
    predict the wrong level; the only way to see that is to bin by prediction
    and compare the mean prediction against the observed rate in each bin.

    Bins are quantiles of the prediction rather than fixed width, because home
    run probability is heavily skewed and fixed bins would leave the top ones
    nearly empty.
    """
    frame = pd.DataFrame({"actual": actual, "predicted": predicted})
    frame["decile"] = pd.qcut(frame["predicted"].rank(method="first"), deciles, labels=False)
    table = (
        frame.groupby("decile", observed=True)
        .agg(
            n=("actual", "size"),
            mean_predicted=("predicted", "mean"),
            observed_rate=("actual", "mean"),
        )
        .reset_index()
    )
    table["gap"] = table["observed_rate"] - table["mean_predicted"]
    return table


def _fit_calibrator(
    frame: pd.DataFrame,
    matrix: pd.DataFrame,
    target: np.ndarray,
    train_idx: np.ndarray,
    config: dict[str, Any],
    n_rounds: int,
    specification: Specification,
    date_column: str,
) -> IsotonicCalibrator | None:
    """Fit an isotonic map on the tail of one fold's training window.

    A second booster is fitted on the earlier part of the window and scored on
    the later part, and the map is fitted to those held-out predictions. The
    fold's real booster still trains on the whole window, so no training data
    is lost -- only the map is estimated out of sample.

    Every row involved predates the validation window, so this adds no leak.

    Returns:
        The calibrator, or None if the tail is too small to fit one.
    """
    import lightgbm as lgb

    dates = pd.to_datetime(frame[date_column].iloc[train_idx]).to_numpy()
    cutoff = np.quantile(dates.astype("datetime64[ns]").astype(np.int64), 1.0 - CALIBRATION_TAIL)
    as_int = dates.astype("datetime64[ns]").astype(np.int64)
    early = train_idx[as_int < cutoff]
    tail = train_idx[as_int >= cutoff]

    if len(early) < 500 or len(tail) < 500 or target[tail].sum() < 50:
        return None

    inner = lgb.train(
        config,
        lgb.Dataset(
            matrix.iloc[early],
            label=target[early],
            categorical_feature=specification.categorical_present() or "auto",
            free_raw_data=False,
        ),
        num_boost_round=n_rounds,
    )
    held_out = np.asarray(inner.predict(matrix.iloc[tail]), dtype=float)
    return IsotonicCalibrator.fit(held_out, target[tail])


def _shap_frame(
    booster: Any,
    matrix: pd.DataFrame,
    specification: Specification,
    keys: pd.DataFrame,
) -> pd.DataFrame:
    """Exact per-prediction SHAP contributions, in log-odds.

    CLAUDE.md requires SHAP persisted per prediction for downstream
    attribution -- Phase 11 needs to say *which* condition drove a residual,
    not merely that one existed.

    Uses LightGBM's own TreeSHAP via ``pred_contrib``, which is exact for
    trees, rather than the sampling approximation in the standalone package.
    The last column is the base value, so contributions plus base equal the
    raw prediction; that identity is asserted in the tests.
    """
    contributions = np.asarray(booster.predict(matrix, pred_contrib=True), dtype=float)
    columns = [f"shap_{f}" for f in specification.features] + ["shap_base"]
    frame = pd.DataFrame(contributions, columns=columns, index=keys.index)
    return pd.concat([keys, frame], axis=1)


def train_specification(
    frame: pd.DataFrame,
    specification: Specification,
    component: "Component",
    *,
    splitter: WalkForwardSplit | None = None,
    params: dict[str, Any] | None = None,
    n_rounds: int = N_ROUNDS,
    collect_shap: bool = False,
    calibrate: bool = True,
    key_columns: tuple[str, ...] | None = None,
) -> SpecificationResult:
    """Walk-forward train and score one rung of the ladder.

    Every fold trains a fresh booster on its own past and predicts its own
    future. Nothing is fitted once and reused across folds, because a booster
    fitted on the full season and scored on part of it has seen the answers.

    Args:
        frame: The batted-ball grain, carrying target, features and date.
        specification: Which rung to fit.
        splitter: Fold generator. Defaults to five forward folds.
        params: LightGBM overrides.
        n_rounds: Boosting rounds per fold.
        collect_shap: Persist per-prediction contributions.
        calibrate: Fit an isotonic map on a held-back tail of each training
            window and apply it to that fold's predictions.
        key_columns: Identifiers carried alongside each prediction.

    Returns:
        Fold metrics, pooled calibration, out-of-sample predictions and
        optionally SHAP.
    """
    import lightgbm as lgb

    splitter = splitter or WalkForwardSplit(date_column=component.date_column)
    config = {**DEFAULT_PARAMS, **(params or {})}
    config["monotone_constraints"] = _monotone_vector(specification, component.monotonic)

    target = frame[component.target].to_numpy().astype(int)
    matrix = _prepare(frame, specification)
    present_keys = [k for k in (key_columns or component.key_columns) if k in frame.columns]

    result = WalkForwardResult()
    predictions: list[pd.DataFrame] = []
    shap_parts: list[pd.DataFrame] = []
    gains: dict[str, list[float]] = {f: [] for f in specification.features}

    for fold, train_idx, valid_idx in splitter.split(frame):
        train_set = lgb.Dataset(
            matrix.iloc[train_idx],
            label=target[train_idx],
            categorical_feature=specification.categorical_present() or "auto",
            free_raw_data=False,
        )
        booster = lgb.train(config, train_set, num_boost_round=n_rounds)

        valid_matrix = matrix.iloc[valid_idx]
        predicted = np.asarray(booster.predict(valid_matrix), dtype=float)

        raw = predicted
        if calibrate:
            calibrator = _fit_calibrator(
                frame,
                matrix,
                target,
                train_idx,
                config,
                n_rounds,
                specification,
                component.date_column,
            )
            if calibrator is not None:
                predicted = calibrator.transform(raw)
        result.folds.append(score_fold(fold, target[valid_idx], predicted))

        neutral = (
            booster.predict(
                _prepare(
                    valid_matrix.assign(**component.counterfactual),
                    specification,
                    {
                        c: pd.CategoricalDtype(matrix[c].cat.categories)
                        for c in specification.categorical_present()
                    },
                )
            )
            if component.counterfactual
            else None
        )

        held = frame.iloc[valid_idx]
        predictions.append(
            pd.DataFrame(
                {
                    **{k: held[k].to_numpy() for k in present_keys},
                    "fold": fold.index,
                    component.date_column: held[component.date_column].to_numpy(),
                    "actual": target[valid_idx],
                    "predicted": predicted,
                    "predicted_raw": raw,
                    **(
                        {"predicted_neutral": np.asarray(neutral, dtype=float)}
                        if neutral is not None
                        else {}
                    ),
                },
                index=held.index,
            )
        )

        for feature, gain in zip(
            specification.features,
            booster.feature_importance(importance_type="gain"),
            strict=True,
        ):
            gains[feature].append(float(gain))

        if collect_shap:
            shap_parts.append(
                _shap_frame(
                    booster,
                    valid_matrix,
                    specification,
                    held[present_keys].copy(),
                )
            )

        log.info(
            "xhr_fold",
            specification=specification.name,
            **result.folds[-1].as_dict(),
        )

    pooled = pd.concat(predictions, ignore_index=True)
    total_gain = {f: float(np.sum(v)) for f, v in gains.items()}
    share = sum(total_gain.values()) or 1.0

    return SpecificationResult(
        specification=specification,
        walk_forward=result,
        calibration=calibration_table(pooled["actual"].to_numpy(), pooled["predicted"].to_numpy()),
        predictions=pooled,
        shap=pd.concat(shap_parts, ignore_index=True) if shap_parts else None,
        feature_gain={f: v / share for f, v in sorted(total_gain.items())},
    )


def contested_mask(baseline_predictions: pd.DataFrame) -> np.ndarray:
    """Rows where the contact baseline is genuinely uncertain.

    Args:
        baseline_predictions: Out-of-sample predictions from the contact rung.

    Returns:
        Boolean mask aligned to that frame.
    """
    p = baseline_predictions["predicted"].to_numpy()
    lo, hi = CONTESTED_BOUNDS
    return (p >= lo) & (p <= hi)


def restricted_metrics(predictions: pd.DataFrame, mask: np.ndarray) -> dict[str, float]:
    """Score one rung over a subset of its out-of-sample predictions."""
    from mlb_env_bot.models.walk_forward import auc, brier, log_loss

    actual = predictions["actual"].to_numpy()[mask]
    predicted = predictions["predicted"].to_numpy()[mask]
    return {
        "n": int(mask.sum()),
        "base_rate": float(np.mean(actual)),
        "log_loss": float(log_loss(actual, predicted)),
        "brier": float(brier(actual, predicted)),
        "auc": float(auc(actual, predicted)),
    }


def calibration_by_band(actual: np.ndarray, predicted: np.ndarray) -> pd.DataFrame:
    """Reliability over fixed probability bands, across all batted balls.

    Args:
        actual: Binary outcomes.
        predicted: Predicted probabilities.

    Returns:
        One row per non-empty band, with the count, the mean prediction, the
        observed rate and the gap between them.
    """
    frame = pd.DataFrame({"actual": actual, "predicted": predicted})
    frame["band"] = pd.cut(frame["predicted"], bins=list(CALIBRATION_BANDS), include_lowest=True)
    table = (
        frame.groupby("band", observed=True)
        .agg(
            n=("actual", "size"),
            mean_predicted=("predicted", "mean"),
            observed_rate=("actual", "mean"),
        )
        .reset_index()
    )
    table["band"] = table["band"].astype(str)
    table["gap"] = table["observed_rate"] - table["mean_predicted"]
    return table


def fit_final(
    frame: pd.DataFrame,
    specification: Specification,
    component: "Component",
    *,
    params: dict[str, Any] | None = None,
    n_rounds: int = N_ROUNDS,
) -> FittedModel:
    """Fit one booster on the whole history, for downstream inference.

    This model is NOT the one the metrics describe. Those come from the
    walk-forward folds, where every prediction was made without seeing its own
    future. This one has seen everything, which is right for predicting
    tomorrow and wrong for claiming an accuracy figure. Never score it on its
    own training data and report the result.

    Args:
        frame: Training rows.
        specification: Which rung to fit. Defaults to the full model.
        params: LightGBM overrides.
        n_rounds: Boosting rounds.

    Returns:
        The fitted model, carrying the categorical encoding it was trained
        under so that inference cannot silently disagree with training.
    """
    import lightgbm as lgb

    config = {**DEFAULT_PARAMS, **(params or {})}
    config["monotone_constraints"] = _monotone_vector(specification, component.monotonic)

    matrix = _prepare(frame, specification)
    dataset = lgb.Dataset(
        matrix,
        label=frame[component.target].to_numpy().astype(int),
        categorical_feature=specification.categorical_present() or "auto",
        free_raw_data=False,
    )
    return FittedModel(
        booster=lgb.train(config, dataset, num_boost_round=n_rounds),
        specification=specification,
        categories={
            c: pd.CategoricalDtype(matrix[c].cat.categories)
            for c in specification.categorical_present()
        },
    )


def sweep(
    model: FittedModel,
    frame: pd.DataFrame,
    feature: str,
    values: np.ndarray,
    sample: int = 4000,
    seed: int = 17,
) -> pd.DataFrame:
    """Average predicted probability as one feature is swept, others held.

    A partial dependence over a real sample of batted balls rather than a
    synthetic average ball, because the interaction between exit velocity and
    launch angle means the average of the inputs is not a ball anyone hits.

    This is how the monotonic constraints get verified against the fitted
    model instead of trusted from the config, and how the effect size is
    stated in units a person can check.

    Args:
        model: The fitted model, carrying its own specification.
        frame: Rows to average over.
        feature: Column to sweep.
        values: Values to sweep through.
        sample: Rows to sample, for speed.
        seed: Sampling seed.

    Returns:
        One row per swept value, with the mean predicted probability.
    """
    rows = frame.sample(min(sample, len(frame)), random_state=seed)
    out = []
    for value in values:
        altered = rows.copy()
        altered[feature] = value
        predicted = model.predict(altered)
        out.append({feature: float(value), "mean_p_hr": float(predicted.mean())})
    return pd.DataFrame(out)


def _delta(better: SpecificationResult, worse: SpecificationResult) -> dict[str, Any]:
    """Change in every metric from one rung to the next.

    Log loss and Brier improve downward, so the sign is flipped to make
    positive mean better everywhere. Reported to five decimals because the
    effects being measured are small and rounding to three would hide them.
    """
    return {
        "log_loss_improvement": round(
            worse.walk_forward.mean("log_loss") - better.walk_forward.mean("log_loss"), 6
        ),
        "brier_improvement": round(
            worse.walk_forward.mean("brier") - better.walk_forward.mean("brier"), 7
        ),
        "auc_improvement": round(
            better.walk_forward.mean("auc") - worse.walk_forward.mean("auc"), 5
        ),
    }


def _contested_delta(better: dict[str, float], worse: dict[str, float]) -> dict[str, Any]:
    """Change between two rungs on the contested subset, signed so up is better."""
    return {
        "log_loss_improvement": round(worse["log_loss"] - better["log_loss"], 6),
        "brier_improvement": round(worse["brier"] - better["brier"], 7),
        "auc_improvement": round(better["auc"] - worse["auc"], 5),
    }


def run_ladder(
    component: Component,
    frame: pd.DataFrame,
    *,
    n_folds: int = 5,
    n_rounds: int = N_ROUNDS,
) -> tuple[dict[str, SpecificationResult], dict[str, Any]]:
    """Fit every rung of one component's ladder and assemble its manifest.

    Each rung trains on identical folds, so a difference between two of them
    is attributable to exactly one addition and nothing else.

    Args:
        component: The model to fit.
        frame: Its grain, already filtered and cleaned.
        n_folds: Walk-forward validation windows.
        n_rounds: Boosting rounds per fold.

    Returns:
        ``(results_by_rung, manifest_fragment)``.
    """
    splitter = WalkForwardSplit(date_column=component.date_column, n_folds=n_folds)

    results: dict[str, SpecificationResult] = {}
    for spec in component.specifications:
        results[spec.name] = train_specification(
            frame,
            spec,
            component,
            splitter=splitter,
            n_rounds=n_rounds,
            collect_shap=spec.name == component.deployed,
        )
        log.info(
            "component_specification",
            component=component.name,
            summary=results[spec.name].describe(),
        )

    baseline = results[component.baseline.name]
    deployed = results[component.deployed]

    keys = [k for k in component.key_columns if k in baseline.predictions.columns]
    for name, other in results.items():
        if not baseline.predictions[keys].equals(other.predictions[keys]):
            msg = f"{component.name}: {name} predictions are not row-aligned"
            raise RuntimeError(msg)

    mask = contested_mask(baseline.predictions)
    contested = {n: restricted_metrics(r.predictions, mask) for n, r in results.items()}

    ladder_deltas: dict[str, Any] = {}
    contested_deltas: dict[str, Any] = {}
    for lower, higher in zip(component.specifications, component.specifications[1:], strict=False):
        key = f"{higher.name}_over_{lower.name}"
        ladder_deltas[key] = _delta(results[higher.name], results[lower.name])
        contested_deltas[key] = _contested_delta(contested[higher.name], contested[lower.name])

    concentration = (
        _concentration(
            component,
            results,
            frame,
            rung=component.environment_rung,
            column=component.environment_column,
            neutral=component.environment_neutral,
            threshold=ENVIRONMENT_EXTREME,
        )
        if component.environment_rung
        else None
    )

    fragment: dict[str, Any] = {
        "model": component.name,
        "description": component.description,
        "source_table": f"gold.{component.source_table}",
        "target": component.target,
        "rows": len(frame),
        "positives": int(frame[component.target].sum()),
        "base_rate": round(float(frame[component.target].mean()), 6),
        "date_range": {
            "start": str(pd.to_datetime(frame[component.date_column]).min().date()),
            "end": str(pd.to_datetime(frame[component.date_column]).max().date()),
        },
        "validation": {
            "scheme": "walk-forward, expanding window, no shuffling",
            "n_folds": n_folds,
            "folds": [f.as_dict() for f in deployed.walk_forward.folds],
        },
        "hyperparameters": {**DEFAULT_PARAMS, "num_boost_round": n_rounds},
        "monotonic_constraints": component.monotonic,
        "deployed_specification": component.deployed,
        "specifications": {
            name: {
                "features": list(r.specification.features),
                "description": r.specification.description,
                "log_loss": round(r.walk_forward.mean("log_loss"), 6),
                "brier": round(r.walk_forward.mean("brier"), 7),
                "auc": round(r.walk_forward.mean("auc"), 5),
                "feature_gain_share": {k: round(v, 4) for k, v in r.feature_gain.items()},
            }
            for name, r in results.items()
        },
        "deltas": ladder_deltas,
        "contested": {
            "definition": (
                f"rows where the {component.baseline.name} baseline predicts "
                f"between {CONTESTED_BOUNDS[0]} and {CONTESTED_BOUNDS[1]}; the "
                "mask comes from the baseline only, so all rungs are scored on "
                "the same rows"
            ),
            "specifications": {
                n: {k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()}
                for n, m in contested.items()
            },
            "deltas": contested_deltas,
            "calibration": calibration_table(
                deployed.predictions["actual"].to_numpy()[mask],
                deployed.predictions["predicted"].to_numpy()[mask],
            )
            .round(6)
            .to_dict(orient="records"),
        },
        "environment_concentration": concentration,
        "directional_concentration": (
            _concentration(
                component,
                results,
                frame,
                rung=component.directional_rung,
                column=component.directional_column,
                neutral=component.directional_neutral,
                threshold=component.directional_threshold,
                contested=mask,
            )
            if component.directional_rung
            else None
        ),
        "calibration": deployed.calibration.round(6).to_dict(orient="records"),
        "calibration_bands": calibration_by_band(
            deployed.predictions["actual"].to_numpy(),
            deployed.predictions["predicted"].to_numpy(),
        )
        .round(6)
        .to_dict(orient="records"),
    }
    return results, fragment


ENVIRONMENT_EXTREME = 4.0
"""Distance from neutral at which conditions count as unusual.

About one standard deviation of the carry index. Fixed in advance rather than
chosen to maximise the contrast, which would turn a null into a finding.
"""


def _concentration(
    component: Component,
    results: dict[str, SpecificationResult],
    frame: pd.DataFrame,
    *,
    rung: str | None,
    column: str,
    neutral: float,
    threshold: float,
    contested: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Is the environmental rung's gain concentrated where the air was unusual?

    The sharpest test available to this project, and it costs nothing here:
    every rung has already been fitted on identical folds, so the two sets of
    predictions are row-aligned and can simply be differenced.

    Physics makes a falsifiable prediction. If carry works because the air
    moves the ball, the gain must be concentrated in games where the air was
    unusual and near zero where it was ordinary. A flat gain across both would
    mean the feature is doing something other than what it claims -- which is
    exactly what the Savant benchmark shows for a model that wins on
    modelling quality rather than on physics.

    Returns:
        The paired gain in each condition, or None if the rung's neighbour
        cannot be identified.
    """
    if rung is None:
        return None

    names = [s.name for s in component.specifications]
    position = names.index(rung)
    if position == 0:
        return None
    baseline = names[position - 1]

    rich = results[rung].predictions
    plain = results[baseline].predictions
    keys = [k for k in component.key_columns if k in rich.columns]
    if not rich[keys].equals(plain[keys]):
        return None

    if column not in frame.columns:
        return None

    merged = rich.merge(frame[[*keys, column]], on=keys, how="left")
    usable = merged[column].notna().to_numpy()
    if contested is not None:
        usable = usable & contested
    if usable.sum() < 1000:
        return None

    actual = rich["actual"].to_numpy().astype(int)[usable]
    ours = rich["predicted"].to_numpy()[usable]
    theirs = plain["predicted"].to_numpy()[usable]
    distance = (merged[column] - neutral).abs().to_numpy()[usable]
    unusual = distance >= threshold

    def paired(mask: np.ndarray) -> dict[str, float]:
        def loss(predicted: np.ndarray) -> np.ndarray:
            p = np.clip(predicted[mask], 1e-9, 1 - 1e-9)
            observed = actual[mask]
            return np.asarray(-(observed * np.log(p) + (1 - observed) * np.log(1 - p)), dtype=float)

        difference = loss(theirs) - loss(ours)
        n = len(difference)
        standard_error = float(difference.std() / np.sqrt(n)) if n else float("nan")
        return {
            "gain": round(float(difference.mean()), 6),
            "standard_error": round(standard_error, 6),
            "z": round(float(difference.mean() / standard_error), 3)
            if standard_error
            else float("nan"),
            "n": int(n),
        }

    return {
        "rung": rung,
        "against": baseline,
        "column": column,
        "threshold_points": threshold,
        "unusual_air": paired(unusual),
        "ordinary_air": paired(~unusual),
    }
