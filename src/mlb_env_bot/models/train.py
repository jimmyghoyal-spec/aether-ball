"""Run a component model's ladder and persist everything needed to defend it.

A model whose training run cannot be reconstructed is not a result, it is an
anecdote. CLAUDE.md requires a manifest carrying the git SHA, the feature list,
the date range, the hyperparameters and the metrics, and this module is what
writes it -- identically for every component, so no model can quietly ship with
less evidence behind it than its neighbours.
"""

import json
import re
import subprocess
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from mlb_env_bot.config import get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.models.called_strike import CALLED_STRIKE
from mlb_env_bot.models.component import (
    N_ROUNDS,
    Component,
    SpecificationResult,
    run_ladder,
)
from mlb_env_bot.models.contact import CONTACT
from mlb_env_bot.models.field_out import FIELD_OUT
from mlb_env_bot.models.field_out_all import FIELD_OUT_ALL
from mlb_env_bot.models.xhr import XHR
from mlb_env_bot.storage import read_table, read_table_columns, table_status

log = get_logger(__name__)

COMPONENTS: tuple[Component, ...] = (
    XHR,
    CALLED_STRIKE,
    CONTACT,
    FIELD_OUT,
    FIELD_OUT_ALL,
)
"""Every L1 component model, in the order they were built."""

COMPONENTS_BY_NAME: dict[str, Component] = {c.name: c for c in COMPONENTS}


def git_sha() -> str | None:
    """Current commit, or None if it cannot be read.

    Rule 1 applies to provenance as much as to data: an unknown SHA is
    recorded as null and flagged, never filled with a placeholder that would
    make an unreproducible run look reproducible.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return out.stdout.strip() or None


def working_tree_dirty() -> bool | None:
    """Whether uncommitted changes exist at training time.

    A clean SHA on a dirty tree is a lie about what produced the model, so the
    manifest carries this next to the SHA.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return bool(out.stdout.strip())


def training_columns(component: Component) -> tuple[str, ...] | None:
    """Every column a component's ladder reads, and nothing else.

    The pitch grain is about a hundred columns and grows by a season's worth of
    rows each year; reading all of it to fit on twenty is what would run the
    machine out of memory first. Columns the table lacks are dropped from the
    list rather than failing, because a rung may name one that only some
    seasons carry. Returns None when the table is absent, so the caller reports
    that rather than a projection error.
    """
    status = table_status("gold", component.source_table, get_settings())
    if not status.exists:
        return None
    available = set(read_table_columns("gold", component.source_table, get_settings()))
    wanted: list[str] = [
        *(f for spec in component.specifications for f in spec.features),
        component.target,
        component.date_column,
        *component.key_columns,
        *component.required_columns,
        component.environment_column,
        component.directional_column,
        *component.counterfactual,
    ]
    if component.row_filter:
        wanted.extend(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", component.row_filter))
    return tuple(dict.fromkeys(c for c in wanted if c in available))


def load_training_frame(component: Component) -> pd.DataFrame:
    """Read a component's grain and drop rows that cannot be modelled.

    Only rows missing the target, the date, or a column the component declares
    essential are dropped. Missing environment is left in place: LightGBM
    handles nulls natively, and dropping those rows would quietly restrict the
    sample to well-instrumented parks and bias every comparison in the ladder.

    Raises:
        ValueError: If the grain or its target is absent.
    """
    frame = read_table(
        "gold", component.source_table, get_settings(), columns=training_columns(component)
    )
    if frame.empty:
        msg = f"gold.{component.source_table} is empty or absent; run `envbot features build` first"
        raise ValueError(msg)
    if component.target not in frame.columns:
        msg = f"{component.source_table} has no {component.target!r} column"
        raise ValueError(msg)

    before = len(frame)
    if component.row_filter:
        frame = frame.query(component.row_filter)

    required = [component.target, component.date_column, *component.required_columns]
    frame = frame.dropna(subset=[c for c in required if c in frame.columns])
    frame = frame.reset_index(drop=True)
    frame[component.target] = frame[component.target].astype(int)

    log.info(
        "training_frame",
        model=component.name,
        rows=len(frame),
        dropped=before - len(frame),
        positives=int(frame[component.target].sum()),
        base_rate=round(float(frame[component.target].mean()), 5),
    )
    return frame


def run(
    component: Component | str = XHR,
    *,
    n_folds: int = 5,
    n_rounds: int = N_ROUNDS,
    frame: pd.DataFrame | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Fit every rung of one component's ladder and write the artifacts.

    Args:
        component: The model to fit, or its name.
        n_folds: Walk-forward validation windows.
        n_rounds: Boosting rounds per fold.
        frame: Pre-loaded training frame, for tests.
        write: Persist artifacts. False keeps the run in memory.

    Returns:
        The manifest.
    """
    resolved = COMPONENTS_BY_NAME[component] if isinstance(component, str) else component
    data = load_training_frame(resolved) if frame is None else frame

    results, manifest = run_ladder(resolved, data, n_folds=n_folds, n_rounds=n_rounds)
    manifest["trained_at_utc"] = datetime.now(UTC).isoformat()
    manifest["git_sha"] = git_sha()
    manifest["git_dirty"] = working_tree_dirty()
    manifest["todo_verify"] = [] if manifest["git_sha"] else ["git_sha"]

    if write:
        _persist(resolved, manifest, results[resolved.deployed])

    return manifest


def run_all(
    *,
    n_folds: int = 5,
    n_rounds: int = N_ROUNDS,
    write: bool = True,
    settings: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit every component model in turn.

    Args:
        n_folds: Walk-forward validation windows.
        n_rounds: Boosting rounds per fold.
        write: Persist artifacts.
        settings: Accepted so a caller with resolved settings can pass them
            through rather than relying on the ambient ones.

    Returns:
        Manifests by model name.
    """
    del settings
    return {c.name: run(c, n_folds=n_folds, n_rounds=n_rounds, write=write) for c in COMPONENTS}


def _persist(component: Component, manifest: dict[str, Any], deployed: SpecificationResult) -> None:
    """Write the manifest, predictions and SHAP contributions."""
    out = get_settings().models / component.name
    out.mkdir(parents=True, exist_ok=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    deployed.predictions.to_parquet(out / "predictions.parquet", index=False)
    deployed.calibration.to_parquet(out / "calibration.parquet", index=False)
    if deployed.shap is not None:
        deployed.shap.to_parquet(out / "shap.parquet", index=False)

    log.info(
        "model_persisted",
        model=component.name,
        directory=str(out),
        predictions=len(deployed.predictions),
        shap_rows=0 if deployed.shap is None else len(deployed.shap),
    )


def load_manifest(name: str) -> dict[str, Any] | None:
    """One model's manifest, or None if it has not been trained."""
    path = get_settings().models / name / "manifest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())  # type: ignore[no-any-return]


def specification_table(manifest: dict[str, Any]) -> pd.DataFrame:
    """The ladder as a frame, in the order the rungs were defined."""
    contested = manifest.get("contested", {}).get("specifications", {})
    rows = [
        {
            "specification": name,
            "n_features": len(spec["features"]),
            "log_loss": spec["log_loss"],
            "brier": spec["brier"],
            "auc": spec["auc"],
            "contested_log_loss": contested.get(name, {}).get("log_loss"),
            "contested_auc": contested.get(name, {}).get("auc"),
        }
        for name, spec in manifest["specifications"].items()
    ]
    return pd.DataFrame(rows)
