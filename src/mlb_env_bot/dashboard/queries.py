"""Read-only queries behind the dashboard API.

Every function here distinguishes three states and never collapses them:

  ``ready``    the table exists and has rows
  ``empty``    the table exists and is genuinely empty
  ``absent``   the table has not been built yet

Collapsing ``absent`` into ``empty`` would draw a chart showing zero home runs
in cold weather, which is not a finding, it is a missing pipeline.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.features.catalog import CATALOG
from mlb_env_bot.features.labels import labels_for
from mlb_env_bot.features.tables import (
    BRONZE_TABLE_NAMES,
    GOLD_BY_NAME,
    GOLD_TABLES,
    REFERENCE_TABLES,
    SILVER_BY_NAME,
    SILVER_TABLES,
)
from mlb_env_bot.reference.stadiums import load_stadiums, validate_stadiums
from mlb_env_bot.storage import connect, read_table, read_table_columns, table_path, table_status

DataState = Literal["ready", "empty", "absent"]


@dataclass(slots=True)
class QueryResult:
    """A dashboard query response.

    Attributes:
        state: Whether the backing table exists and has rows.
        rows: The result rows, empty unless state is ``ready``.
        columns: Column names in display order.
        column_labels: Readable name per column, so a screen never has to show
            a raw identifier like ``batter_slg_prior``.
        total: Rows matching before any limit.
        message: Human-readable explanation when state is not ``ready``.
        source_table: Which gold table was read.
        produced_by_phase: The phase that builds that table, for the empty state.
    """

    state: DataState
    rows: list[dict[str, Any]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    column_labels: dict[str, str] = field(default_factory=dict)
    total: int = 0
    message: str = ""
    source_table: str = ""
    produced_by_phase: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return asdict(self)


def _absent(table: str, layer: str = "gold") -> QueryResult:
    """Build the explicit not-yet-built response for a table."""
    spec = SILVER_BY_NAME.get(table) if layer == "silver" else GOLD_BY_NAME.get(table)
    phase = spec.produced_by.value.replace("phase_", "Phase ") if spec else "a later phase"
    detail = spec.description if spec else ""
    return QueryResult(
        state="absent",
        message=(f"`{table}` has not been built yet. {phase} produces it. {detail}").strip(),
        source_table=table,
        produced_by_phase=phase,
    )


def pipeline_status(settings: Settings | None = None) -> dict[str, Any]:
    """Status of every expected table, plus what is blocking the dashboard."""
    s = settings or get_settings()

    gold: list[dict[str, Any]] = []
    for spec in GOLD_TABLES:
        st = table_status("gold", spec.name, s)
        gold.append(
            {
                "name": spec.name,
                "entity": spec.entity,
                "grain": spec.grain,
                "description": spec.description,
                "phase": spec.produced_by.value.replace("phase_", "Phase "),
                "conditional": spec.is_conditional,
                "exists": st.exists,
                "rows": st.row_count,
                "files": st.file_count,
                "bytes": st.bytes,
            }
        )

    reference: list[dict[str, Any]] = []
    for spec in REFERENCE_TABLES:
        path = s.reference / f"{spec.name}.parquet"
        csv_path = s.reference / f"{spec.name}.csv"
        exists = path.exists() or csv_path.exists()
        reference.append(
            {
                "name": spec.name,
                "description": spec.description,
                "phase": spec.produced_by.value.replace("phase_", "Phase "),
                "exists": exists,
                "rows": None,
                "conditional": False,
                "entity": spec.entity,
                "grain": spec.grain,
                "files": 1 if exists else 0,
                "bytes": path.stat().st_size if path.exists() else 0,
            }
        )

    bronze: list[dict[str, Any]] = []
    for name in BRONZE_TABLE_NAMES:
        st = table_status("bronze", name, s)
        statcast = name == "statcast"
        weather = name == "weather"
        bronze.append(
            {
                "name": name,
                "layer": "bronze",
                "exists": st.exists,
                "rows": st.row_count,
                "files": st.file_count,
                "bytes": st.bytes,
                "phase": "Phase 4" if weather else "Phase 3" if statcast else "Phase 2",
                "conditional": False,
                "entity": "park" if weather else "pitch" if statcast else "-",
                "grain": (
                    "one park, one hour, one source"
                    if weather
                    else "one pitch, Savant numbering"
                    if statcast
                    else "1:1 with raw"
                ),
                "description": (
                    "Open-Meteo hourly weather, observations and historical forecasts side by side."
                    if weather
                    else "Baseball Savant export under an explicit schema. Carries "
                    "the realigned pitch number that makes it join to GUMBO."
                    if statcast
                    else "Flattened straight from the archived MLB Stats API feed."
                ),
            }
        )

    silver: list[dict[str, Any]] = []
    for spec in SILVER_TABLES:
        st = table_status("silver", spec.name, s)
        silver.append(
            {
                "name": spec.name,
                "layer": "silver",
                "entity": spec.entity,
                "grain": spec.grain,
                "description": spec.description,
                "phase": spec.produced_by.value.replace("phase_", "Phase "),
                "conditional": spec.is_conditional,
                "exists": st.exists,
                "rows": st.row_count,
                "files": st.file_count,
                "bytes": st.bytes,
            }
        )

    built = sum(1 for t in gold if t["exists"])
    return {
        "gold": gold,
        "bronze": bronze,
        "silver": silver,
        "reference": reference,
        "silver_built": sum(1 for t in silver if t["exists"]),
        "silver_expected": len(silver),
        "bronze_built": sum(1 for t in bronze if t["exists"]),
        "tables_built": built,
        "tables_expected": len(gold),
        "catalog": {
            "stats": len(CATALOG.stats),
            "splittable": sum(1 for x in CATALOG.stats if x.splittable),
            "conditions": len(CATALOG.conditions),
            "bins": sum(len(c.bins) for c in CATALOG.conditions),
            "policies": len(CATALOG.policies),
            "cells": CATALOG.split_count(),
        },
    }


def parks_payload(settings: Settings | None = None) -> dict[str, Any]:
    """The stadium reference table, shaped for the dashboard.

    The first real data the system holds. Unlike the gold tables this one is
    committed to the repository, so it is present from Phase 1 onward.
    """
    try:
        stadiums = load_stadiums(settings=settings)
    except (FileNotFoundError, ValueError) as exc:
        return {
            "state": "absent",
            "message": f"stadium table unavailable: {exc}",
            "parks": [],
            "findings": [],
        }

    findings = validate_stadiums(stadiums)
    return {
        "state": "ready" if stadiums else "empty",
        "message": "",
        "parks": [
            {
                "park_id": s.park_id,
                "name": s.name,
                "team_abbr": s.team_abbr,
                "mlb_venue_id": s.mlb_venue_id,
                "venue_role": s.venue_role,
                "games_hosted": s.games_hosted,
                "latitude_deg": s.latitude_deg,
                "longitude_deg": s.longitude_deg,
                "elevation_m": s.elevation_m,
                "timezone": s.timezone,
                "center_field_bearing_deg": s.center_field_bearing_deg,
                "roof_type": s.roof_type,
                "surface": s.surface,
                "capacity": s.capacity,
                "lf_line_ft": s.lf_line_ft,
                "lf_power_alley_ft": s.lf_power_alley_ft,
                "cf_ft": s.cf_ft,
                "rf_power_alley_ft": s.rf_power_alley_ft,
                "rf_line_ft": s.rf_line_ft,
                "todo_verify": list(s.todo_verify),
                "disputed": list(s.disputed),
                "source_notes": s.source_notes,
            }
            for s in stadiums
        ],
        "findings": [
            {"level": f.level, "park_id": f.park_id, "field": f.field, "message": f.message}
            for f in findings
        ],
    }


def catalog_payload() -> dict[str, Any]:
    """The full catalog, shaped for the dashboard's filter controls."""
    return {
        "stats": [
            {
                "key": s.key,
                "name": s.name,
                "entity": s.entity.value,
                "family": s.family,
                "unit": s.unit.value,
                "source": s.source.value,
                "definition": s.definition,
                "direction": s.direction.value,
                "phase": s.phase.value.replace("phase_", "Phase "),
                "splittable": s.splittable,
                "min_denominator": s.min_denominator,
                "notes": s.notes,
            }
            for s in CATALOG.stats
        ],
        "conditions": [
            {
                "key": c.key,
                "name": c.name,
                "family": c.family,
                "source": c.source.value,
                "definition": c.definition,
                "null_policy": c.null_policy,
                "hypothesis": c.hypothesis,
                "confounds": list(c.confounds),
                "phase": c.phase.value.replace("phase_", "Phase "),
                "bins": [
                    {"key": b.key, "label": b.label, "lower": b.lower, "upper": b.upper}
                    for b in c.bins
                ],
            }
            for c in CATALOG.conditions
        ],
        "policies": [
            {
                "stat_families": list(p.stat_families),
                "condition_keys": list(p.condition_keys),
                "baseline": p.baseline.value,
                "min_denominator": p.min_denominator,
                "rationale": p.rationale,
            }
            for p in CATALOG.policies
        ],
        "stat_families": list(CATALOG.stat_families()),
        "condition_families": list(CATALOG.condition_families()),
    }


TEAM_COLUMNS = ("team", "team_abbr", "team_id", "team_name", "home_team_abbr", "away_team_abbr")
"""Columns a team filter matches against, whichever a table has."""

TEXT_COLUMNS = (
    "player_name",
    "name",
    "team_name",
    "park_name",
    "park_id",
    "venue_name",
    "official_date",
    "event",
    "event_type",
    "pitch_type_description",
)
"""Columns a free-text search matches against, whichever a table has."""


def _quoted(column: str) -> str:
    """A column name as a DuckDB identifier."""
    return '"' + column.replace('"', '""') + '"'


def _search_filter(
    columns: list[str],
    *,
    team: str | None,
    search_text: str | None,
    season: int | None,
    condition_key: str | None,
    bin_key: str | None,
    numeric_filters: dict[str, dict[str, float | None]],
) -> tuple[str, list[object]]:
    """The dashboard's filters as a WHERE clause, so DuckDB reads only matching rows.

    Pandas filtering read the whole table first, and on twelve seasons of
    pitches that is tens of gigabytes for a page of 200 rows. Column names come
    from the table's own schema, never from the request, and every value is a
    bound parameter. A filter naming a column the table lacks is ignored, as
    before, because the gold schema grows across phases.
    """
    present = set(columns)
    clauses: list[str] = []
    params: list[object] = []

    teams = [c for c in TEAM_COLUMNS if c in present]
    if team and teams:
        clauses.append(
            "(" + " OR ".join(f"upper(CAST({_quoted(c)} AS VARCHAR)) = ?" for c in teams) + ")"
        )
        params.extend([str(team).upper()] * len(teams))

    texts = [c for c in TEXT_COLUMNS if c in present]
    if search_text and texts:
        clauses.append(
            "("
            + " OR ".join(
                f"coalesce(contains(lower(CAST({_quoted(c)} AS VARCHAR)), ?), false)" for c in texts
            )
            + ")"
        )
        params.extend([search_text.lower()] * len(texts))

    for column, value in (
        ("season", season),
        ("condition_key", condition_key),
        ("bin_key", bin_key),
    ):
        if value is not None and column in present:
            clauses.append(f"{_quoted(column)} = ?")
            params.append(value)

    for key, bounds in numeric_filters.items():
        if key not in present:
            continue
        for bound, operator in (("min", ">="), ("max", "<=")):
            limit_value = bounds.get(bound)
            if limit_value is not None:
                clauses.append(f"TRY_CAST({_quoted(key)} AS DOUBLE) {operator} ?")
                params.append(float(limit_value))

    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def search(
    table: str,
    *,
    layer: str = "gold",
    team: str | None = None,
    season: int | None = None,
    search_text: str | None = None,
    numeric_filters: dict[str, dict[str, float | None]] | None = None,
    condition_key: str | None = None,
    bin_key: str | None = None,
    sort_by: str | None = None,
    descending: bool = True,
    limit: int = 200,
    settings: Settings | None = None,
) -> QueryResult:
    """Search one gold table with the dashboard's filter set.

    Args:
        table: Table name.
        layer: Medallion layer to read from.
        team: Team abbreviation or id, matched against any team-ish column.
        season: Season filter.
        search_text: Free text matched against name-ish columns.
        numeric_filters: ``{stat_key: {"min": x, "max": y}}``. Bounds are
            inclusive. A key absent from the table is ignored, not an error.
        condition_key: Restrict to one condition dimension. Conditional tables
            only.
        bin_key: Restrict to one bin of that dimension.
        sort_by: Column to sort on.
        descending: Sort direction.
        limit: Row cap.
        settings: Settings override.

    Returns:
        The result, with its data state made explicit.
    """
    s = settings or get_settings()
    status = table_status(layer, table, s)
    if not status.exists:
        return _absent(table, layer)

    columns = read_table_columns(layer, table, s)
    where, params = _search_filter(
        columns,
        team=team,
        search_text=search_text,
        season=season,
        condition_key=condition_key,
        bin_key=bin_key,
        numeric_filters=numeric_filters or {},
    )
    order = ""
    if sort_by and sort_by in columns:
        order = f" ORDER BY {_quoted(sort_by)} {'DESC' if descending else 'ASC'} NULLS LAST"
    source = f"read_parquet('{status.path}/**/*.parquet', union_by_name = true)"

    with connect(s) as con:
        stored = con.execute(f"SELECT count(*) FROM {source}").fetchone()
        if not stored or stored[0] == 0:
            return QueryResult(
                state="empty",
                message=f"`{table}` exists but holds no rows.",
                source_table=table,
            )
        counted = con.execute(f"SELECT count(*) FROM {source}{where}", params).fetchone()
        total = int(counted[0]) if counted else 0
        page = con.execute(
            f"SELECT * FROM {source}{where}{order} LIMIT {int(limit)}", params
        ).fetch_df()

    limited = _identity_first(page)
    rows: list[dict[str, Any]] = [
        {str(k): _jsonable(v) for k, v in record.items()}
        for record in limited.to_dict(orient="records")
    ]

    return QueryResult(
        state="ready",
        rows=rows,
        columns=list(limited.columns),
        column_labels=labels_for([str(c) for c in limited.columns]),
        total=total,
        source_table=table,
        message="" if total else "No rows match these filters.",
    )


IDENTITY_COLUMNS: tuple[str, ...] = (
    "player_name",
    "team_abbr",
    "park_id",
    "official_date",
    "season",
)
"""Columns that say WHO and WHEN, which belong at the left of any table.

A results grid that opens on ``batter_id`` and ``game_pk`` makes the reader
scroll sideways to find out whose row they are looking at. The numbers are the
point, but the identity is how anyone navigates to them.
"""


def _identity_first(frame: pd.DataFrame) -> pd.DataFrame:
    """Reorder so identity leads, then everything else in its original order."""
    leading = [c for c in IDENTITY_COLUMNS if c in frame.columns]
    if not leading:
        return frame
    rest = [c for c in frame.columns if c not in leading]
    return frame[leading + rest]


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """A frame as JSON-safe records, with missing values preserved as null."""
    return [
        {str(k): _jsonable(v) for k, v in record.items()}
        for record in frame.to_dict(orient="records")
    ]


def _jsonable(value: Any) -> Any:  # noqa: PLR0911
    """Coerce a pandas cell into something ``json.dumps`` accepts.

    ``DataFrame.where(notna, None)`` does NOT do this: on a float column the
    dtype stays float64 and the None is coerced straight back to NaN, which
    then fails serialisation with "Out of range float values are not JSON
    compliant". Missing values must become null in the response, because the
    dashboard's whole contract is that absent and zero are different.

    One branch per type on purpose: each names a specific thing pandas hands
    back that json.dumps refuses, and merging them would hide which.
    """
    if value is None:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        as_float = float(value)
        return None if math.isnan(as_float) or math.isinf(as_float) else as_float
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NaT:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def conditional_view(
    stat_key: str,
    condition_key: str,
    *,
    entity: str = "batter",
    season: int | None = None,
    team: str | None = None,
    min_denominator: int | None = None,
    settings: Settings | None = None,
) -> QueryResult:
    """One statistic, broken out across every bin of one condition.

    This is the view the project exists to produce. Each row is a bin, with
    the conditional value, the baseline it is measured against, the signed
    delta, and the denominator that says whether to believe it.

    Args:
        stat_key: Statistic to show.
        condition_key: Condition dimension to split by.
        entity: ``batter``, ``pitcher`` or ``team``.
        season: Season filter.
        team: Team filter.
        min_denominator: Override the catalog's small-sample threshold.
        settings: Settings override.

    Returns:
        One row per bin, ordered as the catalog orders them.
    """
    table = f"{entity}_condition_split"
    s = settings or get_settings()

    status = table_status("gold", table, s)
    if not status.exists:
        result = _absent(table)
        result.message += (
            f" Once built, this view shows {stat_key} across every bin of "
            f"{condition_key}, with its baseline and denominator."
        )
        return result

    result = search(
        table,
        team=team,
        season=season,
        condition_key=condition_key,
        numeric_filters=None,
        limit=1000,
        settings=s,
    )
    if result.state != "ready":
        return result

    threshold = min_denominator
    if threshold is None:
        try:
            threshold = CATALOG.stat(stat_key).min_denominator
        except KeyError:
            threshold = get_settings().min_sample_pa

    for row in result.rows:
        denom = row.get("denominator")
        row["small_sample"] = denom is not None and denom < threshold
    return result


def models_payload(settings: Settings | None = None) -> dict[str, Any]:
    """Every L1 component model, trained or not.

    The layer is only meaningful as a set -- xHR and field out partition the
    batted balls between them, called strike and contact partition the pitches
    -- so the view lists all four and says which are missing rather than
    showing whichever happens to exist.
    """
    from mlb_env_bot.models.train import COMPONENTS

    return {
        "models": [
            {
                "name": c.name,
                "description": c.description,
                "source_table": c.source_table,
                "row_filter": c.row_filter,
                "target": c.target,
                "ladder": [s.name for s in c.specifications],
                "manifest": model_payload(c.name, settings),
            }
            for c in COMPONENTS
        ]
    }


def model_payload(name: str = "xhr", settings: Settings | None = None) -> dict[str, Any]:
    """One model's training manifest, or a statement that none exists.

    Follows the dashboard's governing rule: absent is not zero. An untrained
    model reports that it has not been trained, with the command that trains
    it, rather than rendering an empty chart that reads as a finding.
    """
    s = settings or get_settings()
    path = s.models / name / "manifest.json"
    if not path.exists():
        return {
            "trained": False,
            "phase": "Phase 8" if name == "xhr" else "Phase 9",
            "command": f"envbot model train {name}",
            "detail": f"{name} has not been trained yet.",
        }

    manifest = json.loads(path.read_text())
    contested = manifest.get("contested", {})

    return {
        "trained": True,
        "model": manifest["model"],
        "description": manifest.get("description"),
        "positives": manifest.get("positives"),
        "target": manifest.get("target"),
        "trained_at_utc": manifest["trained_at_utc"],
        "git_sha": manifest["git_sha"],
        "git_dirty": manifest.get("git_dirty"),
        "deployed_specification": manifest.get("deployed_specification"),
        "rows": manifest["rows"],
        "base_rate": manifest["base_rate"],
        "date_range": manifest["date_range"],
        "validation": manifest["validation"],
        "monotonic_constraints": manifest["monotonic_constraints"],
        "specifications": manifest["specifications"],
        "deltas": manifest["deltas"],
        "contested": contested,
        "calibration": manifest["calibration"],
        "calibration_bands": manifest.get("calibration_bands", []),
        "todo_verify": manifest.get("todo_verify", []),
    }


def anomaly_payload(settings: Settings | None = None) -> dict[str, Any]:
    """Pre-game flags and post-game residuals, or a statement of what is missing.

    Follows the dashboard's governing rule. An untrained model reports as
    untrained; it never renders as a season with no anomalies in it, which
    would read as a finding rather than a missing pipeline.
    """
    from mlb_env_bot.anomaly.flags import flag_games, flag_outcome_separation
    from mlb_env_bot.anomaly.residual import (
        calibration_of_residuals,
        detect,
        season_attribution,
    )

    s = settings or get_settings()
    conditions = read_table("silver", "game_conditions", s)
    batted = read_table("gold", "batted_ball", s, columns=("game_pk", "is_home_run"))
    predictions_path = s.models / "xhr" / "predictions.parquet"

    payload: dict[str, Any] = {"flags": None, "residuals": None}

    if not conditions.empty and "fc_carry_index" in conditions.columns:
        report = flag_games(conditions)
        separation = (
            flag_outcome_separation(report.flags, batted, conditions) if not batted.empty else {}
        )
        payload["flags"] = {
            "available": True,
            "summary": report.describe(),
            "tested": report.tested,
            "skipped_domes": report.skipped_domes,
            "recent": _records(report.flags.tail(30)) if not report.flags.empty else [],
            "separation": separation,
        }
    else:
        payload["flags"] = {
            "available": False,
            "detail": "game conditions are not built yet.",
            "command": "envbot parse silver",
        }

    if predictions_path.exists():
        predictions = pd.read_parquet(predictions_path)
        if "predicted_neutral" in predictions.columns:
            residuals = detect(predictions)
            payload["residuals"] = {
                "available": True,
                "summary": residuals.describe(),
                "threshold": residuals.threshold,
                "dispersion": residuals.dispersion,
                "expected_false_flags": residuals.expected_false_flags,
                "attribution": season_attribution(residuals.games),
                "calibration": calibration_of_residuals(residuals.games),
                "flagged_count": len(residuals.flagged),
                "flagged": _records(residuals.flagged.head(30)),
            }
        else:
            payload["residuals"] = {
                "available": False,
                "detail": "xhr predates counterfactual scoring.",
                "command": "envbot model train xhr",
            }
    else:
        payload["residuals"] = {
            "available": False,
            "detail": "xhr has not been trained yet.",
            "command": "envbot model train xhr",
        }

    return payload


def backtest_payload(settings: Settings | None = None) -> dict[str, Any]:
    """The persisted backtest, scored, or a statement that none exists.

    The resolution floor is carried alongside the comparisons on purpose. A
    0.03-run improvement reads as a finding until you see that the data cannot
    resolve anything under 0.35, and the dashboard should not let anyone make
    that mistake.
    """
    from mlb_env_bot.backtest.score import score

    s = settings or get_settings()
    path = s.models / "backtest" / "games.parquet"
    if not path.exists():
        return {
            "available": False,
            "phase": "Phase 12",
            "command": "envbot backtest run",
            "detail": "no backtest has been run yet.",
        }

    games = pd.read_parquet(path)
    scored = score(games)
    return {
        "available": True,
        "games": len(games),
        "window": {
            "start": str(games["official_date"].min()),
            "end": str(games["official_date"].max()),
        },
        "resolution_floor": scored["resolution_floor"],
        "power": scored["power"],
        "home_runs": scored["home_runs"],
        "runs": scored["runs"],
    }


def _plain_flag(row: dict[str, Any]) -> str:
    """One sentence a person can act on, from a pre-game flag row."""
    carry = row.get("forecast_carry_index")
    percentile = row.get("park_percentile")
    if carry is None or percentile is None:
        return "Conditions unusual for this park."

    place = round(float(percentile) * 100)
    carrying = row.get("direction") == "carries"
    verb = "carry" if carrying else "hold up"
    share = place if carrying else 100 - place

    if share >= 99:
        comparison = f"the {'highest' if carrying else 'lowest'} forecast here so far this season"
    else:
        comparison = f"{'higher' if carrying else 'lower'} than {share}% of nights here"
    sentence = f"The ball should {verb}: forecast index {float(carry):.0f}, {comparison}."
    if row.get("conditional_on_roof"):
        sentence += " Void if the roof is shut."
    return sentence


def _plain_residual(row: dict[str, Any]) -> str:
    """One sentence from a post-game residual row."""
    actual = row.get("actual")
    expected = row.get("expected")
    environment = row.get("environment")
    if actual is None or expected is None:
        return "Diverged from expectation."

    direction = "more" if float(actual) > float(expected) else "fewer"
    plural = "" if int(actual) == 1 else "s"
    sentence = (
        f"{actual} home run{plural} against {float(expected):.1f} expected "
        f"\u2014 {direction} than the model called for."
    )
    if environment is not None and abs(float(environment)) >= 0.15:
        helped = "helped" if float(environment) > 0 else "held them back"
        sentence += f" The air {helped} by {abs(float(environment)):.1f}."
    if float(row.get("variance_concentration") or 0) > 0.5:
        sentence += " Driven by one ball the model was almost sure about."
    return sentence


def _season_narrative(settings: Settings) -> dict[str, Any] | None:
    """The season summary as prose, for the top of the front page.

    Generated by the narrative layer rather than assembled here, so the
    sentences on the dashboard and the sentences from `envbot say season` are
    the same sentences, hedged the same way.
    """
    from mlb_env_bot.narrative.compose import season_report

    report = season_report(settings)
    if report is None:
        return None
    return {
        "title": report.title,
        "paragraphs": report.paragraphs,
        "caveats": report.caveats,
    }


def _last_run_summary(settings: Settings) -> dict[str, Any] | None:
    """When the scheduled job last ran, and whether it worked.

    A dashboard showing month-old numbers with no indication that the job has
    been failing since is worse than one showing nothing. Freshness is part of
    the answer, not a footnote.
    """
    from mlb_env_bot.automation.pipeline import last_run

    record = last_run(settings)
    if record is None:
        return None

    blocked = [s["name"] for s in record["steps"] if s["outcome"] in ("failed", "blocked")]
    return {
        "started_utc": record["started_utc"],
        "ok": record["ok"],
        "verified": record.get("verified"),
        "verification_detail": record.get("verification_detail", ""),
        "problem_steps": blocked,
    }


def overview_payload(settings: Settings | None = None) -> dict[str, Any]:
    """The front page: what to look at, and whether to believe it.

    Assembled server-side and served as one request. The page that answers
    "what should I look at today" should not need seven round trips and
    170 KB of catalog to render its first screen.

    Everything here is a view over work done elsewhere. Nothing is computed
    that a CLI command would not also produce, so the dashboard cannot become
    a second source of truth.
    """
    s = settings or get_settings()
    anomaly = anomaly_payload(s)
    backtest = backtest_payload(s)
    status = pipeline_status(s)

    flags = anomaly.get("flags") or {}
    residuals = anomaly.get("residuals") or {}

    from mlb_env_bot.narrative.voice import park_name

    recent_flags: list[dict[str, Any]] = []
    if flags.get("available"):
        for row in reversed(flags.get("recent") or []):
            recent_flags.append(
                {
                    **row,
                    "plain": _plain_flag(row),
                    "park_name": park_name(str(row.get("park_id") or "")),
                }
            )

    notable: list[dict[str, Any]] = []
    if residuals.get("available"):
        for row in residuals.get("flagged") or []:
            notable.append({**row, "plain": _plain_residual(row)})

    headline: dict[str, Any] = {}
    if residuals.get("available"):
        attribution = residuals["attribution"]
        headline = {
            "games_scored": int(attribution["games"]),
            "home_runs_observed": attribution["actual_home_runs"],
            "home_runs_expected": attribution["expected_home_runs"],
            "attributed_to_conditions": attribution["attributed_to_conditions"],
            "flagged": residuals.get("flagged_count", 0),
            "expected_false_flags": residuals.get("expected_false_flags"),
        }

    trust: dict[str, Any] = {"backtest": None, "residual_calibration": None}
    if backtest.get("available"):
        comparisons = {
            f"{c['better']}_over_{c['worse']}": c for c in backtest["home_runs"]["comparisons"]
        }
        trust["backtest"] = {
            "games": backtest["games"],
            "models_beat_park": comparisons.get("neutral_over_park"),
            "forecast_beats_neutral": comparisons.get("forecast_over_neutral"),
            "power_ratio": backtest["power"]["power_ratio"],
        }
    if residuals.get("available"):
        trust["residual_calibration"] = residuals["calibration"]

    return {
        "headline": headline,
        "narrative": _season_narrative(s),
        "last_run": _last_run_summary(s),
        "flags": {
            "available": bool(flags.get("available")),
            "summary": flags.get("summary"),
            "separation": flags.get("separation"),
            "recent": recent_flags[:12],
            "detail": flags.get("detail"),
            "command": flags.get("command"),
        },
        "notable_games": notable[:12],
        "trust": trust,
        "pipeline": {
            "tables_built": sum(1 for t in status.get("gold", []) if t.get("exists")),
            "tables_expected": len(status.get("gold", [])),
        },
    }


def player_splits_payload(
    condition_key: str = "home_away",
    stat: str = "ops",
    *,
    team: str | None = None,
    bin_key: str | None = None,
    min_pa: int = 40,
    limit: int = 200,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """One statistic for every player, cut by one condition.

    The view the question is usually asked in: ordinary baseball numbers, then
    a circumstance applied to them.

    Built on demand rather than precomputed, because the interesting cut is
    whichever one the reader just chose and precomputing every statistic
    against every condition would be a hundred thousand rows nobody reads.
    """
    from mlb_env_bot.features.labels import condition_labels, label_for
    from mlb_env_bot.features.player_events import CONDITION_COLUMNS
    from mlb_env_bot.features.player_splits import DISPLAY_STATS

    s = settings or get_settings()
    events = _player_events(s)
    if events is None:
        return {
            "available": False,
            "detail": "silver has not been built yet.",
            "command": "envbot parse silver",
        }

    from mlb_env_bot.features.catalog import CATALOG
    from mlb_env_bot.features.splits import assign_bin
    from mlb_env_bot.features.stat_lines import aggregate, prepare

    condition = next((c for c in CATALOG.conditions if c.key == condition_key), None)
    column = CONDITION_COLUMNS.get(condition_key)
    if condition is None or column is None or column not in events.columns:
        return {
            "available": False,
            "detail": f"condition {condition_key!r} is not computable yet.",
        }

    prepared = prepare(events)
    prepared = prepared.assign(_bin=assign_bin(prepared[column], condition))
    prepared = prepared.dropna(subset=["_bin"])
    if team:
        prepared = prepared[prepared["team_abbr"] == team.upper()]

    overall = aggregate(prepared, ["batter_id"]).set_index("batter_id")
    split = aggregate(prepared, ["batter_id", "_bin"])
    split = split[split["pa"] >= min_pa]

    identity = _batter_identity(s)

    rows = split.merge(identity, on="batter_id", how="left")
    bin_labels = condition_labels().get(condition_key, {}).get("bins", {})
    rows["bin_label"] = rows["_bin"].map(lambda b: bin_labels.get(b, b))

    ordered = [bin_labels.get(b, b) for b in bin_labels] or sorted(
        rows["bin_label"].dropna().unique()
    )
    present = [b for b in ordered if b in set(rows["bin_label"])]

    if bin_key:
        wanted = bin_labels.get(bin_key, bin_key)
        rows = rows[rows["bin_label"] == wanted]
        present = [b for b in present if b == wanted]

    wide = _widen(rows, stat, present, overall)
    wide = wide.sort_values("spread", ascending=False, na_position="last")

    columns: list[dict[str, str]] = [
        {"key": "player_name", "label": "Player"},
        {"key": "team_abbr", "label": "Team"},
    ]
    for b in present:
        columns.append({"key": f"{stat}__{b}", "label": b})
        columns.append({"key": f"pa__{b}", "label": f"{b} PA"})
    columns.append({"key": "overall", "label": "Overall"})
    columns.append({"key": "spread", "label": "Spread"})

    keep = [c["key"] for c in columns if c["key"] in wide.columns]
    return {
        "available": True,
        "condition": {
            "key": condition_key,
            **condition_labels().get(condition_key, {"label": condition_key}),
        },
        "stat": {"key": stat, "label": label_for(stat)},
        "stats_available": [{"key": k, "label": label_for(k)} for k in DISPLAY_STATS],
        "conditions_available": [
            {"key": k, "label": condition_labels().get(k, {}).get("label", k)}
            for k in CONDITION_COLUMNS
            if CONDITION_COLUMNS[k] in events.columns
        ],
        "min_pa": min_pa,
        "bins": present,
        "bin_options": [{"key": k, "label": bin_labels.get(k, k)} for k in bin_labels],
        "selected_bin": bin_key,
        "columns": [c for c in columns if c["key"] in wide.columns],
        "rows": _records(wide[keep].head(limit)),
    }


def _widen(
    rows: pd.DataFrame,
    stat: str,
    present: list[str],
    overall: pd.DataFrame,
) -> pd.DataFrame:
    """One row per player, with each bin as a column.

    The long form repeats a player once per bin, so a home-and-away split
    lists everyone twice and a six-bin condition six times -- which reads as
    duplicate data rather than as a split.
    """
    wide = rows.pivot_table(
        index=["batter_id", "player_name", "team_abbr"],
        columns="bin_label",
        values=[stat, "pa"],
        aggfunc="first",
    )
    wide.columns = [
        f"{level[0]}__{level[1]}" if isinstance(level, tuple) else str(level)
        for level in list(wide.columns)
    ]
    wide = wide.reset_index()

    for column in (f"{stat}__{b}" for b in present):
        if column not in wide.columns:
            wide[column] = np.nan

    wide["overall"] = wide["batter_id"].map(overall[stat]) if stat in overall else np.nan
    wide["total_pa"] = wide["batter_id"].map(overall["pa"])

    value_columns = [f"{stat}__{b}" for b in present]
    wide["spread"] = (
        wide[value_columns].max(axis=1) - wide[value_columns].min(axis=1)
        if len(value_columns) >= 2
        else np.nan
    )
    return wide


def _player_events(settings: Settings) -> pd.DataFrame | None:
    """The plate-appearance frame, or None if silver is missing."""
    from mlb_env_bot.features.player_events import build_player_events

    try:
        return build_player_events(settings)
    except (ValueError, FileNotFoundError):
        return None


def anomaly_splits_payload(settings: Settings | None = None) -> dict[str, Any]:
    """Players whose performance genuinely differs under a circumstance.

    The honest version of "red-flag unusual splits". A season offers about a
    hundred thousand player-condition-statistic comparisons, so a naive five
    percent threshold returns thousands of them and every one looks like a
    discovery. This applies a false discovery rate correction across all of
    them and reports what survives, next to what chance would produce.

    The largest raw splits are returned regardless, clearly separated, because
    they are what a reader came to see -- and labelling them as not surviving
    correction is the only way to show them without misleading.
    """
    from mlb_env_bot.features.labels import condition_labels, label_for
    from mlb_env_bot.features.player_events import CONDITION_COLUMNS
    from mlb_env_bot.features.player_splits import FDR_Q, detect

    s = settings or get_settings()
    events = _player_events(s)
    if events is None:
        return {
            "available": False,
            "detail": "silver has not been built yet.",
            "command": "envbot parse silver",
        }

    report = detect(events, CONDITION_COLUMNS)
    identity = _batter_identity(s)

    def decorate(frame: pd.DataFrame) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        merged = frame.merge(identity, on="batter_id", how="left")
        labels = condition_labels()
        merged["condition_label"] = merged["condition_key"].map(
            lambda k: labels.get(k, {}).get("label", k)
        )
        merged["bin_label"] = [
            labels.get(c, {}).get("bins", {}).get(b, b)
            for c, b in zip(merged["condition_key"], merged["bin_key"], strict=True)
        ]
        merged["stat_label"] = merged["stat"].map(label_for)
        keep = [
            "player_name",
            "team_abbr",
            "condition_label",
            "bin_label",
            "stat_label",
            "value",
            "baseline",
            "pa",
            "z",
            "p_value",
        ]
        return _records(merged[[c for c in keep if c in merged.columns]])

    largest = report.splits.reindex(
        report.splits["z"].abs().sort_values(ascending=False).index
    ).head(25)

    return {
        "available": True,
        "comparisons": report.comparisons,
        "conditions": report.conditions,
        "false_discovery_rate": FDR_Q,
        "flagged": decorate(report.flagged),
        "expected_false": report.expected_false,
        "naive_significant": int((report.splits["p_value"] < 0.05).sum()),
        "largest_raw": decorate(largest),
        "summary": report.describe(),
    }


def compare_payload(
    player_a: int,
    player_b: int,
    *,
    dimension: str = "pitch_type",
    match_on: str = "pitcher",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Two players over the opposition they both faced.

    The common-opposition restriction is the point: two batters in different
    divisions face different pitchers in different parks, so a raw comparison
    of their season lines is partly a comparison of their schedules.
    """
    from mlb_env_bot.features.matchup import DIMENSIONS, compare

    s = settings or get_settings()
    try:
        result = compare(player_a, player_b, dimension=dimension, match_on=match_on, settings=s)
    except ValueError as exc:
        return {"available": False, "detail": str(exc)}

    column = DIMENSIONS[dimension]
    rows = result.rows
    metrics = ("pitches", "swing_rate", "contact_rate", "avg", "slg")

    levels: list[dict[str, Any]] = []
    for level, block in rows.groupby(column, observed=True):
        entry: dict[str, Any] = {"level": str(level)}
        for player, tag in ((player_a, "a"), (player_b, "b")):
            side = block[block["batter_id"] == player]
            if side.empty:
                entry[tag] = None
                continue
            record = side.iloc[0]
            entry[tag] = {
                m: (None if pd.isna(record.get(m)) else float(record[m])) for m in metrics
            }
        levels.append(entry)

    def gap(entry: dict[str, Any]) -> float:
        a, b = entry.get("a"), entry.get("b")
        if not a or not b:
            return -1.0
        if min(a.get("pitches") or 0, b.get("pitches") or 0) < 15:
            return -1.0
        left = float(a.get("contact_rate") or 0.0)
        right = float(b.get("contact_rate") or 0.0)
        return abs(left - right)

    levels.sort(key=gap, reverse=True)

    return {
        "available": True,
        "players": [
            {"id": player_a, "name": result.names[0]},
            {"id": player_b, "name": result.names[1]},
        ],
        "dimension": {"key": dimension, "options": sorted(DIMENSIONS)},
        "match_on": match_on,
        "common_pitchers": result.common_pitchers,
        "common_teams": result.common_teams,
        "totals": result.totals,
        "levels": levels,
        "metrics": list(metrics),
    }


def default_comparison(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Two busy batters, so the compare view opens on something real.

    An empty panel with two blank boxes shows nothing about what the tool
    does. Picking the two players with the most plate appearances gives a
    comparison with a large shared sample, which is the case worth seeing
    first.
    """
    s = settings or get_settings()
    if "player_name" not in read_table_columns("gold", "batter_game", s):
        return []
    frame = read_table("gold", "batter_game", s, columns=("batter_id", "player_name"))
    if frame.empty:
        return []

    busiest = (
        frame.groupby(["batter_id", "player_name"], observed=True)
        .size()
        .reset_index(name="games")
        .sort_values("games", ascending=False)
        .head(2)
    )
    return [
        {"batter_id": int(str(r["batter_id"])), "player_name": str(r["player_name"])}
        for r in busiest.to_dict(orient="records")
    ]


def player_search_payload(
    query: str, settings: Settings | None = None, *, role: str = "batter"
) -> dict[str, Any]:
    """Players matching a name, one row each, as batters or as pitchers."""
    from mlb_env_bot.features.matchup import find_players

    return {"players": find_players(query, settings or get_settings(), role=role)[:25]}


def time_series_payload(
    player_ids: list[int],
    *,
    stat: str = "ops",
    window: int = 20,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """A statistic over the season for one or more players."""
    from mlb_env_bot.features.labels import label_for
    from mlb_env_bot.features.matchup import time_series

    payload = time_series(player_ids, stat=stat, window=window, settings=settings or get_settings())
    payload["stat_label"] = label_for(stat)
    return payload


def odds_payload() -> dict[str, Any]:
    """The last predicted slate, the deployed win model, and every market test.

    The dashboard reads what the CLI wrote. Predicting a slate needs network
    calls and simulation, which a read-only view does not make.
    """
    import json

    from mlb_env_bot.betting.odds import load_market_tests, load_replication
    from mlb_env_bot.betting.upcoming import upcoming_path
    from mlb_env_bot.models.win import artifact_dir

    path = upcoming_path()
    slate = json.loads(path.read_text()) if path.exists() else None
    if slate is not None:
        from datetime import UTC, datetime

        slate["generated"] = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(
            timespec="minutes"
        )
    manifest = artifact_dir() / "manifest.json"
    return {
        "slate": slate,
        "model": json.loads(manifest.read_text()) if manifest.exists() else None,
        "market_tests": load_market_tests(),
        "replication": load_replication(),
    }


def _batter_identity(settings: Settings) -> pd.DataFrame:
    """Each batter's name and most recent club, one row per batter.

    Three columns rather than the table, and the latest game rather than the
    first: across twelve seasons the first row names a batter's 2015 club.
    """
    columns = ["batter_id", "player_name", "team_abbr"]
    if not set(columns) <= set(read_table_columns("gold", "batter_game", settings)):
        return pd.DataFrame(columns=columns)
    names = read_table("gold", "batter_game", settings, columns=(*columns, "game_pk"))
    return (
        names.sort_values("game_pk", kind="stable")[columns]
        .drop_duplicates("batter_id", keep="last")
        .reset_index(drop=True)
    )


def _player_name(player_id: int, role: str, settings: Settings | None = None) -> str:
    """A player's name for display, or their id when the store has no name.

    The profile table keys on the id, which is the stable identifier. Names
    live on the per-game tables, so they are looked up rather than duplicated
    into every one of the 160,000 slices.
    """
    table, key = (
        ("batter_game", "batter_id") if role == "batter" else ("pitcher_game", "pitcher_id")
    )
    s = settings or get_settings()
    if "player_name" not in read_table_columns("gold", table, s):
        return str(player_id)
    match = read_table(
        "gold",
        table,
        s,
        columns=("player_name",),
        where=f"{key} = {int(player_id)} AND player_name IS NOT NULL",
        limit=1,
    )
    return str(match["player_name"].iloc[0]) if not match.empty else str(player_id)


PROFILE_METRICS: tuple[str, ...] = (
    "xwoba",
    "woba",
    "whiff_per_swing",
    "swing_rate",
    "chase_rate",
    "run_value_per_100",
    "barrel_rate",
    "avg_exit_velocity",
)
"""Metrics a profile view can be coloured by, default first."""

POLAR_RINGS: tuple[str, ...] = ("heart", "shadow", "chase", "waste")
"""Ring names, innermost first. They match the discrete bands by construction.

A polar chart whose rings disagreed with the table's columns would be two
different answers to the same question on the same page.
"""


def pitch_profile_payload(
    player_id: int,
    *,
    role: str = "batter",
    season: int | None = None,
    hand: str = "all",
    pitch_type: str = "all",
    metric: str = "xwoba",
) -> dict[str, Any]:
    """One player's pitch-type and location profile, with the league beside it.

    Reads the pre-aggregated table. The pitch grain is 660,000 rows and a page
    load must never touch it.
    """
    import pandas as pd

    from mlb_env_bot.features.pitch_profile import MIN_BIP, MIN_PITCHES

    s = get_settings()
    if not table_path("gold", "pitch_profile", s).exists():
        return {
            "state": "absent",
            "message": "The pitch profile has not been built.",
            "action": "envbot profile build",
        }

    source = (
        f"read_parquet('{table_path('gold', 'pitch_profile', s)}/**/*.parquet', "
        "union_by_name = true)"
    )
    with connect(s) as con:
        seasons = sorted(
            int(r[0])
            for r in con.execute(
                f"SELECT DISTINCT season FROM {source} WHERE season IS NOT NULL"
            ).fetchall()
        )
        if not seasons:
            return {
                "state": "absent",
                "message": "The pitch profile has not been built.",
                "action": "envbot profile build",
            }
        target_season = season if season is not None else seasons[-1]
        frame = con.execute(
            f"SELECT * FROM {source} WHERE season = ? AND hand_split = ? "
            "AND (role = 'league' OR (role = ? AND player_id = ?))",
            [target_season, hand, role, player_id],
        ).fetch_df()

    mine = frame[
        (frame["player_id"] == player_id)
        & (frame["role"] == role)
        & (frame["season"] == target_season)
        & (frame["hand_split"] == hand)
    ]
    if mine.empty:
        return {
            "state": "empty",
            "message": f"No {role} pitches for player {player_id} in {target_season} "
            f"against {hand}.",
            "seasons": seasons,
            "player_id": player_id,
        }

    league = frame[
        (frame["role"] == "league")
        & (frame["season"] == target_season)
        & (frame["hand_split"] == hand)
    ]

    def rows(block: pd.DataFrame, grain: str, pitch: str) -> list[dict[str, Any]]:
        """Rows at one location grain, for one pitch type or for every one.

        ``pitch="all"`` is the pooled row; ``pitch="each"`` is every real
        pitch type WITHOUT the pooled one, which is what a per-type table
        wants -- including the pooled row would put a total in the middle of
        a sorted list of types.
        """
        cut = block[block["loc_grain"] == grain]
        cut = (
            cut[cut["pitch_type"] == "all"]
            if pitch == "all"
            else cut[cut["pitch_type"] != "all"]
            if pitch == "each"
            else cut[cut["pitch_type"] == pitch]
        )
        return _records(cut.sort_values("pitches", ascending=False))

    def first(records: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The single pooled row, or None where the player has no pitches."""
        return records[0] if records else None

    overall = rows(mine, "all", "all")
    return {
        "state": "built",
        "player_id": player_id,
        "role": role,
        "season": target_season,
        "seasons": seasons,
        "hand_split": hand,
        "player_hand": (
            str(mine["player_hand"].iloc[0])
            if "player_hand" in mine.columns and not mine.empty
            else "unknown"
        ),
        "switch": bool(mine["switch"].iloc[0]) if "switch" in mine.columns else False,
        "player_name": _player_name(player_id, role, s),
        "metric": metric,
        "metrics": list(PROFILE_METRICS),
        "by_pitch_type": rows(mine, "all", "each"),
        "by_attack_zone": rows(mine, "attack_zone", "all"),
        "by_zone": rows(mine, "zone", "all"),
        "by_polar": rows(mine, "polar_bin", "all"),
        "matrix": rows(mine, "attack_zone", "each" if pitch_type == "all" else pitch_type),
        "overall": first(overall),
        "league": {
            "overall": first(rows(league, "all", "all")),
            "by_pitch_type": rows(league, "all", "each"),
            "by_attack_zone": rows(league, "attack_zone", "all"),
        },
        "thresholds": {"min_pitches": MIN_PITCHES, "min_bip": MIN_BIP},
    }
