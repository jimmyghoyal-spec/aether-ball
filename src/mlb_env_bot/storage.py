"""DuckDB and Parquet access over the medallion layout.

No server database. DuckDB reads Parquet in place, so a "table" here is a
directory of Parquet files and a query is a path glob.

Read paths are resolved through :func:`table_path` so that a missing table
produces an explicit, named absence rather than an empty result that looks
like a real zero.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

Layer = str


@dataclass(frozen=True, slots=True)
class TableStatus:
    """Whether a table exists, and how much of it there is.

    Attributes:
        name: Table name.
        layer: Medallion layer.
        path: Directory the table would live in.
        exists: Whether any Parquet file is present.
        file_count: Number of Parquet parts.
        row_count: Total rows, or None when the table is absent.
        bytes: Total size on disk.
    """

    name: str
    layer: Layer
    path: Path
    exists: bool
    file_count: int
    row_count: int | None
    bytes: int


def layer_dir(layer: Layer, settings: Settings | None = None) -> Path:
    """Absolute directory for a medallion layer.

    Raises:
        ValueError: If the layer name is not one of the four.
    """
    s = settings or get_settings()
    mapping = {
        "raw": s.raw,
        "bronze": s.bronze,
        "silver": s.silver,
        "gold": s.gold,
        "models": s.models,
    }
    if layer not in mapping:
        msg = f"unknown layer {layer!r}; expected one of {sorted(mapping)}"
        raise ValueError(msg)
    return mapping[layer]


def table_path(layer: Layer, name: str, settings: Settings | None = None) -> Path:
    """Directory for one table within a layer."""
    return layer_dir(layer, settings) / name


def table_status(layer: Layer, name: str, settings: Settings | None = None) -> TableStatus:
    """Inspect a table without failing when it is absent.

    An absent table is a normal state in a project that builds up over
    fifteen phases. It is reported as ``exists=False`` with a null row count,
    never as zero rows, so the dashboard can say "not yet ingested" instead of
    drawing an empty chart that implies the answer is nothing.
    """
    path = table_path(layer, name, settings)
    if not path.exists():
        return TableStatus(name, layer, path, False, 0, None, 0)

    parts = sorted(path.rglob("*.parquet"))
    if not parts:
        return TableStatus(name, layer, path, False, 0, None, 0)

    total_bytes = sum(p.stat().st_size for p in parts)
    try:
        with connect(settings) as con:
            row_count = con.execute(
                "SELECT count(*) FROM read_parquet(?)", [f"{path}/**/*.parquet"]
            ).fetchone()
        rows = int(row_count[0]) if row_count else 0
    except duckdb.Error as exc:
        log.warning("table_status_query_failed", table=name, layer=layer, error=str(exc))
        rows = None

    return TableStatus(name, layer, path, True, len(parts), rows, total_bytes)


@contextmanager
def connect(settings: Settings | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """An in-process DuckDB connection scoped to a `with` block.

    In-memory by design. The Parquet files on disk are the database; a DuckDB
    file would be a second, divergent copy of the same data.
    """
    _ = settings
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("SET TimeZone='UTC'")
        yield con
    finally:
        con.close()


def read_table(
    layer: Layer,
    name: str,
    settings: Settings | None = None,
    columns: tuple[str, ...] | None = None,
    where: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Read a table into a DataFrame, or an empty frame when it is absent.

    Args:
        layer: Medallion layer.
        name: Table name.
        settings: Settings override.
        columns: Columns to project, all when None.
        where: SQL predicate, applied by DuckDB before materialising.
        limit: Row cap.

    Returns:
        The rows. An empty DataFrame when the table does not exist yet --
        callers must distinguish that from a real empty result using
        :func:`table_status`.
    """
    status = table_status(layer, name, settings)
    if not status.exists:
        log.info("table_absent", table=name, layer=layer, path=str(status.path))
        return pd.DataFrame()

    projection = ", ".join(columns) if columns else "*"
    sql = (
        f"SELECT {projection} FROM read_parquet('{status.path}/**/*.parquet', union_by_name = true)"
    )
    if where:
        sql += f" WHERE {where}"
    if limit is not None:
        sql += f" LIMIT {int(limit)}"

    with connect(settings) as con:
        return con.execute(sql).fetch_df()


def read_table_columns(layer: Layer, name: str, settings: Settings | None = None) -> list[str]:
    """Column names of a table, read from its Parquet footers without loading rows."""
    status = table_status(layer, name, settings)
    if not status.exists:
        return []
    with connect(settings) as con:
        rows = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{status.path}/**/*.parquet', "
            "union_by_name = true)"
        ).fetchall()
    return [str(r[0]) for r in rows]


def write_table(
    frame: pd.DataFrame,
    layer: Layer,
    name: str,
    partition_cols: tuple[str, ...] = (),
    settings: Settings | None = None,
) -> Path:
    """Write a DataFrame to a layer as Parquet.

    Raw is not writable through this function. Raw responses are written
    verbatim and gzipped by the ingest adapters (CLAUDE.md rule 6), and going
    through a DataFrame would mean they had been parsed.

    Args:
        frame: Rows to write.
        layer: Target layer. Must not be ``raw``.
        name: Table name.
        partition_cols: Hive partition columns.
        settings: Settings override.

    Replaces the table: any file already in its directory is removed first,
    so a table once written in per-season parts cannot be read back doubled.

    Returns:
        The table directory.

    Raises:
        ValueError: If the target layer is ``raw``.
    """
    if layer == "raw":
        msg = (
            "raw/ holds exact API responses and is never written through a "
            "DataFrame (CLAUDE.md rule 6); use the ingest adapter instead"
        )
        raise ValueError(msg)

    path = table_path(layer, name, settings)
    path.mkdir(parents=True, exist_ok=True)
    for stale in path.rglob("*.parquet"):
        stale.unlink()

    if partition_cols:
        frame.to_parquet(path, engine="pyarrow", partition_cols=list(partition_cols), index=False)
    else:
        frame.to_parquet(path / "part-0000.parquet", engine="pyarrow", index=False)

    log.info("table_written", table=name, layer=layer, rows=len(frame), path=str(path))
    return path


def write_table_part(
    frame: pd.DataFrame,
    layer: Layer,
    name: str,
    part: str,
    settings: Settings | None = None,
) -> Path:
    """Write one named file of a table, leaving its other files in place.

    How a table is built in pieces, one season at a time. Readers combine the
    files by column name, so a season whose column is entirely null still
    reads alongside one where it is typed.
    """
    if layer == "raw":
        msg = "raw/ holds exact API responses and is never written through a DataFrame"
        raise ValueError(msg)
    path = table_path(layer, name, settings)
    path.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path / f"part-{part}.parquet", engine="pyarrow", index=False)
    log.info("table_part_written", table=name, layer=layer, part=part, rows=len(frame))
    return path


def clear_table(layer: Layer, name: str, settings: Settings | None = None) -> None:
    """Remove every file of a derived table. Raw is never cleared."""
    if layer == "raw":
        msg = "raw/ is immutable"
        raise ValueError(msg)
    path = table_path(layer, name, settings)
    if path.exists():
        for item in path.rglob("*.parquet"):
            item.unlink()
