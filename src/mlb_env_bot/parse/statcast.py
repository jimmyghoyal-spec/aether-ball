"""Statcast CSV to typed rows, and the realignment that makes it join.

Two things happen here that nothing downstream can recover.

**The explicit schema.** Savant's dtypes shift between responses, not just
between seasons: an integer column widens to float the moment one null appears.
Every column is pinned (see statcast_schema.py) so a day with a null and a day
without produce the same types.

**The pitch-number realignment.** Savant emits a row for every call that was
*awarded* rather than thrown -- four per intentional walk, one per pitch-clock
violation -- and counts them in ``pitch_number``. GUMBO emits none of them.
From the first automatic call in a plate appearance the two numberings are out
of step, so a join on ``pitch_number`` attaches the wrong pitch's expected
stats to every pitch after it. On one sampled day that silently mis-joined
seven pitches; dropping the automatic rows and renumbering joins 4,468 of
4,468 with none wrong.
"""

import io
from dataclasses import dataclass, field

import pandas as pd

from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.parse.statcast_schema import (
    AUTOMATIC_DESCRIPTIONS,
    DEPRECATED_COLUMNS,
    STATCAST_SCHEMA,
)

log = get_logger(__name__)


@dataclass(slots=True)
class StatcastParseReport:
    """What a Statcast parse produced.

    Attributes:
        rows: Rows kept.
        automatic_rows: Awarded calls, flagged rather than dropped.
        missing_columns: Schema columns the response did not contain.
        unexpected_columns: Columns the response gained that the schema has no
            entry for. Kept, not dropped -- a new Statcast field is
            information.
        coercion_failures: ``(column, count)`` where a value would not fit its
            declared type.
    """

    rows: int = 0
    automatic_rows: int = 0
    missing_columns: tuple[str, ...] = ()
    unexpected_columns: tuple[str, ...] = ()
    coercion_failures: dict[str, int] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line human summary."""
        bits = [f"{self.rows:,} rows", f"{self.automatic_rows} awarded calls"]
        if self.missing_columns:
            bits.append(f"{len(self.missing_columns)} missing columns")
        if self.unexpected_columns:
            bits.append(f"{len(self.unexpected_columns)} new columns")
        if self.coercion_failures:
            bits.append(f"{sum(self.coercion_failures.values())} coercion failures")
        return ", ".join(bits)


def parse_statcast_csv(
    body: bytes, *, day: str | None = None
) -> tuple[pd.DataFrame, StatcastParseReport]:
    """Parse one archived Statcast CSV into a typed frame.

    Args:
        body: Raw CSV bytes as archived.
        day: Date string, used only in log lines.

    Returns:
        ``(frame, report)``. The frame carries every schema column with its
        declared dtype, plus ``is_automatic``.
    """
    report = StatcastParseReport()

    frame = pd.read_csv(io.BytesIO(body), dtype=str, keep_default_na=True, encoding="utf-8-sig")
    frame.columns = [_clean_column(c) for c in frame.columns]

    present = set(frame.columns)
    report.missing_columns = tuple(sorted(set(STATCAST_SCHEMA) - present))
    report.unexpected_columns = tuple(sorted(present - set(STATCAST_SCHEMA) - DEPRECATED_COLUMNS))

    if report.missing_columns:
        log.warning("statcast_missing_columns", day=day, columns=report.missing_columns)
    if report.unexpected_columns:
        log.warning(
            "statcast_new_columns",
            day=day,
            columns=report.unexpected_columns,
            detail="kept without a declared dtype; add them to statcast_schema.py",
        )

    frame = frame.drop(columns=[c for c in DEPRECATED_COLUMNS if c in present])

    typed: dict[str, pd.Series] = {}
    for column, dtype in STATCAST_SCHEMA.items():
        series = frame[column] if column in present else pd.Series([None] * len(frame))
        typed[column], failures = _coerce(series, dtype, column, day)
        if failures:
            report.coercion_failures[column] = failures

    for column in report.unexpected_columns:
        typed[column] = frame[column]

    out = pd.DataFrame(typed)
    out["is_automatic"] = (
        out["description"].astype("string").isin(AUTOMATIC_DESCRIPTIONS).fillna(False)
    )

    report.rows = len(out)
    report.automatic_rows = int(out["is_automatic"].sum())
    return out, report


def _clean_column(name: str) -> str:
    """Strip whitespace, quotes and any stray byte-order mark from a header."""
    return name.replace("\ufeff", "").strip().strip('"').strip()


def _coerce(series: pd.Series, dtype: str, column: str, day: str | None) -> tuple[pd.Series, int]:
    """Coerce one column to its declared dtype, counting values that will not fit.

    A value that cannot be coerced becomes null and is counted. It is never
    replaced with a zero or a sentinel: a null says "not known", and a zero
    would say "measured, and it was zero".
    """
    if dtype == "string":
        return series.astype("string"), 0

    numeric = pd.to_numeric(series, errors="coerce")
    failures = int((series.notna() & numeric.isna()).sum())
    if failures:
        log.warning("statcast_coercion_failed", day=day, column=column, count=failures)

    if dtype == "Int64":
        return numeric.round().astype("Int64"), failures
    return numeric.astype("Float64"), failures


def align_pitch_numbers(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the GUMBO-compatible pitch index to a Statcast frame.

    Adds two columns:

    ``at_bat_index``
        Savant numbers plate appearances from one and GUMBO from zero.

    ``tracked_pitch_number``
        Savant's ``pitch_number`` with awarded calls removed and the rest
        renumbered, which is what GUMBO's ``pitch_number`` counts. Null on an
        awarded call, because there is no GUMBO pitch to point at.

    Args:
        frame: A parsed Statcast frame carrying ``is_automatic``.

    Returns:
        The frame with the alignment columns added.
    """
    if frame.empty:
        return frame.assign(
            at_bat_index=pd.Series(dtype="Int64"), tracked_pitch_number=pd.Series(dtype="Int64")
        )

    out = frame.sort_values(["game_pk", "at_bat_number", "pitch_number"]).copy()
    out["at_bat_index"] = out["at_bat_number"] - 1

    thrown = ~out["is_automatic"].astype(bool)
    ordinal = thrown.groupby([out["game_pk"], out["at_bat_number"]]).cumsum()
    out["tracked_pitch_number"] = ordinal.where(thrown).astype("Int64")

    return out


def statcast_rows(
    body: bytes, *, day: str | None = None
) -> tuple[pd.DataFrame, StatcastParseReport]:
    """Parse and align in one step, for the bronze builder."""
    frame, report = parse_statcast_csv(body, day=day)
    return align_pitch_numbers(frame), report
