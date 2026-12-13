"""Baseball Savant ingest and parsing (Phase 3).

The fixture is a real 2026 export trimmed to one game plus every plate
appearance anywhere in that day containing an awarded call, since those are
what the pitch-number realignment exists to handle. No network in this suite.
"""

import gzip
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from mlb_env_bot.config import Settings
from mlb_env_bot.ingest.savant import (
    CAP_WARNING_FRACTION,
    ROW_CAP,
    SavantIngest,
    count_data_rows,
)
from mlb_env_bot.parse.statcast import (
    align_pitch_numbers,
    parse_statcast_csv,
    statcast_rows,
)
from mlb_env_bot.parse.statcast_schema import (
    AUTOMATIC_DESCRIPTIONS,
    DEPRECATED_COLUMNS,
    STATCAST_SCHEMA,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def csv_bytes() -> bytes:
    """A real trimmed Statcast export."""
    return gzip.decompress((FIXTURES / "statcast_2026-08-12.csv.gz").read_bytes())


@pytest.fixture
def frame(csv_bytes: bytes) -> pd.DataFrame:
    """The parsed and aligned frame."""
    aligned, _ = statcast_rows(csv_bytes, day="2026-08-12")
    return aligned


def test_every_column_gets_its_declared_dtype(csv_bytes: bytes) -> None:
    """Nothing is inferred.

    Savant widens an integer column to float the moment one null appears, so
    the same column arrives as int64 on one day and float64 on the next.
    Pinning every column means two days concatenate without the dtype
    depending on which came first.
    """
    parsed, report = parse_statcast_csv(csv_bytes)
    assert not report.missing_columns
    for column, dtype in STATCAST_SCHEMA.items():
        assert str(parsed[column].dtype) == dtype, f"{column}: {parsed[column].dtype}"


def test_nullable_integers_survive_nulls(csv_bytes: bytes) -> None:
    """A column with nulls stays an integer type rather than widening."""
    parsed, _ = parse_statcast_csv(csv_bytes)
    assert parsed["zone"].isna().any()
    assert str(parsed["zone"].dtype) == "Int64"
    assert parsed["launch_speed_angle"].isna().any()
    assert str(parsed["launch_speed_angle"].dtype) == "Int64"


def test_deprecated_columns_are_dropped(csv_bytes: bytes) -> None:
    """Columns the export still emits but never populates.

    ``umpire`` and ``sv_id`` are the ones worth knowing about: one looks like
    it would save a join to the officials table, the other like a stable pitch
    identifier that would make the GUMBO join trivial. Neither carries a value.
    """
    parsed, _ = parse_statcast_csv(csv_bytes)
    for column in DEPRECATED_COLUMNS:
        assert column not in parsed.columns


def test_a_new_column_is_kept_and_reported() -> None:
    """A field Statcast adds is information, not noise."""
    header = ",".join([*STATCAST_SCHEMA, "brand_new_metric"])
    row = ",".join(["" for _ in STATCAST_SCHEMA] + ["1.5"])
    parsed, report = parse_statcast_csv(f"{header}\n{row}\n".encode())
    assert report.unexpected_columns == ("brand_new_metric",)
    assert "brand_new_metric" in parsed.columns


def test_a_missing_column_is_reported_not_fatal() -> None:
    """A response short a column still parses, with that column all-null."""
    columns = [c for c in STATCAST_SCHEMA if c != "bat_speed"]
    header = ",".join(columns)
    row = ",".join("" for _ in columns)
    parsed, report = parse_statcast_csv(f"{header}\n{row}\n".encode())
    assert "bat_speed" in report.missing_columns
    assert parsed["bat_speed"].isna().all()


def test_uncoercible_value_becomes_null_not_zero() -> None:
    """A value that will not fit its type is unknown, not zero.

    Zero is a legitimate exit velocity reading in a way that "unparseable" is
    not, so substituting it would make a parse failure indistinguishable from
    a measurement.
    """
    columns = list(STATCAST_SCHEMA)
    header = ",".join(columns)
    values = ["" for _ in columns]
    values[columns.index("launch_speed")] = "not-a-number"
    parsed, report = parse_statcast_csv(f"{header}\n{','.join(values)}\n".encode())
    assert pd.isna(parsed["launch_speed"].iloc[0])
    assert report.coercion_failures.get("launch_speed") == 1


def test_awarded_calls_are_flagged(frame: pd.DataFrame) -> None:
    """Savant emits rows for calls that were awarded, not thrown."""
    awarded = frame[frame["is_automatic"]]
    assert len(awarded) == 19
    assert set(awarded["description"]) <= AUTOMATIC_DESCRIPTIONS


def test_awarded_calls_carry_no_tracking(frame: pd.DataFrame) -> None:
    """Nothing was thrown, so there is nothing to have measured."""
    awarded = frame[frame["is_automatic"]]
    assert awarded["plate_x"].isna().all()
    assert awarded["plate_z"].isna().all()


def test_awarded_calls_get_no_tracked_number(frame: pd.DataFrame) -> None:
    """There is no GUMBO pitch for them to point at."""
    assert frame.loc[frame["is_automatic"], "tracked_pitch_number"].isna().all()
    assert frame.loc[~frame["is_automatic"], "tracked_pitch_number"].notna().all()


def test_at_bat_index_is_zero_based(frame: pd.DataFrame) -> None:
    """Savant numbers plate appearances from one, GUMBO from zero."""
    assert (frame["at_bat_index"] == frame["at_bat_number"] - 1).all()


def test_realignment_closes_the_gap_left_by_an_awarded_call() -> None:
    """The bug this whole function exists to prevent.

    Savant counts awarded calls in ``pitch_number`` and GUMBO omits them
    entirely, so from the first awarded call in a plate appearance the two
    numberings are out of step. Joining on Savant's number attaches the wrong
    pitch's expected stats to every pitch after it.
    """
    raw = pd.DataFrame(
        {
            "game_pk": [1, 1, 1, 1],
            "at_bat_number": [5, 5, 5, 5],
            "pitch_number": [1, 2, 3, 4],
            "description": ["ball", "automatic_strike", "foul", "called_strike"],
            "is_automatic": [False, True, False, False],
        }
    )
    aligned = align_pitch_numbers(raw)
    assert list(aligned["tracked_pitch_number"].fillna(-1)) == [1, -1, 2, 3]


def test_tracked_numbers_are_contiguous_per_plate_appearance(frame: pd.DataFrame) -> None:
    """Within a plate appearance the tracked numbers run 1..n with no holes."""
    thrown = frame[frame["tracked_pitch_number"].notna()]
    for _, group in thrown.groupby(["game_pk", "at_bat_number"]):
        numbers = sorted(int(v) for v in group["tracked_pitch_number"])
        assert numbers == list(range(1, len(numbers) + 1))


def test_realigned_keys_are_unique(frame: pd.DataFrame) -> None:
    """A duplicate would attach two sets of expected stats to one pitch."""
    thrown = frame[frame["tracked_pitch_number"].notna()]
    keys = ["game_pk", "at_bat_index", "tracked_pitch_number"]
    assert not thrown.duplicated(keys).any()


def test_empty_input_is_survivable() -> None:
    """An empty frame aligns to an empty frame."""
    aligned = align_pitch_numbers(pd.DataFrame())
    assert aligned.empty
    assert "tracked_pitch_number" in aligned.columns


def test_count_data_rows_excludes_the_header() -> None:
    """Counted by newline, since this runs on every response."""
    assert count_data_rows(b"a,b\n1,2\n3,4\n") == 2
    assert count_data_rows(b"a,b\n") == 0
    assert count_data_rows(b"") == 0


def _client(tmp_settings: Settings, handler) -> SavantIngest:
    """An ingest whose transport is a local handler, never the network."""
    http = httpx.Client(transport=httpx.MockTransport(handler))
    ingest = SavantIngest(tmp_settings, client=http)
    ingest.limiter.requests_per_second = 1000.0
    return ingest


def test_a_day_is_archived_then_reused(tmp_settings: Settings, csv_bytes: bytes) -> None:
    """A second read costs no request. Savant is rate limited to 1 req/s."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=csv_bytes)

    ingest = _client(tmp_settings, handler)
    first = ingest.fetch_day(date(2026, 8, 12))
    assert first.fetched
    assert first.rows == 323
    assert calls["n"] == 1

    second = ingest.fetch_day(date(2026, 8, 12))
    assert second.cached
    assert calls["n"] == 1
    ingest.close()


def test_a_response_near_the_row_cap_is_refused(tmp_settings: Settings) -> None:
    """A truncated response must never reach the immutable archive.

    Savant caps a query at 30,000 rows and says nothing when it truncates. The
    missing pitches would simply never appear, which is worse than an error,
    and archiving one would make the hole permanent.
    """
    rows = int(ROW_CAP * CAP_WARNING_FRACTION) + 10
    body = ("a,b\n" + "1,2\n" * rows).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    ingest = _client(tmp_settings, handler)
    result = ingest.fetch_day(date(2026, 8, 12))
    assert result.truncated
    assert result.bytes_stored == 0
    assert not ingest.archive.exists("statcast", "2026-08-12", "2026")
    ingest.close()


def test_a_normal_day_is_well_inside_the_cap(tmp_settings: Settings, csv_bytes: bytes) -> None:
    """A full slate is about 5,000 pitches against a 30,000 cap."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=csv_bytes)

    ingest = _client(tmp_settings, handler)
    result = ingest.fetch_day(date(2026, 8, 12))
    assert not result.truncated
    assert result.rows < ROW_CAP * CAP_WARNING_FRACTION
    ingest.close()


def test_backfill_reports_truncation(tmp_settings: Settings) -> None:
    """A truncated day is surfaced in the summary, not buried."""
    body = ("a,b\n" + "1,2\n" * (ROW_CAP + 1)).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    ingest = _client(tmp_settings, handler)
    summary = ingest.backfill([date(2026, 8, 12), date(2026, 8, 13)], season=2026)
    assert summary.truncated == 2
    assert summary.fetched == 0
    assert "TRUNCATED" in summary.describe()
    ingest.close()


def test_archive_round_trips(tmp_settings: Settings, csv_bytes: bytes) -> None:
    """What was archived reads back byte for byte, as CSV."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=csv_bytes)

    ingest = _client(tmp_settings, handler)
    ingest.fetch_day(date(2026, 8, 12))
    assert ingest.read_archived(date(2026, 8, 12)) == csv_bytes
    assert ingest.path_for(date(2026, 8, 12)).name == "2026-08-12.csv.gz"
    assert ingest.archived_days(2026) == ["2026-08-12"]
    assert [d for d, _ in ingest.iter_archived(2026)] == ["2026-08-12"]
    ingest.close()


def test_statcast_and_gumbo_speeds_are_comparable(frame: pd.DataFrame) -> None:
    """Both sources publish release speed, which is what makes the join checkable.

    They are separate pipelines over the same tracking data. On a correct join
    they agree to about a tenth of a mile per hour; a mis-join would show up as
    whole miles per hour, because the two rows would describe different
    pitches.
    """
    thrown = frame[frame["tracked_pitch_number"].notna()]
    assert thrown["release_speed"].notna().mean() > 0.99
    assert thrown["release_speed"].min() > 40
    assert thrown["release_speed"].max() < 110


def test_call_vocabularies_map_one_to_one() -> None:
    """Every GUMBO call code names exactly one Savant description.

    Derived from the 2026 season, where the two vocabularies agree on all
    660,373 joined pitches with no cross-contamination. That is what makes it
    a sharp join check: two adjacent fastballs can be a tenth of a mile per
    hour apart and slip under any speed tolerance, but one is a ball and the
    other a called strike.
    """
    from mlb_env_bot.parse.verify import CALL_CODE_TO_DESCRIPTION as MAPPING

    assert MAPPING["X"] == MAPPING["D"] == MAPPING["E"] == "hit_into_play"
    assert MAPPING["B"] != MAPPING["C"]
    assert MAPPING["*B"] == "blocked_ball"
    assert MAPPING["W"] == "swinging_strike_blocked"

    assert all(isinstance(v, str) and v for v in MAPPING.values())


def test_speed_tolerance_sits_above_observed_pipeline_noise() -> None:
    """The tolerance must not fail on rounding.

    The two sources agree to 0.1 mph on all but five of 660,007 pitches, and
    those five top out at 0.6 -- same call, same spin rate, same pitch type.
    """
    from mlb_env_bot.parse.verify import SPEED_TOLERANCE_MPH

    assert SPEED_TOLERANCE_MPH > 0.6
    assert SPEED_TOLERANCE_MPH < 2.0
