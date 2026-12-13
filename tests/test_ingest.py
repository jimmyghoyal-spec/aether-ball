"""Raw archive immutability (CLAUDE.md rule 6). No network."""

import gzip
import json
import time

import pytest

from mlb_env_bot.config import Settings
from mlb_env_bot.ingest import RateLimiter, RawArchive
from mlb_env_bot.ingest.base import SUPERSEDED


def test_body_is_stored_byte_for_byte(tmp_settings: Settings) -> None:
    """What comes back is exactly what went in, with no reformatting."""
    archive = RawArchive("mlb_stats_api", tmp_settings)
    body = b'{"gamePk":747000,"weather":{"wind":"8 mph, L To R"}}'

    record = archive.write("feed_live", "747000", body, partition="2026")
    assert record.path.exists()
    assert not record.already_present
    assert gzip.decompress(record.path.read_bytes()) == body
    assert archive.read("feed_live", "747000", "2026") == body


def test_identical_rewrite_is_a_noop(tmp_settings: Settings) -> None:
    """Re-archiving the same bytes is a cache hit, not an error."""
    archive = RawArchive("mlb_stats_api", tmp_settings)
    body = b'{"a":1}'
    archive.write("feed_live", "1", body)
    again = archive.write("feed_live", "1", body)
    assert again.already_present


def test_differing_rewrite_is_refused(tmp_settings: Settings) -> None:
    """Raw is immutable; a changed body will not silently overwrite."""
    archive = RawArchive("mlb_stats_api", tmp_settings)
    archive.write("feed_live", "1", b'{"a":1}')
    with pytest.raises(FileExistsError, match="immutable"):
        archive.write("feed_live", "1", b'{"a":2}')


def test_overwrite_is_possible_but_explicit(tmp_settings: Settings) -> None:
    """The escape hatch exists and requires saying so."""
    archive = RawArchive("mlb_stats_api", tmp_settings)
    archive.write("feed_live", "1", b'{"a":1}')
    record = archive.write("feed_live", "1", b'{"a":2}', overwrite=True)
    assert not record.already_present
    assert archive.read("feed_live", "1") == b'{"a":2}'


def test_an_overwrite_keeps_what_it_replaced(tmp_settings: Settings) -> None:
    """Refreshing a changing response moves the old body aside; raw is never deleted.

    The 2026 schedule fetched in September was replaced by December's refresh
    and survived only by accident, in a staging copy.
    """
    import gzip
    import hashlib

    archive = RawArchive("mlb_stats_api", tmp_settings)
    first = b'{"status":"Scheduled"}'
    archive.write("schedule", "season-2026-R", first, partition="2026")
    archive.write("schedule", "season-2026-R", b'{"status":"Final"}', "2026", overwrite=True)

    digest = hashlib.sha256(first).hexdigest()
    kept = archive.superseded_path_for("schedule", "season-2026-R", "2026", digest)
    assert gzip.decompress(kept.read_bytes()) == first
    assert archive.meta_path_for("schedule", "season-2026-R", "2026").exists()
    assert kept.with_suffix("").with_suffix(".meta.json").exists()
    dataset_root = archive.path_for("schedule", "season-2026-R", "2026").parent.parent
    assert not any(SUPERSEDED in str(p) for p in dataset_root.rglob("*.json.gz"))


def test_an_identical_refresh_moves_nothing(tmp_settings: Settings) -> None:
    """A refresh that returns the same bytes is a cache hit, not a new version."""
    archive = RawArchive("mlb_stats_api", tmp_settings)
    archive.write("schedule", "season-2015-R", b'{"a":1}', partition="2015")
    again = archive.write("schedule", "season-2015-R", b'{"a":1}', "2015", overwrite=True)

    assert again.already_present
    assert not (tmp_settings.raw / "mlb_stats_api" / SUPERSEDED).exists()


def test_sidecar_records_provenance(tmp_settings: Settings) -> None:
    """Fetch time and digest are readable without decompressing the body."""
    archive = RawArchive("open_meteo", tmp_settings)
    record = archive.write("archive", "2026-07-04", b'{"t":1}', partition="2026")
    assert record.path.name.endswith(".json.gz")

    meta = json.loads(archive.meta_path_for("archive", "2026-07-04", "2026").read_text())
    assert meta["source"] == "open_meteo"
    assert meta["sha256"] == record.sha256
    assert meta["fetched_at_utc"].endswith("+00:00")


def test_exists_enables_cache_skip(tmp_settings: Settings) -> None:
    """Completed games are immutable, so an archived response is never re-fetched."""
    archive = RawArchive("mlb_stats_api", tmp_settings)
    assert not archive.exists("feed_live", "1")
    archive.write("feed_live", "1", b"{}")
    assert archive.exists("feed_live", "1")


def test_rate_limiter_spaces_requests() -> None:
    """The limiter blocks rather than dropping requests."""
    limiter = RateLimiter(requests_per_second=20.0, name="test")
    start = time.monotonic()
    for _ in range(4):
        limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.13


def test_rate_limiter_rejects_nonpositive_rate() -> None:
    """A zero rate would divide by zero rather than mean 'unlimited'."""
    with pytest.raises(ValueError, match="must be positive"):
        RateLimiter(requests_per_second=0.0).acquire()


def test_archive_extension_reflects_the_content(tmp_settings: Settings) -> None:
    """A CSV source must not be archived under a .json name.

    Savant serves CSV. Naming its files .json.gz would make the archive lie
    about its own contents to anyone reading the directory, and the raw store
    is meant to be readable without the code that wrote it.
    """
    csv_archive = RawArchive("baseball_savant", tmp_settings, suffix=".csv")
    record = csv_archive.write("statcast", "2026-08-12", b"a,b\n1,2\n", partition="2026")
    assert record.path.name == "2026-08-12.csv.gz"
    assert csv_archive.meta_path_for("statcast", "2026-08-12", "2026").name == (
        "2026-08-12.meta.json"
    )
    assert csv_archive.read("statcast", "2026-08-12", "2026") == b"a,b\n1,2\n"
