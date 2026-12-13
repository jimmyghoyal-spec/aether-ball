"""Tests for the sealed prospective log.

The log exists to make one claim credible: this prediction was made before the
game. Everything here tests that claim's weak points -- that a later edit is
detectable, that a record cannot be revised, that a late seal is marked rather
than hidden, and that the scorer cannot drop a record it dislikes.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mlb_env_bot.sealed import log as log_module
from mlb_env_bot.sealed.log import GENESIS, append, read_all, verify


@pytest.fixture(autouse=True)
def _isolated_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test writes its own log, never the project's."""
    from mlb_env_bot.sealed import log as log_module

    monkeypatch.setattr(log_module, "log_path", lambda _settings=None: tmp_path / "sealed.jsonl")


def _seal(game_pk: int = 1, *, first_pitch: str | None = None, now: datetime | None = None):
    """One record with the shape the real thing writes."""
    return append(
        game_pk=game_pk,
        official_date="2026-09-17",
        first_pitch_utc=first_pitch or (datetime.now(UTC) + timedelta(hours=3)).isoformat(),
        matchup="CWS @ CLE",
        park_id="progressive_field",
        prediction={"home_win_probability": 0.53, "carry_flag": "carries"},
        provenance={"git_sha": "abc123", "git_dirty": False, "reproducible": True},
        now=now,
    )


def test_an_empty_log_is_intact() -> None:
    """Nothing sealed is a state, not a fault."""
    status = verify()

    assert status.intact
    assert status.records == 0
    assert status.head == GENESIS


def test_the_first_record_chains_from_the_sentinel() -> None:
    """Not from an empty string, so a deleted first record is detectable."""
    record = _seal()

    assert record.previous_hash == GENESIS
    assert record.sequence == 1
    assert verify().intact


def test_records_chain_to_one_another() -> None:
    """Each record carries the hash of the one before it."""
    first = _seal(1)
    second = _seal(2)

    assert second.previous_hash == first.record_hash
    assert verify().head == second.record_hash


def test_editing_a_record_breaks_the_chain() -> None:
    """The whole point: a changed prediction is detectable afterwards.

    This is what makes "sealed before the game" a claim rather than an
    assertion. Anyone holding an earlier head hash can prove the edit.
    """
    _seal(1)
    _seal(2)
    _seal(3)
    assert verify().intact

    path = log_module.log_path()
    lines = path.read_text().splitlines()
    tampered = json.loads(lines[1])
    tampered["prediction"]["home_win_probability"] = 0.99
    lines[1] = json.dumps(tampered, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")

    status = verify()
    assert not status.intact
    assert status.broken_at == 2
    assert "does not match its contents" in status.reason


def test_rehashing_an_edited_record_still_breaks_the_chain() -> None:
    """A tamperer who recomputes the hash is caught by the NEXT record.

    Fixing one record's own hash leaves record three still pointing at the
    old value, which is the property a chain buys over a per-record checksum.
    """
    _seal(1)
    _seal(2)
    _seal(3)

    path = log_module.log_path()
    lines = path.read_text().splitlines()
    tampered = json.loads(lines[1])
    tampered["prediction"]["home_win_probability"] = 0.99
    from mlb_env_bot.sealed.log import SealedRecord

    rebuilt = SealedRecord(**{**tampered, "record_hash": ""})
    tampered["record_hash"] = rebuilt.compute_hash()
    lines[1] = json.dumps(tampered, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")

    status = verify()
    assert not status.intact
    assert status.broken_at == 3
    assert "previous_hash" in status.reason


def test_deleting_a_record_breaks_the_chain() -> None:
    """Removing a prediction that went badly is detectable."""
    _seal(1)
    _seal(2)
    _seal(3)

    path = log_module.log_path()
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")

    assert not verify().intact


def test_appending_to_a_broken_chain_is_refused() -> None:
    """Burying a break under new records would hide it."""
    _seal(1)
    path = log_module.log_path()
    tampered = json.loads(path.read_text().splitlines()[0])
    tampered["prediction"]["home_win_probability"] = 0.01
    path.write_text(json.dumps(tampered, sort_keys=True) + "\n")

    with pytest.raises(ValueError, match="broken chain"):
        _seal(2)


def test_an_unparseable_line_raises_rather_than_being_skipped() -> None:
    """A skipped line is an undetected hole in an append-only log."""
    _seal(1)
    path = log_module.log_path()
    path.write_text(path.read_text() + "{not json\n")

    with pytest.raises(ValueError, match="not a usable record"):
        read_all()


def test_a_seal_before_first_pitch_is_marked_prospective() -> None:
    """The ordinary case."""
    record = _seal(first_pitch=(datetime.now(UTC) + timedelta(hours=2)).isoformat())

    assert record.sealed_before_first_pitch


def test_a_seal_after_first_pitch_is_recorded_and_marked() -> None:
    """Marked, not refused, and not silently dropped.

    A late seal that says so is worth more than one quietly discarded: the
    reader can see it happened and the scorer can exclude it. Refusing the
    write would leave no trace that a prediction was attempted at all.
    """
    record = _seal(first_pitch=(datetime.now(UTC) - timedelta(hours=1)).isoformat())

    assert not record.sealed_before_first_pitch
    assert verify().late_seals == 1
    assert verify().intact


def test_an_unparseable_first_pitch_counts_as_late() -> None:
    """Unknown timing cannot be assumed to be prospective."""
    record = _seal(first_pitch="not-a-timestamp")

    assert not record.sealed_before_first_pitch


def test_sealing_the_same_game_twice_is_visible() -> None:
    """A second prediction for one event is a revision, and must be seen."""
    _seal(1)
    _seal(1)

    status = verify()
    assert status.intact
    assert status.duplicates == [1]


def test_the_head_hash_changes_with_every_append() -> None:
    """What a reader writes down elsewhere to pin the log at a moment."""
    first = verify().head
    _seal(1)
    second = verify().head
    _seal(2)

    assert len({first, second, verify().head}) == 3
