"""An append-only, hash-chained log of predictions made before the game.

WHAT THIS DEFENDS AGAINST, AND WHAT IT DOES NOT
------------------------------------------------
Every validation in this project so far is walk-forward, which controls what
the MODEL saw. None of them control what the DEVELOPER saw. I chose the
features, the rungs, the thresholds and the test designs with the season
already on disk, and Phase 20 is a worked example of the hazard: two
pre-specified concentration splits gave 13.2:1 and 1.2:1, and reporting the
first would have been a finding.

A sealed log removes that degree of freedom for anything written into it. A
prediction recorded before first pitch cannot have been shaped by the
outcome, because the outcome did not exist. That is the only validation in the
project that is structurally immune to hindsight.

**It is not proof against fraud.** This is a local file written by the same
person who reads it. The chain makes an edit detectable by anyone holding an
earlier copy of the head hash, and nothing more: someone willing to rewrite
the whole file can do so. It defends against self-deception, which is the
failure mode that actually threatens this project, and a third-party
timestamping authority is what the other one would need.

**It only works if everything is sealed.** Sealing five variants and scoring
the best is the same cherry-pick wearing a hash chain. Every record written is
scored, the scorer reports the count it found, and there is no facility for
excluding one.

THE CHAIN
---------
Each record carries the hash of the record before it, so altering record N
changes N's hash, which invalidates N+1's stored `previous_hash`, and so on to
the head. Verifying is a single pass. The genesis record chains from a fixed
sentinel rather than from nothing, so an empty log and a truncated one are
distinguishable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

GENESIS = "0" * 64
"""What the first record chains from.

A fixed sentinel rather than an empty string, so a log whose first record has
been deleted is detectable: the new first record would still claim a real
predecessor hash.
"""

LOG_NAME = "sealed_predictions.jsonl"
"""One JSON object per line, appended, never rewritten."""


@dataclass(frozen=True, slots=True)
class SealedRecord:
    """One prediction, sealed.

    Attributes:
        sequence: Position in the chain, from 1.
        sealed_at_utc: When this was written.
        game_pk: The game predicted.
        official_date: Local calendar date the game counts for.
        first_pitch_utc: Scheduled first pitch, from the schedule feed.
        matchup: ``AWY @ HOM``, for reading.
        park_id: Where it is played.
        prediction: What the system said. Free-form so the content can grow
            without breaking the chain, since the hash covers whatever is
            there.
        provenance: Which code and which models produced it.
        sealed_before_first_pitch: Whether the seal beat the game. False is
            recorded rather than refused, because a late seal that is HONESTLY
            MARKED is worth more than one quietly dropped -- and the scorer
            excludes it from the headline.
        previous_hash: Hash of the preceding record.
        record_hash: Hash of this record, covering everything above.
    """

    sequence: int
    sealed_at_utc: str
    game_pk: int
    official_date: str
    first_pitch_utc: str | None
    matchup: str
    park_id: str | None
    prediction: dict[str, Any]
    provenance: dict[str, Any]
    sealed_before_first_pitch: bool
    previous_hash: str
    record_hash: str = ""

    def payload(self) -> dict[str, Any]:
        """Everything the hash covers, which is everything but the hash."""
        body = asdict(self)
        body.pop("record_hash")
        return body

    def compute_hash(self) -> str:
        """SHA-256 over the canonical JSON of the payload.

        Sorted keys and no whitespace, so the same content always hashes the
        same way regardless of how the dict was built.
        """
        canonical = json.dumps(self.payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(slots=True)
class ChainStatus:
    """Result of verifying a log.

    Attributes:
        records: How many were read.
        intact: Whether every hash and link checks out.
        head: Hash of the last record, which is what to write down elsewhere.
        broken_at: Sequence of the first bad record, if any.
        reason: What was wrong there.
        late_seals: Records written after first pitch.
    """

    records: int
    intact: bool
    head: str
    broken_at: int | None = None
    reason: str = ""
    late_seals: int = 0
    duplicates: list[int] = field(default_factory=list)


def log_path(settings: Settings | None = None) -> Path:
    """Where the log lives.

    Under `data/` beside the rest of the lake, because it is data: it is
    written once, never modified, and it is the record the project is
    ultimately judged on.
    """
    resolved = settings or get_settings()
    return resolved.path(Path("data/sealed")) / LOG_NAME


def read_all(settings: Settings | None = None) -> list[SealedRecord]:
    """Every record, in order.

    A line that will not parse stops the read rather than being skipped. A
    skipped line is an undetected hole in an append-only log, which is the one
    thing this structure exists to prevent.

    Raises:
        ValueError: If a line is not a usable record.
    """
    path = log_path(settings)
    if not path.exists():
        return []

    out: list[SealedRecord] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            out.append(SealedRecord(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as exc:
            msg = f"sealed log line {number} is not a usable record: {exc}"
            raise ValueError(msg) from exc
    return out


def verify(settings: Settings | None = None) -> ChainStatus:
    """Check every hash and every link.

    Returns:
        What the chain looks like. An empty log is intact by definition and
        says so, rather than being reported as a problem.
    """
    records = read_all(settings)
    if not records:
        return ChainStatus(records=0, intact=True, head=GENESIS)

    previous = GENESIS
    seen: dict[int, int] = {}
    duplicates: list[int] = []
    for index, record in enumerate(records, start=1):
        if record.sequence != index:
            return ChainStatus(
                len(records),
                False,
                previous,
                record.sequence,
                f"expected sequence {index}, found {record.sequence}",
            )
        if record.previous_hash != previous:
            return ChainStatus(
                len(records),
                False,
                previous,
                record.sequence,
                "previous_hash does not match the record before it",
            )
        if record.compute_hash() != record.record_hash:
            return ChainStatus(
                len(records),
                False,
                previous,
                record.sequence,
                "record hash does not match its contents",
            )
        if record.game_pk in seen:
            duplicates.append(record.game_pk)
        seen[record.game_pk] = record.sequence
        previous = record.record_hash

    return ChainStatus(
        records=len(records),
        intact=True,
        head=previous,
        late_seals=sum(1 for r in records if not r.sealed_before_first_pitch),
        duplicates=sorted(set(duplicates)),
    )


def append(
    *,
    game_pk: int,
    official_date: str,
    first_pitch_utc: str | None,
    matchup: str,
    park_id: str | None,
    prediction: dict[str, Any],
    provenance: dict[str, Any],
    settings: Settings | None = None,
    now: datetime | None = None,
) -> SealedRecord:
    """Seal one prediction.

    The chain is verified before the write. Appending to a broken log would
    bury the break under new records and make the damage harder to find, so it
    is refused instead.

    Raises:
        ValueError: If the existing chain does not verify.
    """
    status = verify(settings)
    if not status.intact:
        msg = f"refusing to append to a broken chain: record {status.broken_at} {status.reason}"
        raise ValueError(msg)

    stamp = (now or datetime.now(UTC)).astimezone(UTC)
    before = True
    if first_pitch_utc:
        try:
            first = datetime.fromisoformat(str(first_pitch_utc).replace("Z", "+00:00"))
            before = stamp < first
        except ValueError:
            before = False

    record = SealedRecord(
        sequence=status.records + 1,
        sealed_at_utc=stamp.isoformat(),
        game_pk=game_pk,
        official_date=official_date,
        first_pitch_utc=first_pitch_utc,
        matchup=matchup,
        park_id=park_id,
        prediction=prediction,
        provenance=provenance,
        sealed_before_first_pitch=before,
        previous_hash=status.head,
    )
    record = SealedRecord(**{**record.payload(), "record_hash": record.compute_hash()})

    path = log_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")

    if not before:
        log.warning("sealed_after_first_pitch", game_pk=game_pk, sealed_at=stamp.isoformat())
    return record


def provenance_now() -> dict[str, Any]:
    """Which code and which models are about to make a prediction.

    A SHA that cannot be read is recorded as null and flagged, never filled
    with a placeholder -- rule 1 applies to provenance as much as to data.
    """
    from mlb_env_bot.models.train import git_sha, working_tree_dirty

    sha = git_sha()
    dirty = working_tree_dirty()
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "reproducible": bool(sha) and dirty is False,
    }
