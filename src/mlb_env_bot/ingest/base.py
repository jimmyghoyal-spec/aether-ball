"""Shared ingest machinery: rate limiting and the immutable raw archive.

Every adapter writes through :class:`RawArchive`. Nothing else may write to
``data/raw/`` (CLAUDE.md rule 6): responses land byte-for-byte, gzipped, and
are never modified or deleted. Parsing to bronze is a separate, re-runnable
step, so a parser bug found in month four is fixed by reprocessing rather than
by re-scraping a season.
"""

import gzip
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class RateLimiter:
    """A blocking token-bucket limiter, one per source.

    Rate limits in CLAUDE.md are hard ceilings on undocumented public APIs
    with no contract behind them. This limiter sleeps rather than dropping
    requests, because a dropped request would leave a silent hole in a
    backfill.

    Attributes:
        requests_per_second: Sustained ceiling.
        name: Source name, for logging.
    """

    requests_per_second: float
    name: str = "source"
    _lock: Lock = field(default_factory=Lock, repr=False)
    _next_allowed: float = field(default=0.0, repr=False)

    def acquire(self, cost: float = 1.0) -> None:
        """Block until the next request is permitted.

        Args:
            cost: How many units this request spends. A source that weighs
                its requests by size is paced by the weight, not the count.
        """
        if self.requests_per_second <= 0.0:
            msg = f"requests_per_second must be positive, got {self.requests_per_second}"
            raise ValueError(msg)

        interval = cost / self.requests_per_second
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0.0:
                time.sleep(wait)
                now = time.monotonic()
            self._next_allowed = now + interval


@dataclass(frozen=True, slots=True)
class RawRecord:
    """A stored raw response.

    Attributes:
        path: Where the gzipped body landed.
        sha256: Digest of the uncompressed body, for reprocessing checks.
        bytes_written: Compressed size on disk.
        already_present: True when an identical response was already archived.
    """

    path: Path
    sha256: str
    bytes_written: int
    already_present: bool


SUPERSEDED = "_superseded"
"""Folder, beside the datasets, holding responses a refresh replaced."""


class RawArchive:
    """Append-only writer for ``data/raw/``.

    Layout is ``data/raw/<source>/<dataset>/<partition>/<key>.json.gz``, so a
    reprocessing job can glob one source, one dataset, or one day without
    reading the rest.
    """

    def __init__(
        self,
        source: str,
        settings: Settings | None = None,
        suffix: str = ".json",
    ) -> None:
        """Create an archive rooted at one source's directory.

        Args:
            source: Source name, e.g. ``mlb_stats_api``.
            settings: Settings override.
            suffix: Content extension before ``.gz``. Savant serves CSV, so
                naming its files ``.json.gz`` would make the archive lie about
                what is inside it to anyone reading the directory.
        """
        self.source = source
        self._settings = settings or get_settings()
        self.suffix = suffix

    def path_for(self, dataset: str, key: str, partition: str = "") -> Path:
        """Where a given response will be stored."""
        base = self._settings.raw / self.source / dataset
        if partition:
            base = base / partition
        return base / f"{key}{self.suffix}.gz"

    def meta_path_for(self, dataset: str, key: str, partition: str = "") -> Path:
        """Where a response's provenance sidecar is stored."""
        return self._meta_path(self.path_for(dataset, key, partition))

    @staticmethod
    def _meta_path(body_path: Path) -> Path:
        """Sidecar path for an archived body. One definition, used by both sides."""
        return body_path.with_suffix("").with_suffix(".meta.json")

    def exists(self, dataset: str, key: str, partition: str = "") -> bool:
        """Whether this response has already been archived.

        Completed games are immutable, so an existing file is a cache hit and
        the request must be skipped entirely rather than re-issued.
        """
        return self.path_for(dataset, key, partition).exists()

    def write(
        self,
        dataset: str,
        key: str,
        body: bytes,
        partition: str = "",
        *,
        overwrite: bool = False,
    ) -> RawRecord:
        """Archive one response body verbatim.

        Args:
            dataset: Dataset name within the source.
            key: Stable key, typically a game pk or a date.
            body: The exact response bytes. Not parsed, not reformatted.
            partition: Optional partition directory, typically a season or date.
            overwrite: Permit replacing an existing file. Default False, which
                is what makes the archive append-only in practice.

        Returns:
            The record written, or the existing one when already present.

        The body is written beside its final name and renamed into place, so
        a run killed mid-write leaves no truncated file for the next run to
        mistake for an archived response.

        Raises:
            FileExistsError: If the file exists and ``overwrite`` is False and
                the stored body differs. An identical body is a no-op.
        """
        path = self.path_for(dataset, key, partition)
        digest = hashlib.sha256(body).hexdigest()

        if path.exists():
            existing = hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()
            if existing == digest:
                return RawRecord(path, digest, path.stat().st_size, already_present=True)
            if not overwrite:
                msg = (
                    f"{path} already exists with different content. raw/ is immutable "
                    "(CLAUDE.md rule 6); pass overwrite=True only if you are certain "
                    "the source corrected a previously bad response."
                )
                raise FileExistsError(msg)
            self._supersede(path, dataset, key, partition, existing)

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = gzip.compress(body, mtime=0)
        staging = path.with_name(f".{path.name}.partial")
        staging.write_bytes(payload)
        staging.replace(path)

        self._write_sidecar(path, dataset, key, partition, digest, len(body))

        log.info(
            "raw_archived",
            source=self.source,
            dataset=dataset,
            key=key,
            bytes=len(payload),
            sha256=digest[:12],
        )
        return RawRecord(path, digest, len(payload), already_present=False)

    def superseded_path_for(self, dataset: str, key: str, partition: str, digest: str) -> Path:
        """Where a replaced response is kept.

        Outside every dataset folder, because readers glob a dataset folder and
        a second copy of a schedule or a feed inside one would be read as more
        data. The digest in the name keeps successive versions apart.
        """
        base = self._settings.raw / self.source / SUPERSEDED / dataset
        if partition:
            base = base / partition
        return base / f"{key}.{digest[:12]}{self.suffix}.gz"

    def _supersede(self, path: Path, dataset: str, key: str, partition: str, digest: str) -> None:
        """Move a body about to be replaced, and its sidecar, aside rather than delete them.

        A refresh is legitimate for something still changing, such as a season's
        schedule while it is being played. Deleting what it replaces is not: raw
        is never deleted, and the earlier response is the record of what was
        known when it was fetched.
        """
        target = self.superseded_path_for(dataset, key, partition, digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        path.replace(target)
        sidecar = self._meta_path(path)
        if sidecar.exists():
            sidecar.replace(self._meta_path(target))
        log.info("raw_superseded", source=self.source, dataset=dataset, key=key, kept=str(target))

    def _write_sidecar(
        self,
        path: Path,
        dataset: str,
        key: str,
        partition: str,
        digest: str,
        raw_bytes: int,
    ) -> None:
        """Record provenance beside the body.

        The sidecar answers "when did we fetch this, and is it still the same
        bytes" without decompressing the archive.
        """
        meta = {
            "source": self.source,
            "dataset": dataset,
            "key": key,
            "partition": partition,
            "fetched_at_utc": datetime.now(UTC).isoformat(),
            "sha256": digest,
            "uncompressed_bytes": raw_bytes,
        }
        self._meta_path(path).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def read(self, dataset: str, key: str, partition: str = "") -> bytes:
        """Read an archived body back, uncompressed.

        Raises:
            FileNotFoundError: If the response was never archived.
        """
        path = self.path_for(dataset, key, partition)
        if not path.exists():
            msg = f"no archived response at {path}"
            raise FileNotFoundError(msg)
        return gzip.decompress(path.read_bytes())
