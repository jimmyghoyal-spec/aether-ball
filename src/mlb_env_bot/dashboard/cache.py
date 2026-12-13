"""A cache keyed on the data, not on a clock.

Several dashboard endpoints recompute real work per request: the anomaly view
flags every game in the season and detects residuals across 1,358 of them, and
the backtest view rescores 1,358 predictions. None of that changes between
pipeline runs, and all of it changes the moment one lands.

So the key is the newest modification time under the data directory. A rebuild
invalidates everything automatically, and nothing invalidates while the data
sits still. A time-to-live would be wrong in both directions: stale right after
a rebuild, and needlessly cold during an afternoon of reading.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from mlb_env_bot.config import Settings
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

_CACHE: dict[str, tuple[float, Any]] = {}


def watched_directories(settings: "Settings") -> tuple[Path, ...]:
    """The directories whose contents decide whether a cached answer is true.

    Resolved from settings rather than assembled from the project root, so a
    relocated data directory is followed rather than silently unwatched. That
    exact bug shipped first: joining names onto the project root produced
    paths that did not exist, `data_version` returned 0.0 for everything, and
    the cache would never have invalidated.

    Raw and bronze are upstream of anything the dashboard reads, and a change
    there only matters once processed into silver or gold, which touches these
    anyway.
    """
    return (settings.silver, settings.gold, settings.models)


def data_version(directories: tuple[Path, ...]) -> float:
    """Newest modification time under the watched directories.

    Directory mtimes are included, so a file being added or removed counts
    even when no existing file changed.

    Returns:
        A timestamp, or 0.0 if nothing exists yet.
    """
    newest = 0.0
    for directory in directories:
        if not directory.exists():
            continue
        newest = max(newest, directory.stat().st_mtime)
        for path in directory.rglob("*"):
            try:
                newest = max(newest, path.stat().st_mtime)
            except OSError:
                return float("inf")
    return newest


def cached[T](key: str, settings: "Settings", build: Callable[[], T]) -> T:
    """Return a cached value, rebuilding it if the data has moved.

    Args:
        key: Cache slot.
        settings: Resolved settings, for the data directories to watch.
        build: Called to produce the value when the slot is cold or stale.

    Returns:
        The value.

    Raises:
        RuntimeError: If the watched directories all resolve to nothing, which
            would silently disable invalidation.
    """
    directories = watched_directories(settings)
    version = data_version(directories)
    if version == 0.0 and any(d.exists() for d in directories):
        msg = "watched data directories exist but report no modification time"
        raise RuntimeError(msg)
    hit = _CACHE.get(key)
    if hit is not None and hit[0] == version:
        return hit[1]  # type: ignore[no-any-return]

    value = build()
    _CACHE[key] = (version, value)
    log.info("dashboard_cache_filled", key=key, version=version)
    return value


def clear() -> None:
    """Drop everything. For tests, and for a manual refresh."""
    _CACHE.clear()
