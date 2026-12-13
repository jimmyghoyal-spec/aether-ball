"""Raw archive to bronze Parquet, 1:1 with raw (CLAUDE.md).

Reads only from ``data/raw/``. Issues no requests, so a parser fix is a
reprocess rather than a re-scrape, and reprocessing a full season costs
nothing but CPU.

Bronze holds what the feed said. It does not clean, join or interpret --
that is silver's job.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.ingest.mlb_client import MLBStatsClient
from mlb_env_bot.ingest.mlb_gumbo import GumboIngest
from mlb_env_bot.ingest.open_meteo import OpenMeteoIngest
from mlb_env_bot.ingest.savant import SavantIngest
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.parse import gumbo
from mlb_env_bot.parse.open_meteo import build_weather_bronze
from mlb_env_bot.parse.statcast import statcast_rows
from mlb_env_bot.reference.stadiums import load_stadiums
from mlb_env_bot.storage import table_path, write_table

log = get_logger(__name__)

Parser = Callable[[dict[str, Any]], Any]

BRONZE_TABLES: dict[str, Parser] = {
    "games": gumbo.parse_game,
    "officials": gumbo.parse_officials,
    "players": gumbo.parse_players,
    "lineups": gumbo.parse_lineups,
    "plays": gumbo.parse_plays,
    "pitches": gumbo.parse_pitches,
    "challenges": gumbo.parse_challenges,
    "runners": gumbo.parse_runners,
    "actions": gumbo.parse_actions,
}


@dataclass(slots=True)
class BronzeReport:
    """What a bronze build produced.

    Attributes:
        games: Feeds processed.
        days: Statcast days processed.
        parks: Parks whose weather was processed.
        rows: Row count per table.
        failures: ``(game_pk, error)`` for feeds that could not be parsed.
        written: Table name to path written.
    """

    games: int = 0
    days: int = 0
    parks: int = 0
    rows: dict[str, int] = field(default_factory=dict)
    failures: list[tuple[int, str]] = field(default_factory=list)
    written: dict[str, str] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line human summary."""
        parts = ", ".join(f"{k} {v:,}" for k, v in sorted(self.rows.items()))
        tail = f", {len(self.failures)} failed" if self.failures else ""
        if self.parks:
            unit = f"{self.parks} parks"
        elif self.days:
            unit = f"{self.days} days"
        else:
            unit = f"{self.games} games"
        return f"{unit} -> {parts}{tail}"


def rows_from_feed(payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Extract every bronze table from one feed.

    Returns:
        Table name to rows. A parser that raises takes down only its own
        table, so one malformed section does not lose the whole game.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    game_pk = payload.get("gamePk")

    for name, parser in BRONZE_TABLES.items():
        try:
            result = parser(payload)
        except (KeyError, TypeError, ValueError) as exc:
            log.error("bronze_parser_failed", table=name, game_pk=game_pk, error=str(exc))
            out[name] = []
            continue
        out[name] = [result] if isinstance(result, dict) else list(result)

    return out


BATCH_GAMES = 250
"""Feeds held in memory before a flush.

A full season is roughly 670,000 pitch rows plus a quarter of a million runner
movements. Accumulating all of it as Python dicts before building a DataFrame
runs to several gigabytes, so the build flushes in batches. Parquet tables here
are directories of part files, and the readers glob them, so an append is just
another file.
"""


def build_bronze(
    feeds: Iterator[tuple[int, dict[str, Any]]],
    settings: Settings | None = None,
    *,
    write: bool = True,
    batch_games: int = BATCH_GAMES,
    keep_frames: bool = True,
) -> tuple[BronzeReport, dict[str, pd.DataFrame]]:
    """Parse archived feeds into bronze tables.

    Args:
        feeds: ``(game_pk, payload)`` pairs, typically from
            ``GumboIngest.iter_archived``.
        settings: Settings override.
        write: Write Parquet. Off for a dry run.
        batch_games: Feeds to hold before flushing a part file.
        keep_frames: Return the concatenated frames. Set False for a full
            season, where the point of batching is not to hold it all at once.

    Returns:
        ``(report, frames)``. ``frames`` is empty when ``keep_frames`` is False.
    """
    report = BronzeReport()
    collected: dict[str, list[dict[str, Any]]] = {name: [] for name in BRONZE_TABLES}
    kept: dict[str, list[pd.DataFrame]] = {name: [] for name in BRONZE_TABLES}
    part = _next_part_index(settings) if write else 0
    pending = 0

    def flush() -> None:
        nonlocal pending, part
        if not pending:
            return
        for name, rows in collected.items():
            if not rows:
                continue
            frame = pd.DataFrame(rows)
            report.rows[name] = report.rows.get(name, 0) + len(frame)
            if write:
                path = _write_part(frame, name, part, settings)
                report.written[name] = str(path)
            if keep_frames:
                kept[name].append(frame)
            rows.clear()
        part += 1
        pending = 0

    for game_pk, payload in feeds:
        try:
            extracted = rows_from_feed(payload)
        except Exception as exc:
            log.error("bronze_feed_failed", game_pk=game_pk, error=str(exc))
            report.failures.append((game_pk, str(exc)))
            continue
        for name, rows in extracted.items():
            collected[name].extend(rows)
        report.games += 1
        pending += 1
        if pending >= batch_games:
            flush()

    flush()

    frames: dict[str, pd.DataFrame] = {}
    if keep_frames:
        for name, parts in kept.items():
            frames[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            report.rows.setdefault(name, 0)
    else:
        for name in BRONZE_TABLES:
            report.rows.setdefault(name, 0)

    log.info("bronze_built", feeds_parsed=report.games, **report.rows)
    return report, frames


def _next_part_index(settings: Settings | None) -> int:
    """Start numbering after any part files already on disk.

    A rebuild writes fresh part numbers rather than overwriting, so a partial
    run never leaves a table half old and half new. ``envbot parse bronze``
    clears the layer first.
    """
    highest = -1
    for name in BRONZE_TABLES:
        path = table_path("bronze", name, settings)
        if not path.exists():
            continue
        for existing in path.glob("part-*.parquet"):
            try:
                highest = max(highest, int(existing.stem.split("-")[1]))
            except (IndexError, ValueError):
                continue
    return highest + 1


def _write_part(frame: pd.DataFrame, name: str, part: int, settings: Settings | None) -> Any:
    """Write one batch as its own Parquet part file."""
    path = table_path("bronze", name, settings)
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"part-{part:04d}.parquet"
    frame.to_parquet(target, engine="pyarrow", index=False)
    return target


def build_statcast_bronze(
    season: int | None = None,
    settings: Settings | None = None,
    *,
    write: bool = True,
    limit: int | None = None,
) -> tuple[BronzeReport, pd.DataFrame]:
    """Parse the archived Statcast days into a bronze table.

    Reads only from ``data/raw/baseball_savant/`` and issues no requests, so a
    schema change is a reprocess. Written one part file per day, which keeps
    memory flat across a season of roughly 700,000 pitch rows.

    Args:
        season: Restrict to one season, or None for everything archived.
        settings: Settings override.
        write: Write Parquet.
        limit: Stop after this many days.

    Returns:
        ``(report, frame)``. The frame is empty when ``write`` is on, since a
        season is written per-day rather than held.
    """
    resolved = settings or get_settings()
    report = BronzeReport()

    if write:
        path = table_path("bronze", "statcast", resolved)
        if path.exists():
            for existing in path.glob("*.parquet"):
                existing.unlink()

    ingest = SavantIngest(resolved)
    kept: list[pd.DataFrame] = []
    total = 0

    for index, (day, body) in enumerate(ingest.iter_archived(season)):
        if limit is not None and index >= limit:
            break
        try:
            frame, day_report = statcast_rows(body, day=day)
        except (ValueError, KeyError) as exc:
            log.error("statcast_parse_failed", day=day, error=str(exc))
            report.failures.append((index, f"{day}: {exc}"))
            continue

        report.games += 1
        total += len(frame)
        if write and not frame.empty:
            _write_named_part(frame, "statcast", day, resolved)
        elif not frame.empty:
            kept.append(frame)

        if day_report.unexpected_columns:
            report.failures.append((index, f"{day}: new columns {day_report.unexpected_columns}"))

    report.rows["statcast"] = total
    report.days = report.games
    log.info("statcast_bronze_built", days=report.games, rows=total)
    combined = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()
    return report, combined


def _write_named_part(frame: pd.DataFrame, name: str, part: str, settings: Settings | None) -> Any:
    """Write one day as its own Parquet part, named for the day."""
    path = table_path("bronze", name, settings)
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"part-{part}.parquet"
    frame.to_parquet(target, engine="pyarrow", index=False)
    return target


def build_weather_bronze_from_archive(
    season: int | None = None,
    settings: Settings | None = None,
    *,
    write: bool = True,
) -> tuple[BronzeReport, pd.DataFrame]:
    """Parse the archived Open-Meteo responses into a bronze table.

    Both endpoints are read. Observations and forecasts land in the same
    table, separated by ``is_forecast``, so nothing downstream can reach for
    one while meaning the other.

    Args:
        season: Restrict to one season, or None for everything archived.
        settings: Settings override.
        write: Write Parquet.

    Returns:
        ``(report, frame)``.
    """
    resolved = settings or get_settings()
    report = BronzeReport()

    ingest = OpenMeteoIngest(resolved)
    responses: list[tuple[str, dict[str, Any], bool]] = []
    for kind, is_forecast in (("archive", False), ("forecast", True)):
        for park_id, payload in ingest.iter_archived(season, kind):  # type: ignore[arg-type]
            responses.append((park_id, payload, is_forecast))
    ingest.close()

    elevations = {
        stadium.park_id: stadium.elevation_m
        for stadium in load_stadiums(settings=resolved)
        if stadium.elevation_m is not None
    }

    frame, weather_report = build_weather_bronze(responses, elevations)
    report.rows["weather"] = len(frame)
    report.parks = weather_report.parks
    for park_id, sourced, reported in weather_report.elevation_gaps:
        report.failures.append(
            (0, f"{park_id}: stadium table {sourced:.0f} m vs Open-Meteo {reported:.0f} m")
        )

    if write and not frame.empty:
        path = write_table(frame, "bronze", "weather", settings=resolved)
        report.written["weather"] = str(path)

    log.info("weather_bronze_built", parks=weather_report.parks, rows=len(frame))
    return report, frame


def build_bronze_from_archive(
    season: int | None = None,
    settings: Settings | None = None,
    *,
    write: bool = True,
    limit: int | None = None,
    keep_frames: bool = True,
    clean: bool = True,
) -> tuple[BronzeReport, dict[str, pd.DataFrame]]:
    """Reprocess every archived feed into bronze.

    Args:
        season: Restrict to one season, or None for everything archived.
        settings: Settings override.
        write: Write Parquet.
        limit: Stop after this many feeds.
        keep_frames: Return concatenated frames. False keeps memory flat.
        clean: Remove existing bronze part files first, so a rebuild replaces
            the layer rather than appending a second copy alongside it.

    Returns:
        ``(report, frames)``.
    """
    resolved = settings or get_settings()

    if write and clean:
        _clear_bronze(resolved)
    client = MLBStatsClient(resolved)
    ingest = GumboIngest(client)

    def limited() -> Iterator[tuple[int, dict[str, Any]]]:
        for index, item in enumerate(ingest.iter_archived(season)):
            if limit is not None and index >= limit:
                return
            yield item

    try:
        return build_bronze(limited(), resolved, write=write, keep_frames=keep_frames)
    finally:
        client.close()


def _clear_bronze(settings: Settings) -> None:
    """Delete existing bronze part files before a rebuild.

    Bronze is fully derived from the immutable raw archive, so removing it is
    always safe: it can be rebuilt without a single request. Nothing here
    touches data/raw/.
    """
    for name in BRONZE_TABLES:
        path = table_path("bronze", name, settings)
        if not path.exists():
            continue
        for existing in path.glob("*.parquet"):
            existing.unlink()
        log.info("bronze_cleared", table=name)
