"""GUMBO game-feed ingest.

``/api/v1.1/game/{pk}/feed/live`` is the whole game: line-up, every plate
appearance, every pitch with its tracking data, officials, weather, and from
2026 the ABS challenges.

Completed games are immutable, so an archived final is never refetched
(CLAUDE.md). A game that is not final is refetched every run, because its feed
will keep changing until it is.

Feeds are large -- roughly 800 KB each uncompressed, about 127 KB gzipped, so
a full season is around 285 MB on disk and roughly twenty minutes of wall
clock at the 2 req/s ceiling.
"""

import gzip
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from mlb_env_bot.ingest.mlb_client import MLBStatsClient
from mlb_env_bot.ingest.mlb_schedule import ScheduledGame
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

DATASET = "feed_live"


@dataclass(frozen=True, slots=True)
class FeedResult:
    """Outcome of fetching one game feed.

    Attributes:
        game_pk: The game.
        cached: True when an archived copy was reused.
        fetched: True when a request was issued.
        skipped_not_final: True when the game was skipped because it is not
            final and ``finals_only`` was set.
        missing: True when the API returned 404.
        bytes_stored: Compressed size, zero when nothing was written.
    """

    game_pk: int
    cached: bool
    fetched: bool
    skipped_not_final: bool
    missing: bool
    bytes_stored: int


@dataclass(frozen=True, slots=True)
class BackfillSummary:
    """Totals for a backfill run."""

    requested: int
    fetched: int
    cached: int
    skipped: int
    missing: int
    bytes_stored: int

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"{self.requested} games: {self.fetched} fetched, {self.cached} cached, "
            f"{self.skipped} skipped, {self.missing} missing, "
            f"{self.bytes_stored / 1e6:.1f} MB stored"
        )


class GumboIngest:
    """Fetch and archive game feeds."""

    def __init__(self, client: MLBStatsClient) -> None:
        """Wrap a shared client."""
        self.client = client

    @staticmethod
    def _partition(game: ScheduledGame) -> str:
        """Archive partition: season, then the local calendar date."""
        return f"{game.season}/{game.official_date}"

    def path_for(self, game: ScheduledGame) -> Any:
        """Where this game's feed is archived."""
        return self.client.archive.path_for(DATASET, str(game.game_pk), self._partition(game))

    def fetch_game(
        self,
        game: ScheduledGame,
        *,
        finals_only: bool = True,
        refresh: bool = False,
    ) -> FeedResult:
        """Fetch one game feed.

        Args:
            game: Schedule index row.
            finals_only: Skip games that are not final. On by default, because
                a non-final feed is a moving target and archiving one would put
                a partial game into the immutable store.
            refresh: Refetch even if archived. Only meaningful for a game whose
                previously archived state was not final.

        Returns:
            What happened.
        """
        partition = self._partition(game)
        key = str(game.game_pk)

        if finals_only and not game.is_final:
            return FeedResult(game.game_pk, False, False, True, False, 0)

        if not refresh and self.client.archive.exists(DATASET, key, partition):
            return FeedResult(game.game_pk, True, False, False, False, 0)

        try:
            body = self.client.get(f"/api/v1.1/game/{game.game_pk}/feed/live")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                log.warning("feed_missing", game_pk=game.game_pk)
                return FeedResult(game.game_pk, False, False, False, True, 0)
            raise

        record = self.client.archive.write(DATASET, key, body, partition, overwrite=refresh)
        return FeedResult(
            game.game_pk, record.already_present, True, False, False, record.bytes_written
        )

    def backfill(
        self,
        games: Iterable[ScheduledGame],
        *,
        finals_only: bool = True,
        refresh: bool = False,
        limit: int | None = None,
        on_progress: Any = None,
    ) -> BackfillSummary:
        """Fetch a batch of game feeds.

        Args:
            games: Schedule rows to fetch.
            finals_only: Skip games that are not final.
            refresh: Refetch archived feeds.
            limit: Stop after this many games. Useful for a trial run before
                committing to a full season.
            on_progress: Optional callable taking each :class:`FeedResult`.

        Returns:
            Run totals.
        """
        requested = fetched = cached = skipped = missing = stored = 0

        for index, game in enumerate(games):
            if limit is not None and index >= limit:
                break
            requested += 1
            result = self.fetch_game(game, finals_only=finals_only, refresh=refresh)
            fetched += int(result.fetched)
            cached += int(result.cached)
            skipped += int(result.skipped_not_final)
            missing += int(result.missing)
            stored += result.bytes_stored
            if on_progress is not None:
                on_progress(result)

        summary = BackfillSummary(requested, fetched, cached, skipped, missing, stored)
        log.info("backfill_complete", **asdict(summary))
        return summary

    def read_archived(self, game: ScheduledGame) -> dict[str, Any]:
        """Read one archived feed back as parsed JSON.

        Raises:
            FileNotFoundError: If the game was never archived.
        """
        raw = self.client.archive.read(DATASET, str(game.game_pk), self._partition(game))
        return json.loads(raw)  # type: ignore[no-any-return]

    def iter_archived(self, season: int | None = None) -> Iterator[tuple[int, dict[str, Any]]]:
        """Walk every archived feed on disk, yielding ``(game_pk, payload)``.

        Reads straight from the archive rather than from a schedule index, so
        reprocessing works even if the index is rebuilt.
        """
        root = self.client.settings.raw / "mlb_stats_api" / DATASET
        if season is not None:
            root = root / str(season)
        if not root.exists():
            return

        for path in sorted(root.rglob("*.json.gz")):
            try:
                payload = json.loads(gzip.decompress(path.read_bytes()))
            except (OSError, ValueError) as exc:
                log.error("archived_feed_unreadable", path=str(path), error=str(exc))
                continue
            yield int(payload.get("gamePk", path.stem.split(".")[0])), payload
