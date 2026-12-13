"""Schedule ingest: which games were played, and when.

The schedule is the index the game-feed ingest walks. It is deliberately a
separate archive entry per date, so a backfill can be resumed and a single
day can be refetched without touching the rest.

A schedule for a past date is not quite immutable -- a suspended game gets
resumed, a postponement gets a make-up date -- so unlike a completed game
feed, a schedule day is refetchable and the archive keeps the latest fetch.
"""

import json
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from mlb_env_bot.ingest.mlb_client import MLBStatsClient
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

SCHEDULE_PATH = "/api/v1/schedule"
DATASET = "schedule"

FINAL_STATES: frozenset[str] = frozenset({"Final", "Game Over", "Completed Early"})
"""States in which a game's feed is immutable and safe to cache forever."""


@dataclass(frozen=True, slots=True)
class ScheduledGame:
    """One row of the schedule index.

    Attributes:
        game_pk: MLB game identifier.
        official_date: Local calendar date the game counts for.
        game_date_utc: Scheduled first pitch, ISO 8601 UTC.
        game_type: ``R`` regular season, ``P`` postseason, ``S`` spring, and so on.
        season: Season year.
        status: Detailed state string.
        is_final: Whether the feed is safe to cache forever.
        venue_id: MLB venue id.
        home_team_id: Home club id.
        away_team_id: Away club id.
        day_night: ``day`` or ``night`` as scheduled.
        double_header: ``N``, ``Y`` or ``S``.
        game_number: 1, or 2 for the second of a doubleheader.
        series_game_number: Position within the series.
    """

    game_pk: int
    official_date: str
    game_date_utc: str | None
    game_type: str
    season: int
    status: str
    is_final: bool
    venue_id: int | None
    home_team_id: int | None
    away_team_id: int | None
    day_night: str | None
    double_header: str | None
    game_number: int | None
    series_game_number: int | None


def daterange(start: date, end: date) -> list[date]:
    """Every date from start to end inclusive.

    Raises:
        ValueError: If end precedes start.
    """
    if end < start:
        msg = f"end {end} precedes start {start}"
        raise ValueError(msg)
    return [start + timedelta(days=n) for n in range((end - start).days + 1)]


class ScheduleIngest:
    """Fetch and archive schedule days."""

    def __init__(self, client: MLBStatsClient) -> None:
        """Wrap a shared client."""
        self.client = client

    def fetch_day(self, day: date, *, refresh: bool = False) -> bytes:
        """Fetch one schedule day, archiving the response.

        Args:
            day: Calendar date.
            refresh: Refetch even if already archived. A schedule day is not
                immutable -- suspended games resume and postponements move --
                so refreshing is legitimate here in a way it is not for a
                completed game feed.

        Returns:
            The raw response body.
        """
        key = day.isoformat()
        partition = str(day.year)

        if not refresh and self.client.archive.exists(DATASET, key, partition):
            return self.client.archive.read(DATASET, key, partition)

        body = self.client.get(
            SCHEDULE_PATH, {"sportId": "1", "date": key, "hydrate": "venue,team"}
        )
        self.client.archive.write(DATASET, key, body, partition, overwrite=refresh)
        return body

    def fetch_season(
        self,
        season: int,
        *,
        game_type: str = "R",
        refresh: bool = False,
    ) -> list[ScheduledGame]:
        """Fetch a whole season's index in a single request.

        The date-range form of the schedule endpoint returns the full season
        in one response of a few megabytes. Walking it day by day would be 184
        requests for the same data, so a backfill uses this and the daily form
        is kept for keeping an in-progress season current.

        Args:
            season: Season year.
            game_type: ``R`` regular season, ``P`` postseason, ``S`` spring.
            refresh: Refetch even if archived. A past season is stable; an
                in-progress one is not, so refreshing it is normal.

        Returns:
            The parsed index.
        """
        key = f"season-{season}-{game_type}"
        partition = str(season)

        if not refresh and self.client.archive.exists(DATASET, key, partition):
            body = self.client.archive.read(DATASET, key, partition)
        else:
            body = self.client.get(
                SCHEDULE_PATH,
                {
                    "sportId": "1",
                    "startDate": f"{season}-01-01",
                    "endDate": f"{season}-12-31",
                    "gameType": game_type,
                    "hydrate": "venue,team",
                },
            )
            self.client.archive.write(DATASET, key, body, partition, overwrite=refresh)

        games = parse_schedule(json.loads(body))
        log.info("season_schedule", season=season, game_type=game_type, games=len(games))
        return games

    def venue_ids_used(self, games: list[ScheduledGame]) -> dict[int, int]:
        """Venue id to game count, for every venue that actually hosted.

        A season is not played at thirty parks. Neutral-site and special-event
        games -- Mexico City, the Field of Dreams, the Little League Classic --
        add venues that no club calls home, and they are real games whose
        conditions matter as much as any other.
        """
        counts: dict[int, int] = {}
        for game in games:
            if game.venue_id is None:
                continue
            counts[game.venue_id] = counts.get(game.venue_id, 0) + 1
        return counts

    def fetch_range(self, start: date, end: date, *, refresh: bool = False) -> list[ScheduledGame]:
        """Fetch every day in a range and return the parsed index."""
        games: list[ScheduledGame] = []
        for day in daterange(start, end):
            body = self.fetch_day(day, refresh=refresh)
            games.extend(parse_schedule(json.loads(body)))
        log.info("schedule_fetched", start=str(start), end=str(end), games=len(games))
        return games

    def read_archived(self, day: date) -> list[ScheduledGame]:
        """Read one archived schedule day.

        Raises:
            FileNotFoundError: If the day was never fetched.
        """
        body = self.client.archive.read(DATASET, day.isoformat(), str(day.year))
        return parse_schedule(json.loads(body))


def parse_schedule(payload: dict[str, Any]) -> list[ScheduledGame]:
    """Turn a schedule response into index rows.

    Args:
        payload: Parsed schedule JSON.

    Returns:
        One row per game, in the order the API returned them.
    """
    out: list[ScheduledGame] = []
    for block in payload.get("dates", []) or []:
        for game in block.get("games", []) or []:
            status = (game.get("status") or {}).get("detailedState") or ""
            teams = game.get("teams") or {}
            season_raw = game.get("season")
            try:
                season = int(season_raw)
            except (TypeError, ValueError):
                season = 0

            out.append(
                ScheduledGame(
                    game_pk=int(game["gamePk"]),
                    official_date=game.get("officialDate") or block.get("date") or "",
                    game_date_utc=game.get("gameDate"),
                    game_type=game.get("gameType") or "",
                    season=season,
                    status=status,
                    is_final=status in FINAL_STATES,
                    venue_id=(game.get("venue") or {}).get("id"),
                    home_team_id=((teams.get("home") or {}).get("team") or {}).get("id"),
                    away_team_id=((teams.get("away") or {}).get("team") or {}).get("id"),
                    day_night=game.get("dayNight"),
                    double_header=game.get("doubleHeader"),
                    game_number=game.get("gameNumber"),
                    series_game_number=game.get("seriesGameNumber"),
                )
            )
    return out
