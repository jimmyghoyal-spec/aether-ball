"""Schedule and game-feed ingest. No network: a mock transport serves fixtures."""

import dataclasses
import gzip
import json
from pathlib import Path

import httpx
import pytest

from mlb_env_bot.config import Settings
from mlb_env_bot.ingest.mlb_client import MLBStatsClient
from mlb_env_bot.ingest.mlb_gumbo import GumboIngest
from mlb_env_bot.ingest.mlb_schedule import (
    FINAL_STATES,
    ScheduleIngest,
    daterange,
    parse_schedule,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def schedule_payload() -> dict[str, object]:
    """A real trimmed schedule response."""
    return json.loads((FIXTURES / "schedule_2026-08-12.json").read_text())


@pytest.fixture
def feed_bytes() -> bytes:
    """A real trimmed game feed, uncompressed."""
    return gzip.decompress((FIXTURES / "gumbo_823672.json.gz").read_bytes())


def _client(tmp_settings: Settings, handler) -> MLBStatsClient:
    """A client whose transport is a local handler, never the network."""
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport, base_url="https://statsapi.mlb.com")
    client = MLBStatsClient(tmp_settings, client=http)
    client.limiter.requests_per_second = 1000.0
    return client


def test_parse_schedule(schedule_payload: dict[str, object]) -> None:
    """Index rows carry what the backfill needs."""
    games = parse_schedule(schedule_payload)
    assert games
    game = games[0]
    assert game.game_pk > 0
    assert game.season == 2026
    assert game.venue_id is not None
    assert game.home_team_id is not None
    assert game.official_date


def test_final_games_are_flagged(schedule_payload: dict[str, object]) -> None:
    """Only a final feed is safe to cache forever."""
    games = parse_schedule(schedule_payload)
    for game in games:
        assert game.is_final == (game.status in FINAL_STATES)


def test_parse_schedule_tolerates_an_empty_response() -> None:
    """No games is not an error."""
    assert parse_schedule({"dates": []}) == []
    assert parse_schedule({}) == []


def test_daterange() -> None:
    """Inclusive at both ends, and rejects a reversed range."""
    from datetime import date

    days = daterange(date(2026, 4, 1), date(2026, 4, 3))
    assert len(days) == 3
    with pytest.raises(ValueError, match="precedes"):
        daterange(date(2026, 4, 3), date(2026, 4, 1))


def test_venue_ids_used_counts_hosts(schedule_payload: dict[str, object]) -> None:
    """The season index is the source of truth for which venues hosted."""
    games = parse_schedule(schedule_payload)
    counts = ScheduleIngest.venue_ids_used(None, games)  # type: ignore[arg-type]
    assert sum(counts.values()) == len(games)


def test_schedule_day_is_archived_then_reused(
    tmp_settings: Settings, schedule_payload: dict[str, object]
) -> None:
    """A second read costs no request."""
    from datetime import date

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=schedule_payload)

    client = _client(tmp_settings, handler)
    ingest = ScheduleIngest(client)

    ingest.fetch_day(date(2026, 8, 12))
    assert calls["n"] == 1
    ingest.fetch_day(date(2026, 8, 12))
    assert calls["n"] == 1

    ingest.fetch_day(date(2026, 8, 12), refresh=True)
    assert calls["n"] == 2
    client.close()


def test_final_game_is_fetched_once_and_cached(
    tmp_settings: Settings, schedule_payload: dict[str, object], feed_bytes: bytes
) -> None:
    """Completed games are immutable, so an archived final is never refetched."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=feed_bytes)

    client = _client(tmp_settings, handler)
    ingest = GumboIngest(client)
    game = next(g for g in parse_schedule(schedule_payload) if g.is_final)

    first = ingest.fetch_game(game)
    assert first.fetched
    assert calls["n"] == 1

    second = ingest.fetch_game(game)
    assert second.cached
    assert not second.fetched
    assert calls["n"] == 1
    client.close()


def test_non_final_game_is_skipped_by_default(
    tmp_settings: Settings, schedule_payload: dict[str, object], feed_bytes: bytes
) -> None:
    """A feed that is still changing must not enter the immutable archive."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=feed_bytes)

    client = _client(tmp_settings, handler)
    ingest = GumboIngest(client)

    game = parse_schedule(schedule_payload)[0]
    in_progress = dataclasses.replace(game, status="In Progress", is_final=False)

    result = ingest.fetch_game(in_progress)
    assert result.skipped_not_final
    assert not result.fetched
    client.close()


def test_missing_game_is_reported_not_raised(
    tmp_settings: Settings, schedule_payload: dict[str, object]
) -> None:
    """A 404 means the game does not exist; it is recorded and the run continues."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "not found"})

    client = _client(tmp_settings, handler)
    ingest = GumboIngest(client)
    game = next(g for g in parse_schedule(schedule_payload) if g.is_final)

    result = ingest.fetch_game(game)
    assert result.missing
    assert not result.fetched
    client.close()


def test_backfill_summarises(
    tmp_settings: Settings, schedule_payload: dict[str, object], feed_bytes: bytes
) -> None:
    """A batch run reports what it did."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=feed_bytes)

    client = _client(tmp_settings, handler)
    ingest = GumboIngest(client)
    games = [g for g in parse_schedule(schedule_payload) if g.is_final]

    summary = ingest.backfill(games)
    assert summary.requested == len(games)
    assert summary.fetched == len(games)
    assert summary.bytes_stored > 0
    assert "fetched" in summary.describe()
    client.close()


def test_archived_feed_round_trips(
    tmp_settings: Settings, schedule_payload: dict[str, object], feed_bytes: bytes
) -> None:
    """What was archived reads back as the same JSON."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=feed_bytes)

    client = _client(tmp_settings, handler)
    ingest = GumboIngest(client)
    game = next(g for g in parse_schedule(schedule_payload) if g.is_final)
    ingest.fetch_game(game)

    payload = ingest.read_archived(game)
    assert payload["gamePk"] == json.loads(feed_bytes)["gamePk"]

    walked = list(ingest.iter_archived(game.season))
    assert len(walked) == 1
    client.close()


def test_server_error_is_retried_but_client_error_is_not(tmp_settings: Settings) -> None:
    """Retrying a 404 just burns the rate limit before failing anyway."""
    from mlb_env_bot.ingest.mlb_client import _is_retryable

    request = httpx.Request("GET", "https://statsapi.mlb.com/x")
    not_found = httpx.HTTPStatusError(
        "404", request=request, response=httpx.Response(404, request=request)
    )
    server = httpx.HTTPStatusError(
        "503", request=request, response=httpx.Response(503, request=request)
    )
    assert not _is_retryable(not_found)
    assert _is_retryable(server)
    assert _is_retryable(httpx.ConnectError("boom"))
