"""Phase 13: the API behind the dashboard.

Two things are worth testing here. The cache must invalidate on data rather
than on a clock, because a stale answer after a rebuild is worse than a slow
one. And identity must be derived rather than joined, because the join that
looked reasonable put 89% of batters on more than one team while reporting
full coverage.
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlb_env_bot.config import get_settings
from mlb_env_bot.dashboard import cache, queries
from mlb_env_bot.dashboard.app import create_app
from mlb_env_bot.dashboard.queries import _plain_flag, _plain_residual
from mlb_env_bot.features.build import attach_identity, batting_sides


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    """Each test starts cold, or the first one decides the rest."""
    cache.clear()


@pytest.fixture
def client() -> TestClient:
    """A client over the dashboard app."""
    return TestClient(create_app())


def test_cache_returns_the_same_object_until_data_changes() -> None:
    """A second call must not rebuild."""
    calls = {"n": 0}

    def build() -> dict[str, int]:
        calls["n"] += 1
        return {"value": calls["n"]}

    settings = get_settings()
    first = cache.cached("probe", settings, build)
    second = cache.cached("probe", settings, build)

    assert first is second
    assert calls["n"] == 1


def test_cache_rebuilds_when_the_data_version_moves(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A pipeline run must invalidate every cached payload.

    Keyed on the newest modification time under the data directories rather
    than a time-to-live, which would be stale right after a rebuild and cold
    for no reason during an afternoon of reading.
    """
    calls = {"n": 0}

    def build() -> int:
        calls["n"] += 1
        return calls["n"]

    settings = get_settings().model_copy(update={"project_root": tmp_path})
    (tmp_path / "data" / "gold").mkdir(parents=True)

    assert cache.cached("probe", settings, build) == 1
    (tmp_path / "data" / "gold" / "new.parquet").write_text("x")
    assert cache.cached("probe", settings, build) == 2


def test_cache_watches_the_configured_directories() -> None:
    """Resolved from settings, not assembled from the project root.

    That exact bug shipped first: joining names onto the root produced paths
    that did not exist, every version came back 0.0, and the cache would never
    have invalidated.
    """
    watched = cache.watched_directories(get_settings())

    assert len(watched) == 3
    assert all(d.is_absolute() for d in watched)


def test_overview_is_one_request(client: TestClient) -> None:
    """The first screen must not need seven round trips and a 77 KB catalog."""
    payload = client.get("/api/overview").json()

    assert set(payload) >= {"headline", "flags", "notable_games", "trust"}


def test_overview_carries_plain_language(client: TestClient) -> None:
    """Every finding ships with a sentence someone can act on.

    A row of numbers is not a finding. The dashboard's job is to say what
    happened, not to make the reader derive it.
    """
    payload = client.get("/api/overview").json()
    for row in payload["flags"]["recent"] + payload["notable_games"]:
        assert row["plain"]
        assert len(row["plain"]) > 20


def test_headline_counts_every_flagged_game_not_the_page_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The payload sends thirty flagged games; the headline must count all of them.

    Counting the list it was sent put "30" beside "about 373 expected by
    chance" on a season that flagged 435, which reads as the model being far
    better calibrated than chance and is simply the page size.
    """
    attribution = {
        "games": 16518.0,
        "actual_home_runs": 38940.0,
        "expected_home_runs": 39491.0,
        "attributed_to_conditions": -4043.0,
    }
    residuals = {
        "available": True,
        "flagged_count": 435,
        "flagged": [],
        "expected_false_flags": 373.0,
        "attribution": attribution,
        "calibration": {},
    }
    monkeypatch.setattr(
        queries, "anomaly_payload", lambda _s: {"flags": {}, "residuals": residuals}
    )
    monkeypatch.setattr(queries, "backtest_payload", lambda _s: {"available": False})
    monkeypatch.setattr(queries, "pipeline_status", lambda _s: {"gold": []})
    monkeypatch.setattr(queries, "_season_narrative", lambda _s: None)
    monkeypatch.setattr(queries, "_last_run_summary", lambda _s: None)

    headline = queries.overview_payload(get_settings())["headline"]

    assert headline["flagged"] == 435


def test_flag_sentence_names_the_superlative_at_the_extremes() -> None:
    """ "Higher than 100% of nights" is true and reads like a rounding error."""
    top = _plain_flag(
        {"forecast_carry_index": 108.0, "park_percentile": 1.0, "direction": "carries"}
    )
    middle = _plain_flag(
        {"forecast_carry_index": 104.0, "park_percentile": 0.91, "direction": "carries"}
    )

    assert "highest forecast here" in top
    assert "91%" in middle


def test_flag_sentence_marks_the_roof_caveat() -> None:
    """A retractable-roof flag is void if the roof shuts, and must say so."""
    sentence = _plain_flag(
        {
            "forecast_carry_index": 106.0,
            "park_percentile": 0.95,
            "direction": "carries",
            "conditional_on_roof": True,
        }
    )
    assert "roof" in sentence.lower()


def test_residual_sentence_separates_a_one_ball_anomaly() -> None:
    """A collapsed variance is a different finding from a strange night."""
    sentence = _plain_residual(
        {
            "actual": 1,
            "expected": 2.0,
            "environment": 0.0,
            "variance_concentration": 0.8,
        }
    )
    assert "one ball" in sentence
    assert "1 home run " in sentence


def test_batting_side_comes_from_the_half_inning() -> None:
    """A batter in the top of an inning is on the away side, by the rules.

    No join to miss and no roster to be absent from.
    """
    plate = pd.DataFrame(
        {
            "game_pk": [1, 1],
            "batter_id": [10, 20],
            "pitcher_id": [99, 98],
            "is_top_inning": [True, False],
        }
    )
    sides = batting_sides(plate)

    batters = sides[sides["role"] == "batter"].set_index("player_id")["side"]
    pitchers = sides[sides["role"] == "pitcher"].set_index("player_id")["side"]
    assert batters[10] == "away"
    assert batters[20] == "home"
    assert pitchers[99] == "home"
    assert pitchers[98] == "away"


def test_unknown_side_leaves_the_team_null_rather_than_guessing() -> None:
    """Rule 1. A wrong team is worse than a missing one.

    The roster join guessed, and every guess landed on the opposing team.
    """
    frame = pd.DataFrame({"game_pk": [1], "batter_id": [10]})
    players = pd.DataFrame({"game_pk": [1], "player_id": [10], "full_name": ["A Batter"]})
    games = pd.DataFrame({"game_pk": [1], "home_team_abbr": ["HOM"], "away_team_abbr": ["AWY"]})
    sides = pd.DataFrame(columns=["game_pk", "player_id", "role", "side"])

    out = attach_identity(frame, players, sides, games, "batter_id", "batter")
    assert out["player_name"].iloc[0] == "A Batter"
    assert "team_abbr" not in out.columns or pd.isna(out["team_abbr"].iloc[0])


def test_identity_resolves_the_players_own_team() -> None:
    """Away batter gets the away team, not the park's home side."""
    frame = pd.DataFrame({"game_pk": [1], "batter_id": [10]})
    players = pd.DataFrame({"game_pk": [1], "player_id": [10], "full_name": ["A Batter"]})
    games = pd.DataFrame({"game_pk": [1], "home_team_abbr": ["HOM"], "away_team_abbr": ["AWY"]})
    sides = pd.DataFrame({"game_pk": [1], "player_id": [10], "role": ["batter"], "side": ["away"]})

    out = attach_identity(frame, players, sides, games, "batter_id", "batter")
    assert out["team_abbr"].iloc[0] == "AWY"


def test_search_finds_a_player_by_name_and_team(client: TestClient) -> None:
    """The thing the dashboard was asked for: team, on-base, hits, by name.

    Nobody searches for batter 592450, so the gold tables carry a name and a
    team alongside the ids.
    """
    result = client.get(
        "/api/search",
        params={"table": "batter_game", "layer": "gold", "q": "Judge", "limit": 5},
    ).json()

    if result["state"] != "ready" or not result["rows"]:
        pytest.skip("feature store not built in this environment")

    for row in result["rows"]:
        assert "Judge" in row["player_name"]
        assert row["team_abbr"]


def test_search_leads_with_identity_columns(client: TestClient) -> None:
    """Whose row is this? should be answerable without scrolling sideways.

    A grid opening on batter_id and game_pk makes the reader hunt for the
    name. The numbers are the point; identity is how anyone navigates to them.
    """
    result = client.get(
        "/api/search",
        params={"table": "batter_game", "layer": "gold", "limit": 3},
    ).json()

    if result["state"] != "ready" or not result["rows"]:
        pytest.skip("feature store not built in this environment")

    assert result["columns"][0] == "player_name"
    assert result["columns"][1] == "team_abbr"


def test_overview_reports_data_freshness(client: TestClient) -> None:
    """A dashboard must say when its numbers were last refreshed.

    Month-old figures with no indication that the scheduled job has been
    failing since are worse than no figures: the reader has no way to tell.
    """
    payload = client.get("/api/overview").json()
    assert "last_run" in payload

    if payload["last_run"] is not None:
        assert "started_utc" in payload["last_run"]
        assert "ok" in payload["last_run"]
