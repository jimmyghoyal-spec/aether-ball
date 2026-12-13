"""Dashboard API. No network; the app is exercised in-process."""

import math
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlb_env_bot.config import get_settings
from mlb_env_bot.dashboard.app import create_app, parse_filters


@pytest.fixture
def client() -> TestClient:
    """A test client over the dashboard app."""
    return TestClient(create_app())


def test_index_serves_the_page(client: TestClient) -> None:
    """The dashboard HTML is served at the root."""
    res = client.get("/")
    assert res.status_code == 200
    assert "mlb-env-bot" in res.text


def test_catalog_endpoint(client: TestClient) -> None:
    """The catalog is served with stats, conditions and policies."""
    body = client.get("/api/catalog").json()
    assert body["stats"]
    assert body["conditions"]
    assert body["policies"]
    keys = {s["key"] for s in body["stats"]}
    assert {"obp", "h", "hr", "woba"} <= keys


def test_status_endpoint(client: TestClient) -> None:
    """Status reports catalog size and table counts."""
    body = client.get("/api/status").json()
    assert body["catalog"]["stats"] > 0
    assert body["tables_expected"] > 0
    assert isinstance(body["gold"], list)


def test_search_rejects_unknown_table(client: TestClient) -> None:
    """A typo'd table name is a 404, not an empty result."""
    res = client.get("/api/search", params={"table": "not_a_table"})
    assert res.status_code == 404


def test_search_on_absent_table_says_absent(client: TestClient) -> None:
    """Searching a table that has not been built reports absent, not empty."""
    body = client.get("/api/search", params={"table": "batted_ball"}).json()
    assert body["state"] in {"absent", "empty", "ready"}
    if body["state"] == "absent":
        assert "has not been built yet" in body["message"]
        assert body["produced_by_phase"]
        assert body["rows"] == []


def test_conditional_endpoint_is_reachable(client: TestClient) -> None:
    """The conditional view responds with an explicit state."""
    body = client.get(
        "/api/conditional", params={"stat": "obp", "condition": "wind_out_mph"}
    ).json()
    assert body["state"] in {"absent", "empty", "ready"}


def test_parse_filters_handles_bounds() -> None:
    """The filter string parses into per-column bounds."""
    out = parse_filters("obp>=.320;h>=50;hr<=30")
    assert out["obp"]["min"] == pytest.approx(0.320)
    assert out["h"]["min"] == 50
    assert out["hr"]["max"] == 30


def test_parse_filters_combines_bounds_on_one_column() -> None:
    """Two clauses on one column produce a range."""
    out = parse_filters("obp>=.300;obp<=.400")
    assert out["obp"]["min"] == pytest.approx(0.300)
    assert out["obp"]["max"] == pytest.approx(0.400)


def test_parse_filters_equality() -> None:
    """An equality clause pins both bounds."""
    out = parse_filters("season=2026")
    assert out["season"] == {"min": 2026.0, "max": 2026.0}


def test_parse_filters_drops_garbage() -> None:
    """An unparseable clause is dropped rather than silently widening the query."""
    out = parse_filters("obp>=abc;h>=50")
    assert "obp" not in out
    assert out["h"]["min"] == 50


def test_parse_filters_empty() -> None:
    """None and empty string give no filters."""
    assert parse_filters(None) == {}
    assert parse_filters("") == {}


def test_search_filters_rows(tmp_settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Team, text and numeric filters all narrow the result."""
    from mlb_env_bot.dashboard import queries
    from mlb_env_bot.storage import write_table

    frame = pd.DataFrame(
        {
            "player_id": ["p1", "p2", "p3"],
            "player_name": ["Judge", "Soto", "Ohtani"],
            "team": ["NYY", "NYM", "LAD"],
            "season": [2026, 2026, 2026],
            "obp": [0.430, 0.395, 0.380],
            "h": [150, 160, 170],
        }
    )
    write_table(frame, "gold", "batter_season", settings=tmp_settings)
    monkeypatch.setattr(queries, "get_settings", lambda: tmp_settings)

    by_team = queries.search("batter_season", team="NYY", settings=tmp_settings)
    assert by_team.state == "ready"
    assert by_team.total == 1
    assert by_team.rows[0]["player_name"] == "Judge"

    by_text = queries.search("batter_season", search_text="oht", settings=tmp_settings)
    assert by_text.total == 1

    by_obp = queries.search(
        "batter_season",
        numeric_filters={"obp": {"min": 0.390, "max": None}},
        settings=tmp_settings,
    )
    assert by_obp.total == 2

    stacked = queries.search(
        "batter_season",
        numeric_filters={"obp": {"min": 0.390, "max": None}, "h": {"min": 155, "max": None}},
        settings=tmp_settings,
    )
    assert stacked.total == 1
    assert stacked.rows[0]["player_name"] == "Soto"


def test_search_ignores_filters_on_missing_columns(tmp_settings) -> None:
    """A filter on a column the table lacks is ignored, not an error.

    The gold schema grows across phases; a saved dashboard query should not
    break the moment it references a column that has not landed yet.
    """
    from mlb_env_bot.dashboard import queries
    from mlb_env_bot.storage import write_table

    frame = pd.DataFrame({"player_id": ["p1"], "obp": [0.400]})
    write_table(frame, "gold", "batter_season", settings=tmp_settings)

    result = queries.search(
        "batter_season",
        numeric_filters={"barrel_pct": {"min": 0.10, "max": None}},
        settings=tmp_settings,
    )
    assert result.state == "ready"
    assert result.total == 1


def test_parks_endpoint_serves_the_reference_table(client: TestClient) -> None:
    """The stadium table reaches the dashboard with its findings attached."""
    body = client.get("/api/parks").json()
    assert body["state"] == "ready"
    assert len([p for p in body["parks"] if p["venue_role"] == "home_park"]) == 30

    ids = {p["park_id"] for p in body["parks"]}
    assert {"coors_field", "fenway_park", "wrigley_field"} <= ids

    coors = next(p for p in body["parks"] if p["park_id"] == "coors_field")
    assert coors["elevation_m"] > 1500
    assert coors["center_field_bearing_deg"] is not None
    assert "lf_wall_height_ft" in coors["todo_verify"]


def test_parks_endpoint_reports_disputes(client: TestClient) -> None:
    """A cross-source disagreement is visible in the API, not buried."""
    body = client.get("/api/parks").json()
    disputed = [p["park_id"] for p in body["parks"] if p["disputed"]]
    assert set(disputed) == {"target_field", "tropicana_field"}


def test_tables_endpoint_lists_both_layers(client: TestClient) -> None:
    """Silver tables are reachable from the dashboard, not just gold."""
    body = client.get("/api/tables").json()
    layers = {t["layer"] for t in body["tables"]}
    assert layers == {"silver", "gold"}
    silver = {t["name"] for t in body["tables"] if t["layer"] == "silver"}
    assert {"games", "plate_appearances", "pitches", "challenges"} <= silver


def test_search_rejects_unknown_silver_table(client: TestClient) -> None:
    """A typo in a silver table name is a 404, not an empty result."""
    res = client.get("/api/search", params={"table": "nope", "layer": "silver"})
    assert res.status_code == 404
    assert "silver" in res.json()["detail"]


def test_status_reports_every_layer(client: TestClient) -> None:
    """Bronze and silver appear alongside gold and the reference table."""
    from mlb_env_bot.features.tables import SILVER_BY_NAME

    body = client.get("/api/status").json()
    for key in ("bronze", "silver", "gold", "reference"):
        assert isinstance(body[key], list)
    assert body["silver_expected"] == len(SILVER_BY_NAME)


def test_silver_rows_are_json_serialisable(client: TestClient) -> None:
    """Missing numbers must reach the API as null, not NaN.

    ``DataFrame.where(notna, None)`` does not do this: on a float column the
    dtype stays float64 and the None coerces back to NaN, which then fails
    serialisation with a 500. Real game data has nulls in nearly every numeric
    column, so this only shows up against real rows.
    """
    for table in ("games", "pitches", "plate_appearances", "challenges"):
        res = client.get("/api/search", params={"table": table, "layer": "silver", "limit": 500})
        assert res.status_code == 200, f"{table}: {res.text[:200]}"
        body = res.json()
        if body["state"] != "ready":
            continue
        assert body["rows"]
        for row in body["rows"][:50]:
            for key, value in row.items():
                if isinstance(value, float):
                    assert not math.isnan(value), f"{table}.{key} is NaN"
                    assert not math.isinf(value), f"{table}.{key} is infinite"


def test_statcast_appears_in_pipeline_status(client: TestClient) -> None:
    """The Statcast bronze table is visible alongside the GUMBO ones."""
    body = client.get("/api/status").json()
    names = {t["name"] for t in body["bronze"]}
    assert "statcast" in names


def test_game_conditions_reach_the_dashboard(client: TestClient) -> None:
    """Weather and the physics computed from it are searchable."""
    body = client.get("/api/tables").json()
    silver = {t["name"] for t in body["tables"] if t["layer"] == "silver"}
    assert "game_conditions" in silver

    res = client.get(
        "/api/search",
        params={"table": "game_conditions", "layer": "silver", "limit": 5},
    )
    assert res.status_code == 200
    payload = res.json()
    if payload["state"] != "ready":
        return
    assert "obs_air_density_kg_m3" in payload["columns"]
    assert "fc_air_density_kg_m3" in payload["columns"]
    assert "obs_wind_out_to_center_mph" in payload["columns"]


def test_model_endpoint_reports_untrained_without_inventing_numbers(
    tmp_path: Path,
) -> None:
    """An untrained model must say so, not render as zeroes.

    The dashboard's governing rule: absent is not zero. A model that has not
    been fitted is a missing pipeline, and a reliability table of zeroes would
    read as a perfectly calibrated one.
    """
    from mlb_env_bot.dashboard import queries

    settings = get_settings().model_copy(update={"project_root": tmp_path})
    payload = queries.model_payload("xhr", settings)

    assert payload["trained"] is False
    assert "envbot model train" in payload["command"]
    assert "calibration" not in payload


def test_models_endpoint_lists_every_component(client: TestClient) -> None:
    """All four L1 models are listed, trained or not.

    The layer only makes sense as a set: xHR and field out partition the
    batted balls, called strike and contact partition the pitches. Showing
    whichever happens to be trained would misrepresent the layer.
    """
    from mlb_env_bot.models.train import COMPONENTS

    payload = client.get("/api/models").json()
    listed = {m["name"] for m in payload["models"]}

    assert listed == {c.name for c in COMPONENTS}
    for entry in payload["models"]:
        assert "trained" in entry["manifest"]
        assert entry["ladder"]


def test_model_endpoint_rejects_nothing_but_reports_absence(
    client: TestClient,
) -> None:
    """An unknown model name reports as untrained rather than erroring."""
    payload = client.get("/api/model", params={"name": "not_a_model"}).json()
    assert payload["trained"] is False


def test_anomaly_endpoint_reports_both_halves(client: TestClient) -> None:
    """Pre-game flags and post-game residuals are separate jobs.

    CLAUDE.md keeps them apart deliberately: one uses only what was knowable
    before first pitch, the other only makes sense afterwards. Collapsing them
    into one view would invite reading a residual as a forecast.
    """
    payload = client.get("/api/anomaly").json()

    assert set(payload) == {"flags", "residuals"}
    for half in payload.values():
        assert "available" in half


def test_anomaly_endpoint_states_absence_rather_than_zero(
    tmp_path: Path,
) -> None:
    """An untrained model must not render as a season with no anomalies."""
    from mlb_env_bot.dashboard import queries

    settings = get_settings().model_copy(update={"project_root": tmp_path})
    payload = queries.anomaly_payload(settings)

    assert payload["residuals"]["available"] is False
    assert "envbot model train" in payload["residuals"]["command"]


def test_backtest_endpoint_states_absence_rather_than_zero(tmp_path: Path) -> None:
    """An unrun backtest must not render as a backtest that found nothing."""
    from mlb_env_bot.dashboard import queries

    settings = get_settings().model_copy(update={"project_root": tmp_path})
    payload = queries.backtest_payload(settings)

    assert payload["available"] is False
    assert "envbot backtest run" in payload["command"]


def test_backtest_endpoint_carries_the_resolution_floor(
    client: TestClient,
) -> None:
    """The floor travels with the comparisons, or a reader will over-read them.

    A 0.03-run improvement looks like a finding until you see the data cannot
    resolve anything under 0.35.
    """
    payload = client.get("/api/backtest").json()
    if not payload["available"]:
        pytest.skip("no backtest persisted in this environment")

    assert payload["resolution_floor"]["detectable_runs_per_game"] > 0
    assert "power_ratio" in payload["power"]
    for target in ("home_runs", "runs"):
        for comparison in payload[target]["comparisons"]:
            assert "verdict" in comparison


def test_odds_endpoint_reports_what_exists(client: TestClient) -> None:
    """Slate, model and replication are null until built; market tests are a list."""
    body = client.get("/api/odds").json()
    assert set(body) == {"slate", "model", "market_tests", "replication"}
    assert isinstance(body["market_tests"], list)
    replication = body["replication"]
    if replication is not None:
        assert {"seasons", "pooled"} <= set(replication)
        assert "t3_against_close" in replication["pooled"]


def test_the_odds_view_renders_the_replication(client: TestClient) -> None:
    """The headline market result is the seven-season one, not the 2021 test alone."""
    page = client.get("/").text
    assert "replicationHtml(d.replication)" in page
    assert "Against real sportsbook lines, 2015-2021" in page


def test_the_page_carries_the_odds_tab(client: TestClient) -> None:
    """The odds view is the default, and the betting hub is gone."""
    page = client.get("/").text
    assert 'data-tab="odds" aria-selected="true"' in page
    assert "/api/odds" in page
    assert "Kelly" not in page
    assert "/api/betting" not in page


def test_pitch_profile_endpoint_returns_every_grain(client: TestClient) -> None:
    """The profile carries the pitch-type table, the bands, the grid and the cross."""
    body = client.get("/api/pitch-profile", params={"player": 670541}).json()

    assert body["state"] in {"built", "absent", "empty"}
    if body["state"] != "built":
        return
    for key in ("by_pitch_type", "by_attack_zone", "by_zone", "by_polar", "matrix"):
        assert key in body
    assert body["league"]["overall"] is not None
    assert body["thresholds"]["min_pitches"] > 0


def test_pitch_profile_league_baseline_sits_beside_the_player(
    client: TestClient,
) -> None:
    """A rate is unreadable without one, so it ships in the same response.

    Not a second request: the comparison is the point of the table, and a page
    that renders the player first and the baseline later shows a number that
    means nothing for as long as the second request takes.
    """
    body = client.get("/api/pitch-profile", params={"player": 670541}).json()
    if body["state"] != "built":
        pytest.skip("profile not built")

    league = {r["pitch_type"] for r in body["league"]["by_pitch_type"]}
    player = {r["pitch_type"] for r in body["by_pitch_type"]}

    assert player <= league or not player


def test_pitch_profile_on_an_unknown_player_is_empty_not_an_error(
    client: TestClient,
) -> None:
    """A player with no pitches reports that, rather than 500ing."""
    body = client.get("/api/pitch-profile", params={"player": 1}).json()

    assert body["state"] in {"empty", "absent"}
    assert "message" in body


def test_pitch_profile_rejects_an_unknown_role(client: TestClient) -> None:
    """Only batter and pitcher are roles; 'league' is not addressable."""
    response = client.get("/api/pitch-profile", params={"player": 670541, "role": "league"})

    assert response.status_code == 422


def test_the_page_carries_the_profile_tab(client: TestClient) -> None:
    """The tab, its section and its renderer all exist."""
    page = client.get("/").text

    assert 'data-tab="profile"' in page
    assert 'id="tab-profile"' in page
    assert "renderProfile(" in page
