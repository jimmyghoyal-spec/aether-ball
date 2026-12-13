"""Local FastAPI app serving the dashboard.

Read-only and loopback-only. It never writes to the data lake, so leaving it
running during a backfill is safe.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from mlb_env_bot.config import get_settings
from mlb_env_bot.dashboard import cache, queries
from mlb_env_bot.features.tables import GOLD_BY_NAME, SILVER_BY_NAME
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def create_app() -> FastAPI:
    """Build the dashboard application."""
    app = FastAPI(
        title="mlb-env-bot dashboard",
        description="Local, read-only view over the gold feature store and the "
        "tracked-statistic catalog.",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Serve the single-page dashboard."""
        return FileResponse(STATIC_DIR / "index.html")

    def _cached(key: str, build: Any) -> dict[str, Any]:
        """Cache a payload against the data it was built from.

        Keyed on the newest modification time under the data directories, so a
        rebuild invalidates every payload and nothing else does.
        """
        payload: dict[str, Any] = cache.cached(key, get_settings(), build)
        return payload

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        """The front page in one request: what to look at, and whether to
        believe it."""
        return _cached("overview", queries.overview_payload)

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        """Pipeline status: which tables exist and how large they are."""
        return _cached("status", queries.pipeline_status)

    @app.get("/api/catalog")
    def catalog() -> dict[str, Any]:
        """The full tracked-statistic catalog."""
        return queries.catalog_payload()

    @app.get("/api/parks")
    def parks() -> dict[str, Any]:
        """The stadium reference table, with its validation findings."""
        return queries.parks_payload()

    @app.get("/api/tables")
    def tables() -> dict[str, Any]:
        """Every queryable table, by layer, and the phase that builds each."""
        return {
            "tables": [
                {
                    "layer": layer,
                    "name": t.name,
                    "entity": t.entity,
                    "grain": t.grain,
                    "keys": list(t.key_columns),
                    "phase": t.produced_by.value.replace("phase_", "Phase "),
                    "description": t.description,
                    "conditional": t.is_conditional,
                }
                for layer, registry in (
                    ("silver", SILVER_BY_NAME),
                    ("gold", GOLD_BY_NAME),
                )
                for t in registry.values()
            ]
        }

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        """Every L1 component model and its training manifest."""
        return _cached("models", queries.models_payload)

    @app.get("/api/model")
    def model(
        name: str = Query(default="xhr", description="Component model name."),
    ) -> dict[str, Any]:
        """One model's training manifest, or a statement that none exists."""
        return queries.model_payload(name)

    @app.get("/api/anomaly")
    def anomaly() -> dict[str, Any]:
        """Pre-game condition flags and post-game residual attribution."""
        return _cached("anomaly", queries.anomaly_payload)

    @app.get("/api/backtest")
    def backtest() -> dict[str, Any]:
        """The persisted backtest, scored."""
        return _cached("backtest", queries.backtest_payload)

    _register_betting(app, _cached)

    @app.get("/api/splits")
    def splits(
        condition: str = Query(default="home_away", description="Condition key."),
        stat: str = Query(default="ops", description="Statistic key."),
        team: str | None = Query(default=None),
        bin_key: str | None = Query(default=None, alias="bin", description="Narrow to one bin."),
        min_pa: int = Query(default=40, ge=1, le=700),
        limit: int = Query(default=200, ge=1, le=2000),
    ) -> dict[str, Any]:
        """One statistic for every player, cut by one condition."""
        return queries.player_splits_payload(
            condition, stat, team=team, bin_key=bin_key, min_pa=min_pa, limit=limit
        )

    @app.get("/api/anomaly-splits")
    def anomaly_splits() -> dict[str, Any]:
        """Players whose performance genuinely differs under a circumstance."""
        return _cached("anomaly_splits", queries.anomaly_splits_payload)

    @app.get("/api/labels")
    def labels() -> dict[str, Any]:
        """Display names for columns, statistics and conditions."""
        from mlb_env_bot.features.labels import condition_labels

        return {"conditions": condition_labels()}

    _register_compare(app)

    @app.get("/api/pitch-profile")
    def pitch_profile(
        player: int = Query(description="Player id."),
        role: str = Query(default="batter", pattern="^(batter|pitcher)$"),
        season: int | None = Query(default=None),
        hand: str = Query(default="all", description="Opposing hand, or 'all'."),
        pitch_type: str = Query(default="all"),
        metric: str = Query(default="xwoba"),
    ) -> dict[str, Any]:
        """How a player fares by pitch type and location."""
        return queries.pitch_profile_payload(
            player,
            role=role,
            season=season,
            hand=hand,
            pitch_type=pitch_type,
            metric=metric,
        )

    @app.get("/api/search")
    def search(
        table: str = Query(description="Table name."),
        layer: str = Query(default="gold", description="silver or gold."),
        team: str | None = Query(default=None),
        season: int | None = Query(default=None),
        q: str | None = Query(default=None, description="Free-text name match."),
        condition_key: str | None = Query(default=None),
        bin_key: str | None = Query(default=None),
        sort_by: str | None = Query(default=None),
        desc: bool = Query(default=True),
        limit: int = Query(default=200, ge=1, le=5000),
        filters: str | None = Query(
            default=None,
            description="Numeric filters, semicolon separated: "
            "'obp>=.320;h>=50;hr<=30'. Operators >=, <=, >, <, =.",
        ),
    ) -> JSONResponse:
        """Search a gold table.

        Raises:
            HTTPException: If the table name is not known in that layer.
        """
        registry = SILVER_BY_NAME if layer == "silver" else GOLD_BY_NAME
        if table not in registry:
            raise HTTPException(
                status_code=404,
                detail=f"unknown {layer} table {table!r}; expected one of {sorted(registry)}",
            )

        result = queries.search(
            table,
            layer=layer,
            team=team,
            season=season,
            search_text=q,
            numeric_filters=parse_filters(filters),
            condition_key=condition_key,
            bin_key=bin_key,
            sort_by=sort_by,
            descending=desc,
            limit=limit,
        )
        return JSONResponse(result.to_dict())

    @app.get("/api/conditional")
    def conditional(
        stat: str = Query(description="Statistic key."),
        condition: str = Query(description="Condition dimension key."),
        entity: str = Query(default="batter"),
        season: int | None = Query(default=None),
        team: str | None = Query(default=None),
        min_n: int | None = Query(default=None),
    ) -> JSONResponse:
        """One statistic across every bin of one condition."""
        result = queries.conditional_view(
            stat,
            condition,
            entity=entity,
            season=season,
            team=team,
            min_denominator=min_n,
        )
        return JSONResponse(result.to_dict())

    return app


def _register_compare(app: FastAPI) -> None:
    """Attach the player-comparison routes.

    Search, the default pair, the head-to-head cut and the rolling series are
    one feature split across four requests, so they are registered together.
    """

    @app.get("/api/players")
    def players(
        q: str = Query(description="Name fragment."),
        role: str = Query(default="batter", pattern="^(batter|pitcher)$"),
    ) -> dict[str, Any]:
        """Players matching a name, one row each."""
        return queries.player_search_payload(q, role=role)

    @app.get("/api/compare-default")
    def compare_default() -> dict[str, Any]:
        """Two players to open the comparison view on."""
        return {"players": queries.default_comparison()}

    @app.get("/api/compare")
    def compare(
        a: int = Query(description="First batter id."),
        b: int = Query(description="Second batter id."),
        dimension: str = Query(default="pitch_type"),
        match_on: str = Query(default="pitcher", pattern="^(pitcher|team|none)$"),
    ) -> dict[str, Any]:
        """Two players over the opposition they both faced."""
        return queries.compare_payload(a, b, dimension=dimension, match_on=match_on)

    @app.get("/api/timeseries")
    def timeseries(
        ids: str = Query(description="Comma-separated batter ids."),
        stat: str = Query(default="ops"),
        window: int = Query(default=20, ge=5, le=80),
    ) -> dict[str, Any]:
        """A statistic over the season, as a rolling window."""
        parsed = [int(x) for x in ids.split(",") if x.strip().isdigit()][:4]
        return queries.time_series_payload(parsed, stat=stat, window=window)


def _register_betting(app: FastAPI, cached: Callable[[str, Any], dict[str, Any]]) -> None:
    """Attach the odds route."""

    @app.get("/api/odds")
    def odds() -> dict[str, Any]:
        """The last slate, the win model's record, and the market tests."""
        return cached("odds", queries.odds_payload)


def parse_filters(spec: str | None) -> dict[str, dict[str, float | None]]:
    """Parse a filter string into per-column bounds.

    Accepts ``obp>=.320;h>=50;hr<=30``. An unparseable clause is dropped with a
    warning rather than silently treated as no filter on a different column --
    a filter that quietly does nothing is worse than one that is reported.

    Args:
        spec: The filter string, or None.

    Returns:
        ``{column: {"min": lo, "max": hi}}``.
    """
    out: dict[str, dict[str, float | None]] = {}
    if not spec:
        return out

    for clause in spec.split(";"):
        text = clause.strip()
        if not text:
            continue
        for op in (">=", "<=", ">", "<", "="):
            if op in text:
                col, _, raw = text.partition(op)
                col = col.strip()
                try:
                    value = float(raw.strip())
                except ValueError:
                    log.warning("filter_unparseable", clause=text)
                    break
                bounds = out.setdefault(col, {"min": None, "max": None})
                if op in (">=", ">"):
                    bounds["min"] = value
                elif op in ("<=", "<"):
                    bounds["max"] = value
                else:
                    bounds["min"] = value
                    bounds["max"] = value
                break
        else:
            log.warning("filter_no_operator", clause=text)

    return out


def serve(host: str | None = None, port: int | None = None) -> None:
    """Run the dashboard with uvicorn.

    Binds to loopback by default. This project holds no secrets, but it also
    has no auth, so it does not listen on a public interface.
    """
    import uvicorn

    s = get_settings()
    uvicorn.run(
        create_app(),
        host=host or s.dashboard_host,
        port=port or s.dashboard_port,
        log_config=None,
    )
