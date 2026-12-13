"""A static copy of the dashboard, for hosting where there is no server.

GitHub Pages serves files, not queries. The dashboard's fixed views are a
handful of requests and copy exactly. Its open-ended ones range over the whole
store -- search any table, compare any two hitters -- and cannot be copied.

So the copy holds every fixed view, every split the conditions view offers at
its default filters, a pitch profile for each regular, and every pairing of the
busiest hitters. The page asks for anything else by the same key, finds it
missing, and says that it runs locally. Nothing absent is rendered as empty.

Requests go through the real application, so a published payload is exactly
what the local dashboard would have served.
"""

import json
import math
import re
import shutil
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.dashboard.app import create_app
from mlb_env_bot.features.matchup import find_players, latest_season
from mlb_env_bot.storage import read_table

MANIFEST = "manifest.json"
DATA_DIR = "snapshot"
META_TAG = f'<meta name="aether-snapshot" content="{DATA_DIR}/{MANIFEST}">'

IGNORED_PARAMS: Mapping[str, frozenset[str]] = {"/api/pitch-profile": frozenset({"metric"})}
"""Parameters the page sends that do not change the answer.

The pitch profile is the same payload whichever metric leads; the page colours
it client-side. Keying on the metric would store one profile nine times.
"""

FIXED_VIEWS: tuple[str, ...] = (
    "/api/catalog",
    "/api/status",
    "/api/tables",
    "/api/odds",
    "/api/parks",
    "/api/overview",
    "/api/models",
    "/api/anomaly",
    "/api/backtest",
    "/api/labels",
    "/api/splits",
    "/api/anomaly-splits",
    "/api/compare-default",
)

OPENING_SEARCH = {"table": "batter_season", "layer": "gold", "desc": "true", "limit": "200"}
OPENING_CONDITIONAL = {"stat": "h", "condition": "temp_f", "entity": "batter"}
SPLIT_MIN_PA = "40"
COMPARE_DIMENSION = "pitch_type"
COMPARE_MATCH = "pitcher"
MATCH_OPTIONS = ("pitcher", "team", "none")
SERIES_STAT = "ops"
SERIES_WINDOW = "20"

PROFILE_MIN_PITCHES = 1000
"""Pitches seen or thrown in the season for a player to get a published profile.

About 300 batters and 270 pitchers in 2026: the regulars, at about 100 KB each.
"""

COMPARE_HITTERS = 24
"""The busiest hitters whose every pairing is published, with the opening pair added.

Pairs grow as the square of this, at about four seconds each to build.
"""

Request = tuple[str, dict[str, str]]
HTTP_OK = 200
A_PAIR = 2


def snapshot_key(path: str, params: Mapping[str, Any]) -> str:
    """The key a request is stored under.

    The page computes the same key from the URL it would have fetched: empty
    values dropped, ignored parameters dropped, the rest sorted by name.
    """
    ignored = IGNORED_PARAMS.get(path, frozenset())
    items = sorted(
        (k, str(v)) for k, v in params.items() if v not in (None, "") and k not in ignored
    )
    if not items:
        return path
    return path + "?" + "&".join(f"{k}={v}" for k, v in items)


def compact(value: Any) -> Any:
    """Round floats to six significant figures, which is more than the page shows.

    Halves the size of the published copy. Significant figures rather than
    decimal places, so a p-value of 5e-12 stays 5e-12 instead of becoming zero.
    """
    if isinstance(value, float):
        return float(f"{value:.6g}") if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


def inject_meta(html: str) -> str:
    """Mark the page as a published copy, so it reads files instead of the API."""
    if META_TAG in html:
        return html
    marked, count = re.subn(r"(<meta charset=[^>]*>)", rf"\1\n{META_TAG}", html, count=1)
    if count != 1:
        msg = "the dashboard page has no charset meta tag to anchor the snapshot marker"
        raise ValueError(msg)
    return marked


@dataclass(slots=True)
class SiteReport:
    """What a build wrote, and what it could not."""

    out: Path
    written: int = 0
    total_bytes: int = 0
    missing: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


def _profile_players(settings: Settings, season: int, min_pitches: int) -> dict[str, set[int]]:
    """Batters and pitchers with enough pitches in the season for a profile."""
    frame = read_table(
        "gold",
        "pitch_profile",
        settings,
        columns=("role", "player_id", "pitches"),
        where=(
            f"season = {int(season)} AND hand_split = 'all' AND loc_grain = 'all' "
            "AND pitch_type <> 'all' AND role IN ('batter', 'pitcher')"
        ),
    )
    totals = frame.groupby(["role", "player_id"], observed=True)["pitches"].sum().reset_index()
    regulars = totals[totals["pitches"] >= min_pitches]
    return {
        role: {int(str(x)) for x in regulars.loc[regulars["role"] == role, "player_id"]}
        for role in ("batter", "pitcher")
    }


def _busiest_hitters(settings: Settings, season: int, n: int) -> list[int]:
    """The hitters with the most plate appearances in the season."""
    frame = read_table(
        "gold",
        "batter_season",
        settings,
        columns=("batter_id", "pa"),
        where=f"season = {int(season)}",
    )
    ranked = frame.groupby("batter_id", observed=True)["pa"].sum().nlargest(n)
    return [int(str(x)) for x in ranked.index]


def _index(role: str, ids: set[int], settings: Settings) -> list[dict[str, Any]]:
    """Name-search rows for the published players, busiest first."""
    field_name = "batter_id" if role == "batter" else "player_id"
    return [row for row in find_players("", settings, role=role) if row[field_name] in ids]


def _requests(
    opening: Mapping[str, Any],
    pair: tuple[int, int] | None,
    profiles: Mapping[str, set[int]],
    hitters: list[int],
) -> Iterator[Request]:
    """Every request the published copy answers."""
    for path in FIXED_VIEWS:
        yield path, {}
    yield "/api/search", dict(OPENING_SEARCH)
    yield "/api/conditional", dict(OPENING_CONDITIONAL)

    for stat in opening.get("stats_available", []):
        for condition in opening.get("conditions_available", []):
            yield (
                "/api/splits",
                {"stat": stat["key"], "condition": condition["key"], "min_pa": SPLIT_MIN_PA},
            )

    for role, ids in profiles.items():
        for player in sorted(ids):
            yield "/api/pitch-profile", {"player": str(player), "role": role, "hand": "all"}

    for a, b in combinations(sorted(hitters), 2):
        yield (
            "/api/compare",
            {"a": str(a), "b": str(b), "dimension": COMPARE_DIMENSION, "match_on": COMPARE_MATCH},
        )
        yield "/api/timeseries", {"ids": f"{a},{b}", "stat": SERIES_STAT, "window": SERIES_WINDOW}
    for player in sorted(hitters):
        yield "/api/timeseries", {"ids": str(player), "stat": SERIES_STAT, "window": SERIES_WINDOW}

    if pair is not None:
        a, b = sorted(pair)
        for dimension in opening.get("compare_dimensions", []):
            for match in MATCH_OPTIONS:
                yield (
                    "/api/compare",
                    {"a": str(a), "b": str(b), "dimension": dimension, "match_on": match},
                )


def _prepare(out: Path) -> Path:
    """An output directory that is empty or holds an earlier build, never anything else."""
    data = out / DATA_DIR
    if out.exists() and any(out.iterdir()) and not (data / MANIFEST).exists():
        msg = f"{out} holds files that are not an earlier site build; refusing to write there"
        raise FileExistsError(msg)
    if data.exists():
        shutil.rmtree(data)
    data.mkdir(parents=True)
    return data


def build_site(
    out: Path,
    settings: Settings | None = None,
    *,
    profile_min_pitches: int = PROFILE_MIN_PITCHES,
    compare_hitters: int = COMPARE_HITTERS,
    progress: Callable[[int, int, str], None] | None = None,
) -> SiteReport:
    """Write the dashboard and a snapshot of its data as static files.

    Args:
        out: Directory to write. Created if absent; an earlier build is replaced.
        settings: Resolved settings.
        profile_min_pitches: Season pitches a player needs for a published profile.
        compare_hitters: How many of the busiest hitters to pair with each other.
        progress: Called after each request with the count done, the total and the key.

    Returns:
        What was written and what could not be.
    """
    s = settings or get_settings()
    season = latest_season(s)
    if season is None:
        msg = "the feature store has no season to publish"
        raise RuntimeError(msg)

    data = _prepare(out)
    client = TestClient(create_app())
    report = SiteReport(out=out)

    opening: dict[str, Any] = dict(client.get("/api/splits").json())
    pair_rows = client.get("/api/compare-default").json().get("players") or []
    pair = (
        (int(pair_rows[0]["batter_id"]), int(pair_rows[1]["batter_id"]))
        if len(pair_rows) >= A_PAIR
        else None
    )
    if pair is not None:
        default = client.get("/api/compare", params={"a": pair[0], "b": pair[1]}).json()
        opening["compare_dimensions"] = (default.get("dimension") or {}).get("options", [])

    profiles = _profile_players(s, season, profile_min_pitches)
    hitters = sorted(set(_busiest_hitters(s, season, compare_hitters)) | set(pair or ()))
    requests = list(_requests(opening, pair, profiles, hitters))

    files: dict[str, str] = {}
    for done, (path, params) in enumerate(requests, start=1):
        key = snapshot_key(path, params)
        if key in files:
            continue
        response = client.get(path, params=params)
        if response.status_code != HTTP_OK:
            report.missing.append(f"{key} -> {response.status_code}")
        else:
            name = f"{len(files):05d}.json"
            body = json.dumps(compact(response.json()), separators=(",", ":"))
            (data / name).write_text(body)
            files[key] = name
            report.written += 1
            report.total_bytes += len(body)
        if progress is not None:
            progress(done, len(requests), key)

    players = {
        "batter": _index("batter", profiles["batter"], s),
        "pitcher": _index("pitcher", profiles["pitcher"], s),
        "compare": _index("batter", set(hitters), s),
    }
    report.counts = {role: len(rows) for role, rows in players.items()}
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "season": season,
        "profile_min_pitches": profile_min_pitches,
        "counts": report.counts,
        "players": players,
        "files": files,
    }
    (data / MANIFEST).write_text(json.dumps(manifest, separators=(",", ":")))
    (out / "index.html").write_text(inject_meta(client.get("/").text))
    (out / ".nojekyll").write_text("")
    return report
