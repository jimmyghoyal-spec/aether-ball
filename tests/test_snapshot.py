"""The static copy of the dashboard published to GitHub Pages.

The page and the builder must agree on how a request becomes a key, or every
lookup misses and the published site says "runs locally" for views it holds.
"""

import json
import re
from pathlib import Path

import pytest

from mlb_env_bot.dashboard import snapshot
from mlb_env_bot.dashboard.snapshot import (
    IGNORED_PARAMS,
    META_TAG,
    compact,
    inject_meta,
    snapshot_key,
)

PAGE = Path(snapshot.__file__).parent / "static" / "index.html"


def test_key_sorts_parameters_and_drops_empty_ones() -> None:
    """The page sets parameters in whatever order its code happens to."""
    assert (
        snapshot_key("/api/splits", {"stat": "avg", "team": "", "condition": "temp_f"})
        == "/api/splits?condition=temp_f&stat=avg"
    )
    assert snapshot_key("/api/overview", {}) == "/api/overview"


def test_profile_key_ignores_the_metric() -> None:
    """The payload is the same whichever metric leads, so one file serves all nine."""
    a = snapshot_key(
        "/api/pitch-profile", {"player": "1", "role": "batter", "hand": "all", "metric": "xwoba"}
    )
    b = snapshot_key(
        "/api/pitch-profile", {"player": "1", "role": "batter", "hand": "all", "metric": "woba"}
    )
    assert a == b == "/api/pitch-profile?hand=all&player=1&role=batter"


def test_page_ignores_the_same_parameters_as_the_builder() -> None:
    """A parameter ignored on one side only makes every lookup of that view miss."""
    source = PAGE.read_text()
    match = re.search(r"const SNAPSHOT_IGNORED = (\{[^;]*\});", source)
    assert match is not None
    page_ignored = json.loads(match.group(1))
    assert {k: set(v) for k, v in page_ignored.items()} == {
        k: set(v) for k, v in IGNORED_PARAMS.items()
    }


def test_every_fixed_view_is_one_the_page_requests() -> None:
    """A published view the page never asks for is dead weight; one it asks for and
    the builder skips is a hole."""
    source = PAGE.read_text()
    for path in snapshot.FIXED_VIEWS:
        assert f'"{path}"' in source, path


def test_rounding_keeps_tiny_values() -> None:
    """Significant figures, not decimal places: a p-value of 5e-12 is not zero."""
    assert compact({"p": 4.791710874751656e-12, "z": 6.9116137466359655}) == {
        "p": 4.79171e-12,
        "z": 6.91161,
    }
    assert compact([float("nan"), 1, "x"]) == [None, 1, "x"]


def test_marker_goes_in_once() -> None:
    """The page reads files instead of the API only when the marker is present."""
    html = '<head>\n<meta charset="utf-8">\n<title>x</title>'
    marked = inject_meta(html)
    assert marked.count(META_TAG) == 1
    assert inject_meta(marked) == marked


def test_marker_needs_an_anchor() -> None:
    """Silently publishing a page that calls a missing API would look like an outage."""
    with pytest.raises(ValueError, match="charset"):
        inject_meta("<head><title>x</title></head>")


def test_build_refuses_a_directory_that_is_not_a_site(tmp_path: Path) -> None:
    """An earlier build is replaced; anything else is someone's files."""
    (tmp_path / "notes.txt").write_text("keep me")
    with pytest.raises(FileExistsError):
        snapshot._prepare(tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "keep me"


def test_pairs_are_stored_in_one_order() -> None:
    """The page flips a pair it cannot find, so storing both orders is waste."""
    requests = list(snapshot._requests({}, None, {"batter": set(), "pitcher": set()}, [30, 10, 20]))
    compares = [p for path, p in requests if path == "/api/compare"]
    assert [(int(p["a"]), int(p["b"])) for p in compares] == [(10, 20), (10, 30), (20, 30)]
