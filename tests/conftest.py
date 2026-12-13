"""Shared fixtures. No network calls anywhere in this suite."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from mlb_env_bot.config import Settings


@pytest.fixture
def as_of() -> datetime:
    """A fixed, timezone-aware cutoff for feature computation."""
    return datetime(2026, 7, 4, 18, 5, tzinfo=UTC)


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Settings pointed at an isolated temporary data lake.

    No teardown: pytest removes tmp_path itself.
    """
    for sub in ("raw", "bronze", "silver", "gold", "models", "reference"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return Settings(
        project_root=tmp_path,
        raw_dir=Path("raw"),
        bronze_dir=Path("bronze"),
        silver_dir=Path("silver"),
        gold_dir=Path("gold"),
        model_dir=Path("models"),
        reference_dir=Path("reference"),
    )


@pytest.fixture
def fixtures_dir() -> Path:
    """Directory holding committed test fixtures."""
    return Path(__file__).parent / "fixtures"
