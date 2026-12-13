"""Paths and settings. The only module that reads the environment.

physics/ must never import this (CLAUDE.md rule 4) -- that boundary is
enforced by tests/test_physics_purity.py.
"""

from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    """Repository root, resolved from this file's location."""
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings. Override any field with an ``ENVBOT_`` prefixed var."""

    model_config = SettingsConfigDict(
        env_prefix="ENVBOT_",
        env_file=".env",
        extra="ignore",
    )

    project_root: Path = Field(default_factory=_project_root)

    raw_dir: Path = Field(default=Path("data/raw"))
    bronze_dir: Path = Field(default=Path("data/bronze"))
    silver_dir: Path = Field(default=Path("data/silver"))
    gold_dir: Path = Field(default=Path("data/gold"))
    model_dir: Path = Field(default=Path("data/models"))
    reference_dir: Path = Field(default=Path("reference"))

    mlb_stats_api_rps: float = 2.0
    baseball_savant_rps: float = 1.0
    open_meteo_rps: float = 1.0

    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8787

    season: int = Field(default_factory=lambda: datetime.now(UTC).year)
    """The season every command works on unless told otherwise.

    The current year, not a pinned one. Twelve CLI commands used to default to
    2026 while the scheduled job defaulted to the current year, so in 2027 a
    manual backfill would silently fetch 2026 and report success.
    """

    abs_regime_start_season: int = 2026
    """First season of league-wide ABS challenge. Umpire and framing models
    train on this season forward separately, or carry a regime indicator."""

    min_sample_pa: int = 50
    """Default minimum plate appearances before a conditional split is shown
    without a small-sample warning. Splits below this are still computed and
    still returned -- they are labelled, not hidden."""

    odds_api_key: str = ""
    """The Odds API key for live sportsbook moneylines. Set via ENVBOT_ODDS_API_KEY."""

    def path(self, relative: Path) -> Path:
        """Resolve a configured relative path against the project root."""
        return relative if relative.is_absolute() else self.project_root / relative

    @property
    def raw(self) -> Path:
        """Absolute path to data/raw."""
        return self.path(self.raw_dir)

    @property
    def bronze(self) -> Path:
        """Absolute path to data/bronze."""
        return self.path(self.bronze_dir)

    @property
    def silver(self) -> Path:
        """Absolute path to data/silver."""
        return self.path(self.silver_dir)

    @property
    def gold(self) -> Path:
        """Absolute path to data/gold."""
        return self.path(self.gold_dir)

    @property
    def models(self) -> Path:
        """Absolute path to data/models."""
        return self.path(self.model_dir)

    @property
    def reference(self) -> Path:
        """Absolute path to reference/."""
        return self.path(self.reference_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
