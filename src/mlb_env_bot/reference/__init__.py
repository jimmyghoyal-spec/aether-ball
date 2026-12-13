"""The stadium reference table: build, load, validate.

Hand-curated, human-verified ground truth (CLAUDE.md). The build step turns an
archived API response into a candidate table; a person reviews and commits it.
Nothing downstream writes here.
"""

from mlb_env_bot.reference.stadiums import (
    build_from_archive,
    load_stadiums,
    validate_stadiums,
    write_stadiums,
)

__all__ = [
    "build_from_archive",
    "load_stadiums",
    "validate_stadiums",
    "write_stadiums",
]
