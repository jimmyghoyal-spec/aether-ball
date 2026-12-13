"""Source adapters. Write to data/raw/ only, exactly as received.

Raw responses are gzipped and never modified (CLAUDE.md rule 6). Parsing to
bronze is a separate, re-runnable step so a parser bug found in month four is
fixed by reprocessing rather than re-scraping.

Rate limits are hard ceilings on undocumented public APIs, enforced by
RateLimiter rather than by remembering to sleep:

    MLB Stats API     2 req/s
    Baseball Savant   1 req/s
    Open-Meteo        1 req/s
"""

from mlb_env_bot.ingest.base import RateLimiter, RawArchive, RawRecord

__all__ = ["RateLimiter", "RawArchive", "RawRecord"]
