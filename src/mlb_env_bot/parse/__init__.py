"""Raw JSON to typed rows.

Parsing is kept apart from fetching so a parser bug found in month four is a
reprocess, not a re-scrape (CLAUDE.md rule 6). Nothing here issues a request.

Three rules hold throughout:

  * An unrecognised code yields ``None`` and is logged. It is never mapped to
    the nearest familiar value, and never defaulted.
  * The raw string is carried alongside anything parsed out of it, so a bad
    parse is recoverable without going back to the archive.
  * A count of zero and an absent value are different, and stay different.
"""

from mlb_env_bot.parse.weather import (
    RoofState,
    WeatherReading,
    WindReading,
    infer_roof_state,
    parse_weather,
    parse_wind,
)

__all__ = [
    "RoofState",
    "WeatherReading",
    "WindReading",
    "infer_roof_state",
    "parse_weather",
    "parse_wind",
]
