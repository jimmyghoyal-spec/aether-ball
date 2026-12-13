"""Historical opening and closing lines, archived verbatim.

sportsbookreviewsonline.com published one spreadsheet per MLB season and
stopped after 2021. It is the only free source of real sportsbook prices for a
season this project has also archived, which makes it the only way to test the
system against a market it did not build.
"""

import httpx

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.ingest.base import RawArchive, RawRecord
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

SOURCE = "sbr_odds"
DATASET = "mlb"
URL = (
    "https://www.sportsbookreviewsonline.com/wp-content/uploads/"
    "sportsbookreviewsonline_com_737/mlb-odds-{season}.xlsx"
)
FIRST_SEASON = 2010
LAST_SEASON = 2021
SPREADSHEET = "spreadsheetml"


def archive(settings: Settings | None = None) -> RawArchive:
    """The raw archive for this source."""
    return RawArchive(SOURCE, settings or get_settings(), suffix=".xlsx")


def key_for(season: int) -> str:
    """Archive key for one season's spreadsheet."""
    return f"mlb-odds-{season}"


def fetch_season(
    season: int,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> RawRecord:
    """Archive one season's spreadsheet, or return the copy already held.

    Raises:
        ValueError: If the season is outside what the source publishes, or the
            response is not a spreadsheet.
    """
    if not FIRST_SEASON <= season <= LAST_SEASON:
        msg = f"the archive publishes {FIRST_SEASON}-{LAST_SEASON}, not {season}"
        raise ValueError(msg)
    store = archive(settings)
    key = key_for(season)
    if store.exists(DATASET, key, str(season)):
        return store.write(DATASET, key, store.read(DATASET, key, str(season)), str(season))
    owned = client is None
    http = client or httpx.Client(timeout=60.0, follow_redirects=True)
    try:
        response = http.get(URL.format(season=season))
        response.raise_for_status()
    finally:
        if owned:
            http.close()
    if SPREADSHEET not in response.headers.get("content-type", ""):
        msg = f"{season}: expected a spreadsheet, got {response.headers.get('content-type')}"
        raise ValueError(msg)
    log.info("sbr_odds_fetched", season=season, bytes=len(response.content))
    return store.write(DATASET, key, response.content, str(season))
