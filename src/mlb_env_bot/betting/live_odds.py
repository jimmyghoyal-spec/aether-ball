"""Live moneylines from The Odds API, devigged and shopped across books.

Used only to show the market's price beside the model's fair price. With no
key configured nothing is fetched and the market column stays empty; no price
is ever invented in its place.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx
import numpy as np

from mlb_env_bot.betting.market import (
    Market,
    american_to_probability,
    probability_to_american,
    profit_per_unit,
)
from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

ODDS_API_BASE_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"

TEAM_NAME_MAP: dict[str, str] = {
    "Arizona Diamondbacks": "AZ",
    "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CWS",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KC",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Oakland Athletics": "OAK",
    "Athletics": "ATH",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SD",
    "San Francisco Giants": "SF",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TB",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSH",
}


@dataclass(slots=True)
class BookQuote:
    """A moneyline quote from a specific sportsbook."""

    bookmaker: str
    home_odds: int
    away_odds: int

    @property
    def market(self) -> Market:
        return Market(home_odds=self.home_odds, away_odds=self.away_odds)


@dataclass(slots=True)
class GameOddsQuote:
    """Aggregated multi-book odds and best-price line shopping for an upcoming game."""

    home_abbr: str
    away_abbr: str
    commence_time_utc: str
    consensus_home_odds: int
    consensus_away_odds: int
    best_home_odds: int
    best_home_book: str
    best_away_odds: int
    best_away_book: str
    devig_p_home: float
    devig_p_away: float
    books: list[BookQuote] = field(default_factory=list)


MAX_FAVOURITE_ODDS = -450
MAX_UNDERDOG_ODDS = 350
MAX_BOOK_DIVERGENCE = 0.12


def _started(commence: str, as_of_time: datetime | None, matchup: str) -> bool:
    """Whether a game should be left out because it may already be under way.

    An unreadable start time counts as started: a live price beside a pre-game
    fair price is worse than no price.
    """
    if as_of_time is None:
        return False
    try:
        commence_dt = datetime.fromisoformat(commence.replace("Z", "+00:00"))
    except ValueError:
        log.warning("odds_unreadable_commence_time", matchup=matchup, commence=commence)
        return True
    if commence_dt <= as_of_time:
        log.info("skipping_in_play_or_commenced_game", matchup=matchup, commence=commence)
        return True
    return False


def _quotable(price: object) -> int | None:
    """A price as an integer moneyline, or None if it is missing or not a moneyline."""
    if not isinstance(price, int | float | str):
        return None
    try:
        odds = int(price)
        american_to_probability(odds)
    except (ValueError, OverflowError):
        return None
    return odds


def _h2h_prices(
    item: dict[str, Any], home_name: str, away_name: str, matchup: str
) -> list[tuple[str, int, int]]:
    """Every book's two-sided moneyline for one game, extremes and gaps dropped."""
    prices: list[tuple[str, int, int]] = []
    for bm in item.get("bookmakers", []):
        book = bm.get("title", bm.get("key", "Unknown"))
        for mkt in bm.get("markets", []):
            if mkt.get("key") != "h2h":
                continue
            by_name = {out.get("name"): out.get("price") for out in mkt.get("outcomes", [])}
            h_price = _quotable(by_name.get(home_name))
            a_price = _quotable(by_name.get(away_name))
            if h_price is None or a_price is None:
                log.warning("odds_quote_missing_a_side", book=book, matchup=matchup)
                continue
            in_bounds = (
                MAX_FAVOURITE_ODDS <= h_price <= MAX_UNDERDOG_ODDS
                and MAX_FAVOURITE_ODDS <= a_price <= MAX_UNDERDOG_ODDS
            )
            if not in_bounds:
                log.warning(
                    "rejected_extreme_odds_quote",
                    book=book,
                    matchup=matchup,
                    home_price=h_price,
                    away_price=a_price,
                )
                continue
            prices.append((book, h_price, a_price))
    return prices


def _best(prices: list[tuple[str, int]]) -> tuple[int, str]:
    """The price that pays most, and the book offering it. The first book wins a tie."""
    book, odds = prices[0]
    for candidate_book, candidate in prices[1:]:
        if profit_per_unit(candidate) > profit_per_unit(odds):
            book, odds = candidate_book, candidate
    return odds, book


def _quote_game(
    h_abbr: str, a_abbr: str, commence: str, prices: list[tuple[str, int, int]]
) -> GameOddsQuote | None:
    """Line-shop one game's prices into a quote, or None if every book was an outlier.

    The consensus is the median implied probability on each side, not the median
    moneyline: American odds jump from -100 to +100, so the median of -102 and
    +100 is -1, which is not a price.
    """
    median_h = float(np.median([american_to_probability(h) for _, h, _ in prices]))
    kept = []
    for book, h_price, a_price in prices:
        book_p = american_to_probability(h_price)
        if abs(book_p - median_h) > MAX_BOOK_DIVERGENCE:
            log.warning(
                "rejected_bookmaker_outlier_divergence",
                book=book,
                matchup=f"{a_abbr} @ {h_abbr}",
                book_h_prob=book_p,
                median_h_prob=median_h,
            )
            continue
        kept.append((book, h_price, a_price))
    if not kept:
        return None

    p_home = float(np.median([american_to_probability(h) for _, h, _ in kept]))
    p_away = float(np.median([american_to_probability(a) for _, _, a in kept]))
    best_h_odds, best_h_book = _best([(book, h) for book, h, _ in kept])
    best_a_odds, best_a_book = _best([(book, a) for book, _, a in kept])
    return GameOddsQuote(
        home_abbr=h_abbr,
        away_abbr=a_abbr,
        commence_time_utc=commence,
        consensus_home_odds=probability_to_american(p_home),
        consensus_away_odds=probability_to_american(p_away),
        best_home_odds=best_h_odds,
        best_home_book=best_h_book,
        best_away_odds=best_a_odds,
        best_away_book=best_a_book,
        devig_p_home=p_home / (p_home + p_away),
        devig_p_away=p_away / (p_home + p_away),
        books=[BookQuote(bookmaker=b, home_odds=h, away_odds=a) for b, h, a in kept],
    )


def parse_odds_api_response(
    data: list[dict[str, Any]],
    as_of_time: datetime | None = None,
) -> dict[tuple[str, str], GameOddsQuote]:
    """Parse raw payload from The Odds API into line-shopped GameOddsQuotes.

    A game is left out, and logged, when it may already have started, when a
    club's name is not one this module knows, or when no book quotes both sides
    within bounds. Nothing is filled in: a missing price is a missing price.
    """
    quotes: dict[tuple[str, str], GameOddsQuote] = {}

    for item in data:
        home_name = item.get("home_team", "")
        away_name = item.get("away_team", "")
        h_abbr = TEAM_NAME_MAP.get(home_name)
        a_abbr = TEAM_NAME_MAP.get(away_name)
        matchup = f"{away_name} @ {home_name}"
        if h_abbr is None or a_abbr is None:
            log.warning("odds_unknown_team", matchup=matchup)
            continue
        commence = item.get("commence_time", "")
        if _started(commence, as_of_time, matchup):
            continue
        prices = _h2h_prices(item, home_name, away_name, matchup)
        if not prices:
            continue
        quote = _quote_game(h_abbr, a_abbr, commence, prices)
        if quote is not None:
            quotes[(a_abbr, h_abbr)] = quote

    return quotes


def fetch_live_odds(
    api_key: str | None = None,
    settings: Settings | None = None,
    regions: str = "us",
    bookmakers: str = "draftkings,fanduel,betmgm,pinnacle,bovada",
    as_of_time: datetime | None = None,
) -> dict[tuple[str, str], GameOddsQuote]:
    """Fetch live MLB moneylines from The Odds API."""
    resolved = settings or get_settings()
    key = api_key if api_key is not None else getattr(resolved, "odds_api_key", "")

    if not key:
        log.info("no_odds_api_key")
        return {}

    params = {
        "apiKey": key,
        "regions": regions,
        "markets": "h2h",
        "oddsFormat": "american",
        "bookmakers": bookmakers,
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(ODDS_API_BASE_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
            return parse_odds_api_response(data, as_of_time=as_of_time)
    except Exception as exc:
        log.warning("odds_api_request_failed", error=str(exc))
        return {}
