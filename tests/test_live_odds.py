"""Tests for live sportsbook odds connector, line shopping, and devigging."""

from datetime import UTC

import pytest

from mlb_env_bot.betting.live_odds import (
    BookQuote,
    fetch_live_odds,
    parse_odds_api_response,
)
from mlb_env_bot.betting.market import Market


def test_book_quote_market() -> None:
    bq = BookQuote(bookmaker="DraftKings", home_odds=-125, away_odds=+105)
    assert isinstance(bq.market, Market)
    assert bq.home_odds == -125
    assert bq.away_odds == 105


def test_parse_odds_api_response_line_shopping() -> None:
    sample_payload = [
        {
            "home_team": "New York Yankees",
            "away_team": "Boston Red Sox",
            "commence_time": "2026-09-15T23:05:00Z",
            "bookmakers": [
                {
                    "title": "DraftKings",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "New York Yankees", "price": -130},
                                {"name": "Boston Red Sox", "price": 110},
                            ],
                        }
                    ],
                },
                {
                    "title": "FanDuel",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "New York Yankees", "price": -120},
                                {"name": "Boston Red Sox", "price": 115},
                            ],
                        }
                    ],
                },
                {
                    "title": "BetMGM",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "New York Yankees", "price": -125},
                                {"name": "Boston Red Sox", "price": 105},
                            ],
                        }
                    ],
                },
            ],
        }
    ]

    quotes = parse_odds_api_response(sample_payload)
    assert ("BOS", "NYY") in quotes

    q = quotes[("BOS", "NYY")]
    assert q.home_abbr == "NYY"
    assert q.away_abbr == "BOS"

    assert q.best_home_odds == -120
    assert q.best_home_book == "FanDuel"

    assert q.best_away_odds == 115
    assert q.best_away_book == "FanDuel"

    assert q.consensus_home_odds == -125
    assert q.consensus_away_odds == 110

    assert pytest.approx(q.devig_p_home + q.devig_p_away, rel=1e-3) == 1.0
    assert q.devig_p_home > 0.50


def test_fetch_live_odds_no_key_returns_empty() -> None:
    result = fetch_live_odds(api_key="")
    assert result == {}


def test_commence_time_gate() -> None:
    from datetime import datetime

    sample_payload = [
        {
            "home_team": "Colorado Rockies",
            "away_team": "San Diego Padres",
            "commence_time": "2026-09-17T20:00:00Z",
            "bookmakers": [
                {
                    "title": "BetMGM",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Colorado Rockies", "price": 3300},
                                {"name": "San Diego Padres", "price": -5000},
                            ],
                        }
                    ],
                }
            ],
        }
    ]

    eval_after = datetime(2026, 9, 17, 21, 30, tzinfo=UTC)
    quotes = parse_odds_api_response(sample_payload, as_of_time=eval_after)
    assert ("SD", "COL") not in quotes

    eval_before = datetime(2026, 9, 17, 19, 0, tzinfo=UTC)
    quotes_before = parse_odds_api_response(sample_payload, as_of_time=eval_before)
    assert ("SD", "COL") not in quotes_before


def _game(
    home: str, away: str, books: list[tuple[str, object, object]], commence: str = ""
) -> dict:
    return {
        "home_team": home,
        "away_team": away,
        "commence_time": commence or "2026-09-15T23:05:00Z",
        "bookmakers": [
            {
                "title": title,
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": home, "price": h},
                            {"name": away, "price": a},
                        ],
                    }
                ],
            }
            for title, h, a in books
        ],
    }


def test_a_near_even_game_has_a_real_consensus_price() -> None:
    """The median of -102 and +100 as moneylines is -1, which is not a price.

    That raised inside the parse, the fetch swallowed it, and the whole slate's
    market column came back empty on any day with a near-even game.
    """
    payload = [
        _game("New York Yankees", "Boston Red Sox", [("A", -102, -108), ("B", 100, -110)]),
        _game("Chicago Cubs", "St. Louis Cardinals", [("A", -105, -105), ("B", 105, -115)]),
    ]
    quotes = parse_odds_api_response(payload)
    assert set(quotes) == {("BOS", "NYY"), ("STL", "CHC")}
    for quote in quotes.values():
        for odds in (quote.consensus_home_odds, quote.consensus_away_odds):
            assert odds <= -100 or odds >= 100
        assert quote.devig_p_home + quote.devig_p_away == pytest.approx(1.0)
        assert 0.45 < quote.devig_p_home < 0.55


def test_a_missing_price_drops_that_book_and_invents_nothing() -> None:
    payload = [
        _game(
            "New York Yankees",
            "Boston Red Sox",
            [("Complete", -130, 110), ("OneSided", -125, None), ("Garbled", -120, "n/a")],
        )
    ]
    quote = parse_odds_api_response(payload)[("BOS", "NYY")]
    assert [b.bookmaker for b in quote.books] == ["Complete"]
    assert quote.consensus_home_odds == -130
    assert quote.consensus_away_odds == 110


def test_an_unknown_club_is_skipped_not_abbreviated() -> None:
    """First-three-letters would make San Diego and San Francisco both SAN."""
    payload = [_game("San Antonio Missions", "Boston Red Sox", [("A", -130, 110)])]
    assert parse_odds_api_response(payload) == {}


def test_the_athletics_carry_the_abbreviation_the_schedule_uses() -> None:
    payload = [_game("Athletics", "Texas Rangers", [("A", 120, -140)])]
    assert ("TEX", "ATH") in parse_odds_api_response(payload)


def test_an_unreadable_start_time_is_treated_as_started() -> None:
    from datetime import datetime

    payload = [_game("New York Yankees", "Boston Red Sox", [("A", -130, 110)], "tonight")]
    now = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
    assert parse_odds_api_response(payload, as_of_time=now) == {}
    assert ("BOS", "NYY") in parse_odds_api_response(payload)


@pytest.mark.parametrize("odds", [-450, -200, -111, -110, -101, -100, 100, 101, 110, 145, 350])
def test_probability_to_american_inverts_american_to_probability(odds: int) -> None:
    from mlb_env_bot.betting.market import american_to_probability, probability_to_american

    expected = 100 if odds == -100 else odds
    assert probability_to_american(american_to_probability(odds)) == expected
