"""The moneyline arithmetic, the closing-line archive, and scoring against it.

The arithmetic is the part that is easy to get subtly wrong and impossible to
notice: an inverted devig, or a break-even rate that omits the margin. The
archive parser carries one convention that would invert every totals result if
it were backwards, and it is pinned here.
"""

import io

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.backtest.market import ols_slope, score_bets
from mlb_env_bot.betting.market import (
    Market,
    american_to_decimal,
    american_to_probability,
    break_even_rate,
    profit_per_unit,
)
from mlb_env_bot.betting.odds import fair_american
from mlb_env_bot.parse.market_lines import join_to_games, parse_sheet


@pytest.mark.parametrize(
    ("odds", "expected"),
    [
        (-110, 110 / 210),
        (100, 0.5),
        (-100, 0.5),
        (200, 1 / 3),
        (-200, 2 / 3),
        (150, 0.4),
    ],
)
def test_american_to_probability(odds: int, expected: float) -> None:
    """Both signs convert to the implied probability."""
    assert american_to_probability(odds) == pytest.approx(expected)


@pytest.mark.parametrize("odds", [0, 50, -50, 99, -99])
def test_invalid_moneylines_are_refused(odds: int) -> None:
    """Nothing strictly inside -100..100 is a moneyline.

    Silently accepting one would produce a probability outside [0, 1] and every
    downstream number would be nonsense while still printing.
    """
    with pytest.raises(ValueError, match="not a valid American moneyline"):
        american_to_probability(odds)


def test_decimal_and_profit_agree() -> None:
    """Decimal odds are profit plus the returned stake."""
    for odds in (-250, -110, 100, 145, 900):
        assert american_to_decimal(odds) == pytest.approx(profit_per_unit(odds) + 1.0)


def test_break_even_is_the_implied_probability() -> None:
    """A price's break-even win rate is exactly what it implies.

    At -110 that is 52.38%, which is why a 50/50 coin loses money.
    """
    assert break_even_rate(-110) == pytest.approx(110 / 210, abs=5e-5)
    assert break_even_rate(100) == pytest.approx(0.5)


def test_devig_sums_to_one_and_preserves_order() -> None:
    """Devigging normalises without reordering the two sides."""
    market = Market(home_odds=-150, away_odds=130)
    home, away = market.devig()

    assert home + away == pytest.approx(1.0)
    assert home > away
    assert home < market.raw_home


def test_a_balanced_market_devigs_to_even() -> None:
    """-110 both ways is a coin flip once the margin comes out.

    The raw implied probabilities sum to 1.0476. Treating either 0.524 as the
    market's view manufactures 2.4 points of edge out of the bookmaker's margin.
    """
    market = Market(home_odds=-110, away_odds=-110)
    home, away = market.devig()

    assert market.overround == pytest.approx(0.0476, abs=5e-4)
    assert home == pytest.approx(0.5)
    assert away == pytest.approx(0.5)


def test_overround_is_positive_on_any_real_market() -> None:
    """The margin is how the book makes money; it is never negative here."""
    for home, away in ((-110, -110), (-200, 170), (-350, 280), (120, -140)):
        assert Market(home_odds=home, away_odds=away).overround > 0.0


def test_fair_american_round_trips_through_the_implied_probability() -> None:
    for p in (0.25, 0.4, 0.5, 0.6, 0.75):
        odds = fair_american(p)
        assert odds is not None
        assert american_to_probability(odds) == pytest.approx(p, abs=0.003)


def test_fair_american_refuses_certainty() -> None:
    assert fair_american(0.0) is None
    assert fair_american(1.0) is None
    assert fair_american(float("nan")) is None


def _sheet() -> bytes:
    rows = [
        [
            401,
            901,
            "V",
            "NYY",
            "R",
            1,
            2,
            3,
            0,
            0,
            0,
            0,
            0,
            0,
            3,
            120,
            125,
            1.5,
            -170,
            8.5,
            -110,
            8.5,
            -105,
        ],
        [
            401,
            902,
            "H",
            "BOS",
            "L",
            0,
            1,
            0,
            0,
            1,
            0,
            0,
            0,
            0,
            2,
            -130,
            -135,
            -1.5,
            150,
            8.5,
            -110,
            8.5,
            -115,
        ],
        [
            401,
            903,
            "V",
            "SFO",
            "R",
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            105,
            100,
            1.5,
            -190,
            7.0,
            -110,
            7.5,
            100,
        ],
        [
            401,
            904,
            "H",
            "SDG",
            "R",
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            4,
            -115,
            -110,
            -1.5,
            165,
            7.0,
            -110,
            7.5,
            -120,
        ],
    ]
    columns = [
        "Date",
        "Rot",
        "VH",
        "Team",
        "Pitcher",
        "1st",
        "2nd",
        "3rd",
        "4th",
        "5th",
        "6th",
        "7th",
        "8th",
        "9th",
        "Final",
        "Open",
        "Close",
        "RunLine",
        "Unnamed: 18",
        "OpenOU",
        "Unnamed: 20",
        "CloseOU",
        "Unnamed: 22",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    return buffer.getvalue()


def test_the_archive_parses_one_row_per_game_with_mlb_codes() -> None:
    lines = parse_sheet(_sheet(), 2021)
    assert len(lines) == 2
    first = lines.iloc[0]
    assert first["official_date"] == "2021-04-01"
    assert (first["away_team_abbr"], first["home_team_abbr"]) == ("NYY", "BOS")
    assert (first["close_ml_away"], first["close_ml_home"]) == (125, -135)
    assert lines.iloc[1]["away_team_abbr"] == "SF"
    assert lines.iloc[1]["home_team_abbr"] == "SD"


def _edited(edit) -> bytes:  # type: ignore[no-untyped-def]
    frame = pd.read_excel(io.BytesIO(_sheet()))
    frame = edit(frame)
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    return buffer.getvalue()


def test_2015_to_2019_headers_carry_a_space_and_still_parse() -> None:
    body = _edited(
        lambda f: f.rename(
            columns={"OpenOU": "Open OU", "CloseOU": "Close OU", "RunLine": "Run Line"}
        )
    )
    assert parse_sheet(body, 2017).iloc[0]["close_total"] == 8.5


def test_a_missing_header_is_named_not_a_key_error() -> None:
    body = _edited(lambda f: f.drop(columns=["CloseOU"]))
    with pytest.raises(ValueError, match="CloseOU"):
        parse_sheet(body, 2021)


def test_a_game_with_no_final_is_dropped() -> None:
    """2016 lists NYM at PIT on 6 June with prices and "NL" for a score."""

    def no_final(frame: pd.DataFrame) -> pd.DataFrame:
        frame["Final"] = frame["Final"].astype(object)
        frame.loc[[2, 3], "Final"] = "NL"
        return frame

    lines = parse_sheet(_edited(no_final), 2016)
    assert len(lines) == 1
    assert lines.iloc[0]["away_team_abbr"] == "NYY"


def test_the_archives_odd_club_codes_map_to_mlbs() -> None:
    def recode(frame: pd.DataFrame) -> pd.DataFrame:
        frame.loc[0, "Team"] = "LOS"
        frame.loc[1, "Team"] = "BRS"
        frame.loc[2, "Team"] = "SFG"
        return frame

    lines = parse_sheet(_edited(recode), 2020)
    assert (lines.iloc[0]["away_team_abbr"], lines.iloc[0]["home_team_abbr"]) == ("LAD", "BOS")
    assert lines.iloc[1]["away_team_abbr"] == "SF"


def test_a_neutral_site_pair_is_read_in_sheet_order() -> None:
    def neutral(frame: pd.DataFrame) -> pd.DataFrame:
        frame.loc[[0, 1], "VH"] = "N"
        return frame

    first = parse_sheet(_edited(neutral), 2019).iloc[0]
    assert (first["away_team_abbr"], first["home_team_abbr"]) == ("NYY", "BOS")


def test_the_visitor_row_carries_the_over_price() -> None:
    first = parse_sheet(_sheet(), 2021).iloc[0]
    assert first["close_total"] == 8.5
    assert first["close_over_price"] == -105
    assert first["close_under_price"] == -115


def _games() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_pk": [1, 2],
            "official_date": ["2021-04-01", "2021-04-01"],
            "home_team_abbr": ["BOS", "SD"],
            "away_team_abbr": ["NYY", "SF"],
            "first_pitch_utc": ["2021-04-01T17:00:00Z", "2021-04-01T20:00:00Z"],
            "home_runs_scored": [2, 4],
            "away_runs_scored": [3, 1],
        }
    )


def test_the_join_requires_the_final_score_to_match() -> None:
    lines = parse_sheet(_sheet(), 2021)
    _, report = join_to_games(lines, _games())
    assert report.joined == 2
    assert not report.score_mismatches
    games = _games()
    games.loc[1, "home_runs_scored"] = 5
    _, report = join_to_games(lines, games)
    assert report.joined == 1
    assert [m["game_pk"] for m in report.score_mismatches] == [2]


def test_a_doubleheader_is_told_apart_by_its_score() -> None:
    lines = parse_sheet(_sheet(), 2021)
    lines = pd.concat([lines.iloc[[0]], lines.iloc[[0]]], ignore_index=True)
    lines.loc[1, ["rotation", "away_final", "home_final"]] = [905, 0, 6]
    games = pd.DataFrame(
        {
            "game_pk": [10, 11],
            "official_date": ["2021-04-01"] * 2,
            "home_team_abbr": ["BOS"] * 2,
            "away_team_abbr": ["NYY"] * 2,
            "first_pitch_utc": ["2021-04-01T17:00:00Z", "2021-04-01T22:00:00Z"],
            "home_runs_scored": [6, 2],
            "away_runs_scored": [0, 3],
        }
    )
    joined, report = join_to_games(lines, games)
    assert report.joined == 2
    assert not report.score_mismatches
    assert dict(zip(joined["rotation"], joined["game_pk"], strict=True)) == {901: 11, 905: 10}


def test_a_side_priced_correctly_scores_zero_however_often_it_wins() -> None:
    won = pd.Series([True] * 60 + [False] * 40)
    price = pd.Series([-150] * 100)
    fair = pd.Series([0.6] * 100)
    result = score_bets("x", won, price, fair)
    assert result.z == pytest.approx(0.0)
    assert result.roi < 0.01


def test_score_bets_pays_at_the_price() -> None:
    result = score_bets("x", pd.Series([True, False]), pd.Series([150, 150]), pd.Series([0.4, 0.4]))
    assert result.units == pytest.approx(1.5 - 1.0)


def test_ols_slope_recovers_a_known_line() -> None:
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(100, 4, 2000))
    y = 0.05 * x + rng.normal(0, 0.1, 2000)
    fit = ols_slope(x, y)
    assert fit.slope == pytest.approx(0.05, abs=0.002)
    assert fit.z > 10
