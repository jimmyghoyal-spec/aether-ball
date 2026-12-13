"""Archived sportsbook lines, one row per game, joined to MLB game ids.

The spreadsheet lists each game as two rows, visitor then home. Moneylines sit
on both rows. Totals follow the archive's convention: the visitor row carries
the total and the OVER price, the home row the total and the UNDER price. That
convention is checked against outcomes in ``over_price_direction`` rather than
taken on trust, because swapping it would invert every totals result while
leaving every number plausible.

The join is accepted only when the archive's final score matches MLB's.
"""

import io
from collections.abc import Hashable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.betting.market import Market
from mlb_env_bot.config import Settings
from mlb_env_bot.ingest.sbr_odds import DATASET, archive, key_for
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

SBR_TO_MLB = {
    "ARI": "AZ",
    "BRS": "BOS",
    "CUB": "CHC",
    "KAN": "KC",
    "LOS": "LAD",
    "SDG": "SD",
    "SFG": "SF",
    "SFO": "SF",
    "TAM": "TB",
    "WAS": "WSH",
}
"""The archive's club codes where they differ from MLB's.

The archive is not consistent with itself: the Dodgers are LOS in some seasons and
LAD in others, and 2020 also writes BRS, SFG and CHC beside BOS, SFO and CUB. Each
odd code was identified by its starting pitchers (BRS is Martin Perez's Boston, SFG
Johnny Cueto's San Francisco). A code missing here does not fail; it fails to join,
and the join report counts it.
"""


@dataclass(slots=True)
class MarketJoinReport:
    """How the archive's games lined up with MLB's."""

    archive_games: int = 0
    joined: int = 0
    unmatched_archive: int = 0
    score_mismatches: list[dict[Hashable, Any]] = field(default_factory=list)

    def describe(self) -> str:
        """One-line summary."""
        return (
            f"{self.joined:,} of {self.archive_games:,} archived games joined; "
            f"{self.unmatched_archive:,} unmatched; "
            f"{len(self.score_mismatches)} final-score mismatches"
        )


HEADER_VARIANTS = {"Open OU": "OpenOU", "Close OU": "CloseOU", "Run Line": "RunLine"}
"""2015-2019 sheets put a space in these headers; 2020-2021 do not. Same columns, same place."""

REQUIRED_HEADERS = (
    "Date",
    "Rot",
    "VH",
    "Team",
    "Final",
    "Open",
    "Close",
    "OpenOU",
    "Unnamed: 20",
    "CloseOU",
    "Unnamed: 22",
)


def _price(value: object) -> float:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(number) if pd.notna(number) else np.nan


def parse_sheet(body: bytes, season: int) -> pd.DataFrame:
    """One row per archived game, prices as published.

    A neutral-site game lists both clubs ``N`` (2019's Tokyo series, 2020's
    postseason bubble). It is read in sheet order, first club away; where MLB
    designated the other club home, the game fails to join and is counted, rather
    than being joined with its prices on the wrong sides.

    Raises:
        ValueError: If an expected header is missing, or the rows do not alternate
            visitor then home.
    """
    sheet = pd.read_excel(io.BytesIO(body)).rename(columns=HEADER_VARIANTS)
    missing = [name for name in REQUIRED_HEADERS if name not in sheet.columns]
    if missing:
        msg = f"{season} sheet lacks {missing}; its headers are {list(sheet.columns)}"
        raise ValueError(msg)
    if len(sheet) % 2:
        msg = f"{len(sheet)} rows cannot pair into games"
        raise ValueError(msg)
    rows: list[dict[str, object]] = []
    for index in range(0, len(sheet), 2):
        away = sheet.iloc[index]
        home = sheet.iloc[index + 1]
        listed = (away["VH"], home["VH"])
        if listed not in (("V", "H"), ("V", "N"), ("N", "N")):
            msg = f"rows {index}-{index + 1} are not a visitor/home pair"
            raise ValueError(msg)
        if pd.isna(pd.to_numeric(away["Final"], errors="coerce")) or pd.isna(
            pd.to_numeric(home["Final"], errors="coerce")
        ):
            log.warning(
                "market_line_without_a_final",
                season=season,
                date=away["Date"],
                away=away["Team"],
                home=home["Team"],
                final=str(away["Final"]),
            )
            continue
        mmdd = int(away["Date"])
        rows.append(
            {
                "official_date": date(season, mmdd // 100, mmdd % 100).isoformat(),
                "rotation": int(away["Rot"]),
                "away_team_abbr": SBR_TO_MLB.get(str(away["Team"]), str(away["Team"])),
                "home_team_abbr": SBR_TO_MLB.get(str(home["Team"]), str(home["Team"])),
                "away_final": int(away["Final"]),
                "home_final": int(home["Final"]),
                "open_ml_away": _price(away["Open"]),
                "open_ml_home": _price(home["Open"]),
                "close_ml_away": _price(away["Close"]),
                "close_ml_home": _price(home["Close"]),
                "open_total": _price(away["OpenOU"]),
                "open_over_price": _price(away["Unnamed: 20"]),
                "open_under_price": _price(home["Unnamed: 20"]),
                "close_total": _price(away["CloseOU"]),
                "close_over_price": _price(away["Unnamed: 22"]),
                "close_under_price": _price(home["Unnamed: 22"]),
            }
        )
    return pd.DataFrame(rows)


def read_season(season: int, settings: Settings | None = None) -> pd.DataFrame:
    """Parse one archived season."""
    body = archive(settings).read(DATASET, key_for(season), str(season))
    return parse_sheet(body, season)


def _devig_pair(first: float, second: float) -> tuple[float, float]:
    if not (np.isfinite(first) and np.isfinite(second)):
        return np.nan, np.nan
    try:
        return Market(home_odds=int(first), away_odds=int(second)).devig()
    except ValueError:
        return np.nan, np.nan


def add_fair_probabilities(lines: pd.DataFrame) -> pd.DataFrame:
    """Devigged closing and opening probabilities for each side."""
    out = lines.copy()
    for stage in ("open", "close"):
        home_away = [
            _devig_pair(h, a)
            for h, a in zip(out[f"{stage}_ml_home"], out[f"{stage}_ml_away"], strict=True)
        ]
        out[f"{stage}_p_home"] = [pair[0] for pair in home_away]
        over_under = [
            _devig_pair(o, u)
            for o, u in zip(out[f"{stage}_over_price"], out[f"{stage}_under_price"], strict=True)
        ]
        out[f"{stage}_p_over"] = [pair[0] for pair in over_under]
    return out


def join_to_games(
    lines: pd.DataFrame, games: pd.DataFrame
) -> tuple[pd.DataFrame, MarketJoinReport]:
    """Attach MLB game ids by date and teams, and check the final score.

    A doubleheader is two games under the same date and teams. The archive's
    rotation numbers do not follow first-pitch order, so the two are told apart
    by their final scores, which always differ. Anything left after that is
    paired in order and must still pass the score check. Games whose scores
    disagree are reported and not returned.
    """
    report = MarketJoinReport(archive_games=len(lines))
    keys = ["official_date", "home_team_abbr", "away_team_abbr"]
    right = games[
        [*keys, "game_pk", "first_pitch_utc", "home_runs_scored", "away_runs_scored"]
    ].copy()
    right["official_date"] = pd.to_datetime(right["official_date"]).dt.date.astype(str)
    left = lines.sort_values("rotation").copy()
    left["_row"] = range(len(left))
    by_score = (
        left.merge(
            right,
            left_on=[*keys, "home_final", "away_final"],
            right_on=[*keys, "home_runs_scored", "away_runs_scored"],
            how="inner",
        )
        .drop_duplicates("_row")
        .drop_duplicates("game_pk")
    )
    rest_left = left[~left["_row"].isin(by_score["_row"])].copy()
    rest_right = right[~right["game_pk"].isin(by_score["game_pk"])].sort_values("first_pitch_utc")
    rest_left["_seq"] = rest_left.groupby(keys).cumcount()
    rest_right["_seq"] = rest_right.groupby(keys).cumcount()
    by_order = rest_left.merge(rest_right, on=[*keys, "_seq"], how="inner")
    merged = pd.concat([by_score, by_order.drop(columns="_seq")], ignore_index=True)
    bad = (merged["home_final"] != merged["home_runs_scored"]) | (
        merged["away_final"] != merged["away_runs_scored"]
    )
    report.score_mismatches = merged.loc[
        bad, ["game_pk", *keys, "home_final", "home_runs_scored", "away_final", "away_runs_scored"]
    ].to_dict("records")
    good = merged.loc[~bad].drop(columns="_row")
    report.joined = len(good)
    report.unmatched_archive = len(left) - len(merged)
    return add_fair_probabilities(good), report


def over_price_direction(joined: pd.DataFrame) -> tuple[float, float]:
    """Correlation between the devigged over probability and the over hitting.

    Positive under the archive's convention, negative if over and under were
    swapped. Returns the correlation and its approximate z.
    """
    total_runs = joined["home_final"] + joined["away_final"]
    decided = joined["close_total"].notna() & (total_runs != joined["close_total"])
    frame = joined.loc[decided & joined["close_p_over"].notna()]
    went_over = (frame["home_final"] + frame["away_final"] > frame["close_total"]).astype(float)
    correlation = float(np.corrcoef(frame["close_p_over"], went_over)[0, 1])
    return correlation, correlation * float(np.sqrt(len(frame)))
