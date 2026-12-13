"""Fair odds from the win model, beside the market's price where one exists.

Nothing here recommends a bet. The model was scored against real closing
lines (``docs/MARKET_TEST_2021.md``) and lost, so a gap between its fair price
and the market's is reported as a difference of opinion, not as an edge.
"""

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from mlb_env_bot.anomaly.flags import EXTREME_PERCENTILE, MIN_HISTORY
from mlb_env_bot.backtest.market import (
    carry_residual_slope,
    flagged_totals,
    moneyline_against_close,
)
from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.ingest.open_meteo import FORECAST_FIRST_SEASON
from mlb_env_bot.models.win import load_game_frame, score, walk_forward
from mlb_env_bot.parse.market_lines import join_to_games, over_price_direction, read_season
from mlb_env_bot.storage import read_table

MARKET_TEST_DIR = "market_test"


def fair_american(probability: float) -> int | None:
    """The American price with no margin for a probability, or None at 0 or 1."""
    if not 0.0 < probability < 1.0 or math.isnan(probability):
        return None
    if probability >= 0.5:
        return -round(100.0 * probability / (1.0 - probability))
    return round(100.0 * (1.0 - probability) / probability)


def season_settings(root: Path, base: Settings | None = None) -> Settings:
    """Settings whose bronze, silver and gold point at one season's store."""
    resolved = base or get_settings()
    return resolved.model_copy(
        update={
            "bronze_dir": root / "bronze",
            "silver_dir": root / "silver",
            "gold_dir": root / "gold",
        }
    )


def market_test_path(season: int, settings: Settings | None = None) -> Path:
    """Where one season's market test is recorded."""
    resolved = settings or get_settings()
    return resolved.models / MARKET_TEST_DIR / f"{season}.json"


def run_market_test(
    season: int, store: Settings, record_to: Settings | None = None
) -> dict[str, Any]:
    """The three pre-registered tests, against one season's archived lines."""

    games = read_table("silver", "games", store)
    conditions = read_table("silver", "game_conditions", store)
    joined, join_report = join_to_games(read_season(season, store), games)
    over_r, over_z = over_price_direction(joined)
    _, flags_close = flagged_totals(joined, conditions, stage="close")
    _, flags_open = flagged_totals(joined, conditions, stage="open")
    slope = carry_residual_slope(joined, conditions)
    frame = load_game_frame(store)
    predictions = walk_forward(frame)
    own = score(predictions, frame)
    _, paired, bets = moneyline_against_close(predictions, joined)
    opening = joined.assign(
        close_p_home=joined["open_p_home"],
        close_ml_home=joined["open_ml_home"],
        close_ml_away=joined["open_ml_away"],
    )
    _, paired_open, _ = moneyline_against_close(predictions, opening)
    record = {
        "season": season,
        "join": {
            "archive_games": join_report.archive_games,
            "joined": join_report.joined,
            "unmatched_archive": join_report.unmatched_archive,
            "score_mismatches": join_report.score_mismatches,
        },
        "over_price_convention": {"r": over_r, "z": over_z},
        "t1_flags_close": {k: v.as_dict() for k, v in flags_close.items()},
        "t1_flags_open": {k: v.as_dict() for k, v in flags_open.items()},
        "t2_carry_slope": slope.as_dict(),
        "t3_win_model": own.as_dict(),
        "t3_against_close": paired.as_dict(),
        "t3_against_open": paired_open.as_dict(),
        "t3_disagreement_bets": {k: v.as_dict() for k, v in bets.items()},
    }
    path = market_test_path(season, record_to)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str))
    return record


REPLICATION_DIR = "market_replication"
MAX_SCORE_MISMATCH = 0.01
"""Share of joined games whose final score may disagree with MLB's.

Fixed in the replication's registration, from the 2021 run: suspended games and
the odd rain-shortened one are graded differently by the archive, and five in
2,420 is that. A season past one percent has a broken join and is not scored.
"""


def run_replication(seasons: list[int], store: Settings | None = None) -> dict[str, Any]:
    """The three tests on every season with archived lines, then pooled.

    Registered in ``docs/MARKET_TEST_2021.md`` before the 2015-2020 lines were
    fetched. One walk-forward over the multi-season store predicts every game;
    each season is scored on its own and the qualifying seasons are pooled by
    running the same tests on their joined lines together. T1 and T2 need the
    forecast and run only from the first season it exists.
    """
    resolved = store or get_settings()
    games = read_table("silver", "games", resolved)
    conditions = read_table("silver", "game_conditions", resolved)
    frame = load_game_frame(resolved)
    predictions = walk_forward(frame)

    per_season: dict[int, dict[str, Any]] = {}
    scored: list[pd.DataFrame] = []
    for season in seasons:
        joined, report = join_to_games(read_season(season, resolved), games)
        joined = joined.assign(line_season=season)
        mismatched = len(report.score_mismatches) / max(report.joined, 1)
        entry: dict[str, Any] = {
            "season": season,
            "join": {
                "archive_games": report.archive_games,
                "joined": report.joined,
                "unmatched_archive": report.unmatched_archive,
                "score_mismatches": report.score_mismatches,
                "mismatch_share": mismatched,
            },
        }
        if mismatched > MAX_SCORE_MISMATCH:
            entry["join_failed"] = True
            per_season[season] = entry
            continue
        entry.update(_market_tests(joined, conditions, predictions, frame, season))
        entry["forecast_tests_run"] = season >= FORECAST_FIRST_SEASON
        per_season[season] = entry
        scored.append(joined)

    pooled: dict[str, Any] = {}
    if scored:
        everything = pd.concat(scored, ignore_index=True)
        pooled = _market_tests(everything, conditions, predictions, frame, None)
        forecast = everything[everything["line_season"] >= FORECAST_FIRST_SEASON]
        if not forecast.empty:
            _, flags = flagged_totals(forecast, conditions, stage="close")
            pooled["t1_flags_close"] = {k: v.as_dict() for k, v in flags.items()}
            pooled["t2_carry_slope"] = carry_residual_slope(forecast, conditions).as_dict()
        pooled["seasons"] = [int(y) for y in sorted(everything["line_season"].unique())]

    record = {
        "design": "2015-2021 replication, multi-season store; docs/MARKET_TEST_2021.md",
        "seasons": {str(k): v for k, v in per_season.items()},
        "pooled": pooled,
    }
    folder = resolved.models / REPLICATION_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "replication.json").write_text(json.dumps(record, indent=2, default=str))
    return record


def _market_tests(
    joined: pd.DataFrame,
    conditions: pd.DataFrame,
    predictions: pd.DataFrame,
    frame: pd.DataFrame,
    season: int | None,
) -> dict[str, Any]:
    """T1 to T3 on one set of joined lines."""
    out: dict[str, Any] = {}
    if season is not None and season >= FORECAST_FIRST_SEASON:
        _, flags = flagged_totals(joined, conditions, stage="close")
        out["t1_flags_close"] = {k: v.as_dict() for k, v in flags.items()}
        out["t2_carry_slope"] = carry_residual_slope(joined, conditions).as_dict()
    own = predictions[predictions["game_pk"].isin(joined["game_pk"])]
    out["t3_win_model"] = score(own, frame).as_dict() if not own.empty else None
    _, paired, bets = moneyline_against_close(predictions, joined)
    out["t3_against_close"] = paired.as_dict()
    out["t3_disagreement_bets"] = {k: v.as_dict() for k, v in bets.items()}
    return out


def load_replication(settings: Settings | None = None) -> dict[str, Any] | None:
    """The recorded replication, or None before it has been run."""
    path = (settings or get_settings()).models / REPLICATION_DIR / "replication.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_market_tests(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Every recorded market test, oldest season first."""
    folder = (settings or get_settings()).models / MARKET_TEST_DIR
    if not folder.exists():
        return []
    return [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]


def attach_market(slate: list[dict[str, Any]], quotes: dict[tuple[str, str], Any]) -> None:
    """Add the market's devigged view to each game that has a quote, in place."""
    for game in slate:
        away, home = game["matchup"].split(" @ ")
        quote = quotes.get((away, home))
        if quote is None:
            game["market"] = None
            continue
        game["market"] = {
            "home_odds": quote.consensus_home_odds,
            "away_odds": quote.consensus_away_odds,
            "best_home": [quote.best_home_odds, quote.best_home_book],
            "best_away": [quote.best_away_odds, quote.best_away_book],
            "p_home": quote.devig_p_home,
            "books": len(quote.books),
        }
        game["model_minus_market"] = game["home_win_probability"] - quote.devig_p_home


def slate_rows(predictions: list[Any]) -> list[dict[str, Any]]:
    """Each predicted game as plain values, fair prices included."""
    rows: list[dict[str, Any]] = []
    for prediction in predictions:
        row = prediction.as_dict()
        p = row["home_win_probability"]
        row["fair_home"] = fair_american(p)
        row["fair_away"] = fair_american(1.0 - p)
        rows.append(row)
    return rows


def flag_for(
    park_id: str | None, carry: float | None, settings: Settings | None = None
) -> str | None:
    """Whether a forecast carry is in the top or bottom tenth of its park's history."""

    if park_id is None or carry is None:
        return None
    conditions = read_table("silver", "game_conditions", settings or get_settings())
    history = pd.to_numeric(
        conditions.loc[conditions["park_id"] == park_id, "fc_carry_index"], errors="coerce"
    ).dropna()
    if len(history) < MIN_HISTORY:
        return None
    percentile = float((history < carry).mean())
    if percentile >= 1.0 - EXTREME_PERCENTILE:
        return "carries"
    if percentile <= EXTREME_PERCENTILE:
        return "holds up"
    return None
