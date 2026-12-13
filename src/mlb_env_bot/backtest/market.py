"""Scoring the system against real closing prices.

The design is fixed in ``docs/MARKET_TEST_2021.md`` and was committed before
any line was joined to a prediction. Every function here implements one test
from that document as written. A z score is measured against the market's own
devigged probability, so a side the market already priced correctly scores
zero however often it wins.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from mlb_env_bot.anomaly.flags import FIXED_ROOF, flag_games
from mlb_env_bot.betting.market import profit_per_unit

CLOSED_ROOFS = ("retractable_closed", FIXED_ROOF)


@dataclass(frozen=True, slots=True)
class BetScore:
    """Bets on one side of a market, scored against its own price."""

    label: str
    bets: int
    wins: int
    expected_wins: float
    z: float
    units: float
    roi: float

    def as_dict(self) -> dict[str, object]:
        """Plain values for JSON."""
        return asdict(self)

    def describe(self) -> str:
        """One line."""
        return (
            f"{self.label:<22} {self.bets:>5} bets  {self.wins:>4} won  "
            f"{self.expected_wins:>7.1f} priced  z {self.z:+.2f}  "
            f"{self.units:+7.2f} units  ROI {self.roi:+.1%}"
        )


def score_bets(label: str, won: pd.Series, price: pd.Series, fair: pd.Series) -> BetScore:
    """Score a set of bets: outcome, American price paid, devigged probability."""
    frame = pd.DataFrame({"won": won, "price": price, "fair": fair}).dropna()
    n = len(frame)
    if n == 0:
        return BetScore(label, 0, 0, 0.0, float("nan"), 0.0, float("nan"))
    wins = int(frame["won"].sum())
    expected = float(frame["fair"].sum())
    variance = float((frame["fair"] * (1.0 - frame["fair"])).sum())
    z = (wins - expected) / np.sqrt(variance) if variance > 0 else float("nan")
    payout = frame["price"].astype(int).map(profit_per_unit)
    units = float(np.where(frame["won"].astype(bool), payout, -1.0).sum())
    return BetScore(label, n, wins, expected, float(z), units, units / n)


def flagged_totals(
    joined: pd.DataFrame, conditions: pd.DataFrame, *, stage: str = "close"
) -> tuple[pd.DataFrame, dict[str, BetScore]]:
    """T1: over on "carries", under on "holds up", at one stage's total and price.

    Pushes are excluded. A flag stands only if the roof was open on the day.
    """
    report = flag_games(conditions)
    if report.flags.empty:
        return report.flags, {}
    flags = report.flags.merge(conditions[["game_pk", "roof_state"]], on="game_pk", how="left")
    flags = flags[~flags["roof_state"].isin(CLOSED_ROOFS)]
    frame = flags.merge(joined, on="game_pk", how="inner", suffixes=("", "_line"))
    total = frame["home_final"] + frame["away_final"]
    line = frame[f"{stage}_total"]
    frame = frame.assign(total_runs=total).loc[line.notna() & (total != line)].copy()
    over = frame["direction"] == "carries"
    frame["side"] = np.where(over, "over", "under")
    frame["won"] = np.where(
        over,
        frame["total_runs"] > frame[f"{stage}_total"],
        frame["total_runs"] < frame[f"{stage}_total"],
    )
    frame["price"] = np.where(over, frame[f"{stage}_over_price"], frame[f"{stage}_under_price"])
    frame["fair"] = np.where(over, frame[f"{stage}_p_over"], 1.0 - frame[f"{stage}_p_over"])
    scores = {
        "all": score_bets(f"all flags ({stage})", frame["won"], frame["price"], frame["fair"]),
        "carries": score_bets(
            f"carries -> over ({stage})",
            frame.loc[over, "won"],
            frame.loc[over, "price"],
            frame.loc[over, "fair"],
        ),
        "holds_up": score_bets(
            f"holds up -> under ({stage})",
            frame.loc[~over, "won"],
            frame.loc[~over, "price"],
            frame.loc[~over, "fair"],
        ),
    }
    return frame, scores


@dataclass(frozen=True, slots=True)
class Slope:
    """Ordinary least squares of a residual on one regressor."""

    n: int
    slope: float
    standard_error: float
    z: float
    intercept: float
    mean_residual: float

    def as_dict(self) -> dict[str, object]:
        """Plain values for JSON."""
        return asdict(self)


def ols_slope(x: pd.Series, y: pd.Series) -> Slope:
    """Slope, its standard error, and z."""
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(frame)
    xc = frame["x"] - frame["x"].mean()
    slope = float((xc * frame["y"]).sum() / (xc**2).sum())
    intercept = float(frame["y"].mean() - slope * frame["x"].mean())
    residual = frame["y"] - (intercept + slope * frame["x"])
    sigma2 = float((residual**2).sum() / (n - 2))
    se = float(np.sqrt(sigma2 / (xc**2).sum()))
    return Slope(n, slope, se, slope / se, intercept, float(frame["y"].mean()))


def carry_residual_slope(joined: pd.DataFrame, conditions: pd.DataFrame) -> Slope:
    """T2: runs minus the closing total, regressed on the forecast carry index.

    Open-air and open-roof games only. Zero slope means the market prices the
    forecast air in full.
    """
    frame = joined.merge(
        conditions[["game_pk", "fc_carry_index", "roof_state"]], on="game_pk", how="inner"
    )
    frame = frame[~frame["roof_state"].isin(CLOSED_ROOFS)]
    residual = frame["home_final"] + frame["away_final"] - frame["close_total"]
    return ols_slope(frame["fc_carry_index"], residual)


@dataclass(frozen=True, slots=True)
class PairedLogLoss:
    """Model against the devigged closing price on the same games."""

    games: int
    model_log_loss: float
    market_log_loss: float
    difference: float
    standard_error: float
    z: float

    def as_dict(self) -> dict[str, object]:
        """Plain values for JSON."""
        return asdict(self)


def _log_loss(p: pd.Series, y: pd.Series) -> pd.Series:
    clipped = p.clip(1e-6, 1 - 1e-6)
    out: pd.Series = -(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
    return out


def moneyline_against_close(
    predictions: pd.DataFrame, joined: pd.DataFrame, *, threshold: float = 0.04
) -> tuple[pd.DataFrame, PairedLogLoss, dict[str, BetScore]]:
    """T3: the win model's log loss against the closing price, paired by game.

    A positive difference means the model was better. The subset bet is the
    side the model rates higher than the market, where they differ by at least
    ``threshold``, at the closing price.
    """
    frame = predictions.merge(joined, on="game_pk", how="inner", suffixes=("", "_line"))
    frame = frame[frame["close_p_home"].notna()].copy()
    frame["home_won"] = (frame["home_final"] > frame["away_final"]).astype(float)
    model = _log_loss(frame["p_home"], frame["home_won"])
    market = _log_loss(frame["close_p_home"], frame["home_won"])
    gain = market - model
    n = len(frame)
    se = float(gain.std(ddof=1) / np.sqrt(n))
    paired = PairedLogLoss(
        n,
        float(model.mean()),
        float(market.mean()),
        float(gain.mean()),
        se,
        float(gain.mean() / se) if se > 0 else float("nan"),
    )
    gap = frame["p_home"] - frame["close_p_home"]
    frame["gap"] = gap
    pick_home = gap >= threshold
    pick_away = gap <= -threshold
    home = frame[pick_home]
    away = frame[pick_away]
    won = pd.concat([home["home_won"] == 1, away["home_won"] == 0])
    price = pd.concat([home["close_ml_home"], away["close_ml_away"]])
    fair = pd.concat([home["close_p_home"], 1.0 - away["close_p_home"]])
    bets = {
        "disagree": score_bets(f"model vs close >= {threshold:.2f}", won, price, fair),
        "home": score_bets(
            "  backing home", home["home_won"] == 1, home["close_ml_home"], home["close_p_home"]
        ),
        "away": score_bets(
            "  backing away",
            away["home_won"] == 0,
            away["close_ml_away"],
            1.0 - away["close_p_home"],
        ),
    }
    return frame, paired, bets
