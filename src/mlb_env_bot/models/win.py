"""Home win probability from what is known before first pitch.

Three inputs, each already leak-tested: the posted lineup's on-base and
slugging to date, the starter's strikeout-minus-walk rate and contact quality
allowed to date, and each club's record on earlier dates. Home field is the
intercept. Nothing else, because every input added after Phase 7 that was
audited read the future somewhere.

A logistic regression rather than a boosted model: about 2,400 games a season
is too few for trees to beat a linear fit on a handful of differences, and a
linear model's coefficients can be read.

Individual rates are regressed toward the league before they are averaged.
The league figure is taken from the training rows only, so it is known at the
time of the fit.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.features.team_form import team_form_table
from mlb_env_bot.models.train import git_sha, working_tree_dirty
from mlb_env_bot.storage import read_table

NAME = "win"
BATTER_REGRESSION_PA = 200.0
PITCHER_REGRESSION_BATTERS = 150.0
PITCHER_REGRESSION_BALLS = 100.0
REFIT_DAYS = 14
MIN_TRAIN_GAMES = 300
L2_PENALTY = 1.0
LINEUP_SIZE = 9

RATES: dict[str, tuple[str, str]] = {
    "lineup_obp": ("batter_obp_prior", "batter_prior_pa"),
    "lineup_slg": ("batter_slg_prior", "batter_prior_pa"),
    "starter_k_bb": ("pitcher_k_bb_prior", "pitcher_prior_batters"),
    "starter_xwoba": ("pitcher_xwoba_prior", "pitcher_prior_batted_balls"),
}
REGRESSION = {
    "lineup_obp": BATTER_REGRESSION_PA,
    "lineup_slg": BATTER_REGRESSION_PA,
    "starter_k_bb": PITCHER_REGRESSION_BATTERS,
    "starter_xwoba": PITCHER_REGRESSION_BALLS,
}
FEATURES = (
    "d_lineup_obp",
    "d_lineup_slg",
    "d_starter_k_bb",
    "d_starter_xwoba",
    "d_team_win_pct",
    "d_team_run_diff",
)


def _weights(values: pd.Series, counts: pd.Series, k: float) -> pd.DataFrame:
    n = pd.to_numeric(counts, errors="coerce").fillna(0.0)
    v = pd.to_numeric(values, errors="coerce")
    w = (n / (n + k)).where(v.notna(), 0.0)
    return pd.DataFrame(
        {
            "a": (w * v.fillna(0.0)),
            "b": 1.0 - w,
            "vn": (v.fillna(0.0) * n).where(v.notna(), 0.0),
            "n": n.where(v.notna(), 0.0),
        }
    )


def _side_sums(frame: pd.DataFrame, key: str, values: str, counts: str) -> pd.DataFrame:
    parts = _weights(frame[values], frame[counts], REGRESSION[key])
    parts["game_pk"] = frame["game_pk"].to_numpy()
    parts["side"] = frame["side"].to_numpy()
    summed = parts.groupby(["game_pk", "side"], as_index=False)[["a", "b", "vn", "n"]].sum()
    wide = summed.pivot_table(
        index="game_pk", columns="side", values=["a", "b", "vn", "n"], aggfunc="sum"
    )
    wide.columns = [f"{pair[1]}_{key}_{pair[0]}" for pair in wide.columns]
    expected = [
        f"{side}_{key}_{part}" for side in ("home", "away") for part in ("a", "b", "vn", "n")
    ]
    return wide.reindex(columns=expected).reset_index()


def starters_from_plays(plate_appearances: pd.DataFrame) -> pd.DataFrame:
    """The pitcher who faced the first batter of each half of the first inning."""
    first = (
        plate_appearances[plate_appearances["inning"] == 1]
        .sort_values("at_bat_index")
        .groupby(["game_pk", "is_top_inning"], as_index=False)
        .first()
    )
    first["side"] = np.where(first["is_top_inning"].astype(bool), "home", "away")
    return first[["game_pk", "side", "pitcher_id"]]


def game_frame(
    games: pd.DataFrame,
    starters: pd.DataFrame,
    lineups: pd.DataFrame,
    batter_game: pd.DataFrame,
    pitcher_game: pd.DataFrame,
) -> pd.DataFrame:
    """One row per game: the regression sums for each side, team form, outcome.

    ``starters`` has game_pk, side and pitcher_id. ``lineups`` has game_pk,
    side and player_id for the nine who started.
    """
    out = games[
        [
            "game_pk",
            "season",
            "official_date",
            "home_team_id",
            "away_team_id",
            "home_team_abbr",
            "away_team_abbr",
            "home_runs_scored",
            "away_runs_scored",
        ]
    ].copy()
    out["official_date"] = pd.to_datetime(out["official_date"]).dt.date.astype(str)

    batting = lineups[["game_pk", "side", "player_id"]].merge(
        batter_game.rename(columns={"batter_id": "player_id"}),
        on=["game_pk", "player_id"],
        how="left",
    )
    for key in ("lineup_obp", "lineup_slg"):
        values, counts = RATES[key]
        out = out.merge(_side_sums(batting, key, values, counts), on="game_pk", how="left")

    pitching = starters.merge(pitcher_game, on=["game_pk", "pitcher_id"], how="left")
    pitching["pitcher_k_bb_prior"] = pd.to_numeric(
        pitching["pitcher_k_rate_prior"], errors="coerce"
    ) - pd.to_numeric(pitching["pitcher_bb_rate_prior"], errors="coerce")
    for key in ("starter_k_bb", "starter_xwoba"):
        values, counts = RATES[key]
        out = out.merge(_side_sums(pitching, key, values, counts), on="game_pk", how="left")

    form = team_form_table(games)
    for side in ("home", "away"):
        renamed = form.rename(
            columns={
                "team_id": f"{side}_team_id",
                "team_win_pct_prior": f"{side}_team_win_pct",
                "team_run_diff_prior": f"{side}_team_run_diff",
                "team_prior_games": f"{side}_team_prior_games",
            }
        )
        out = out.merge(renamed, on=["game_pk", f"{side}_team_id"], how="left")

    decided = out["home_runs_scored"].notna() & out["away_runs_scored"].notna()
    out["home_won"] = np.where(
        decided, (out["home_runs_scored"] > out["away_runs_scored"]).astype(float), np.nan
    )
    return out.sort_values(["official_date", "game_pk"]).reset_index(drop=True)


def load_game_frame(settings: Settings | None = None) -> pd.DataFrame:
    """The frame above, from the configured store."""
    resolved = settings or get_settings()
    games = read_table("silver", "games", resolved)
    plate = read_table("silver", "plate_appearances", resolved)
    lineups = read_table("bronze", "lineups", resolved)
    lineups = lineups[lineups["role"] == "starter"]
    return game_frame(
        games,
        starters_from_plays(plate),
        lineups,
        read_table("gold", "batter_game", resolved),
        read_table("gold", "pitcher_game", resolved),
    )


def league_targets(frame: pd.DataFrame) -> dict[str, float]:
    """The league figure each rate is regressed toward, from these rows only."""
    targets: dict[str, float] = {}
    for key in RATES:
        vn = frame[[f"home_{key}_vn", f"away_{key}_vn"]].to_numpy().sum()
        n = frame[[f"home_{key}_n", f"away_{key}_n"]].to_numpy().sum()
        targets[key] = float(vn / n) if n > 0 else 0.0
    return targets


def design(frame: pd.DataFrame, targets: dict[str, float]) -> pd.DataFrame:
    """Home-minus-away differences, with each rate regressed toward ``targets``."""
    out = pd.DataFrame(index=frame.index)
    for key in RATES:
        size = LINEUP_SIZE if key.startswith("lineup") else 1
        sides = {}
        for side in ("home", "away"):
            a = frame[f"{side}_{key}_a"].fillna(0.0)
            b = frame[f"{side}_{key}_b"].fillna(float(size))
            sides[side] = (a + targets[key] * b) / size
        out[f"d_{key}"] = sides["home"] - sides["away"]
    out["d_team_win_pct"] = frame["home_team_win_pct"] - frame["away_team_win_pct"]
    out["d_team_run_diff"] = frame["home_team_run_diff"] - frame["away_team_run_diff"]
    return out[list(FEATURES)].fillna(0.0)


def _fit_logistic(x: np.ndarray, y: np.ndarray, penalty: float) -> tuple[float, np.ndarray]:
    rows, cols = x.shape
    design_matrix = np.column_stack([np.ones(rows), x])
    beta = np.zeros(cols + 1)
    ridge = np.full(cols + 1, penalty)
    ridge[0] = 0.0
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-design_matrix @ beta))
        gradient = design_matrix.T @ (y - p) - ridge * beta
        hessian = (design_matrix * (p * (1 - p))[:, None]).T @ design_matrix + np.diag(ridge)
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(beta[0]), beta[1:]


@dataclass(slots=True)
class WinModel:
    """A fitted model, small enough to store as JSON."""

    targets: dict[str, float]
    center: list[float]
    scale: list[float]
    intercept: float
    coefficients: list[float]
    trained_through: str
    training_games: int
    features: tuple[str, ...] = FEATURES
    home_rate: float = 0.0

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Home win probability for each row of a game frame."""
        x = design(frame, self.targets).to_numpy(dtype=float)
        z = (x - np.asarray(self.center)) / np.asarray(self.scale)
        return 1.0 / (1.0 + np.exp(-(self.intercept + z @ np.asarray(self.coefficients))))

    def to_json(self) -> dict[str, object]:
        """Plain values."""
        out = asdict(self)
        out["features"] = list(self.features)
        return out

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "WinModel":
        """Inverse of ``to_json``."""
        data = dict(payload)
        data["features"] = tuple(data.get("features", FEATURES))
        return cls(**data)


def fit(frame: pd.DataFrame, *, penalty: float = L2_PENALTY) -> WinModel:
    """Fit on every decided game in ``frame``."""
    train = frame[frame["home_won"].notna()]
    if len(train) < 50:
        msg = f"{len(train)} decided games is too few to fit"
        raise ValueError(msg)
    targets = league_targets(train)
    x = design(train, targets).to_numpy(dtype=float)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    y = train["home_won"].to_numpy(dtype=float)
    intercept, coefficients = _fit_logistic((x - center) / scale, y, penalty)
    return WinModel(
        targets=targets,
        center=center.tolist(),
        scale=scale.tolist(),
        intercept=intercept,
        coefficients=coefficients.tolist(),
        trained_through=str(train["official_date"].max()),
        training_games=len(train),
        home_rate=float(y.mean()),
    )


def walk_forward(
    frame: pd.DataFrame,
    *,
    refit_days: int = REFIT_DAYS,
    min_train_games: int = MIN_TRAIN_GAMES,
) -> pd.DataFrame:
    """Predict every game from a model fitted only on games on earlier dates.

    Refit every ``refit_days``. Games before enough history exists are not
    predicted at all, rather than predicted from a model that saw too little.
    """
    dates = pd.to_datetime(frame["official_date"])
    decided = frame["home_won"].notna()
    ordered = np.sort(dates[decided].unique())
    if len(ordered) == 0:
        return pd.DataFrame(columns=["game_pk", "official_date", "p_home", "fit_through"])
    counts = np.array([(dates[decided] < d).sum() for d in ordered])
    eligible = ordered[counts >= min_train_games]
    if len(eligible) == 0:
        return pd.DataFrame(columns=["game_pk", "official_date", "p_home", "fit_through"])
    cutoff = pd.Timestamp(eligible[0])
    last = dates.max()
    parts: list[pd.DataFrame] = []
    while cutoff <= last:
        stop = cutoff + timedelta(days=refit_days)
        block = frame[(dates >= cutoff) & (dates < stop)]
        if len(block):
            model = fit(frame[(dates < cutoff) & decided])
            parts.append(
                pd.DataFrame(
                    {
                        "game_pk": block["game_pk"].to_numpy(),
                        "official_date": block["official_date"].to_numpy(),
                        "p_home": model.predict(block),
                        "fit_through": model.trained_through,
                    }
                )
            )
        cutoff = stop
    return pd.concat(parts, ignore_index=True)


@dataclass(slots=True)
class WinScore:
    """Walk-forward accuracy against the two naive answers."""

    games: int
    log_loss: float
    brier: float
    accuracy: float
    home_rate: float
    log_loss_always_home_rate: float
    accuracy_always_home: float
    extra: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        """Plain values."""
        return asdict(self)


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-game log loss."""
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    out: np.ndarray = -(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
    return out


def score(predictions: pd.DataFrame, frame: pd.DataFrame) -> WinScore:
    """Score walk-forward predictions. The naive rate is taken walk-forward too."""
    merged = predictions.merge(frame[["game_pk", "home_won"]], on="game_pk")
    merged = merged[merged["home_won"].notna()]
    y = merged["home_won"].to_numpy(dtype=float)
    p = merged["p_home"].to_numpy(dtype=float)
    dates = pd.to_datetime(frame["official_date"])
    decided = frame["home_won"].notna()
    naive = np.array(
        [
            frame.loc[decided & (dates < pd.Timestamp(d)), "home_won"].mean()
            for d in merged["official_date"]
        ]
    )
    return WinScore(
        games=len(merged),
        log_loss=float(log_loss(p, y).mean()),
        brier=float(((p - y) ** 2).mean()),
        accuracy=float(((p >= 0.5) == (y == 1)).mean()),
        home_rate=float(y.mean()),
        log_loss_always_home_rate=float(log_loss(naive, y).mean()),
        accuracy_always_home=float(y.mean()),
    )


def artifact_dir(settings: Settings | None = None) -> Path:
    """Where the deployed model and its manifest live."""
    resolved = settings or get_settings()
    return resolved.models / NAME


def save(model: WinModel, manifest: dict[str, object], settings: Settings | None = None) -> Path:
    """Write the model and its manifest."""
    folder = artifact_dir(settings)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.json").write_text(json.dumps(model.to_json(), indent=2))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return folder


def load(settings: Settings | None = None) -> WinModel | None:
    """The deployed model, or None if none has been trained."""
    path = artifact_dir(settings) / "model.json"
    if not path.exists():
        return None
    return WinModel.from_json(json.loads(path.read_text()))


def train_and_save(settings: Settings | None = None) -> tuple[WinModel, WinScore, Path]:
    """Walk-forward score, then fit on everything and deploy."""
    frame = load_game_frame(settings)
    predictions = walk_forward(frame)
    measured = score(predictions, frame)
    model = fit(frame)
    manifest: dict[str, object] = {
        "model": NAME,
        "trained_on": datetime.now(UTC).date().isoformat(),
        "git_sha": git_sha(),
        "git_dirty": working_tree_dirty(),
        "features": list(FEATURES),
        "date_range": [str(frame["official_date"].min()), str(frame["official_date"].max())],
        "hyperparameters": {
            "l2_penalty": L2_PENALTY,
            "refit_days": REFIT_DAYS,
            "min_train_games": MIN_TRAIN_GAMES,
            "batter_regression_pa": BATTER_REGRESSION_PA,
            "pitcher_regression_batters": PITCHER_REGRESSION_BATTERS,
            "pitcher_regression_balls": PITCHER_REGRESSION_BALLS,
        },
        "walk_forward": measured.as_dict(),
    }
    folder = save(model, manifest, settings)
    predictions.to_parquet(folder / "walk_forward.parquet", index=False)
    return model, measured, folder


def _latest_by_player(table: pd.DataFrame, player: str, games: pd.DataFrame) -> pd.DataFrame:
    dated = table.merge(games[["game_pk", "official_date"]], on="game_pk", how="inner")
    dated = dated.sort_values(["official_date", "game_pk"])
    return dated.groupby(player, as_index=False).last().drop(columns=["official_date", "game_pk"])


def fixture_frame(fixtures: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    """Game-frame rows for games not yet played.

    ``fixtures`` carries game_pk, official_date, home_team_abbr, away_team_abbr,
    home_pitcher_id, away_pitcher_id, home_lineup and away_lineup (lists of
    batter ids). A player's rates are those entering his most recent game, so
    they lag by one game; nothing later than the store exists to use.
    """
    resolved = settings or get_settings()
    games = read_table("silver", "games", resolved)
    games["official_date"] = pd.to_datetime(games["official_date"]).dt.date.astype(str)
    ids = (
        pd.concat(
            [
                games[["home_team_abbr", "home_team_id"]].set_axis(["abbr", "team_id"], axis=1),
                games[["away_team_abbr", "away_team_id"]].set_axis(["abbr", "team_id"], axis=1),
            ]
        )
        .drop_duplicates("abbr")
        .set_index("abbr")["team_id"]
    )
    pending = fixtures.copy()
    pending["home_team_id"] = pending["home_team_abbr"].map(ids)
    pending["away_team_id"] = pending["away_team_abbr"].map(ids)
    pending["season"] = pd.to_datetime(pending["official_date"]).dt.year
    pending["home_runs_scored"] = np.nan
    pending["away_runs_scored"] = np.nan
    columns = [
        "game_pk",
        "season",
        "official_date",
        "home_team_id",
        "away_team_id",
        "home_team_abbr",
        "away_team_abbr",
        "home_runs_scored",
        "away_runs_scored",
    ]
    combined = pd.concat([games[columns], pending[columns]], ignore_index=True)

    lineups = pd.DataFrame(
        [
            {"game_pk": row.game_pk, "side": side, "player_id": int(pid)}
            for row in pending.itertuples()
            for side in ("home", "away")
            for pid in getattr(row, f"{side}_lineup")
        ],
        columns=["game_pk", "side", "player_id"],
    )
    starters = pd.DataFrame(
        [
            {"game_pk": row.game_pk, "side": side, "pitcher_id": int(pid)}
            for row in pending.itertuples()
            for side in ("home", "away")
            if pd.notna(pid := getattr(row, f"{side}_pitcher_id"))
        ],
        columns=["game_pk", "side", "pitcher_id"],
    )
    batters = _latest_by_player(read_table("gold", "batter_game", resolved), "batter_id", games)
    pitchers = _latest_by_player(read_table("gold", "pitcher_game", resolved), "pitcher_id", games)
    batter_rows = lineups.rename(columns={"player_id": "batter_id"})[
        ["game_pk", "batter_id"]
    ].merge(batters, on="batter_id", how="left")
    pitcher_rows = starters[["game_pk", "pitcher_id"]].merge(pitchers, on="pitcher_id", how="left")
    frame = game_frame(combined, starters, lineups, batter_rows, pitcher_rows)
    return frame[frame["game_pk"].isin(set(pending["game_pk"]))].reset_index(drop=True)
