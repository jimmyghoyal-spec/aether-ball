"""The win model and the team record it reads.

The vectorised team form is checked against the registered definitions, which
the leakage suite covers, and walk-forward is checked never to fit on a game
from the day it predicts.
"""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.features.team_form import (
    REGRESSION_GAMES,
    team_form_table,
    team_games,
    team_run_diff_prior,
    team_win_pct_prior,
)
from mlb_env_bot.models.win import FEATURES, design, fit, game_frame, league_targets, walk_forward


def _season(days: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    pk = 0
    teams = list(range(1, 9))
    for day in range(days):
        date = (pd.Timestamp("2021-04-01") + pd.Timedelta(days=day)).date().isoformat()
        order = rng.permutation(teams)
        for home, away in zip(order[::2], order[1::2], strict=True):
            pk += 1
            strength = 0.3 * (home - away) / 8
            rows.append(
                {
                    "game_pk": pk,
                    "season": 2021,
                    "official_date": date,
                    "first_pitch_utc": f"{date}T23:00:00Z",
                    "home_team_id": int(home),
                    "away_team_id": int(away),
                    "home_team_abbr": f"T{home}",
                    "away_team_abbr": f"T{away}",
                    "home_runs_scored": int(rng.poisson(4.6 + strength)),
                    "away_runs_scored": int(rng.poisson(4.4 - strength)),
                }
            )
    games = pd.DataFrame(rows)
    ties = games["home_runs_scored"] == games["away_runs_scored"]
    games.loc[ties, "home_runs_scored"] += 1
    return games


def test_vectorised_form_matches_the_registered_definitions() -> None:
    games = _season(20)
    table = team_form_table(games)
    rows = team_games(games)
    for _, sample in table.sample(40, random_state=1).iterrows():
        game = games[games["game_pk"] == sample["game_pk"]].iloc[0]
        as_of = datetime.fromisoformat(game["official_date"]).replace(tzinfo=UTC)
        own = rows[rows["team_id"] == sample["team_id"]]
        assert sample["team_win_pct_prior"] == pytest.approx(team_win_pct_prior(own, as_of=as_of))
        assert sample["team_run_diff_prior"] == pytest.approx(team_run_diff_prior(own, as_of=as_of))


def test_a_club_with_no_games_reads_exactly_500() -> None:
    table = team_form_table(_season(1))
    assert (table["team_win_pct_prior"] == 0.5).all()
    assert (table["team_run_diff_prior"] == 0.0).all()


def test_an_unplayed_game_is_neither_a_win_nor_a_loss() -> None:
    games = _season(5)
    last = games["official_date"].max()
    scheduled = games[games["official_date"] == last].copy()
    scheduled["game_pk"] += 10_000
    scheduled["official_date"] = "2021-04-06"
    pending = scheduled.copy()
    pending[["home_runs_scored", "away_runs_scored"]] = np.nan
    later = pending.copy()
    later["game_pk"] += 10_000
    later["official_date"] = "2021-04-07"
    table = team_form_table(pd.concat([games, pending, later], ignore_index=True))
    on_six = table[table["game_pk"].isin(pending["game_pk"])].set_index("team_id")
    on_seven = table[table["game_pk"].isin(later["game_pk"])].set_index("team_id")
    assert (on_six["team_prior_games"] == on_seven["team_prior_games"]).all()


def test_regression_is_the_stated_constant() -> None:
    assert REGRESSION_GAMES == 70.0


def _frame(games: pd.DataFrame) -> pd.DataFrame:
    lineups = pd.DataFrame(
        [
            {"game_pk": pk, "side": side, "player_id": 100 * team + slot}
            for pk, h, a in games[["game_pk", "home_team_id", "away_team_id"]].itertuples(
                index=False
            )
            for side, team in (("home", h), ("away", a))
            for slot in range(9)
        ]
    )
    starters = pd.DataFrame(
        [
            {"game_pk": pk, "side": side, "pitcher_id": 9000 + team}
            for pk, h, a in games[["game_pk", "home_team_id", "away_team_id"]].itertuples(
                index=False
            )
            for side, team in (("home", h), ("away", a))
        ]
    )
    batter_game = lineups.rename(columns={"player_id": "batter_id"})[
        ["game_pk", "batter_id"]
    ].assign(batter_prior_pa=50.0, batter_obp_prior=0.320, batter_slg_prior=0.410)
    pitcher_game = starters[["game_pk", "pitcher_id"]].assign(
        pitcher_prior_batters=80.0,
        pitcher_k_rate_prior=0.22,
        pitcher_bb_rate_prior=0.08,
        pitcher_prior_batted_balls=55.0,
        pitcher_xwoba_prior=0.37,
    )
    return game_frame(games, starters, lineups, batter_game, pitcher_game)


def test_no_history_regresses_to_the_league_target() -> None:
    frame = _frame(_season(3))
    frame[[c for c in frame.columns if c.endswith(("_a", "_vn", "_n"))]] = 0.0
    frame[[c for c in frame.columns if c.endswith("_b") and "lineup" in c]] = 9.0
    frame[[c for c in frame.columns if c.endswith("_b") and "starter" in c]] = 1.0
    x = design(
        frame, {"lineup_obp": 0.3, "lineup_slg": 0.4, "starter_k_bb": 0.1, "starter_xwoba": 0.37}
    )
    assert (
        (x[["d_lineup_obp", "d_lineup_slg", "d_starter_k_bb", "d_starter_xwoba"]] == 0.0)
        .all()
        .all()
    )


def test_league_targets_weight_by_sample() -> None:
    frame = _frame(_season(3))
    targets = league_targets(frame)
    assert targets["lineup_obp"] == pytest.approx(0.320)
    assert targets["starter_k_bb"] == pytest.approx(0.14)


def test_walk_forward_never_fits_on_the_day_it_predicts() -> None:
    frame = _frame(_season(60))
    predictions = walk_forward(frame, refit_days=7, min_train_games=60)
    assert len(predictions)
    assert (predictions["fit_through"] < predictions["official_date"]).all()


def test_the_model_finds_the_planted_strength() -> None:
    frame = _frame(_season(150, seed=3))
    model = fit(frame)
    weights = dict(zip(FEATURES, model.coefficients, strict=True))
    assert weights["d_team_run_diff"] + weights["d_team_win_pct"] > 0
    assert model.intercept > 0.0
