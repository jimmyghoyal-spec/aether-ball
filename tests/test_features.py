"""The gold feature store (Phase 7).

The leakage suite in test_leakage.py guards the feature *definitions*. This
suite guards the *builder*: that its expanding aggregates exclude the game
they are attached to, that the baselines group the way the catalog says, and
that a thin cell is labelled rather than dropped.
"""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from mlb_env_bot.features.build import (
    _expanding_prior,
    _safe_rate,
    build_batter_game,
    build_pitcher_game,
)
from mlb_env_bot.features.catalog_types import Baseline
from mlb_env_bot.features.rolling import MIN_EVENTS_DEFAULT
from mlb_env_bot.features.splits import (
    _baseline_keys,
    _policies_for,
    assign_bin,
    build_condition_splits,
    build_league_splits,
)

START = datetime(2026, 4, 1, 18, 0, tzinfo=UTC)


def _games(count: int) -> pd.DataFrame:
    """A season of games, one a day."""
    return pd.DataFrame(
        {
            "game_pk": range(1, count + 1),
            "first_pitch_utc": [(START + timedelta(days=d)).isoformat() for d in range(count)],
            "official_date": [(START + timedelta(days=d)).date().isoformat() for d in range(count)],
            "season": 2026,
            "park_id": "test_park",
        }
    )


def _plate_appearances(games: pd.DataFrame, per_game: int = 4) -> pd.DataFrame:
    """One batter taking the same number of turns every game."""
    rows = []
    for game in games["game_pk"]:
        for index in range(per_game):
            rows.append(
                {
                    "game_pk": game,
                    "batter_id": 1,
                    "pitcher_id": 9,
                    "at_bat_index": index,
                    "event_type": "home_run" if index == 0 else "strikeout",
                }
            )
    return pd.DataFrame(rows)


def test_prior_totals_exclude_the_game_itself() -> None:
    """The shift is by GAME, not by event.

    Shifting by one event would leave the rest of the same game in the window,
    so the third plate appearance of a game would see the first two. Those have
    not happened when a pre-game prediction is made.
    """
    games = _games(5)
    pa = _plate_appearances(games, per_game=4).merge(games, on="game_pk")
    counts = _expanding_prior(
        pa,
        "batter_id",
        "game_pk",
        "first_pitch_utc",
        {"home_run": (pa["event_type"] == "home_run").astype(float)},
    ).sort_values("game_pk")

    assert list(counts["prior_events"]) == [0.0, 4.0, 8.0, 12.0, 16.0]
    assert list(counts["prior_home_run"]) == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_first_game_has_nothing_behind_it() -> None:
    """Before a player's first game there is no history to aggregate."""
    games = _games(3)
    pa = _plate_appearances(games)
    out = build_batter_game(pa, pd.DataFrame(), games).sort_values("game_pk")
    assert out.iloc[0]["batter_prior_pa"] == 0
    assert pd.isna(out.iloc[0]["batter_hr_rate_prior"])


def test_rates_match_the_events_that_preceded_them() -> None:
    """A home run every fourth turn is a rate of exactly one quarter."""
    games = _games(30)
    pa = _plate_appearances(games, per_game=4)
    out = build_batter_game(pa, pd.DataFrame(), games).sort_values("game_pk")
    settled = out[out["batter_prior_pa"] >= MIN_EVENTS_DEFAULT]
    assert not settled.empty
    assert settled["batter_hr_rate_prior"].dropna().eq(0.25).all()


def test_a_thin_history_yields_null_not_zero() -> None:
    """A rate over five plate appearances means almost nothing.

    Null says unknown. Zero would claim the batter had been measured and found
    never to have homered.
    """
    games = _games(2)
    pa = _plate_appearances(games, per_game=2)
    out = build_batter_game(pa, pd.DataFrame(), games)
    assert out["batter_hr_rate_prior"].isna().all()
    assert out["batter_prior_pa"].notna().all()


def test_safe_rate_threshold() -> None:
    """Below the minimum the answer is unknown, above it the rate is returned."""
    numerator = pd.Series([1.0, 50.0])
    denominator = pd.Series([2.0, 100.0])
    out = _safe_rate(numerator, denominator, minimum=25)
    assert pd.isna(out.iloc[0])
    assert out.iloc[1] == pytest.approx(0.5)


def test_pitcher_features_build_the_same_way() -> None:
    """Same window discipline on the pitching side."""
    games = _games(30)
    pa = _plate_appearances(games)
    out = build_pitcher_game(pa, pd.DataFrame(), games).sort_values("game_pk")
    assert out.iloc[0]["pitcher_prior_batters"] == 0
    assert out["pitcher_prior_batters"].is_monotonic_increasing


def test_numeric_bins_are_half_open() -> None:
    """Lower inclusive, upper exclusive, so a boundary value lands in one bin."""
    from mlb_env_bot.features.catalog import CATALOG

    condition = CATALOG.condition("temp_f")
    values = pd.Series([49.0, 50.0, 64.9, 65.0, 120.0])
    bins = assign_bin(values, condition)
    assert bins.iloc[0] == "cold"
    assert bins.iloc[1] == "cool"
    assert bins.iloc[2] == "cool"
    assert bins.iloc[3] == "mild"
    assert bins.iloc[4] == "hot"


def test_a_missing_value_gets_no_bin() -> None:
    """Never the nearest bin."""
    from mlb_env_bot.features.catalog import CATALOG

    bins = assign_bin(pd.Series([None, float("nan")]), CATALOG.condition("temp_f"))
    assert bins.isna().all()


def test_categorical_bins_match_on_key() -> None:
    """Roof state is a category, not a range."""
    from mlb_env_bot.features.catalog import CATALOG

    bins = assign_bin(
        pd.Series(["open_air", "retractable_closed", "nonsense"]),
        CATALOG.condition("roof_state"),
    )
    assert list(bins[:2]) == ["open_air", "retractable_closed"]
    assert pd.isna(bins.iloc[2])


def test_baseline_grouping_matches_its_name() -> None:
    """The baseline is the point. Getting the grouping wrong confounds the split."""
    assert _baseline_keys(Baseline.LEAGUE_SEASON, "batter_id") == ["season"]
    assert _baseline_keys(Baseline.ENTITY_SEASON, "batter_id") == ["batter_id", "season"]
    assert _baseline_keys(Baseline.PARK_SEASON, "batter_id") == ["park_id", "season"]
    assert _baseline_keys(Baseline.ENTITY_PARK_SEASON, "batter_id") == [
        "batter_id",
        "park_id",
        "season",
    ]


def test_the_stat_family_picks_the_policy() -> None:
    """A dimension appears in several policies, each with its own baseline.

    Temperature is split for batting rates, for counting stats and for park
    factors. Taking whichever policy came last would attach a league baseline
    to a batter-level split, which is exactly the confounding the baselines
    exist to remove.
    """
    batted = _policies_for("batted_ball")
    assert batted["temp_f"].baseline is Baseline.ENTITY_PARK_SEASON

    park = _policies_for("park")
    assert park["temp_f"].baseline is Baseline.LEAGUE_SEASON


def _batted_balls() -> pd.DataFrame:
    """A small batted-ball frame spanning two temperature bins."""
    rows = []
    for index in range(200):
        hot = index % 2 == 0
        rows.append(
            {
                "batter_id": 1,
                "park_id": "test_park",
                "season": 2026,
                "obs_temp_f": 90.0 if hot else 45.0,
                "launch_speed_mph": 100.0,
                "total_distance_ft": 400.0 if hot else 360.0,
                "is_home_run": hot,
                "launch_speed_angle": 6,
            }
        )
    return pd.DataFrame(rows)


def test_splits_carry_baseline_and_delta() -> None:
    """A cell without its baseline and denominator is not interpretable."""
    out, report = build_condition_splits(_batted_balls(), "batter_id", {"hr_rate": "is_home_run"})
    assert not out.empty
    assert report.dimensions >= 1
    for column in (
        "condition_key",
        "bin_key",
        "denominator",
        "baseline",
        "hr_rate",
        "baseline_hr_rate",
        "delta_hr_rate",
        "small_sample",
    ):
        assert column in out.columns


def test_small_cells_are_labelled_not_dropped() -> None:
    """Dropping a sparse cell quietly turns it into a missing one."""
    thin = _batted_balls().head(10)
    out, report = build_condition_splits(thin, "batter_id", {"hr_rate": "is_home_run"})
    assert not out.empty
    assert out["small_sample"].all()
    assert report.small_sample_rows == len(out)


def test_delta_is_the_cell_minus_its_baseline() -> None:
    """Arithmetic, but the column a reader will trust without checking."""
    out, _ = build_condition_splits(_batted_balls(), "batter_id", {"hr_rate": "is_home_run"})
    temp = out[out["condition_key"] == "temp_f"]
    for row in temp.to_dict("records"):
        assert row["delta_hr_rate"] == pytest.approx(row["hr_rate"] - row["baseline_hr_rate"])


def test_league_splits_are_ordered_by_bin() -> None:
    """A condition's bins read in their catalog order, not alphabetically."""
    out, _ = build_league_splits(_batted_balls(), {"hr_rate": "is_home_run"})
    temp = out[out["condition_key"] == "temp_f"].sort_values("bin_order")
    assert list(temp["bin_key"]) == ["cold", "hot"]


def test_empty_input_is_survivable() -> None:
    """No events in, no cells out."""
    out, report = build_condition_splits(pd.DataFrame(), "batter_id", {})
    assert out.empty
    assert report.rows == 0
