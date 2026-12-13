"""Statistics under circumstances, and which of those splits mean anything.

The screen tests roughly a hundred thousand player-by-condition comparisons.
At a naive five percent, five thousand come back "significant" on a season
where nothing whatsoever is true -- which is where most published situational
splits come from. Almost every test here defends against that.
"""

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.features import stat_lines
from mlb_env_bot.features.labels import condition_labels, label_for
from mlb_env_bot.features.player_splits import (
    FDR_Q,
    RATE_STATS,
    benjamini_hochberg,
    detect,
)


@pytest.fixture
def events() -> pd.DataFrame:
    """Plate appearances where the null is exactly true.

    Outcomes are independent of the condition by construction, so anything the
    screen flags here is a false positive.
    """
    rng = np.random.default_rng(5)
    n = 60_000
    outcomes = rng.choice(
        ["single", "double", "home_run", "walk", "strikeout", "field_out"],
        n,
        p=[0.14, 0.04, 0.03, 0.09, 0.22, 0.48],
    )
    return pd.DataFrame(
        {
            "batter_id": rng.integers(1, 260, n),
            "event_type": outcomes,
            "rbi": 0,
            "home_away": rng.choice(["home", "away"], n),
        }
    )


def test_the_slash_line_uses_the_standard_definitions() -> None:
    """Each of these treats walks and sacrifices differently.

    Getting one wrong produces a number that looks right, which is why they
    are pinned against a hand-computed case.
    """
    frame = pd.DataFrame(
        {
            "batter_id": [1] * 10,
            "rbi": [0] * 10,
            "event_type": [
                "single",
                "double",
                "home_run",
                "walk",
                "walk",
                "strikeout",
                "field_out",
                "field_out",
                "sac_fly",
                "hit_by_pitch",
            ],
        }
    )
    line = stat_lines.batter_lines(frame).iloc[0]

    assert line["pa"] == 10
    assert line["ab"] == 6
    assert line["h"] == 3
    assert line["tb"] == 1 + 2 + 4
    assert line["avg"] == pytest.approx(3 / 6)
    assert line["obp"] == pytest.approx(6 / 10)
    assert line["slg"] == pytest.approx(7 / 6)


def test_a_sacrifice_bunt_is_not_an_on_base_chance() -> None:
    """But a sacrifice fly is. The asymmetry is real and easy to miss."""

    def obp(event: str) -> float:
        frame = pd.DataFrame({"batter_id": [1, 1], "rbi": [0, 0], "event_type": ["single", event]})
        return float(stat_lines.batter_lines(frame).iloc[0]["obp"])

    assert obp("sac_fly") == pytest.approx(1 / 2)
    assert obp("sac_bunt") == pytest.approx(1 / 1)


def test_a_caught_stealing_is_not_a_plate_appearance() -> None:
    """It ends a half inning without ending the batter's turn.

    Counting it would charge him for an out he never made.
    """
    frame = pd.DataFrame(
        {
            "batter_id": [1, 1],
            "rbi": [0, 0],
            "event_type": ["single", "caught_stealing_2b"],
        }
    )
    assert stat_lines.batter_lines(frame).iloc[0]["pa"] == 1


def test_a_rate_with_no_denominator_is_null_not_zero() -> None:
    """A batter with no at bats has an undefined average.

    Zero would be averaged into a split as though he had failed.
    """
    frame = pd.DataFrame({"batter_id": [1], "rbi": [0], "event_type": ["walk"]})
    assert pd.isna(stat_lines.batter_lines(frame).iloc[0]["avg"])


def test_slugging_variance_is_measured_not_assumed() -> None:
    """Total bases per at bat is not a coin flip.

    Its variance is roughly twice what a Bernoulli model gives, and treating
    it as one inflates every slugging z-score by about 1.46 -- enough to fill
    the flag list with slugging and nothing else.
    """
    frame = pd.DataFrame(
        {
            "batter_id": [1] * 8,
            "rbi": [0] * 8,
            "event_type": [
                "home_run",
                "home_run",
                "triple",
                "double",
                "single",
                "field_out",
                "field_out",
                "strikeout",
            ],
        }
    )
    line = stat_lines.batter_lines(frame).iloc[0]

    bases = np.array([4, 4, 3, 2, 1, 0, 0, 0], dtype=float)
    assert line["tb_variance"] == pytest.approx(bases.var(), abs=1e-6)


def test_the_screen_finds_nothing_when_nothing_is_there(
    events: pd.DataFrame,
) -> None:
    """The single most important test in this module.

    On data where outcomes are independent of the condition, the corrected
    screen must come back empty or nearly so. A screen that flags here would
    flag anything.
    """
    report = detect(events, {"home_away": "home_away"})

    assert report.comparisons > 500
    assert len(report.flagged) <= max(1, int(0.001 * report.comparisons))


def test_a_real_split_is_caught(events: pd.DataFrame) -> None:
    """And a screen that never fires is not conservative, it is broken."""
    rng = np.random.default_rng(3)
    target = int(events["batter_id"].value_counts().index[0])
    home = (events["batter_id"] == target) & (events["home_away"] == "home")

    injected = events.copy()
    injected.loc[home, "event_type"] = np.where(
        rng.random(int(home.sum())) < 0.6, "home_run", injected.loc[home, "event_type"]
    )
    report = detect(injected, {"home_away": "home_away"})

    assert target in set(report.flagged["batter_id"])


def test_the_correction_is_far_stricter_than_a_naive_threshold(
    events: pd.DataFrame,
) -> None:
    """This is the whole reason the module exists.

    A five percent threshold on a hundred thousand comparisons returns
    thousands of them, every one looking like a discovery.
    """
    report = detect(events, {"home_away": "home_away"})
    naive = int((report.splits["p_value"] < 0.05).sum())

    assert naive > 10 * max(len(report.flagged), 1)


def test_benjamini_hochberg_is_a_step_up_procedure() -> None:
    """Everything below the largest passing rank is accepted.

    A per-test threshold would reject a small p-value sitting just under a
    larger one that passed, which is not the procedure.
    """
    p_values = np.array([0.001, 0.008, 0.02, 0.9, 0.95])
    survivors = benjamini_hochberg(p_values, q=0.05)

    assert survivors[0]
    assert survivors[1]
    assert not survivors[-1]


def test_an_empty_comparison_set_is_handled() -> None:
    """No tests means no survivors, not an index error."""
    assert benjamini_hochberg(np.array([]), q=0.05).size == 0


def test_the_report_carries_its_own_false_discovery_budget(
    events: pd.DataFrame,
) -> None:
    """A count of flags without the expected false count reports nothing."""
    report = detect(events, {"home_away": "home_away"})

    assert report.expected_false == pytest.approx(FDR_Q * len(report.flagged))
    assert "expected to be false" in report.describe()


def test_ops_is_displayed_but_never_tested() -> None:
    """It is the sum of two correlated rates.

    Its sampling variance needs their covariance, and a screen that guessed at
    that would report whatever the guess implied.
    """
    from mlb_env_bot.features.player_splits import DISPLAY_STATS

    assert "ops" in DISPLAY_STATS
    assert "ops" not in RATE_STATS


def test_columns_resolve_to_readable_names() -> None:
    """A grid headed BATTER_SLG_PRIOR asks the reader to decode an identifier."""
    assert label_for("batter_slg_prior") == "Slugging Percentage (entering the game)"
    assert label_for("player_name") == "Player"
    assert label_for("env_carry_index") == "Carry index"


def test_the_prior_suffix_survives_the_label() -> None:
    """``batter_slg_prior`` is not slugging; it is slugging BEFORE this game.

    That distinction is what makes the column leak-free, and dropping it from
    the label would hide the only thing that makes it trustworthy.
    """
    assert "entering the game" in label_for("batter_obp_prior")


def test_an_unknown_column_still_renders() -> None:
    """A new column should show a tidy name rather than break the page."""
    assert label_for("some_new_thing") == "Some new thing"


def test_every_condition_has_labelled_bins() -> None:
    """The picker shows bins, so an unlabelled one would read as a key."""
    for key, entry in condition_labels().items():
        assert entry["label"], key
        for bin_key, bin_label in entry["bins"].items():
            assert bin_label, f"{key}.{bin_key}"


def test_a_comparison_uses_only_shared_opposition() -> None:
    """A raw comparison of two batters is partly a comparison of schedules.

    Two players in different divisions face different pitchers in different
    parks, so the intersection is what makes the difference attributable to
    the players.
    """
    import inspect

    from mlb_env_bot.features import matchup

    source = inspect.getsource(matchup.compare)
    assert "faced_a & faced_b" in source
    assert 'match_on == "pitcher"' in source


def test_an_outcome_is_attached_only_to_the_pitch_that_ended_the_turn() -> None:
    """A plate appearance has one result and several pitches.

    Attributing a home run to all six pitches of the at bat would count it
    six times.
    """
    import inspect

    from mlb_env_bot.features import matchup

    source = inspect.getsource(matchup.build_batting_pitches)
    assert "is_terminal" in source
    assert 'where(frame["is_terminal"]' in source


def test_player_search_returns_one_row_per_player() -> None:
    """The store is keyed by batter and game.

    A naive search returns the same person once per game, which reads as
    duplicate data rather than as a season.
    """
    import inspect

    from mlb_env_bot.features import matchup

    source = inspect.getsource(matchup.find_players)
    assert "groupby" in source
    assert "drop_duplicates" in source or "nunique" in source


def test_a_pitcher_who_never_batted_can_be_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pitchers are looked up in the pitcher table, not the batter table.

    Since the universal designated hitter most pitchers never bat, so searching
    batters for them returns nothing, and the pitch profile could not be opened
    for Paul Skenes at all.
    """
    from mlb_env_bot.config import get_settings
    from mlb_env_bot.features import matchup

    tables = {
        "batter_game": pd.DataFrame(
            {"batter_id": [], "game_pk": [], "player_name": [], "team_abbr": []}
        ),
        "pitcher_game": pd.DataFrame(
            {
                "pitcher_id": [694973, 694973],
                "game_pk": [1, 2],
                "player_name": ["Paul Skenes", "Paul Skenes"],
                "team_abbr": ["PIT", "PIT"],
            }
        ),
    }
    monkeypatch.setattr(matchup, "read_table", lambda _layer, name, *_args, **_kwargs: tables[name])

    settings = get_settings()
    assert matchup.find_players("skenes", settings, role="batter") == []
    assert matchup.find_players("skenes", settings, role="pitcher") == [
        {"player_id": 694973, "player_name": "Paul Skenes", "team_abbr": "PIT", "games": 2}
    ]


def test_the_rolling_window_rebuilds_rates_from_components() -> None:
    """Averaging per-game rates weights a one-appearance game like a six.

    The window has to sum the numerator and denominator and divide once.
    """
    import inspect

    from mlb_env_bot.features import matchup

    source = inspect.getsource(matchup._rolling_rate)
    assert ".sum()" in source


def test_the_season_table_has_one_row_per_player_season() -> None:
    """The grain a lookup should open on.

    Every other batter table is per game, so searching a name returned the
    same person once for each game he played -- sixty-nine Sam Huffs, which
    reads as duplicate data rather than as a season.
    """
    from mlb_env_bot.storage import read_table

    frame = read_table("gold", "batter_season")
    if frame.empty:
        pytest.skip("feature store not built in this environment")

    assert not frame.duplicated(["batter_id", "season"]).any()
    assert {"player_name", "team_abbr", "season", "avg", "obp", "slg"} <= set(frame.columns)


def test_a_split_never_repeats_a_player() -> None:
    """Bins are columns, not extra rows.

    The long form listed a player once per bin, so home-and-away showed
    everyone twice and a six-bin condition six times.
    """
    from mlb_env_bot.dashboard.queries import player_splits_payload

    payload = player_splits_payload("home_away", "ops")
    if not payload.get("available"):
        pytest.skip("feature store not built in this environment")

    names = [row["player_name"] for row in payload["rows"]]
    assert len(names) == len(set(names))


def test_narrowing_to_one_bin_keeps_one_row_each() -> None:
    """ "Just October" should answer directly, not hide October among six
    columns."""
    from mlb_env_bot.dashboard.queries import player_splits_payload

    payload = player_splits_payload("month", "ops", bin_key="sep_oct")
    if not payload.get("available"):
        pytest.skip("feature store not built in this environment")

    assert payload["bins"] == ["September-October"]
    names = [row["player_name"] for row in payload["rows"]]
    assert len(names) == len(set(names))


def test_the_bin_selector_offers_every_bin_of_the_condition() -> None:
    """Populated from the catalog, so it follows the condition chosen.

    Keeping options from the previous condition would offer months against a
    roof-state split.
    """
    from mlb_env_bot.dashboard.queries import player_splits_payload

    payload = player_splits_payload("month", "ops")
    if not payload.get("available"):
        pytest.skip("feature store not built in this environment")

    labels = [option["label"] for option in payload["bin_options"]]
    assert "September-October" in labels
    assert len(labels) == 6
