"""The narrative layer.

Prose is where a carefully hedged number becomes an overconfident claim, and
nothing downstream would catch it. So these tests are almost entirely about
refusal: what the vocabulary declines to say, and when.
"""

import pytest

from mlb_env_bot.narrative import voice
from mlb_env_bot.narrative.reports import preview, recap, season


@pytest.fixture
def attribution() -> dict[str, float]:
    """A season's worth of attribution, shaped like the real one."""
    return {
        "games": 1358.0,
        "actual_home_runs": 3254.0,
        "expected_home_runs": 3272.6,
        "expected_at_neutral_air": 2949.9,
        "attributed_to_conditions": 322.8,
    }


@pytest.fixture
def calibration() -> dict[str, float]:
    """Residual calibration, shaped like the real one."""
    return {"mean_z": -0.01, "sd_z": 1.07, "share_beyond_2": 0.069}


class _Explanation:
    """Stands in for a GameExplanation."""

    def __init__(self, **kwargs: object) -> None:
        defaults = {
            "game_pk": 1,
            "official_date": "2026-07-01",
            "park_id": "wrigley_field",
            "batted_balls": 47,
            "actual": 2,
            "expected": 2.1,
            "expected_neutral": 2.0,
            "environment": 0.1,
            "residual": -0.1,
            "z": -0.1,
            "carry_index": 101.0,
        }
        for key, value in {**defaults, **kwargs}.items():
            setattr(self, key, value)


def test_no_report_promises_an_outcome(
    attribution: dict[str, float], calibration: dict[str, float]
) -> None:
    """The single most important test in this module.

    Nothing this system knows about one baseball game justifies "will",
    "guaranteed" or "proves". If a template ever reaches for one, every
    careful hedge upstream is undone in the last sentence anyone reads.
    """
    reports = [
        season(attribution, calibration),
        preview("wrigley_field", 108.0, 0.99, separation_z=3.2, separation_effect=0.64),
        preview("oracle_park", 91.0, 0.01),
        recap(_Explanation()),
        recap(_Explanation(actual=6, expected=1.2, residual=4.8, z=5.6)),
        recap(_Explanation(actual=0, expected=3.4, residual=-3.4, z=-3.9)),
    ]

    for report in reports:
        for sentence in [report.title, *report.paragraphs, *report.caveats]:
            clean, offender = voice.sentence_is_clean(sentence)
            assert clean, f"{offender!r} in: {sentence}"


def test_the_banned_list_is_actually_enforced() -> None:
    """A guard that never fires is not a guard."""
    clean, offender = voice.sentence_is_clean("The ball will fly out tonight.")
    assert not clean
    assert offender == "will"


def test_undefined_evidence_reads_as_the_weakest_case() -> None:
    """A NaN must never come out as the most confident wording.

    The Phase 12 backtest shipped with exactly that bug: an undefined z sailed
    past every threshold and was reported as "resolved".
    """
    undefined = voice.Evidence(estimate=1.0, z=float("nan"))

    assert "noise" in voice.confidence(undefined)
    assert voice.qualifier(undefined) == ""
    assert not undefined.resolvable


def test_confidence_strengthens_with_z_only() -> None:
    """A huge effect with no evidence must read weaker than a small sure one."""
    big_unsure = voice.Evidence(estimate=5.0, z=0.3)
    small_sure = voice.Evidence(estimate=0.05, z=6.0)

    assert "indistinguishable" in voice.confidence(big_unsure)
    assert "unambiguous" in voice.confidence(small_sure)


def test_thin_evidence_yields_no_qualifier_rather_than_a_weak_one() -> None:
    """When nothing can be claimed the sentence should be rewritten.

    Softening it with "possibly" would still be making the claim.
    """
    assert voice.qualifier(voice.Evidence(estimate=1.0, z=0.9)) == ""
    assert voice.qualifier(voice.Evidence(estimate=1.0, z=2.0)) == "perhaps"
    assert voice.qualifier(voice.Evidence(estimate=1.0, z=3.0)) == "likely"


def test_resolvable_matches_the_flag_threshold() -> None:
    """The narrative and the detector must agree on what counts."""
    from mlb_env_bot.anomaly.residual import FLAG_Z

    assert voice.RESOLVED_Z == FLAG_Z


def test_home_run_wording_is_deliberately_coarse() -> None:
    """ "0.37 home runs" implies a precision one game does not have."""
    assert voice.home_runs(0.01) == "essentially nothing"
    assert "fraction" in voice.home_runs(0.1)
    assert "half" in voice.home_runs(0.5)
    assert voice.home_runs(-0.5) == "about half a home run"


def test_carry_phrases_are_park_relative() -> None:
    """100 is this park's own normal, never a league reference."""
    assert "about normal" in voice.carry_phrase(100.0)
    assert "carrying unusually well" in voice.carry_phrase(108.0)
    assert "holding the ball up hard" in voice.carry_phrase(91.0)
    assert "not known" in voice.carry_phrase(None)


def test_park_names_read_as_names() -> None:
    """Joining words stay lowercase or it reads as a headline."""
    assert voice.park_name("wrigley_field") == "Wrigley Field"
    assert voice.park_name("oriole_park_at_camden_yards") == "Oriole Park at Camden Yards"


def test_every_report_carries_caveats(
    attribution: dict[str, float], calibration: dict[str, float]
) -> None:
    """Caveats are not optional. A finding without its limits is a claim."""
    for report in (
        season(attribution, calibration),
        preview("wrigley_field", 106.0, 0.95),
        recap(_Explanation()),
    ):
        assert report.caveats


def test_preview_says_it_is_using_a_forecast() -> None:
    """A reader must know the difference between forecast and observation."""
    report = preview("wrigley_field", 107.0, 0.96)
    assert any("forecast, not an observation" in c for c in report.caveats)


def test_preview_marks_the_roof_caveat_first() -> None:
    """A shut roof voids the call rather than falsifying it."""
    report = preview("chase_field", 107.0, 0.98, roof_conditional=True)
    assert "roof" in report.caveats[0].lower()


def test_recap_says_nothing_to_explain_for_an_ordinary_game() -> None:
    """Saying when nothing happened is as much the job as saying when it did."""
    report = recap(_Explanation(residual=-0.1, z=-0.1))
    assert any("nothing here to explain" in p for p in report.paragraphs)


def test_recap_warns_about_the_tail_on_an_extreme_game() -> None:
    """A three-sigma game in a season of 2,400 is not by itself a finding."""
    report = recap(_Explanation(actual=6, expected=1.2, residual=4.8, z=5.6))
    assert any("tail fills up" in c for c in report.caveats)


def test_recap_separates_residual_from_environment() -> None:
    """The residual is what conditions do NOT explain.

    Reading a big residual as a weather finding is exactly backwards, and the
    caveat says so on every recap.
    """
    report = recap(_Explanation())
    assert any("do NOT explain" in c for c in report.caveats)


def test_season_report_states_the_backtest_null_as_sample_size(
    attribution: dict[str, float], calibration: dict[str, float]
) -> None:
    """ "The forecast adds nothing" must not read as "weather does not matter".

    Phase 12's null was guaranteed by the resolution floor before the run
    started, and the prose has to carry that or it misleads.
    """
    report = season(
        attribution,
        calibration,
        backtest={"power_ratio": 0.41, "forecast_beats_neutral": {"delta": 0.001, "z": 0.14}},
    )
    joined = " ".join(report.caveats)
    assert "sample size" in joined
    assert "not about the weather" in joined


def test_season_report_quotes_flag_evidence_when_it_has_it(
    attribution: dict[str, float], calibration: dict[str, float]
) -> None:
    """A claim ships with its z or it is not made."""
    report = season(
        attribution,
        calibration,
        flag_separation={"difference_home_runs_per_game": 0.64, "z": 3.19},
    )
    assert any("0.64" in p and "clear" in p for p in report.paragraphs)


def test_report_text_round_trips() -> None:
    """The plain-text form is what the CLI prints."""
    text = recap(_Explanation()).text()
    assert "Recap:" in text
    assert len(text.splitlines()) > 5


def test_real_reports_stay_within_the_register() -> None:
    """The guard applied to what the system actually says, not to fixtures.

    A template can pass on synthetic inputs and reach for a banned word on a
    real extreme game. This runs the real season through it.
    """
    from mlb_env_bot.anomaly.residual import detect
    from mlb_env_bot.narrative.compose import (
        preview_report,
        recap_report,
        season_report,
    )
    from mlb_env_bot.storage import read_table

    overall = season_report()
    if overall is None:
        pytest.skip("models not trained in this environment")

    reports = [overall]

    import pandas as pd

    from mlb_env_bot.config import get_settings

    predictions = pd.read_parquet(get_settings().models / "xhr" / "predictions.parquet")
    for game_pk in detect(predictions).flagged["game_pk"].head(5):
        report = recap_report(int(game_pk))
        if report is not None:
            reports.append(report)

    conditions = read_table("silver", "game_conditions")
    if not conditions.empty:
        for game_pk in conditions["game_pk"].tail(5):
            report = preview_report(int(game_pk))
            if report is not None:
                reports.append(report)

    assert len(reports) > 3
    for report in reports:
        for sentence in [report.title, *report.paragraphs, *report.caveats]:
            clean, offender = voice.sentence_is_clean(sentence)
            assert clean, f"{offender!r} in: {sentence}"


def test_season_report_quotes_the_attribution_interval(
    attribution: dict[str, float], calibration: dict[str, float]
) -> None:
    """The most quotable number in the project must ship with its uncertainty.

    It is repeated in a sentence on the dashboard front page, and a bare point
    estimate invites being read as exact.
    """
    report = season(
        attribution,
        calibration,
        interval={"attributed": 322.8, "low": 289.0, "high": 356.0},
    )
    joined = " ".join(report.paragraphs)

    assert "95% interval" in joined
    assert "+289" in joined
    assert "+356" in joined


def test_season_report_omits_the_interval_when_it_has_none() -> None:
    """A missing interval must not print an empty bracket."""
    report = season(
        {
            "games": 40.0,
            "actual_home_runs": 90.0,
            "expected_home_runs": 92.0,
            "expected_at_neutral_air": 85.0,
            "attributed_to_conditions": 7.0,
        },
        {"mean_z": 0.0, "sd_z": 1.0},
    )
    assert "interval" not in " ".join(report.paragraphs)
