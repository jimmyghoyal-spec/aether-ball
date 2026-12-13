"""The scheduled run.

An orchestrator is mostly ordering and refusal, so that is what these test.
The load-bearing one is the gate: a pipeline that retrains after its own
reconciliations failed will eventually train on something broken and say
nothing about it.
"""

import json

import pytest

from mlb_env_bot.automation import schedule
from mlb_env_bot.automation.pipeline import (
    STEPS,
    Outcome,
    RunContext,
    Step,
    StepResult,
    daily_run,
    last_run,
)
from mlb_env_bot.config import get_settings


@pytest.fixture
def settings(tmp_path):  # type: ignore[no-untyped-def]
    """Settings rooted in a temporary directory."""
    return get_settings().model_copy(update={"project_root": tmp_path})


def _step(name: str, detail: str = "done", **kwargs: object) -> Step:
    """A step that succeeds and records that it ran."""
    return Step(name, lambda _c: detail, **kwargs)  # type: ignore[arg-type]


def _failing(name: str) -> Step:
    """A step that raises."""

    def boom(_context: RunContext) -> str:
        msg = "upstream exploded"
        raise RuntimeError(msg)

    return Step(name, boom)


def test_failed_verification_blocks_training_and_publishing(settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The rule the whole module exists for.

    Yesterday's correct model beats today's model fitted on data that failed
    its own checks, and a flag published from it is worse still.
    """

    def failing_verify(record, _settings) -> bool:  # type: ignore[no-untyped-def]
        record.steps.append(StepResult("verify", Outcome.FAILED, 0.0, "2 checks failed"))
        return False

    monkeypatch.setattr("mlb_env_bot.automation.pipeline._verify", failing_verify)
    steps = (
        _step("parse"),
        _step("train", needs_verification=True),
        _step("publish", needs_verification=True),
    )
    record = daily_run(settings=settings, steps=steps, season=2026)

    by_name = {s.name: s for s in record.steps}
    assert by_name["parse"].outcome is Outcome.OK
    assert by_name["train"].outcome is Outcome.BLOCKED
    assert by_name["publish"].outcome is Outcome.BLOCKED


def test_passing_verification_lets_the_gated_steps_run(settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The gate opens when the checks hold."""
    monkeypatch.setattr("mlb_env_bot.automation.pipeline._verify", lambda _r, _s: True)
    steps = (_step("parse"), _step("train", needs_verification=True))
    record = daily_run(settings=settings, steps=steps, season=2026)

    assert all(s.outcome is Outcome.OK for s in record.steps)


def test_verification_runs_once_even_with_several_gated_steps(settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Reconciling the whole season twice per run would double the cost."""
    calls = {"n": 0}

    def counting(_record, _s) -> bool:  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return True

    monkeypatch.setattr("mlb_env_bot.automation.pipeline._verify", counting)
    steps = (
        _step("a", needs_verification=True),
        _step("b", needs_verification=True),
        _step("c", needs_verification=True),
    )
    daily_run(settings=settings, steps=steps, season=2026)

    assert calls["n"] == 1


def test_a_failed_step_stops_everything_after_it(settings) -> None:  # type: ignore[no-untyped-def]
    """Parsing a half-fetched season produces a table that looks complete.

    Which is worse than no table, so the run stops rather than carrying on.
    """
    steps = (_step("first"), _failing("second"), _step("third"))
    record = daily_run(settings=settings, steps=steps, season=2026)

    names = [s.name for s in record.steps]
    assert names == ["first", "second"]
    assert record.failed[0].name == "second"
    assert not record.ok


def test_a_failed_step_records_its_traceback(settings) -> None:  # type: ignore[no-untyped-def]
    """A cron job nobody is watching must leave enough to debug with."""
    record = daily_run(settings=settings, steps=(_failing("boom"),), season=2026)

    assert "RuntimeError" in (record.steps[0].error or "")
    assert "upstream exploded" in record.steps[0].detail


def test_a_step_failure_does_not_raise(settings) -> None:  # type: ignore[no-untyped-def]
    """The run records and reports; it does not explode into the scheduler."""
    record = daily_run(settings=settings, steps=(_failing("boom"),), season=2026)
    assert record.steps[0].outcome is Outcome.FAILED


def test_a_cadenced_step_is_skipped_when_it_ran_recently(settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Retraining daily would stop the backtest describing what is running.

    Phase 12 measured a fortnightly cadence, so the scheduled system uses one.
    """
    monkeypatch.setattr("mlb_env_bot.automation.pipeline._verify", lambda _r, _s: True)
    steps = (_step("train", needs_verification=True, cadence_days=14),)

    first = daily_run(settings=settings, steps=steps, season=2026)
    second = daily_run(settings=settings, steps=steps, season=2026)

    assert first.steps[-1].outcome is Outcome.OK
    assert second.steps[-1].outcome is Outcome.SKIPPED
    assert "not due" in second.steps[-1].detail


def test_force_overrides_the_cadence(settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """An operator asking for a refit should get one."""
    monkeypatch.setattr("mlb_env_bot.automation.pipeline._verify", lambda _r, _s: True)
    steps = (_step("train", needs_verification=True, cadence_days=14),)

    daily_run(settings=settings, steps=steps, season=2026)
    forced = daily_run(settings=settings, steps=steps, season=2026, force=True)

    assert forced.steps[-1].outcome is Outcome.OK


def test_skip_ingest_skips_only_the_network_steps(settings) -> None:  # type: ignore[no-untyped-def]
    """Reprocessing what is archived must not touch the network."""
    steps = (_step("ingest_games"), _step("parse_bronze"))
    record = daily_run(settings=settings, steps=steps, season=2026, skip_ingest=True)

    by_name = {s.name: s for s in record.steps}
    assert by_name["ingest_games"].outcome is Outcome.SKIPPED
    assert by_name["parse_bronze"].outcome is Outcome.OK


def test_the_season_defaults_to_the_current_year(settings) -> None:  # type: ignore[no-untyped-def]
    """A job running in April 2027 should work on 2027 without an edit."""
    from datetime import UTC, datetime

    seen: dict[str, int] = {}
    steps = (Step("probe", lambda c: str(seen.setdefault("season", c.season))),)
    daily_run(settings=settings, steps=steps)

    assert seen["season"] == datetime.now(UTC).year


def test_every_run_is_recorded(settings) -> None:  # type: ignore[no-untyped-def]
    """ "Why is there no flag for Tuesday" needs an answer weeks later."""
    daily_run(settings=settings, steps=(_step("only"),), season=2026)

    record = last_run(settings)
    assert record is not None
    assert record["steps"][0]["name"] == "only"
    assert record["ok"] is True


def test_a_corrupt_record_does_not_break_the_next_run(settings) -> None:  # type: ignore[no-untyped-def]
    """A run killed mid-write leaves a truncated file.

    The next run should not care: it is a log, not a dependency.
    """
    directory = settings.models / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "20260101T000000.json").write_text("{not json")

    record = daily_run(settings=settings, steps=(_step("only"),), season=2026)
    assert record.ok


def test_record_is_json_serialisable(settings) -> None:  # type: ignore[no-untyped-def]
    """It is written to disk, so it has to survive the round trip."""
    record = daily_run(settings=settings, steps=(_step("only"),), season=2026)
    assert json.loads(json.dumps(record.as_dict()))["ok"] is True


def test_ingest_runs_before_parse_before_features(settings) -> None:  # type: ignore[no-untyped-def]
    """Order is the whole contribution of this module."""
    names = [s.name for s in STEPS]
    assert names.index("ingest_games") < names.index("parse_bronze")
    assert names.index("parse_bronze") < names.index("parse_silver")
    assert names.index("parse_silver") < names.index("build_features")
    assert names.index("build_features") < names.index("build_profiles")
    assert names.index("build_profiles") < names.index("train_models")


def test_only_the_expensive_half_is_gated() -> None:
    """Ingest and parse run unconditionally; training and publishing do not.

    Gating the parse would mean a failed check left the store stale, and the
    next run would verify the same stale store and fail identically.
    """
    gated = {s.name for s in STEPS if s.needs_verification}
    assert gated == {"train_models", "publish_flags"}


def test_the_reference_table_is_never_automated() -> None:
    """CLAUDE.md: hand-curated ground truth, do not modify without asking.

    A nightly job that rewrote it from an API response would overwrite a
    human-verified value the first time the endpoint changed shape.
    """
    assert not any("reference" in s.name for s in STEPS)


def test_plist_uses_an_absolute_interpreter_path(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """launchd runs with a minimal PATH.

    A bare command name does not resolve, and the job fails silently every
    morning -- the worst possible failure mode for something nobody watches.
    """
    plist = schedule.render_plist(tmp_path, uv_path="/opt/homebrew/bin/uv")
    assert "<string>/opt/homebrew/bin/uv</string>" in plist


def test_plist_does_not_run_at_load(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Installing the job should not kick off a full ingest immediately."""
    plist = schedule.render_plist(tmp_path)
    assert "<key>RunAtLoad</key>\n  <false/>" in plist


def test_plist_captures_both_streams(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A 09:00 failure is only debuggable if it was written down."""
    plist = schedule.render_plist(tmp_path)
    assert "StandardOutPath" in plist
    assert "StandardErrorPath" in plist


def test_install_instructions_do_not_load_anything(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The command is printed, not run.

    A scheduled job is a persistent change to someone's machine and that
    decision is theirs.
    """
    text = schedule.install_instructions(tmp_path / "x.plist")
    assert "launchctl load" in text
    assert "remove with" in text
