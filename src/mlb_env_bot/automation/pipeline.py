"""The daily run.

Composes steps that already exist and are already tested. This module adds
ordering, a gate, and a record -- not new behaviour. Anything it did itself
would be a second implementation of something the CLI already does, and the
two would drift.

THREE RULES
-----------
1. **Verification is a gate, not a report.** If the reconciliations fail, the
   run stops before retraining and before publishing flags. Yesterday's
   correct model beats today's model fitted on data that failed its own
   checks, and a pipeline that trains anyway will eventually train on
   something broken and say nothing.

2. **Every step is idempotent.** Raw responses are immutable and completed
   games are never refetched, so a re-run costs almost nothing and changes
   nothing. That matters because the honest response to a half-finished run is
   to run it again, and that has to be safe.

3. **A run that does nothing says so.** Out of season there is no new data,
   and the run should report "nothing to do" rather than either failing or
   quietly producing the same artifacts with a new timestamp.

WHAT IS DELIBERATELY NOT AUTOMATED
-----------------------------------
The reference table. `reference/stadiums.csv` is hand-curated ground truth and
CLAUDE.md says not to modify it without asking. A nightly job that rewrote it
from an API response would silently overwrite a human-verified value the first
time the endpoint changed shape.
"""

import json
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

RETRAIN_DAYS = 14
"""Days between model refits.

The same cadence the Phase 12 backtest was measured under. If the scheduled
system retrained daily while the backtest scored a fortnightly one, the
backtest would no longer describe the thing that is running.
"""


class Outcome(StrEnum):
    """What happened to one step."""

    OK = "ok"
    SKIPPED = "skipped"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass(slots=True)
class StepResult:
    """One step's outcome.

    Attributes:
        name: Step name.
        outcome: What happened.
        seconds: Wall time.
        detail: One-line human summary.
        error: Traceback, when it failed.
    """

    name: str
    outcome: Outcome
    seconds: float
    detail: str = ""
    error: str | None = None

    def line(self) -> str:
        """One line for a log or a terminal."""
        mark = {
            Outcome.OK: "ok",
            Outcome.SKIPPED: "--",
            Outcome.FAILED: "FAILED",
            Outcome.BLOCKED: "blocked",
        }[self.outcome]
        return f"{mark:<8}{self.name:<22}{self.seconds:6.1f}s  {self.detail}"


@dataclass(slots=True)
class RunContext:
    """What a step needs to know.

    The season is a property of the run, not of the installation: a scheduled
    job in April 2027 should be working on 2027 without anyone editing a
    config file. It defaults to the current year for that reason.

    Attributes:
        settings: Resolved settings.
        season: Season being brought up to date.
    """

    settings: Settings
    season: int


@dataclass(slots=True)
class Step:
    """A unit of work in the daily run.

    Attributes:
        name: Identifier, used in the record.
        run: Does the work, returns a one-line summary.
        needs_verification: Whether this step may only run once the
            reconciliations have passed.
        cadence_days: Run at most this often. None means every run.
    """

    name: str
    run: Callable[[RunContext], str]
    needs_verification: bool = False
    cadence_days: int | None = None


@dataclass(slots=True)
class RunRecord:
    """What one daily run did.

    Persisted so that "why is there no flag for Tuesday" has an answer.
    """

    started_utc: str
    finished_utc: str = ""
    steps: list[StepResult] = field(default_factory=list)
    verified: bool | None = None
    verification_detail: str = ""

    @property
    def failed(self) -> list[StepResult]:
        """Steps that did not complete."""
        return [s for s in self.steps if s.outcome is Outcome.FAILED]

    @property
    def ok(self) -> bool:
        """Whether the run completed without a failure."""
        return not self.failed

    def describe(self) -> str:
        """One-line human summary."""
        counts: dict[str, int] = {}
        for step in self.steps:
            counts[step.outcome] = counts.get(step.outcome, 0) + 1
        parts = ", ".join(f"{v} {k}" for k, v in counts.items())
        return f"{len(self.steps)} steps: {parts}"

    def as_dict(self) -> dict[str, Any]:
        """Serialisable form."""
        return {
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "verified": self.verified,
            "verification_detail": self.verification_detail,
            "ok": self.ok,
            "steps": [
                {
                    "name": s.name,
                    "outcome": str(s.outcome),
                    "seconds": round(s.seconds, 2),
                    "detail": s.detail,
                    "error": s.error,
                }
                for s in self.steps
            ],
        }


def _step_ingest_schedule(context: RunContext) -> str:
    """Refresh the season index. One request."""
    from mlb_env_bot.ingest.mlb_client import MLBStatsClient
    from mlb_env_bot.ingest.mlb_schedule import ScheduleIngest

    with MLBStatsClient(context.settings) as client:
        games = ScheduleIngest(client).fetch_season(context.season, refresh=True)
    finals = sum(1 for g in games if g.is_final)
    return f"season {context.season}: {len(games):,} games, {finals:,} final"


def _step_ingest_games(context: RunContext) -> str:
    """Fetch GUMBO for games not already archived as final.

    A completed game is immutable, so this costs nothing for anything already
    in the archive -- which is what makes a daily run cheap in October.
    """
    from mlb_env_bot.ingest.mlb_client import MLBStatsClient
    from mlb_env_bot.ingest.mlb_gumbo import GumboIngest
    from mlb_env_bot.ingest.mlb_schedule import ScheduleIngest

    with MLBStatsClient(context.settings) as client:
        games = ScheduleIngest(client).fetch_season(context.season)
        finals = [g for g in games if g.is_final]
        summary = GumboIngest(client).backfill(finals, finals_only=True)
    return summary.describe()


def _step_ingest_statcast(context: RunContext) -> str:
    """Fetch Baseball Savant, one day per request.

    Raises:
        RuntimeError: If any day came back at the row cap. Savant truncates
            silently, and a truncated file in an immutable archive is a
            permanent hole -- so this fails the run rather than continuing on
            data that is quietly incomplete.
    """
    from datetime import date

    from mlb_env_bot.ingest.mlb_client import MLBStatsClient
    from mlb_env_bot.ingest.mlb_schedule import ScheduleIngest
    from mlb_env_bot.ingest.savant import SavantIngest

    with MLBStatsClient(context.settings) as client:
        games = ScheduleIngest(client).fetch_season(context.season)

    days = sorted({g.official_date for g in games if g.is_final and g.official_date})
    with SavantIngest(context.settings) as ingest:
        summary = ingest.backfill([date.fromisoformat(d) for d in days], season=context.season)

    if summary.truncated:
        msg = (
            f"{summary.truncated} day(s) hit Savant's row cap and were not "
            "archived; split those queries before trusting the season"
        )
        raise RuntimeError(msg)
    return summary.describe()


def weather_plan(
    season: int, settings: Settings
) -> tuple[list[tuple[str, float | None, float | None]], str, str]:
    """Which parks to fetch weather for in a season, and over which dates.

    Only the parks the season schedule says hosted a game, and only from the
    day before its first game to the day after its last -- a 7pm Pacific
    first pitch is the next day in UTC. Open-Meteo counts a request by its
    length, so a March-to-November window at every park in the table spent
    the daily allowance on weather nobody played in. Without an archived
    schedule it falls back to every park over March to mid-November.

    Returns:
        ``(parks, start, end)``.
    """
    from datetime import date, timedelta

    from mlb_env_bot.ingest.mlb_client import MLBStatsClient
    from mlb_env_bot.ingest.mlb_schedule import ScheduleIngest
    from mlb_env_bot.reference.stadiums import load_stadiums

    stadiums = load_stadiums(settings=settings)
    every = [(s.park_id, s.latitude_deg, s.longitude_deg) for s in stadiums]
    fallback = (every, f"{season}-03-01", f"{season}-11-15")
    with MLBStatsClient(settings) as client:
        if not client.archive.exists("schedule", f"season-{season}-R", str(season)):
            return fallback
        games = ScheduleIngest(client).fetch_season(season)
    venues = {g.venue_id for g in games if g.venue_id is not None}
    dates = sorted(g.official_date for g in games if g.official_date)
    if not venues or not dates:
        return fallback
    parks = [
        (s.park_id, s.latitude_deg, s.longitude_deg) for s in stadiums if s.mlb_venue_id in venues
    ]
    start = (date.fromisoformat(dates[0]) - timedelta(days=1)).isoformat()
    end = (date.fromisoformat(dates[-1]) + timedelta(days=1)).isoformat()
    return parks, start, end


def _step_ingest_weather(context: RunContext) -> str:
    """Fetch observations and forecasts for the parks the season is played in.

    Both endpoints, always. They are different numbers answering different
    questions, and a pre-game flag built on the observation would be using
    information nobody had.
    """
    from mlb_env_bot.ingest.open_meteo import OpenMeteoIngest, WeatherKind

    parks, start, end = weather_plan(context.season, context.settings)
    kinds: tuple[WeatherKind, ...] = ("archive", "forecast")
    with OpenMeteoIngest(context.settings) as ingest:
        summary = ingest.backfill(parks, context.season, start, end, kinds=kinds)
    return summary.describe()


def _step_parse_bronze(context: RunContext) -> str:
    """Raw to bronze for every archived season, no requests.

    Every season, not just the current one: a bronze table is written whole,
    so parsing one season would replace the others.
    """
    from mlb_env_bot.parse.bronze import build_bronze_from_archive

    report, _ = build_bronze_from_archive(None, context.settings)
    return report.describe()


def _step_parse_statcast(context: RunContext) -> str:
    """Savant archive to bronze, under an explicit schema."""
    from mlb_env_bot.parse.bronze import build_statcast_bronze

    report, _ = build_statcast_bronze(None, context.settings, write=True)
    return report.describe()


def _step_parse_weather(context: RunContext) -> str:
    """Open-Meteo archive to bronze."""
    from mlb_env_bot.parse.bronze import build_weather_bronze_from_archive

    report, _ = build_weather_bronze_from_archive(None, context.settings, write=True)
    return report.describe()


def _step_parse_silver(context: RunContext) -> str:
    """Bronze to silver: cleaned, typed, joined, conditions attached."""
    from mlb_env_bot.parse.silver import build_silver_by_season

    reports = build_silver_by_season(context.settings)
    return "; ".join(f"{season}: {report.describe()}" for season, report in reports.items())


def _step_build_features(context: RunContext) -> str:
    """Silver to gold."""
    from mlb_env_bot.features.build import build_gold

    report, _ = build_gold(context.settings)
    return report.describe()


def _step_build_profiles(context: RunContext) -> str:
    """Pitch-type and location profiles from the rebuilt pitch grain.

    Verification checks the profiles against their own definition, so a store
    whose pitch grain moved on without them fails to verify and nothing trains.
    """
    from mlb_env_bot.features.pitch_profile import build_and_write

    counts = build_and_write(context.settings)
    return ", ".join(f"{role} {rows:,} slices" for role, rows in sorted(counts.items()))


def _step_train_models(context: RunContext) -> str:
    """Refit every component model.

    Gated on verification and on the retrain cadence, so the expensive step
    runs neither on suspect data nor more often than the backtest measured.
    """
    from mlb_env_bot.models import win
    from mlb_env_bot.models.train import run_all

    manifests = run_all(settings=context.settings)
    _, measured, _ = win.train_and_save(context.settings)
    parts = [f"{name} {m['rows']:,} rows" for name, m in manifests.items()]
    parts.append(f"win {measured.games:,} games, log loss {measured.log_loss:.4f}")
    return ", ".join(parts)


def _step_publish_flags(context: RunContext) -> str:
    """Write the pre-game flags for the games that have them.

    The daily output. Everything upstream exists so this file can be written.
    """
    from mlb_env_bot.anomaly.flags import flag_games
    from mlb_env_bot.storage import read_table

    conditions = read_table("silver", "game_conditions", context.settings)
    if conditions.empty:
        return "no conditions to flag"

    report = flag_games(conditions)
    out = context.settings.models / "flags"
    out.mkdir(parents=True, exist_ok=True)
    if not report.flags.empty:
        report.flags.to_parquet(out / "pregame_flags.parquet", index=False)
    return report.describe()


STEPS: tuple[Step, ...] = (
    Step("ingest_schedule", _step_ingest_schedule),
    Step("ingest_games", _step_ingest_games),
    Step("ingest_statcast", _step_ingest_statcast),
    Step("ingest_weather", _step_ingest_weather),
    Step("parse_bronze", _step_parse_bronze),
    Step("parse_statcast", _step_parse_statcast),
    Step("parse_weather", _step_parse_weather),
    Step("parse_silver", _step_parse_silver),
    Step("build_features", _step_build_features),
    Step("build_profiles", _step_build_profiles),
    Step("train_models", _step_train_models, needs_verification=True, cadence_days=RETRAIN_DAYS),
    Step("publish_flags", _step_publish_flags, needs_verification=True),
)


def _last_run_of(step_name: str, settings: Settings) -> datetime | None:
    """When a step last completed successfully, from the run records."""
    newest: datetime | None = None
    for record in _read_records(settings):
        for step in record.get("steps", []):
            if step.get("name") != step_name or step.get("outcome") != "ok":
                continue
            stamp = datetime.fromisoformat(record["started_utc"])
            if newest is None or stamp > newest:
                newest = stamp
    return newest


def _read_records(settings: Settings) -> list[dict[str, Any]]:
    """Every persisted run record, oldest first."""
    directory = settings.models / "runs"
    if not directory.exists():
        return []
    records = []
    for path in sorted(directory.glob("*.json")):
        try:
            records.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return records


def _due(step: Step, settings: Settings, now: datetime) -> bool:
    """Whether a step on a cadence is due."""
    if step.cadence_days is None:
        return True
    last = _last_run_of(step.name, settings)
    if last is None:
        return True
    return (now - last).days >= step.cadence_days


def daily_run(
    *,
    season: int | None = None,
    settings: Settings | None = None,
    steps: tuple[Step, ...] = STEPS,
    skip_ingest: bool = False,
    force: bool = False,
) -> RunRecord:
    """Bring the system up to date, then verify, then publish.

    The order is the point. Ingest and parse run first and unconditionally.
    Then the reconciliations run. Only if they pass do the model refit and the
    flag publication happen -- because a model fitted on data that failed its
    own checks is worse than no new model, and a flag published from it is
    worse still.

    Args:
        season: Season to bring up to date. Defaults to the current year.
        settings: Settings override.
        steps: Steps to run. Overridable for tests.
        skip_ingest: Skip the network steps and reprocess what is archived.
        force: Run cadenced steps even if they are not due.

    Returns:
        The run record, which is also persisted.
    """
    resolved = settings or get_settings()
    now = datetime.now(UTC)
    context = RunContext(settings=resolved, season=season or now.year)
    record = RunRecord(started_utc=now.isoformat())

    verified: bool | None = None
    for step in steps:
        if skip_ingest and step.name.startswith("ingest_"):
            record.steps.append(StepResult(step.name, Outcome.SKIPPED, 0.0, "ingest skipped"))
            continue

        if step.needs_verification:
            if verified is None:
                verified = _verify(record, resolved)
            if not verified:
                record.steps.append(
                    StepResult(
                        step.name,
                        Outcome.BLOCKED,
                        0.0,
                        "reconciliations failed; not run",
                    )
                )
                continue

        if not force and not _due(step, resolved, now):
            record.steps.append(
                StepResult(
                    step.name,
                    Outcome.SKIPPED,
                    0.0,
                    f"not due; runs every {step.cadence_days} days",
                )
            )
            continue

        started = time.monotonic()
        try:
            detail = step.run(context)
            outcome, error = Outcome.OK, None
        except Exception as exc:
            detail, outcome, error = str(exc), Outcome.FAILED, traceback.format_exc()
            log.error("pipeline_step_failed", step=step.name, error=str(exc))

        result = StepResult(step.name, outcome, time.monotonic() - started, detail, error)
        record.steps.append(result)
        log.info("pipeline_step", **{"summary": result.line()})

        if outcome is Outcome.FAILED:
            break

    record.finished_utc = datetime.now(UTC).isoformat()
    record.verified = verified
    _persist(record, resolved)
    log.info("pipeline_run", **{"summary": record.describe()})
    return record


def _verify(record: RunRecord, settings: Settings) -> bool:
    """Run the reconciliations and record the outcome.

    This is the gate. Its result decides whether anything downstream runs at
    all, so its own failure counts as a failure to verify rather than as a
    pass.
    """
    from mlb_env_bot.parse.verify import verify

    started = time.monotonic()
    try:
        report = verify(settings)
        passed = not report.failed
        detail = report.describe()
        if not passed:
            detail += " -- " + ", ".join(c.name for c in report.failed[:5])
    except Exception as exc:
        passed, detail = False, f"verification itself failed: {exc}"

    record.verification_detail = detail
    record.steps.append(
        StepResult(
            "verify",
            Outcome.OK if passed else Outcome.FAILED,
            time.monotonic() - started,
            detail,
        )
    )
    return passed


def _persist(record: RunRecord, settings: Settings) -> None:
    """Write the run record.

    Kept so that "why is there no flag for Tuesday" has an answer three weeks
    later, and so a cadenced step can tell when it last ran.
    """
    directory = settings.models / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = record.started_utc.replace(":", "").replace("-", "")[:15]
    (directory / f"{stamp}.json").write_text(json.dumps(record.as_dict(), indent=2))


def last_run(settings: Settings | None = None) -> dict[str, Any] | None:
    """The most recent run record, or None if the job has never run."""
    records = _read_records(settings or get_settings())
    return records[-1] if records else None
