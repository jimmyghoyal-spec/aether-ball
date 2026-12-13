"""`envbot` command line interface."""

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from mlb_env_bot.config import get_settings
from mlb_env_bot.logging_setup import configure_logging, get_logger

app = typer.Typer(
    name="envbot",
    help="Model how physical and contextual conditions affect MLB outcomes.",
    no_args_is_help=True,
    add_completion=False,
)
catalog_app = typer.Typer(help="Inspect and export the tracked-statistic catalog.")
data_app = typer.Typer(help="Inspect the local data lake.")
ref_app = typer.Typer(help="The stadium reference table -- hand-curated ground truth.")
ingest_app = typer.Typer(help="Fetch source data into the immutable raw archive.")
features_app = typer.Typer(help="Build and inspect the gold feature store.")
model_app = typer.Typer(help="Train and inspect the L1 component models.")
sim_app = typer.Typer(help="Monte Carlo game simulator composing the L1 models.")
app_app = typer.Typer(help="The desktop app: install it, open it, stop it.")
profile_app = typer.Typer(help="Pitch type and location profiles.")
sealed_app = typer.Typer(help="Predictions sealed before first pitch.")
odds_app = typer.Typer(help="Fair odds for games, and how they compare with the market.")
say_app = typer.Typer(help="The system's findings, in sentences.")
run_app = typer.Typer(help="Scheduled operation: bring the system up to date.")
backtest_app = typer.Typer(help="Roll the whole system forward through a season and score it.")
anomaly_app = typer.Typer(help="Pre-game condition flags and post-game residual attribution.")
parse_app = typer.Typer(help="Reprocess the raw archive into bronze and silver.")
site_app = typer.Typer(help="A static copy of the dashboard, for GitHub Pages.")
app.add_typer(catalog_app, name="catalog")
app.add_typer(data_app, name="data")
app.add_typer(ref_app, name="reference")
app.add_typer(ingest_app, name="ingest")
app.add_typer(parse_app, name="parse")
app.add_typer(features_app, name="features")
app.add_typer(model_app, name="model")
app.add_typer(sim_app, name="sim")
app.add_typer(anomaly_app, name="anomaly")
app.add_typer(backtest_app, name="backtest")
app.add_typer(run_app, name="run")
app.add_typer(say_app, name="say")
app.add_typer(app_app, name="app")
app.add_typer(odds_app, name="odds")
app.add_typer(profile_app, name="profile")
app.add_typer(sealed_app, name="sealed")
app.add_typer(site_app, name="site")

log = get_logger(__name__)


@app.callback()
def main(
    log_level: Annotated[str, typer.Option(help="Logging level.")] = "INFO",
    json_logs: Annotated[bool, typer.Option(help="Force JSON log output.")] = False,
) -> None:
    """Configure logging before any subcommand runs."""
    configure_logging(log_level, force_json=json_logs)


@app.command()
def status() -> None:
    """Show the medallion layout and which tables exist."""
    from mlb_env_bot.dashboard.queries import pipeline_status

    s = get_settings()
    st = pipeline_status(s)
    c = st["catalog"]

    typer.secho("mlb-env-bot", bold=True)
    typer.echo(f"  root       {s.project_root}")
    for layer in ("raw", "bronze", "silver", "gold", "models"):
        path = getattr(s, layer if layer != "models" else "models")
        mark = "ok " if path.exists() else "-- "
        typer.echo(f"  {layer:<10} {mark}{path}")
    typer.echo(f"  reference  {'ok ' if s.reference.exists() else '-- '}{s.reference}")

    typer.echo("")
    typer.secho("Catalog", bold=True)
    typer.echo(f"  {c['stats']} statistics, {c['splittable']} splittable")
    typer.echo(f"  {c['conditions']} condition dimensions, {c['bins']} bins")
    typer.echo(f"  {c['policies']} split policies, {c['cells']:,} conditional cells")

    typer.echo("")
    typer.secho("Feature store", bold=True)
    typer.echo(f"  {st['tables_built']} of {st['tables_expected']} tables built")
    for t in st["gold"]:
        mark = "ok " if t["exists"] else "-- "
        rows = f"{t['rows']:,} rows" if t["rows"] is not None else "not built"
        typer.echo(f"  {mark}{t['name']:<26} {rows:<16} {t['phase']}")


@catalog_app.command("list")
def catalog_list(
    kind: Annotated[str, typer.Option(help="stats, conditions, or both.")] = "both",
    family: Annotated[str, typer.Option(help="Filter to one family.")] = "",
) -> None:
    """List tracked statistics and condition dimensions."""
    from mlb_env_bot.features.catalog import CATALOG

    if kind in ("stats", "both"):
        typer.secho("Statistics", bold=True)
        for st in CATALOG.stats:
            if family and st.family != family:
                continue
            flag = "split" if st.splittable else "     "
            typer.echo(f"  {st.key:<28} {flag}  {st.family:<22} {st.name}")

    if kind in ("conditions", "both"):
        typer.echo("")
        typer.secho("Conditions", bold=True)
        for cond in CATALOG.conditions:
            if family and cond.family != family:
                continue
            bins = f"{len(cond.bins)} bins" if cond.bins else "continuous"
            typer.echo(f"  {cond.key:<28} {bins:<12} {cond.family:<18} {cond.name}")


@catalog_app.command("show")
def catalog_show(key: Annotated[str, typer.Argument(help="Statistic or condition key.")]) -> None:
    """Show everything known about one statistic or condition.

    Raises:
        typer.Exit: If the key is not in the catalog.
    """
    from mlb_env_bot.features.catalog import CATALOG

    try:
        st = CATALOG.stat(key)
    except KeyError:
        st = None

    if st is not None:
        typer.secho(f"{st.name}  ({st.key})", bold=True)
        typer.echo(f"  entity      {st.entity.value}")
        typer.echo(f"  family      {st.family}")
        typer.echo(f"  unit        {st.unit.value}")
        typer.echo(f"  source      {st.source.value}")
        typer.echo(f"  phase       {st.phase.value}")
        typer.echo(f"  splittable  {st.splittable} (min n {st.min_denominator})")
        typer.echo(f"  definition  {st.definition}")
        if st.notes:
            typer.echo(f"  notes       {st.notes}")
        return

    try:
        cond = CATALOG.condition(key)
    except KeyError:
        typer.secho(f"no statistic or condition named {key!r}", fg="red", err=True)
        raise typer.Exit(code=1) from None

    typer.secho(f"{cond.name}  ({cond.key})", bold=True)
    typer.echo(f"  family      {cond.family}")
    typer.echo(f"  source      {cond.source.value}")
    typer.echo(f"  phase       {cond.phase.value}")
    typer.echo(f"  definition  {cond.definition}")
    typer.echo(f"  when null   {cond.null_policy}")
    if cond.bins:
        typer.echo("  bins")
        for b in cond.bins:
            typer.echo(f"    {b.key:<20} {b.label}")
    if cond.hypothesis:
        typer.echo(f"  prior       {cond.hypothesis}")
    for c in cond.confounds:
        typer.echo(f"  confound    {c}")


@catalog_app.command("export-doc")
def catalog_export(
    out: Annotated[Path, typer.Option(help="Destination markdown file.")] = Path(
        "docs/STATISTICS.md"
    ),
) -> None:
    """Regenerate docs/STATISTICS.md from the catalog."""
    from mlb_env_bot.features.catalog_doc import write

    s = get_settings()
    path = out if out.is_absolute() else s.project_root / out
    written = write(path)
    typer.secho(f"wrote {written}", fg="green")


@catalog_app.command("splits")
def catalog_splits() -> None:
    """Show the split policies and the size of the multiple-comparison budget."""
    from mlb_env_bot.features.catalog import CATALOG

    for i, p in enumerate(CATALOG.policies, start=1):
        typer.secho(f"{i}. {', '.join(p.stat_families)}", bold=True)
        typer.echo(f"   conditions  {', '.join(p.condition_keys)}")
        typer.echo(f"   baseline    {p.baseline.value}")
        typer.echo(f"   min n       {p.min_denominator}")
        typer.echo(f"   why         {p.rationale}")
        typer.echo("")
    typer.secho(f"{CATALOG.split_count():,} conditional cells in total.", bold=True)
    typer.echo("That number is a multiple-comparison budget, not a menu.")


@data_app.command("tables")
def data_tables() -> None:
    """List every expected table and whether it exists."""
    from mlb_env_bot.storage import table_status

    s = get_settings()
    from mlb_env_bot.features.tables import GOLD_TABLES

    for spec in GOLD_TABLES:
        st = table_status("gold", spec.name, s)
        rows = f"{st.row_count:,}" if st.row_count is not None else "-"
        mark = "ok" if st.exists else "--"
        typer.echo(f"  {mark} {spec.name:<26} {rows:>12}  {spec.grain}")


@app.command()
def leakage() -> None:
    """Report every registered feature and its as_of contract status."""
    from mlb_env_bot.features import registry

    if not len(registry):
        typer.secho("No features registered yet.", fg="yellow")
        typer.echo(
            "Features register via the @feature decorator in mlb_env_bot.features. "
            "Registration is what places a feature under tests/test_leakage.py."
        )
        return

    for spec in registry:
        typer.echo(f"  {spec.key:<32} {spec.entity:<12} {spec.qualname}")
    typer.secho(f"{len(registry)} features registered.", bold=True)


@app.command()
def dashboard(
    host: Annotated[str, typer.Option(help="Bind address.")] = "",
    port: Annotated[int, typer.Option(help="Bind port.")] = 0,
) -> None:
    """Serve the local dashboard."""
    from mlb_env_bot.dashboard.app import serve

    s = get_settings()
    h, p = host or s.dashboard_host, port or s.dashboard_port
    typer.secho(f"dashboard on http://{h}:{p}", fg="green", bold=True)
    serve(h, p)


@app.command()
def now() -> None:
    """Print the current UTC instant, the default as_of for a live run."""
    typer.echo(datetime.now(UTC).isoformat())


@ref_app.command("build")
def reference_build(
    season: Annotated[
        int, typer.Option(help="Season for the club-to-venue map. 0 uses the configured season.")
    ] = 0,
    refresh: Annotated[bool, typer.Option(help="Re-request even if already archived.")] = False,
    write: Annotated[bool, typer.Option(help="Write the table. Off by default.")] = False,
) -> None:
    """Build a candidate stadium table from the MLB Stats API.

    Dry run unless ``--write`` is passed, and even then it refuses to clobber a
    populated table without ``--force``. The stadium table is ground truth
    (CLAUDE.md) and a person reviews the diff before it lands.

    Raises:
        typer.Exit: If the candidate table has validation errors.
    """
    season = season or get_settings().season
    from mlb_env_bot.ingest.mlb_venues import MLBVenueClient
    from mlb_env_bot.reference.stadiums import (
        build_from_archive,
        load_stadiums,
        stadium_csv_path,
        validate_stadiums,
        write_stadiums,
    )

    settings = get_settings()
    path = stadium_csv_path(settings)

    existing_ids: dict[int, str] = {}
    existing_count = 0
    if path.exists():
        for stadium in load_stadiums(path=path):
            existing_count += 1
            if stadium.mlb_venue_id is not None:
                existing_ids[stadium.mlb_venue_id] = stadium.park_id

    with MLBVenueClient(settings) as client:
        fetched = client.fetch(season, refresh=refresh)
        venues, teams = client.read_archived(season)
    typer.echo(f"archive: {'cached' if fetched.from_cache else 'fetched'} season {season}")

    hosted = _hosted_counts(season, settings)
    if hosted:
        typer.echo(f"season schedule: {len(hosted)} venues hosted a game")

    report = build_from_archive(
        venues, teams, season, existing_ids=existing_ids, hosted_counts=hosted
    )
    typer.echo(f"built {len(report.stadiums)} parks")
    _report_build(report)

    findings = validate_stadiums(report.stadiums)
    errors = [f for f in findings if f.level == "error"]
    if errors:
        typer.secho(f"\n{len(errors)} validation errors; not writing", fg="red", bold=True)
        for finding in errors:
            typer.echo(f"  {finding.park_id or '(table)'} {finding.field}: {finding.message}")
        raise typer.Exit(code=1)

    if not write:
        typer.secho("\ndry run. Pass --write to update the table.", bold=True)
        return

    if existing_count and not _confirm_overwrite(existing_count):
        typer.echo("aborted.")
        raise typer.Exit(code=1)

    written = write_stadiums(report.stadiums, path=path, settings=settings)
    typer.secho(f"\nwrote {written}", fg="green")
    typer.echo("Review the diff before committing -- this file is ground truth.")


@ref_app.command("extend")
def reference_extend(
    season: Annotated[int, typer.Option(help="Past season whose venues to add.")],
    write: Annotated[bool, typer.Option(help="Append to the table. Off by default.")] = False,
) -> None:
    """Add the venues a past season played in that the table does not hold.

    Append-only: existing rows are never changed. Reads the venue records MLB
    publishes for that season (two requests, archived) and the season
    schedule, which must already be ingested. Dry run unless ``--write``.

    Raises:
        typer.Exit: If the schedule is missing or the result fails validation.
    """
    from mlb_env_bot.ingest.mlb_venues import MLBVenueClient
    from mlb_env_bot.reference.stadiums import (
        build_from_archive,
        extend_from_archive,
        load_stadiums,
        stadium_csv_path,
        validate_stadiums,
        write_stadiums,
    )

    settings = get_settings()
    path = stadium_csv_path(settings)
    existing = load_stadiums(path=path)
    hosted = _hosted_counts(season, settings)
    if not hosted:
        raise typer.Exit(code=1)

    with MLBVenueClient(settings) as client:
        client.fetch(season)
        venues, teams = client.read_archived(season)
    existing_ids = {s.mlb_venue_id: s.park_id for s in existing if s.mlb_venue_id is not None}
    report = build_from_archive(
        venues, teams, season, existing_ids=existing_ids, hosted_counts=hosted
    )
    additions = extend_from_archive(existing, report, season, hosted)

    built = {s.mlb_venue_id for s in report.stadiums}
    absent = sorted(v for v in hosted if v not in built and v not in existing_ids)
    for venue_id in absent:
        typer.secho(
            f"  venue {venue_id} hosted {hosted[venue_id]} game(s) and MLB published no "
            f"record for it in {season}; its games keep a null park",
            fg="yellow",
        )
    if not additions:
        typer.echo(f"{season}: nothing to add")
        return
    for stadium in additions:
        gaps = ", ".join(
            f for f in stadium.todo_verify if f in ("center_field_bearing_deg", "elevation_m")
        )
        typer.echo(
            f"  + {stadium.park_id:<34} {stadium.venue_role:<16} venue {stadium.mlb_venue_id:<5} "
            f"{hosted.get(stadium.mlb_venue_id or 0, 0):>3} games"
            + (f"   missing {gaps}" if gaps else "")
        )

    combined = (*existing, *additions)
    errors = [f for f in validate_stadiums(combined) if f.level == "error"]
    if errors:
        typer.secho(f"{len(errors)} validation errors; not writing", fg="red", bold=True)
        for finding in errors:
            typer.echo(f"  {finding.park_id or '(table)'} {finding.field}: {finding.message}")
        raise typer.Exit(code=1)
    if not write:
        typer.secho("dry run. Pass --write to append.", bold=True)
        return
    write_stadiums(combined, path=path, settings=settings)
    typer.secho(f"appended {len(additions)} to {path}", fg="green")


def _hosted_counts(season: int, settings: object) -> dict[int, int]:
    """Venues that actually hosted a game, from the archived season schedule.

    Returns an empty mapping when the schedule has not been ingested, in which
    case the table covers home parks only and neutral-site games will land
    with a null park until the schedule is fetched.
    """
    from mlb_env_bot.ingest.mlb_client import MLBStatsClient
    from mlb_env_bot.ingest.mlb_schedule import ScheduleIngest

    try:
        with MLBStatsClient(settings) as client:  # type: ignore[arg-type]
            ingest = ScheduleIngest(client)
            if not client.archive.exists("schedule", f"season-{season}-R", str(season)):
                typer.secho(
                    "season schedule not archived; run `envbot ingest schedule` first "
                    "or neutral-site venues will be missing",
                    fg="yellow",
                )
                return {}
            return ingest.venue_ids_used(ingest.fetch_season(season))
    except (FileNotFoundError, OSError) as exc:
        typer.secho(f"could not read season schedule: {exc}", fg="yellow")
        return {}


def _report_build(report: object) -> None:
    """Print what the build found that a person should look at."""
    unmapped_roof = getattr(report, "unmapped_roof", ())
    unmapped_surface = getattr(report, "unmapped_surface", ())
    if unmapped_roof or unmapped_surface:
        typer.secho("unmapped source vocabulary (left null, never guessed):", fg="yellow")
        for value in unmapped_roof:
            typer.echo(f"  roof    {value!r}")
        for value in unmapped_surface:
            typer.echo(f"  surface {value!r}")

    unchecked = getattr(report, "unchecked", ())
    if unchecked:
        typer.echo(f"\nno comparable cross-check entry ({len(unchecked)}):")
        for park_id in unchecked:
            typer.echo(f"  {park_id}")

    disputed = getattr(report, "disputed", ())
    if disputed:
        typer.secho(f"\nbearing disputed ({len(disputed)}):", fg="yellow", bold=True)
        for park_id, primary, other, gap in disputed:
            typer.echo(f"  {park_id:<26} MLB {primary:g}  cross-check {other:g}  gap {gap:.0f} deg")
        typer.echo("  MLB value retained. Check these against an aerial image.")


def _confirm_overwrite(existing_count: int) -> bool:
    """Ask before replacing a populated ground-truth table."""
    typer.secho(
        f"\nreference/stadiums.csv already holds {existing_count} parks.",
        fg="yellow",
        bold=True,
    )
    return typer.confirm("Overwrite it?", default=False)


@ref_app.command("validate")
def reference_validate() -> None:
    """Validate the committed stadium table.

    Raises:
        typer.Exit: If the table has validation errors.
    """
    from mlb_env_bot.reference.stadiums import load_stadiums, validate_stadiums

    stadiums = load_stadiums()
    findings = validate_stadiums(stadiums)
    errors = [f for f in findings if f.level == "error"]
    warnings = [f for f in findings if f.level == "warn"]

    typer.echo(f"{len(stadiums)} parks")

    for finding in errors:
        typer.secho(
            f"  ERROR {finding.park_id or '(table)':<20} {finding.field:<26} {finding.message}",
            fg="red",
        )
    for finding in warnings:
        typer.secho(
            f"  warn  {finding.park_id or '(table)':<20} {finding.field:<26} {finding.message}",
            fg="yellow",
        )

    typer.echo("")
    if errors:
        typer.secho(f"{len(errors)} errors, {len(warnings)} warnings", fg="red", bold=True)
        raise typer.Exit(code=1)
    typer.secho(f"no errors, {len(warnings)} warnings", fg="green", bold=True)


@ref_app.command("list")
def reference_list(
    sort: Annotated[str, typer.Option(help="park, elevation, or bearing.")] = "park",
) -> None:
    """List every park with the fields that drive environmental features."""
    from mlb_env_bot.reference.stadiums import load_stadiums

    stadiums = list(load_stadiums())
    if sort == "elevation":
        stadiums.sort(key=lambda s: -(s.elevation_m or -1e9))
    elif sort == "bearing":
        stadiums.sort(
            key=lambda s: (
                s.center_field_bearing_deg if s.center_field_bearing_deg is not None else 1e9
            )
        )

    header = (
        f"  {'park_id':<28} {'tm':<4} {'elev_m':>7} {'bearing':>8}  "
        f"{'roof':<12} {'surf':<6} {'cf_ft':>6}"
    )
    typer.secho(header, bold=True)
    for s in stadiums:
        elev = f"{s.elevation_m:7.1f}" if s.elevation_m is not None else "      -"
        bearing = (
            f"{s.center_field_bearing_deg:8.1f}"
            if s.center_field_bearing_deg is not None
            else "       -"
        )
        flag = " *" if s.is_disputed("center_field_bearing_deg") else ""
        cf = f"{s.cf_ft:6.0f}" if s.cf_ft is not None else "     -"
        typer.echo(
            f"  {s.park_id:<28} {s.team_abbr or '-':<4} {elev} {bearing}{flag:<2} "
            f"{s.roof_type or '-':<12} {s.surface or '-':<6} {cf}"
        )
    typer.echo("\n  * bearing disputed between sources; value is usable, wants a human eye")


@ref_app.command("show")
def reference_show(
    park_id: Annotated[str, typer.Argument(help="Park id, or a team abbreviation.")],
) -> None:
    """Show everything known about one park, gaps included.

    Raises:
        typer.Exit: If no park matches.
    """
    from mlb_env_bot.reference.stadiums import load_stadiums

    stadiums = load_stadiums()
    key = park_id.strip().lower()
    match = next(
        (s for s in stadiums if s.park_id == key or (s.team_abbr or "").lower() == key),
        None,
    )
    if match is None:
        typer.secho(f"no park matching {park_id!r}", fg="red", err=True)
        raise typer.Exit(code=1)

    typer.secho(f"{match.name}  ({match.park_id})", bold=True)
    for field_name in (
        "team_abbr",
        "mlb_venue_id",
        "latitude_deg",
        "longitude_deg",
        "elevation_m",
        "timezone",
        "center_field_bearing_deg",
        "roof_type",
        "surface",
        "capacity",
        "lf_line_ft",
        "lf_power_alley_ft",
        "cf_ft",
        "rf_power_alley_ft",
        "rf_line_ft",
    ):
        value = getattr(match, field_name)
        mark = " [disputed]" if match.is_disputed(field_name) else ""
        typer.echo(f"  {field_name:<26} {value if value is not None else '-'}{mark}")

    if match.todo_verify:
        typer.echo("")
        typer.secho("  unsourced -- null, never guessed:", fg="yellow")
        for field_name in match.todo_verify:
            typer.echo(f"    {field_name}")

    typer.echo("")
    typer.echo(f"  source: {match.source_notes}")


@ingest_app.command("schedule")
def ingest_schedule(
    season: Annotated[int, typer.Option(help="Season to index. 0 uses the configured season.")] = 0,
    game_type: Annotated[str, typer.Option(help="R regular, P postseason, S spring.")] = "R",
    refresh: Annotated[bool, typer.Option(help="Refetch even if archived.")] = False,
) -> None:
    """Fetch a season's schedule index.

    One request for the whole season. This is the index the game-feed backfill
    walks, and the source of truth for which venues actually hosted a game.
    """
    season = season or get_settings().season
    from mlb_env_bot.ingest.mlb_client import MLBStatsClient
    from mlb_env_bot.ingest.mlb_schedule import ScheduleIngest

    with MLBStatsClient(get_settings()) as client:
        ingest = ScheduleIngest(client)
        games = ingest.fetch_season(season, game_type=game_type, refresh=refresh)
        venues = ingest.venue_ids_used(games)

    finals = sum(1 for g in games if g.is_final)
    typer.secho(f"season {season} ({game_type})", bold=True)
    typer.echo(f"  {len(games):,} games, {finals:,} final")
    typer.echo(f"  {len(venues)} venues hosted a game")

    statuses: dict[str, int] = {}
    for game in games:
        statuses[game.status] = statuses.get(game.status, 0) + 1
    for status, count in sorted(statuses.items(), key=lambda kv: -kv[1]):
        typer.echo(f"    {count:>5}  {status}")


@ingest_app.command("games")
def ingest_games(
    season: Annotated[
        int, typer.Option(help="Season to backfill. 0 uses the configured season.")
    ] = 0,
    limit: Annotated[int, typer.Option(help="Stop after N games. 0 for all.")] = 0,
    include_non_final: Annotated[
        bool, typer.Option(help="Also fetch games that are not final.")
    ] = False,
    refresh: Annotated[bool, typer.Option(help="Refetch archived feeds.")] = False,
) -> None:
    """Backfill GUMBO game feeds into the raw archive.

    Completed games are immutable, so an archived final is never refetched and
    re-running this is cheap. About 127 KB gzipped per game, roughly 285 MB and
    twenty minutes for a full season at the 2 req/s ceiling.
    """
    season = season or get_settings().season
    from mlb_env_bot.ingest.mlb_client import MLBStatsClient
    from mlb_env_bot.ingest.mlb_gumbo import GumboIngest
    from mlb_env_bot.ingest.mlb_schedule import ScheduleIngest

    with MLBStatsClient(get_settings()) as client:
        games = ScheduleIngest(client).fetch_season(season)
        target = games if include_non_final else [g for g in games if g.is_final]
        typer.echo(f"{len(target):,} games to consider")

        with typer.progressbar(length=len(target), label="feeds") as bar:
            summary = GumboIngest(client).backfill(
                target,
                finals_only=not include_non_final,
                refresh=refresh,
                limit=limit or None,
                on_progress=lambda _r: bar.update(1),
            )

    typer.secho(summary.describe(), fg="green", bold=True)


@ingest_app.command("status")
def ingest_status() -> None:
    """Show what is in the raw archive."""
    settings = get_settings()
    root = settings.raw / "mlb_stats_api"
    if not root.exists():
        typer.secho("raw archive is empty", fg="yellow")
        return

    typer.secho("data/raw/mlb_stats_api", bold=True)
    for dataset in sorted(p for p in root.iterdir() if p.is_dir()):
        files = list(dataset.rglob("*.json.gz"))
        size = sum(f.stat().st_size for f in files)
        typer.echo(f"  {dataset.name:<14} {len(files):>6,} files  {size / 1e6:>8.1f} MB")


@parse_app.command("bronze")
def parse_bronze(
    season: Annotated[
        int, typer.Option(help="Season to reprocess. 0 for every archived season.")
    ] = 0,
    limit: Annotated[int, typer.Option(help="Stop after N feeds. 0 for all.")] = 0,
    write: Annotated[bool, typer.Option(help="Write Parquet.")] = True,
) -> None:
    """Reprocess the raw archive into bronze tables.

    Reads only from data/raw/, so this costs no requests and can be re-run
    after any parser change.
    """
    from mlb_env_bot.parse.bronze import build_bronze_from_archive

    report, _ = build_bronze_from_archive(
        season or None,
        get_settings(),
        write=write,
        limit=limit or None,
        keep_frames=False,
    )
    typer.secho(report.describe(), bold=True)
    for game_pk, error in report.failures[:10]:
        typer.secho(f"  failed {game_pk}: {error}", fg="red")
    if not write:
        typer.echo("dry run; pass --write to persist")


@parse_app.command("silver")
def parse_silver(
    write: Annotated[bool, typer.Option(help="Write Parquet.")] = True,
) -> None:
    """Build silver from bronze: parsed weather, park join, reconstructed state."""
    from mlb_env_bot.parse.silver import SilverReport, build_silver_by_season

    reports = build_silver_by_season(get_settings(), write=write)
    for season, season_report in reports.items():
        typer.secho(f"{season}: {season_report.describe()}", bold=True)
    report = SilverReport(
        unmatched_venues=[v for r in reports.values() for v in r.unmatched_venues],
        unparsed_wind=sum(r.unparsed_wind for r in reports.values()),
        uncertain_roof=sum(r.uncertain_roof for r in reports.values()),
    )

    if report.unmatched_venues:
        unique = sorted(set(report.unmatched_venues))
        typer.secho(
            f"\n{len(unique)} venue id(s) not in the stadium table: {unique}",
            fg="yellow",
        )
        typer.echo(
            "  Those games carry a null park and are excluded from park-relative "
            "features. Run `envbot ingest schedule` then `envbot reference build "
            "--write` to pick up neutral-site venues."
        )
    if report.unparsed_wind:
        typer.secho(f"{report.unparsed_wind} unparseable wind strings", fg="yellow")
    if report.uncertain_roof:
        typer.secho(f"{report.uncertain_roof} games with an uncertain roof state", fg="yellow")


@parse_app.command("all")
def parse_all(
    season: Annotated[
        int, typer.Option(help="Season to reprocess. 0 for every archived season.")
    ] = 0,
) -> None:
    """Rebuild bronze then silver from the raw archive."""
    from mlb_env_bot.parse.bronze import (
        build_bronze_from_archive,
        build_statcast_bronze,
        build_weather_bronze_from_archive,
    )
    from mlb_env_bot.parse.silver import build_silver_by_season

    settings = get_settings()
    bronze_report, _ = build_bronze_from_archive(
        season or None, settings, write=True, keep_frames=False
    )
    typer.secho(f"bronze: {bronze_report.describe()}", bold=True)

    statcast_report, _ = build_statcast_bronze(season or None, settings, write=True)
    typer.secho(f"statcast: {statcast_report.describe()}", bold=True)

    weather_report, _ = build_weather_bronze_from_archive(season or None, settings, write=True)
    typer.secho(f"weather: {weather_report.describe()}", bold=True)

    for year, silver_report in build_silver_by_season(settings, write=True).items():
        typer.secho(f"silver {year}: {silver_report.describe()}", bold=True)


@parse_app.command("verify")
def parse_verify() -> None:
    """Reconcile the parsed season against facts the feed states independently.

    A parser that is right on one game can still be wrong on the two thousand
    it has not seen. Every check here compares a derived value against a
    separate statement of the same fact, so a silent corruption has somewhere
    to show up.

    Raises:
        typer.Exit: If any reconciliation fails.
    """
    from mlb_env_bot.parse.verify import challenge_summary, verify

    report = verify(get_settings())
    for check in report.checks:
        colour = "green" if check.passed else "red"
        mark = "ok  " if check.passed else "FAIL"
        typer.secho(f"  {mark} {check.name:<30} {check.detail}", fg=colour)
        for offender in check.offenders:
            typer.echo(f"         {offender}")

    typer.echo("")
    summary = challenge_summary(get_settings())
    if not summary.empty:
        typer.secho("ABS challenges by challenger", bold=True)
        for row in summary.to_dict("records"):
            typer.echo(
                f"  {row['challenger_role']:<10} {int(row['challenges']):>6,} challenges  "
                f"{int(row['overturned']):>6,} overturned  "
                f"{row['success_rate'] * 100:>5.1f}% success"
            )
        typer.echo("")

    if report.failed:
        typer.secho(report.describe(), fg="red", bold=True)
        raise typer.Exit(code=1)
    typer.secho(report.describe(), fg="green", bold=True)


@ingest_app.command("statcast")
def ingest_statcast(
    season: Annotated[
        int, typer.Option(help="Season to backfill. 0 uses the configured season.")
    ] = 0,
    limit: Annotated[int, typer.Option(help="Stop after N days. 0 for all.")] = 0,
    refresh: Annotated[bool, typer.Option(help="Refetch archived days.")] = False,
) -> None:
    """Backfill Baseball Savant Statcast, one day per request.

    Chunked by day because Savant caps a query at 30,000 rows and says nothing
    when it truncates. A full slate is about 5,000 pitches, so a day is
    comfortably inside the cap; any response that approaches it is refused
    rather than archived, since a truncated file in an immutable store is a
    permanent hole.

    Rate limited to 1 req/s, half the MLB Stats API's ceiling.

    Raises:
        typer.Exit: If any day came back truncated.
    """
    season = season or get_settings().season
    from datetime import date

    from mlb_env_bot.ingest.mlb_client import MLBStatsClient
    from mlb_env_bot.ingest.mlb_schedule import ScheduleIngest
    from mlb_env_bot.ingest.savant import SavantIngest

    settings = get_settings()
    with MLBStatsClient(settings) as client:
        games = ScheduleIngest(client).fetch_season(season)

    days = sorted({g.official_date for g in games if g.is_final and g.official_date})
    if limit:
        days = days[:limit]
    typer.echo(f"{len(days)} game days in season {season}")

    with SavantIngest(settings) as ingest, typer.progressbar(length=len(days), label="days") as bar:
        summary = ingest.backfill(
            [date.fromisoformat(d) for d in days],
            season=season,
            refresh=refresh,
            on_progress=lambda _r: bar.update(1),
        )

    typer.secho(summary.describe(), fg="green" if not summary.truncated else "red", bold=True)
    if summary.truncated:
        typer.secho(
            "Some days hit the row cap and were NOT archived. Split those queries "
            "further before trusting the season.",
            fg="red",
        )
        raise typer.Exit(code=1)


@parse_app.command("statcast")
def parse_statcast_cmd(
    season: Annotated[
        int, typer.Option(help="Season to reprocess. 0 for every archived season.")
    ] = 0,
    limit: Annotated[int, typer.Option(help="Stop after N days. 0 for all.")] = 0,
    write: Annotated[bool, typer.Option(help="Write Parquet.")] = True,
) -> None:
    """Reprocess the archived Statcast days into bronze.

    Applies the explicit schema, so a column that arrives as an integer one day
    and a float the next lands the same way in both.
    """
    from mlb_env_bot.parse.bronze import build_statcast_bronze

    report, _ = build_statcast_bronze(
        season or None, get_settings(), write=write, limit=limit or None
    )
    typer.secho(report.describe(), bold=True)
    for _index, detail in report.failures[:10]:
        typer.secho(f"  {detail}", fg="yellow")


@ingest_app.command("backfill")
def ingest_backfill(
    first: Annotated[int, typer.Option(help="First season.")] = 2021,
    last: Annotated[int, typer.Option(help="Last season. 0 uses the configured season.")] = 0,
) -> None:
    """Archive a range of seasons: feeds, Statcast, both weather endpoints.

    Resumable. Archived responses are never refetched, so rerunning after an
    interruption costs only what is still missing. Writes raw only; run
    `envbot parse all` afterwards. About forty minutes per new season.
    """
    final = last or get_settings().season
    failures: list[str] = []
    for season in range(first, final + 1):
        for name, step in (
            ("games", ingest_games),
            ("statcast", ingest_statcast),
            ("weather", ingest_weather),
        ):
            typer.secho(f"\n{season} {name}", bold=True)
            try:
                step(season=season)
            except (typer.Exit, Exception) as exc:
                failures.append(f"{season} {name}: {exc!r}")
                typer.secho(f"  failed: {exc!r}", fg="red")
    if failures:
        typer.secho("\nincomplete; rerun to resume:", fg="red", bold=True)
        for line in failures:
            typer.echo(f"  {line}")
        raise typer.Exit(1)
    typer.secho("\nevery season archived", fg="green")


@ingest_app.command("odds")
def ingest_odds(
    season: Annotated[int, typer.Option(help="Season, 2010-2021.")] = 2021,
) -> None:
    """Archive one season of closing lines, for scoring against the market.

    The public archive stops at 2021. One request; an archived season is
    never refetched.
    """
    from mlb_env_bot.ingest.sbr_odds import fetch_season

    try:
        record = fetch_season(season)
    except ValueError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    typer.echo(f"{season}: {record.path}")


@ingest_app.command("weather")
def ingest_weather(
    season: Annotated[
        int, typer.Option(help="Season to backfill. 0 uses the configured season.")
    ] = 0,
    start: Annotated[str, typer.Option(help="First date, ISO.")] = "",
    end: Annotated[str, typer.Option(help="Last date, ISO.")] = "",
    archive_only: Annotated[
        bool, typer.Option(help="Skip the historical forecast endpoint.")
    ] = False,
    refresh: Annotated[bool, typer.Option(help="Refetch archived park-seasons.")] = False,
) -> None:
    """Backfill Open-Meteo weather for the parks a season was played in.

    Fetches BOTH the archive and the historical forecast. They are different
    numbers and they answer different questions: a backtest of a pre-game
    prediction must use what was forecast, an attribution of a completed game
    should use what happened (CLAUDE.md). One request covers a park's whole
    season, so a full backfill is about seventy requests.

    A park with no sourced coordinates is skipped, never fetched against a
    guessed location.
    """
    season = season or get_settings().season
    from mlb_env_bot.automation.pipeline import weather_plan
    from mlb_env_bot.ingest.open_meteo import FORECAST_FIRST_SEASON, OpenMeteoIngest, WeatherKind

    settings = get_settings()
    parks, first, last = weather_plan(season, settings)
    first, last = start or first, end or last
    if season < FORECAST_FIRST_SEASON and not archive_only:
        typer.secho(
            f"{season} predates the historical forecast archive ({FORECAST_FIRST_SEASON}); "
            "observations only, so this season cannot back a pre-game flag",
            fg="yellow",
        )
        archive_only = True
    kinds: tuple[WeatherKind, ...] = ("archive",) if archive_only else ("archive", "forecast")

    typer.echo(f"{len(parks)} parks, {len(kinds)} endpoint(s), {first} to {last}")

    total = len([p for p in parks if p[1] is not None and p[2] is not None]) * len(kinds)
    with (
        OpenMeteoIngest(settings) as ingest,
        typer.progressbar(length=total, label="park-seasons") as bar,
    ):
        summary = ingest.backfill(
            parks,
            season,
            first,
            last,
            kinds=kinds,
            refresh=refresh,
            on_progress=lambda _r: bar.update(1),
        )

    typer.secho(summary.describe(), fg="green", bold=True)
    if summary.skipped_no_coordinates:
        typer.secho(
            "Parks without coordinates carry null weather rather than somebody "
            "else's. Fill them in reference/stadiums.csv to close the gap.",
            fg="yellow",
        )


@parse_app.command("weather")
def parse_weather_cmd(
    season: Annotated[
        int, typer.Option(help="Season to reprocess. 0 for every archived season.")
    ] = 0,
    write: Annotated[bool, typer.Option(help="Write Parquet.")] = True,
) -> None:
    """Reprocess the archived Open-Meteo responses into bronze."""
    from mlb_env_bot.parse.bronze import build_weather_bronze_from_archive

    report, _ = build_weather_bronze_from_archive(season or None, get_settings(), write=write)
    typer.secho(report.describe(), bold=True)
    for _index, detail in report.failures[:10]:
        typer.secho(f"  elevation check: {detail}", fg="yellow")


@app.command()
def sun(
    park: Annotated[str, typer.Argument(help="Park id, or a team abbreviation.")],
    at: Annotated[str, typer.Option(help="UTC instant, ISO. Defaults to now.")] = "",
    hours: Annotated[int, typer.Option(help="Hours to step forward.")] = 4,
) -> None:
    """Show where the sun sits over a park, hour by hour.

    Useful for seeing what a game-level value would miss: over three hours the
    sun's altitude can fall seventy degrees and its bearing swing thirty.

    Raises:
        typer.Exit: If the park is unknown or has no coordinates.
    """
    from datetime import UTC, datetime, timedelta

    from mlb_env_bot.parse.solar import daylight_state, shadow_length_ratio, sun_sector
    from mlb_env_bot.physics.solar import solar_position, sun_relative_to_park_deg
    from mlb_env_bot.reference.stadiums import load_stadiums

    key = park.strip().lower()
    match = next(
        (s for s in load_stadiums() if s.park_id == key or (s.team_abbr or "").lower() == key),
        None,
    )
    if match is None:
        typer.secho(f"no park matching {park!r}", fg="red", err=True)
        raise typer.Exit(code=1)
    if match.latitude_deg is None or match.longitude_deg is None:
        typer.secho(
            f"{match.park_id} has no sourced coordinates, so solar geometry is unavailable for it",
            fg="yellow",
            err=True,
        )
        raise typer.Exit(code=1)

    start = datetime.fromisoformat(at.replace("Z", "+00:00")) if at else datetime.now(UTC)
    typer.secho(f"{match.name}  ({match.park_id})", bold=True)
    typer.echo(
        f"  {match.latitude_deg:.4f}, {match.longitude_deg:.4f}  "
        f"centre field bearing "
        f"{match.center_field_bearing_deg if match.center_field_bearing_deg is not None else '-'}"
    )
    typer.echo("")
    typer.secho(
        f"  {'time (UTC)':<20} {'alt':>7} {'azimuth':>8} {'vs CF':>8}  "
        f"{'state':<9} {'sector':<16} {'shadow/ft':>9}",
        bold=True,
    )

    for step in range(hours + 1):
        moment = start + timedelta(hours=step)
        position = solar_position(moment, match.latitude_deg, match.longitude_deg)
        relative = (
            sun_relative_to_park_deg(position.azimuth_deg, match.center_field_bearing_deg)
            if match.center_field_bearing_deg is not None
            else None
        )
        ratio = shadow_length_ratio(position.altitude_deg)
        typer.echo(
            f"  {moment.strftime('%Y-%m-%d %H:%M'):<20} "
            f"{position.altitude_deg:7.2f} {position.azimuth_deg:8.2f} "
            f"{relative if relative is None else f'{relative:8.2f}'}  "
            f"{daylight_state(position.altitude_deg) or '-':<9} "
            f"{sun_sector(relative) or '-':<16} "
            f"{'-' if ratio is None else f'{ratio:9.2f}'}"
        )


@app.command()
def carry(
    density: Annotated[float, typer.Option(help="Air density, kg/m3.")] = 1.1845,
    wind: Annotated[float, typer.Option(help="Wind out to centre field, mph.")] = 0.0,
    exit_velocity: Annotated[float, typer.Option(help="Exit velocity, mph.")] = 102.4,
    launch_angle: Annotated[float, typer.Option(help="Launch angle, degrees.")] = 28.0,
) -> None:
    """Fly the reference batted ball under stated conditions.

    Read the index, not the distance. A fly ball spends about 77% of its
    flight below the speeds a pitch ever reaches, and drag could only be
    measured where pitches live. Phase 19 fitted the unmeasured low-speed end
    against 5,092 home run distances, but that fit absorbed the Magnus defect
    Phase 20 then fixed. Against the corrected engine it was withdrawn, the
    coefficient was held at its old value on physical grounds, and the engine
    runs about 19 ft long on the mean.

    The index is what the feature store carries: a ratio of two flights on the
    same curve, which moves by at most 0.31 points across the whole plausible
    range of that coefficient.
    """
    from mlb_env_bot.physics.aero import CD_DOMAIN_MPH, FIT_PITCHES
    from mlb_env_bot.physics.carry import (
        LEAGUE_MEAN_AIR_DENSITY_KG_M3,
        carry_index,
        fly_reference_ball,
    )

    flight = fly_reference_ball(
        density, wind, exit_velocity_mph=exit_velocity, launch_angle_deg=launch_angle
    )
    baseline = fly_reference_ball(
        LEAGUE_MEAN_AIR_DENSITY_KG_M3,
        0.0,
        exit_velocity_mph=exit_velocity,
        launch_angle_deg=launch_angle,
    )

    typer.secho(
        f"{exit_velocity:.1f} mph at {launch_angle:.1f} degrees, "
        f"air {density:.4f} kg/m3, wind {wind:+.1f} mph out",
        bold=True,
    )
    typer.echo(f"  distance      {flight.distance_ft:7.1f} ft")
    typer.echo(f"  hang time     {flight.hang_time_s:7.2f} s")
    typer.echo(f"  apex          {flight.apex_ft:7.1f} ft")
    typer.echo(
        f"  index vs league mean conditions "
        f"{carry_index(flight.distance_ft, baseline.distance_ft):.1f}"
    )
    typer.echo("")
    low, high = CD_DOMAIN_MPH
    typer.secho(
        f"  {flight.drag_extrapolated_fraction * 100:.0f}% of the flight ran outside "
        f"{low:.0f}-{high:.0f} mph, the range the drag coefficient was measured over "
        f"({FIT_PITCHES:,} pitches). The low-speed end is held on physical grounds, "
        "not fitted, and the engine runs about 19 ft long: read the index, not the "
        "distance.",
        fg="yellow",
    )


@features_app.command("build")
def features_build(
    write: Annotated[bool, typer.Option(help="Write Parquet.")] = True,
) -> None:
    """Build the gold feature store from silver.

    Every rolling column is an expanding aggregate over EARLIER games only.
    The definitions live in features/rolling.py, one function per feature, each
    taking as_of and each covered by the leakage suite; this builds them all at
    once because calling the definitions per entity per game would be
    quadratic. `envbot parse verify` checks the two agree.
    """
    from mlb_env_bot.features.build import build_gold

    report, _ = build_gold(get_settings(), write=write)
    typer.secho(report.describe(), bold=True)
    if report.feature_coverage:
        typer.echo("")
        for column, share in sorted(report.feature_coverage.items()):
            typer.echo(f"  {column:<28} present on {share * 100:5.1f}% of batted balls")
    if report.splits and report.splits.skipped_dimensions:
        typer.echo("")
        typer.secho(
            "condition dimensions not yet computable: "
            + ", ".join(report.splits.skipped_dimensions),
            fg="yellow",
        )
    if not write:
        typer.echo("\ndry run; pass --write to persist")


@features_app.command("list")
def features_list() -> None:
    """Every registered feature and what it reads.

    Registration is what places a feature under the leakage suite, so this is
    also the list of what is actually being guarded.
    """
    from mlb_env_bot.features import rolling  # noqa: F401  registers the features
    from mlb_env_bot.features.registry import registry

    typer.secho(f"{len(registry)} features registered", bold=True)
    for spec in registry:
        nullable = "nullable" if spec.nullable else ""
        typer.echo(f"  {spec.key:<32} {spec.entity:<8} {spec.sources[0]:<28} {nullable}")
    typer.echo("")
    typer.echo("Every one takes as_of and reads only data strictly before it.")


@features_app.command("splits")
def features_splits(
    condition: Annotated[str, typer.Option(help="Condition dimension key.")] = "",
    stat: Annotated[str, typer.Option(help="Statistic column.")] = "hr_rate",
) -> None:
    """Show a statistic across the bins of a condition, pooled league-wide.

    The pooled view is the one a person reads. The entity-grain table is the
    one a model consumes, and it is thin by construction: one batter, one park,
    one bin.

    Raises:
        typer.Exit: If the splits have not been built.
    """
    from mlb_env_bot.storage import read_table

    frame = read_table("gold", "league_condition_split", get_settings())
    if frame.empty:
        typer.secho("no splits built; run `envbot features build`", fg="red", err=True)
        raise typer.Exit(code=1)

    dimensions = sorted(frame["condition_key"].unique())
    if not condition:
        typer.secho("condition dimensions available:", bold=True)
        for key in dimensions:
            typer.echo(f"  {key}")
        return

    block = frame[frame["condition_key"] == condition].sort_values("bin_order")
    if block.empty:
        typer.secho(f"no split for {condition!r}", fg="red", err=True)
        raise typer.Exit(code=1)
    if stat not in block.columns:
        typer.secho(f"no statistic {stat!r}", fg="red", err=True)
        raise typer.Exit(code=1)

    typer.secho(f"{stat} by {condition}", bold=True)
    typer.secho(f"  {'bin':<14} {'n':>8} {stat:>12} {'vs league':>12}", bold=True)
    for row in block.to_dict("records"):
        typer.echo(
            f"  {row['bin_key']:<14} {int(row['denominator']):>8,} "
            f"{row[stat]:>12.4f} {row.get(f'delta_{stat}', float('nan')):>+12.4f}"
        )


@model_app.command("list")
def model_list() -> None:
    """Every L1 component model, what it predicts, and whether it is trained."""
    from mlb_env_bot.models.train import COMPONENTS, load_manifest

    for component in COMPONENTS:
        manifest = load_manifest(component.name)
        state = "trained" if manifest else "not trained"
        colour = "green" if manifest else "yellow"
        typer.secho(f"{component.name:<16}{state}", fg=colour, bold=True)
        typer.echo(f"  {component.description}")
        typer.echo(
            f"  grain    gold.{component.source_table}"
            + (f" where {component.row_filter}" if component.row_filter else "")
        )
        typer.echo(f"  target   {component.target}")
        typer.echo(f"  ladder   {' -> '.join(s.name for s in component.specifications)}")
        if manifest:
            typer.echo(
                f"  result   {manifest['rows']:,} rows, base rate "
                f"{manifest['base_rate'] * 100:.2f}%, deployed "
                f"{manifest['deployed_specification']}"
            )
        typer.echo("")


def _report(manifest: dict[str, Any]) -> None:
    """Print one component's ladder, deltas and provenance."""
    from mlb_env_bot.models.train import specification_table

    typer.secho(f"{manifest['model']} -- {manifest['description']}", bold=True)
    typer.echo(
        f"{manifest['rows']:,} rows, {manifest['positives']:,} positive "
        f"({manifest['base_rate'] * 100:.2f}%), "
        f"{manifest['date_range']['start']} to {manifest['date_range']['end']}"
    )
    typer.echo(f"{manifest['validation']['scheme']}, {manifest['validation']['n_folds']} folds\n")

    contested = manifest["contested"]["specifications"]
    first = contested[next(iter(contested))]
    typer.secho(
        f"{'specification':<42}{'log loss':>10}{'AUC':>8}{'contested':>12}{'AUC':>8}",
        bold=True,
    )
    for row in specification_table(manifest).to_dict("records"):
        mark = "*" if row["specification"] == manifest["deployed_specification"] else " "
        typer.echo(
            f"{mark}{row['specification']:<41}{row['log_loss']:>10.5f}"
            f"{row['auc']:>8.4f}{row['contested_log_loss']:>12.5f}"
            f"{row['contested_auc']:>8.4f}"
        )
    typer.echo(
        f"\ncontested subset: {first['n']:,} rows, "
        f"{first['base_rate'] * 100:.1f}% positive  "
        f"(* = deployed)"
    )

    typer.secho("\nwhat each rung bought, on the contested subset", bold=True)
    for name, delta in manifest["contested"]["deltas"].items():
        typer.echo(
            f"  {name:<46} log loss {delta['log_loss_improvement']:+.5f}   "
            f"AUC {delta['auc_improvement']:+.5f}"
        )

    if manifest["git_sha"] is None:
        typer.secho("\nno git SHA; this run is not reproducible", fg="yellow")


@model_app.command("train")
def model_train(
    model: Annotated[str, typer.Argument(help="Model name, or 'all' for every component.")] = "xhr",
    folds: Annotated[int, typer.Option(help="Walk-forward validation windows.")] = 5,
    rounds: Annotated[int, typer.Option(help="Boosting rounds per fold.")] = 400,
    write: Annotated[bool, typer.Option(help="Persist artifacts and manifest.")] = True,
) -> None:
    """Train a component model and report its ladder.

    Nested specifications are fitted on identical walk-forward folds, so each
    delta is attributable to exactly one addition.

    Every metric is reported twice. Pooled over the whole grain it is dominated
    by the easy majority -- most batted balls are obviously not home runs, most
    taken pitches are obviously balls. The contested subset is where the
    outcome is genuinely in doubt.
    """
    from mlb_env_bot.models.train import COMPONENTS_BY_NAME, run, run_all

    if model == "all":
        for manifest in run_all(n_folds=folds, n_rounds=rounds, write=write).values():
            _report(manifest)
            typer.echo("")
    else:
        if model not in COMPONENTS_BY_NAME:
            typer.secho(
                f"unknown model {model!r}; expected one of "
                f"{', '.join(COMPONENTS_BY_NAME)} or 'all'",
                fg="red",
            )
            raise typer.Exit(1)
        _report(run(model, n_folds=folds, n_rounds=rounds, write=write))

    if not write:
        typer.echo("\ndry run; pass --write to persist")


@model_app.command("calibration")
def model_calibration(
    model: Annotated[str, typer.Argument(help="Model name.")] = "xhr",
) -> None:
    """The reliability of one deployed component model, two ways.

    Deciles are required of every model in this project and are shown first,
    but on this target eight of the ten sit at a predicted probability of
    zero. The fixed bands underneath spread that top decile out, which is
    where every home run actually lives.
    """
    from mlb_env_bot.models.train import load_manifest

    manifest = load_manifest(model)
    if manifest is None:
        typer.secho(
            f"{model} has not been trained; run `envbot model train {model}`",
            fg="yellow",
        )
        raise typer.Exit(1)

    typer.secho("by predicted-probability decile", bold=True)
    typer.echo(f"{'decile':>7}{'n':>8}{'predicted':>12}{'observed':>11}{'gap':>10}")
    for row in manifest["calibration"]:
        typer.echo(
            f"{row['decile']:>7}{row['n']:>8,}{row['mean_predicted']:>12.5f}"
            f"{row['observed_rate']:>11.5f}{row['gap']:>+10.5f}"
        )

    typer.secho("\nby fixed probability band", bold=True)
    typer.echo(f"{'band':>16}{'n':>8}{'predicted':>12}{'observed':>11}{'gap':>10}")
    for row in manifest.get("calibration_bands", []):
        typer.echo(
            f"{row['band']:>16}{row['n']:>8,}{row['mean_predicted']:>12.5f}"
            f"{row['observed_rate']:>11.5f}{row['gap']:>+10.5f}"
        )


@model_app.command("manifest")
def model_manifest(
    model: Annotated[str, typer.Argument(help="Model name.")] = "xhr",
) -> None:
    """What produced a component model's current artifacts."""
    from mlb_env_bot.models.train import load_manifest

    manifest = load_manifest(model)
    if manifest is None:
        typer.secho(
            f"{model} has not been trained; run `envbot model train {model}`",
            fg="yellow",
        )
        raise typer.Exit(1)

    sha = manifest["git_sha"]
    typer.secho(f"{model} trained {manifest['trained_at_utc']}", bold=True)
    typer.echo(
        f"  commit        {sha[:12] if sha else 'UNKNOWN'}"
        f"{'  (working tree dirty)' if manifest.get('git_dirty') else ''}"
    )
    typer.echo(f"  source        {manifest['source_table']}")
    typer.echo(f"  rows          {manifest['rows']:,}")
    typer.echo(
        f"  dates         {manifest['date_range']['start']} to {manifest['date_range']['end']}"
    )
    typer.echo(f"  validation    {manifest['validation']['scheme']}")
    typer.echo(f"  deployed      {manifest.get('deployed_specification', 'n/a')}")

    typer.secho("\nmonotonic constraints", bold=True)
    for feature, direction in manifest["monotonic_constraints"].items():
        arrow = "non-decreasing" if direction == 1 else "non-increasing"
        typer.echo(f"  {feature:<28} {arrow}")

    typer.secho("\nfolds", bold=True)
    for fold in manifest["validation"]["folds"]:
        typer.echo(
            f"  {fold['fold']}  train through {fold['train_end']}  "
            f"predict {fold['valid_start']} to {fold['valid_end']}  "
            f"({fold['valid_rows']:,} rows, log loss {fold['log_loss']:.5f})"
        )

    if manifest.get("todo_verify"):
        typer.secho(f"\ntodo_verify: {', '.join(manifest['todo_verify'])}", fg="yellow")


@sim_app.command("sweep")
def sim_sweep(
    park: Annotated[str, typer.Argument(help="Park id to simulate in.")],
    as_of: Annotated[
        str, typer.Option(help="Cutoff date. Everything used predates it.")
    ] = "2026-09-01",
    games: Annotated[int, typer.Option(help="Games per condition.")] = 2000,
) -> None:
    """Simulate one matchup across the observed range of carry.

    Every row draws the same pitches, the same swings and the same batted
    balls -- the seed is shared deliberately. The only thing that differs
    between rows is the air those batted balls fly through, so the spread in
    runs is the environmental effect and nothing else.
    """
    from mlb_env_bot.sim.run import (
        build_tables,
        league_average_lineup,
        sweep_conditions,
    )

    tables, predictors, counts = build_tables(as_of)
    lineup = league_average_lineup()
    frame = sweep_conditions(park, tables, predictors, lineup, lineup, games=games)

    typer.secho(
        f"{park}, {games:,} games per condition, everything fitted before {as_of}",
        bold=True,
    )
    typer.echo(f"  pools: {counts['pitches']:,} pitches, {counts['batted_balls']:,} batted balls\n")
    typer.secho(
        f"{'carry':>7}{'P(HR|ball)':>12}{'runs':>9}{'vs neutral':>12}{'home runs':>11}{'PA':>7}",
        bold=True,
    )
    for row in frame.to_dict("records"):
        typer.echo(
            f"{row['carry_index']:>7.0f}{row['mean_home_run_probability']:>12.4f}"
            f"{row['runs']:>9.2f}{row['runs_vs_neutral']:>+12.2f}"
            f"{row['home_runs']:>11.2f}{row['plate_appearances']:>7.1f}"
        )

    span = float(frame["runs"].max() - frame["runs"].min())
    typer.echo(f"\nacross the whole observed range of carry, runs move by {span:.2f}.")
    typer.secho(
        "the ends are extreme days, not typical ones; a park's own game-to-game "
        "spread is about four carry points.",
        fg="yellow",
    )


@sim_app.command("game")
def sim_game(
    park: Annotated[str, typer.Argument(help="Park id.")],
    carry: Annotated[float, typer.Option(help="Carry index for the air.")] = 100.0,
    crosswind: Annotated[float, typer.Option(help="Crosswind, mph L to R.")] = 0.0,
    as_of: Annotated[str, typer.Option(help="Cutoff date.")] = "2026-09-01",
    games: Annotated[int, typer.Option(help="Games to simulate.")] = 2000,
) -> None:
    """Simulate one matchup under one set of conditions.

    Reports the distribution, not a prediction. The spread is what matters:
    a single baseball game is noisy enough that the mean alone is misleading.
    """
    from mlb_env_bot.sim.engine import GameConditions
    from mlb_env_bot.sim.run import (
        build_tables,
        condition_board,
        league_average_lineup,
        simulate,
    )

    tables, predictors, _ = build_tables(as_of)
    lineup = league_average_lineup()
    board = condition_board(GameConditions(park, carry, crosswind), tables, predictors)
    report = simulate(board, tables, lineup, lineup, games=games, as_of=as_of)

    typer.secho(f"{park}, carry {carry:.0f}, crosswind {crosswind:+.0f} mph", bold=True)
    typer.echo(report.describe())
    summary = report.summary()
    typer.echo(
        f"\n  runs      {summary['runs_mean']:.2f} "
        f"(p10 {summary['runs_p10']:.0f}, p90 {summary['runs_p90']:.0f})"
    )
    typer.echo(f"  home runs {summary['home_runs_mean']:.2f}")
    typer.echo(f"  P(HR|ball) {board.home_run_p.mean():.4f}")


def _xhr_predictions() -> Any:
    """Load the persisted xHR predictions, or exit with what to run."""
    import pandas as pd

    path = get_settings().models / "xhr" / "manifest.json"
    parquet = path.parent / "predictions.parquet"
    if not parquet.exists():
        typer.secho("xhr has not been trained; run `envbot model train xhr`", fg="yellow")
        raise typer.Exit(1)
    return pd.read_parquet(parquet)


@anomaly_app.command("flags")
def anomaly_flags(
    limit: Annotated[int, typer.Option(help="Rows to print.")] = 20,
) -> None:
    """Games whose FORECAST air was extreme for their park.

    Pre-game only: the flag reads the forecast, never the observation, and the
    park percentile is computed from that park's earlier games alone. A flag
    at a retractable-roof park is conditional -- if the roof shuts, it is void
    rather than wrong.
    """
    from mlb_env_bot.anomaly.flags import flag_games, flag_outcome_separation
    from mlb_env_bot.storage import read_table

    conditions = read_table("silver", "game_conditions", get_settings())
    if conditions.empty:
        typer.secho("no game conditions; run `envbot parse silver`", fg="yellow")
        raise typer.Exit(1)

    report = flag_games(conditions)
    typer.secho(report.describe(), bold=True)
    if report.flags.empty:
        return

    typer.echo("")
    columns = [
        "official_date",
        "park_id",
        "forecast_carry_index",
        "park_percentile",
        "direction",
        "conditional_on_roof",
    ]
    typer.echo(report.flags[columns].tail(limit).to_string(index=False))

    batted = read_table("gold", "batted_ball", get_settings())
    if batted.empty:
        return

    separation = flag_outcome_separation(report.flags, batted, conditions)
    if "z" not in separation:
        return

    typer.secho("\ndid the flags predict anything? (park-adjusted)", bold=True)
    typer.echo(
        f"  flagged 'carries'  {separation['high_flag_games']:.0f} games, "
        f"{separation['high_home_runs_vs_park']:+.2f} home runs vs park mean"
    )
    typer.echo(
        f"  flagged 'holds up' {separation['low_flag_games']:.0f} games, "
        f"{separation['low_home_runs_vs_park']:+.2f} home runs vs park mean"
    )
    typer.echo(
        f"  difference {separation['difference_home_runs_per_game']:+.2f} "
        f"home runs per game, z = {separation['z']:.2f}"
    )


@anomaly_app.command("residuals")
def anomaly_residuals(
    threshold: Annotated[float, typer.Option(help="Flag at this |z|.")] = 2.5,
    limit: Annotated[int, typer.Option(help="Rows to print.")] = 15,
) -> None:
    """Games that diverged from expectation by more than noise explains.

    The flagged count is always printed next to how many chance alone
    produces. Over a season the tail fills up on its own, and a detector that
    reports the first number without the second has not reported anything.
    """
    from mlb_env_bot.anomaly.residual import (
        calibration_of_residuals,
        detect,
        season_attribution,
    )

    report = detect(_xhr_predictions(), threshold=threshold)
    typer.secho(report.describe(), bold=True)

    typer.secho("\nseason attribution, in home runs", bold=True)
    attribution = season_attribution(report.games)
    typer.echo(f"  observed                 {attribution['actual_home_runs']:9.1f}")
    typer.echo(f"  expected                 {attribution['expected_home_runs']:9.1f}")
    typer.echo(f"  expected at neutral air   {attribution['expected_at_neutral_air']:8.1f}")
    typer.echo(f"  attributed to conditions {attribution['attributed_to_conditions']:9.1f}")
    typer.echo(f"  unexplained              {attribution['unexplained_residual']:9.1f}")

    typer.secho("\nare the residuals distributed as claimed?", bold=True)
    calibration = calibration_of_residuals(report.games)
    typer.echo(
        f"  mean z {calibration['mean_z']:+.3f} (want 0), sd {calibration['sd_z']:.3f} (want 1)"
    )
    typer.echo(
        f"  beyond 2 sigma: {calibration['share_beyond_2'] * 100:.1f}% against "
        f"{calibration['share_beyond_2_if_normal'] * 100:.1f}% if normal"
    )

    if report.flagged.empty:
        return
    one_ball = int((report.flagged["variance_concentration"] > 0.5).sum())
    typer.secho(
        f"\n{len(report.flagged)} flagged; {one_ball} ride on a single ball the "
        "model was near-certain about, which is a different finding from a "
        "strange night",
        fg="yellow",
    )
    typer.echo("")
    columns = [
        "official_date",
        "batted_balls",
        "actual",
        "expected",
        "environment",
        "residual",
        "z",
        "variance_concentration",
    ]
    typer.echo(report.flagged[columns].head(limit).round(3).to_string(index=False))


@anomaly_app.command("game")
def anomaly_game(
    game_pk: Annotated[int, typer.Argument(help="Game to explain.")],
) -> None:
    """Decompose one game: expected, what the air was worth, what is left."""
    from mlb_env_bot.anomaly.explain import explain_game, feature_attribution
    from mlb_env_bot.storage import read_table

    conditions = read_table("silver", "game_conditions", get_settings())
    try:
        explanation = explain_game(game_pk, _xhr_predictions(), conditions)
    except KeyError as exc:
        typer.secho(str(exc), fg="yellow")
        raise typer.Exit(1) from exc

    typer.secho(f"game {game_pk}", bold=True)
    typer.echo(explanation.narrative())

    shap_path = get_settings().models / "xhr" / "shap.parquet"
    if not shap_path.exists():
        return

    import pandas as pd

    attribution = feature_attribution(game_pk, pd.read_parquet(shap_path))
    if not attribution:
        return

    typer.secho("\nmean SHAP contribution per batted ball, in log-odds", bold=True)
    for key in ("contact", "park", "environment"):
        typer.echo(f"  {key:<14}{attribution[key]:+.4f}")
    typer.secho(
        "  these say which features the model leaned on, not what caused the "
        "outcome; the outcome contains the noise that dominates one game.",
        fg="yellow",
    )


def _print_score(result: dict[str, Any]) -> None:
    """Print a scored backtest, resolution floor first."""
    floor = result["resolution_floor"]
    typer.secho("what this many games can resolve", bold=True)
    typer.echo(
        f"  {floor['games']:.0f} games; a run total varies by "
        f"{floor['runs_sd']:.2f} game to game, home runs by "
        f"{floor['home_runs_sd']:.2f}"
    )
    typer.echo(
        f"  smallest resolvable difference: "
        f"{floor['detectable_runs_per_game']:.3f} runs, "
        f"{floor['detectable_home_runs_per_game']:.3f} home runs per game"
    )

    power = result.get("power")
    if power:
        typer.secho("\ncould it have detected the weather effect?", bold=True)
        typer.echo(
            f"  the forecast moves expected home runs by "
            f"{power['adjustment_sd']:.3f} (sd) against a "
            f"{power['outcome_sd']:.2f} game-to-game spread"
        )
        typer.echo(
            f"  best achievable error reduction "
            f"{power['achievable_mae_gain']:.4f}, smallest detectable "
            f"{power['detectable_mae_gain']:.4f}"
        )
        if power["power_ratio"] < 1:
            typer.secho(
                f"  power ratio {power['power_ratio']:.2f}: a season cannot "
                "resolve this even with a perfect model, so a null below is "
                "about sample size, not about the weather.",
                fg="yellow",
            )

    for target in ("home_runs", "runs"):
        block = result[target]
        typer.secho(f"\n{target.replace('_', ' ')}", bold=True)
        typer.echo("  mean absolute error per game")
        for method, value in block["mean_absolute_error"].items():
            typer.echo(f"    {method:<12}{value:8.4f}")
        typer.echo("  paired comparisons")
        for comparison in block["comparisons"]:
            colour = "green" if abs(comparison["z"]) >= 2.5 else None
            typer.secho(
                f"    {comparison['better']:<9} over {comparison['worse']:<9}"
                f"{comparison['delta']:+9.4f}  z {comparison['z']:+6.2f}",
                fg=colour,
            )


@backtest_app.command("run")
def backtest_run(
    start: Annotated[str, typer.Option(help="First date predicted.")] = "2026-06-01",
    end: Annotated[str, typer.Option(help="Last date predicted.")] = "2026-09-13",
    sims: Annotated[int, typer.Option(help="Monte Carlo games per prediction.")] = 300,
    refit_days: Annotated[int, typer.Option(help="Days between refits.")] = 14,
    write: Annotated[bool, typer.Option(help="Persist the result.")] = True,
) -> None:
    """Walk the season forward, predicting each day from its own past.

    At every date the models, the resampling pools and the baselines are built
    from games strictly before it, and every prediction uses the FORECAST
    weather rather than what actually happened. This is slow on purpose:
    refitting on a fortnightly cadence and predicting a game at a time is what
    an operator would have run.
    """
    import json

    from mlb_env_bot.backtest.harness import run_backtest
    from mlb_env_bot.backtest.score import score

    result = run_backtest(start=start, end=end, sims=sims, refit_days=refit_days)
    typer.secho(result.describe(), bold=True)
    if result.games.empty:
        return

    scored = score(result.games)
    typer.echo("")
    _print_score(scored)

    if write:
        out = get_settings().models / "backtest"
        out.mkdir(parents=True, exist_ok=True)
        result.games.to_parquet(out / "games.parquet", index=False)
        (out / "score.json").write_text(json.dumps(scored, indent=2, default=str))
        typer.echo(f"\nwritten to {out}")


@backtest_app.command("score")
def backtest_score() -> None:
    """Score the persisted backtest without rerunning it."""
    import pandas as pd

    from mlb_env_bot.backtest.score import score

    path = get_settings().models / "backtest" / "games.parquet"
    if not path.exists():
        typer.secho("no backtest yet; run `envbot backtest run`", fg="yellow")
        raise typer.Exit(1)

    _print_score(score(pd.read_parquet(path)))


@run_app.command("daily")
def run_daily(
    season: Annotated[int, typer.Option(help="Season. 0 for the current year.")] = 0,
    skip_ingest: Annotated[
        bool, typer.Option(help="Reprocess what is archived, fetch nothing.")
    ] = False,
    force: Annotated[bool, typer.Option(help="Run cadenced steps even if not due.")] = False,
) -> None:
    """Bring the system up to date, verify, then publish.

    Ingest and parse run first and unconditionally. Then the reconciliations
    run. Only if they pass do the model refit and the flag publication happen,
    because a model fitted on data that failed its own checks is worse than no
    new model, and a flag published from it is worse still.

    Every step is idempotent: completed games are never refetched and raw
    responses are immutable, so re-running a half-finished run is both safe
    and cheap.

    Raises:
        typer.Exit: If any step failed, so a scheduler sees a non-zero exit.
    """
    from mlb_env_bot.automation.pipeline import Outcome, daily_run

    record = daily_run(season=season or None, skip_ingest=skip_ingest, force=force)

    typer.secho(record.describe(), bold=True)
    typer.echo("")
    for step in record.steps:
        colour = {
            Outcome.OK: None,
            Outcome.SKIPPED: "bright_black",
            Outcome.BLOCKED: "yellow",
            Outcome.FAILED: "red",
        }[step.outcome]
        typer.secho(f"  {step.line()}", fg=colour)

    if record.verified is False:
        typer.secho(
            "\nreconciliations failed, so nothing downstream ran. The last good "
            "model and flags are untouched.",
            fg="yellow",
        )
    if not record.ok:
        raise typer.Exit(code=1)


@run_app.command("status")
def run_status(
    limit: Annotated[int, typer.Option(help="Runs to show.")] = 5,
) -> None:
    """What the scheduled job has been doing.

    The answer to "why is there no flag for Tuesday", weeks after Tuesday.
    """
    from mlb_env_bot.automation.pipeline import _read_records

    records = _read_records(get_settings())
    if not records:
        typer.secho("no runs recorded; try `envbot run daily --skip-ingest`", fg="yellow")
        return

    for record in records[-limit:]:
        state = "ok" if record["ok"] else "FAILED"
        colour = "green" if record["ok"] else "red"
        typer.secho(f"{record['started_utc'][:19]}  {state}", fg=colour, bold=True)
        if record.get("verification_detail"):
            typer.echo(f"  verify: {record['verification_detail']}")
        for step in record["steps"]:
            if step["outcome"] in ("failed", "blocked"):
                typer.secho(
                    f"  {step['outcome']:<8}{step['name']:<22}{step['detail']}",
                    fg="yellow",
                )
        typer.echo("")


@run_app.command("install-schedule")
def run_install_schedule(
    hour: Annotated[int, typer.Option(help="Local hour to run.")] = 9,
    minute: Annotated[int, typer.Option(help="Local minute.")] = 0,
    write: Annotated[bool, typer.Option(help="Write the plist. Off by default.")] = False,
) -> None:
    """Generate the launchd job for the daily run.

    Prints the plist by default and writes it only with --write. Loading it is
    left to you: a scheduled job is a persistent change to your machine, and
    the command to activate it is printed rather than run.
    """
    from mlb_env_bot.automation.schedule import (
        cron_line,
        install_instructions,
        plist_path,
        render_plist,
    )

    settings = get_settings()
    uv_path = shutil.which("uv") or "/opt/homebrew/bin/uv"
    plist = render_plist(settings.project_root, hour=hour, minute=minute, uv_path=uv_path)

    if not write:
        typer.echo(plist)
        line = cron_line(settings.project_root, hour=hour, minute=minute)
        typer.echo(f"\ncron equivalent:\n  {line}")
        typer.secho("\ndry run; pass --write to save the plist", fg="yellow")
        return

    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plist)
    (settings.project_root / "data" / "logs").mkdir(parents=True, exist_ok=True)

    typer.secho(f"written to {path}", bold=True)
    typer.echo("\nload it yourself when you are ready:")
    typer.echo(f"  {install_instructions(path)}")


def _emit(report: Any, missing: str) -> None:
    """Print a report, or say why there is none."""
    if report is None:
        typer.secho(missing, fg="yellow")
        raise typer.Exit(1)
    typer.secho(report.title, bold=True)
    typer.echo("")
    for paragraph in report.paragraphs:
        typer.echo(paragraph)
        typer.echo("")
    for caveat in report.caveats:
        typer.secho(f"  - {caveat}", fg="bright_black")


@say_app.command("season")
def say_season() -> None:
    """What the system currently believes, with the evidence attached.

    Includes the parts that did not work. A null reported clearly is worth
    more than a null omitted.
    """
    from mlb_env_bot.narrative.compose import season_report

    _emit(
        season_report(),
        "nothing to say yet; run `envbot model train xhr` first",
    )


@say_app.command("preview")
def say_preview(
    game_pk: Annotated[int, typer.Argument(help="Game to preview.")],
) -> None:
    """What to expect from the air, before a game is played.

    Built from the FORECAST only, and it says so. A prediction without its own
    hit rate attached is an opinion, so the season-long record of these flags
    is quoted alongside.
    """
    from mlb_env_bot.narrative.compose import preview_report

    _emit(
        preview_report(game_pk),
        f"no forecast conditions for game {game_pk}",
    )


@say_app.command("recap")
def say_recap(
    game_pk: Annotated[int, typer.Argument(help="Game to recap.")],
) -> None:
    """What a completed game did, against what was expected."""
    from mlb_env_bot.narrative.compose import recap_report

    _emit(
        recap_report(game_pk),
        f"game {game_pk} has no out-of-sample prediction; it likely falls in "
        "the first training window, which is never predicted",
    )


@model_app.command("benchmark")
def model_benchmark() -> None:
    """Score xHR against Baseball Savant's own expected statistics.

    Every other comparison in this project is against a baseline built from
    the same data by the same hands. Savant's expected slugging is computed
    independently from exit velocity and launch angle, and CLAUDE.md has noted
    since Phase 3 why it is a fair fight: it is environment-blind.

    Read the split, not the headline. If xHR wins uniformly across ordinary
    and unusual air, that is a result about modelling quality and no result at
    all about the environment.
    """
    import pandas as pd

    from mlb_env_bot.models.benchmark import compare
    from mlb_env_bot.storage import read_table

    settings = get_settings()
    predictions = settings.models / "xhr" / "predictions.parquet"
    if not predictions.exists():
        typer.secho("xhr has not been trained; run `envbot model train xhr`", fg="yellow")
        raise typer.Exit(1)

    result = compare(read_table("gold", "batted_ball", settings), pd.read_parquet(predictions))

    typer.secho(result.describe(), bold=True)
    typer.echo("")
    typer.secho(f"{'':16}{'log loss':>10}{'Brier':>10}{'AUC':>9}", bold=True)
    for name, metrics in (("Savant xSLG", result.savant), ("xHR", result.xhr)):
        typer.echo(
            f"{name:16}{metrics['log_loss']:>10.5f}{metrics['brier']:>10.5f}{metrics['auc']:>9.4f}"
        )

    typer.secho("\nwhere does the gain come from?", bold=True)
    for label, block in (("unusual air", result.extreme), ("ordinary air", result.ordinary)):
        typer.echo(
            f"  {label:14}{block['gain']:+.5f} per ball   z {block['z']:+6.2f}"
            f"   n={block['n']:,.0f}"
        )
    typer.secho(
        "  a gain that is flat across both is about modelling, not physics.",
        fg="yellow",
    )


@model_app.command("drag-fit")
def model_drag_fit(
    sample: Annotated[int, typer.Option(help="Flights per evaluation.")] = 1200,
) -> None:
    """Fit the drag curve where a batted ball actually flies.

    Phase 6 could only measure drag over the 68-98 mph window pitches occupy
    and reported a park-relative index because a fly ball spends 77% of its
    flight outside it. Statcast projects a landing distance for every home
    run, which is exactly what the integrator computes, so the unmeasured end
    can be fitted against thousands of individually measured flights.

    Slow: each evaluation re-flies the whole sample.
    """
    from mlb_env_bot.calibration.drag_fit import (
        fit,
        high_speed_sensitivity,
        load_flights,
    )

    result = fit(sample=sample)
    typer.secho(result.describe(), bold=True)
    typer.echo(f"\n  mean error after fitting   {result.mean_error_ft:+.2f} ft")
    typer.echo(f"  median absolute error      {result.median_absolute_error_ft:.1f} ft")

    typer.secho("\nselection check", bold=True)
    typer.echo(
        "  home runs are selected on distance, so the fit is repeated on\n"
        "  progressively longer ones. A ball hit 420 feet clears every fence."
    )
    for threshold, value in result.stability.items():
        typer.echo(f"    {threshold:<10}{value:.3f}")

    sensitivity = high_speed_sensitivity(load_flights(), result.low_speed_rise)
    typer.secho("\nhigh-speed extension", bold=True)
    typer.echo(
        f"  raising it 40% moves a flight by "
        f"{sensitivity['difference_ft']:+.2f} ft, so flat is measured rather "
        "than assumed."
    )


@site_app.command("build")
def site_build(
    out: Annotated[Path, typer.Option(help="Directory to write the site into.")] = Path("site"),
    min_pitches: Annotated[
        int, typer.Option(help="Season pitches a player needs for a published profile.")
    ] = 1000,
    hitters: Annotated[
        int, typer.Option(help="Busiest hitters whose every pairing is published.")
    ] = 24,
) -> None:
    """Write the dashboard and a snapshot of its data as static files.

    The open-ended views -- search any table, compare any two hitters -- need
    the live store. The snapshot holds every fixed view, every split at its
    default filters, a profile for each regular and every pairing of the
    busiest hitters, and says plainly that anything else runs locally.
    """
    from mlb_env_bot.dashboard.snapshot import build_site

    started = datetime.now(UTC)

    def progress(done: int, total: int, key: str) -> None:
        if done % 50 == 0 or done == total:
            elapsed = (datetime.now(UTC) - started).total_seconds() / 60
            typer.echo(f"  {done:,}/{total:,}  {elapsed:5.1f} min  {key[:70]}")

    report = build_site(
        out, profile_min_pitches=min_pitches, compare_hitters=hitters, progress=progress
    )
    typer.secho(
        f"wrote {report.written:,} payloads, {report.total_bytes / 1e6:.1f} MB, to {out}",
        bold=True,
    )
    typer.echo(
        f"  profiles: {report.counts.get('batter', 0)} batters, "
        f"{report.counts.get('pitcher', 0)} pitchers; "
        f"comparisons among {report.counts.get('compare', 0)} hitters"
    )
    if report.missing:
        typer.secho(f"  {len(report.missing)} requests failed and are not published:", fg="yellow")
        for line in report.missing[:20]:
            typer.echo(f"    {line}")


@app_app.command("open")
def app_open(
    browser: Annotated[bool, typer.Option(help="Open a browser too.")] = True,
) -> None:
    """Make the dashboard available and show it.

    What the application bundle runs. Idempotent: opening it twice focuses the
    same dashboard rather than binding a second port, because that is what
    someone expects from an icon they can click more than once.

    Waits for the server to actually answer before opening a browser. A
    process that has started is not the same as a server that responds, and
    the first request builds the whole overview.

    Raises:
        typer.Exit: If the server never answered, so a caller sees a failure.
    """
    from mlb_env_bot.dashboard.launcher import launch

    result = launch(open_page=browser)
    colour = "green" if result.ready else "red"
    typer.secho(f"{result.url}  ({result.detail})", fg=colour, bold=True)
    if not result.ready:
        raise typer.Exit(1)


@app_app.command("stop")
def app_stop() -> None:
    """Stop the dashboard server."""
    from mlb_env_bot.dashboard.launcher import stop

    if stop():
        typer.secho("dashboard stopped", bold=True)
    else:
        typer.secho("nothing was running", fg="yellow")


@app_app.command("status")
def app_status() -> None:
    """Whether the dashboard is up, and where."""
    from mlb_env_bot.dashboard.launcher import log_path, port_is_open, responds

    settings = get_settings()
    url = f"http://{settings.dashboard_host}:{settings.dashboard_port}/"
    listening = port_is_open(settings.dashboard_host, settings.dashboard_port)
    answering = responds(url) if listening else False

    if answering:
        typer.secho(f"running at {url}", fg="green", bold=True)
    elif listening:
        typer.secho(f"{url} is bound but not answering yet", fg="yellow")
    else:
        typer.secho("not running -- open the app, or `envbot app open`", fg="yellow")
    typer.echo(f"  log: {log_path(settings)}")


@app_app.command("install")
def app_install(
    directory: Annotated[
        str, typer.Option(help="Where to install. Defaults to ~/Applications.")
    ] = "",
) -> None:
    """Build the macOS application bundle.

    Writes a real .app, so the Dock, Spotlight and Launchpad all treat it as an
    application: it has an icon, it can be pinned, and double-clicking opens
    the dashboard.

    Every path inside is absolute, because an app launched from the Finder
    inherits almost no PATH and a bare `python` would fail silently -- the icon
    would bounce once and stop.

    Re-run this after moving the project: the bundle records where it was.
    """
    from pathlib import Path as _Path

    from mlb_env_bot.dashboard.bundle import build

    result = build(directory=_Path(directory).expanduser() if directory else None)

    typer.secho(f"{'replaced' if result.replaced else 'installed'} {result.path}", bold=True)
    if not result.has_icon:
        typer.secho("  no icon generated; the app works with a generic one", fg="yellow")
    typer.echo("")
    typer.echo("  open it from Spotlight or Launchpad as 'Aether-Ball',")
    typer.echo("  or drag it to the Dock to keep it there.")
    typer.echo("")
    typer.secho(
        "  the project folder is recorded inside the app; re-run this if you move it.",
        fg="bright_black",
    )
    typer.echo("")
    typer.secho("  to have it start at login, add it yourself:", bold=True)
    typer.echo("    System Settings > General > Login Items > +")
    typer.secho(
        "  not done for you: a login item is a persistent change to your machine.",
        fg="bright_black",
    )


def _odds(value: int | None) -> str:
    return "  --  " if value is None else f"{value:+5d}"


@odds_app.command("train")
def odds_train() -> None:
    """Fit the win model walk-forward, score it, and deploy it.

    Scored against two naive answers on games it never saw: the home side's
    rate to date as a probability, and always picking the home side.
    """
    from mlb_env_bot.models.win import FEATURES, train_and_save

    model, measured, folder = train_and_save()
    typer.secho("win model, walk-forward", bold=True)
    typer.echo(f"  games scored        {measured.games:,}")
    typer.echo(
        f"  log loss            {measured.log_loss:.4f}   "
        f"home rate alone {measured.log_loss_always_home_rate:.4f}"
    )
    typer.echo(
        f"  winners called      {measured.accuracy:.1%}   "
        f"always home {measured.accuracy_always_home:.1%}"
    )
    typer.echo(f"  Brier               {measured.brier:.4f}")
    typer.secho("\nweights, per standard deviation (home minus away)", bold=True)
    for name, weight in zip(FEATURES, model.coefficients, strict=True):
        typer.echo(f"  {name:<20} {weight:+.3f}")
    typer.echo(f"  {'home field':<20} {model.intercept:+.3f}")
    typer.echo(f"\ntrained through {model.trained_through} on {model.training_games:,} games")
    typer.echo(f"wrote {folder}")


@odds_app.command("slate")
def odds_slate(
    start: Annotated[str | None, typer.Option(help="First date, ISO. Defaults to today.")] = None,
    days: Annotated[int, typer.Option(help="How many days.")] = 1,
    simulations: Annotated[int, typer.Option(help="Simulations per game, for run totals.")] = 800,
    market: Annotated[bool, typer.Option(help="Fetch live prices if a key is configured.")] = True,
) -> None:
    """Fair odds for games not yet played, beside the market where available.

    Win probability is the walk-forward win model. Run totals are the
    simulator's. Carry is the forecast air at the park, flagged when it is in
    the top or bottom tenth of that park's history.
    """
    import json as _json
    from datetime import date as _date
    from datetime import timedelta as _td

    from mlb_env_bot.betting.live_odds import fetch_live_odds
    from mlb_env_bot.betting.odds import attach_market, flag_for, load_market_tests, slate_rows
    from mlb_env_bot.betting.upcoming import predict_upcoming, upcoming_path

    first = start or datetime.now(UTC).astimezone().date().isoformat()
    last = (_date.fromisoformat(first) + _td(days=days - 1)).isoformat()
    try:
        predictions, skipped = predict_upcoming(first, last, simulations=simulations)
    except RuntimeError as exc:
        typer.secho(str(exc), fg="red")
        raise typer.Exit(1) from exc
    rows = slate_rows(predictions)
    for row, prediction in zip(rows, predictions, strict=True):
        row["carry_flag"] = flag_for(prediction.matchup.park_id, prediction.carry_index)
    quotes = fetch_live_odds(as_of_time=datetime.now(UTC)) if market else {}
    attach_market(rows, quotes)

    for test in load_market_tests():
        paired = test["t3_against_close"]
        flags = test["t1_flags_close"]["all"]
        typer.secho(
            f"Against {test['season']} closing lines: the market's log loss beat this model's "
            f"by {-paired['difference']:.3f} (z {paired['z']:+.1f}); carry flags went "
            f"{flags['wins']}-{flags['bets'] - flags['wins']} against {flags['expected_wins']:.0f} "
            f"priced (z {flags['z']:+.1f}). No edge has been shown.",
            fg="yellow",
        )
    typer.echo("")
    header = (
        f"{'date':<10} {'game':<11} {'home':>5} {'fair H':>6} {'fair A':>6} "
        f"{'mkt H':>6} {'mkt A':>6} {'mkt p':>5} {'runs 10-50-90':>14} {'carry':>6}  flag"
    )
    typer.secho(header, bold=True)
    for row in rows:
        q = row.get("total_runs_quantiles") or {}
        runs = "-".join(f"{q[k]:.0f}" for k in ("p10", "p50", "p90") if k in q) or "--"
        m = row.get("market")
        carry = row.get("carry_index")
        typer.echo(
            f"{row['date']:<10} {row['matchup']:<11} {row['home_win_probability']:>5.3f} "
            f"{_odds(row['fair_home']):>6} {_odds(row['fair_away']):>6} "
            f"{_odds(m['home_odds'] if m else None):>6} {_odds(m['away_odds'] if m else None):>6} "
            f"{(format(m['p_home'], '.3f') if m else '  -- '):>5} {runs:>14} "
            f"{(format(carry, '.1f') if carry is not None else '--'):>6}  "
            f"{row.get('carry_flag') or ''}"
        )
    for fixture, reason in skipped:
        typer.secho(
            f"  skipped {fixture.label} {fixture.official_date}: {reason}", fg="bright_black"
        )
    if rows:
        typer.secho(
            "\nRun ranges are the simulator's and have not been scored against a market. "
            "Its season backtest found nothing that predicts runs.",
            fg="bright_black",
        )
    if not rows and not skipped:
        typer.echo(f"no games scheduled {first} to {last}")
    if market and rows and not quotes:
        typer.secho(
            "\nno market prices: ENVBOT_ODDS_API_KEY is unset or the request failed",
            fg="bright_black",
        )
    path = upcoming_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _json.dumps(
            {
                "start": first,
                "end": last,
                "games": rows,
                "skipped": [[f.label, f.official_date, r] for f, r in skipped],
            },
            indent=2,
            default=str,
        )
    )
    typer.echo(f"\nwrote {path}")


@odds_app.command("market-test")
def odds_market_test(
    season: Annotated[int, typer.Option(help="Season with archived closing lines.")] = 2021,
    store: Annotated[
        Path | None,
        typer.Option(
            help="A separate data root holding bronze/silver/gold. The main store if omitted."
        ),
    ] = None,
) -> None:
    """Score the system against real closing lines, as pre-registered.

    The design is fixed in docs/MARKET_TEST_2021.md. The season's archive is
    fetched once with `envbot ingest odds --season`. The registered 2021 result
    was computed on a store holding 2021 alone; on the main store the win model
    has every earlier season behind it, which `envbot odds replicate` reports.
    """
    from mlb_env_bot.betting.odds import run_market_test, season_settings

    record = run_market_test(season, season_settings(store) if store else get_settings())
    join = record["join"]
    typer.secho(
        f"{season}: {join['joined']:,} of {join['archive_games']:,} archived games joined",
        bold=True,
    )
    typer.echo(
        f"  {len(join['score_mismatches'])} excluded for a final score that disagrees with MLB's"
    )
    typer.echo(f"  over/under price convention r {record['over_price_convention']['r']:+.3f}")
    typer.secho("\nT1  carry flags at the closing total", bold=True)
    for item in record["t1_flags_close"].values():
        typer.echo(
            f"  {item['label']:<26} {item['bets']:>4} bets  {item['wins']:>4} won  "
            f"{item['expected_wins']:>6.1f} priced  z {item['z']:+.2f}  ROI {item['roi']:+.1%}"
        )
    slope = record["t2_carry_slope"]
    typer.secho("\nT2  runs minus closing total, on forecast carry", bold=True)
    typer.echo(
        f"  {slope['slope']:+.4f} runs per index point  se {slope['standard_error']:.4f}  "
        f"z {slope['z']:+.2f}  n {slope['n']:,}"
    )
    own = record["t3_win_model"]
    typer.secho("\nT3  win model against the moneyline", bold=True)
    typer.echo(
        f"  walk-forward log loss {own['log_loss']:.4f}  "
        f"home rate alone {own['log_loss_always_home_rate']:.4f}"
    )
    for label, key in (("closing", "t3_against_close"), ("opening", "t3_against_open")):
        p = record[key]
        typer.echo(
            f"  vs {label:<8} model {p['model_log_loss']:.4f}  market {p['market_log_loss']:.4f}  "
            f"model worse by {-p['difference']:+.4f}  z {p['z']:+.2f}"
        )
    for item in record["t3_disagreement_bets"].values():
        typer.echo(
            f"  {item['label']:<26} {item['bets']:>4} bets  "
            f"z {item['z']:+.2f}  ROI {item['roi']:+.1%}"
        )


@odds_app.command("replicate")
def odds_replicate(
    first: Annotated[int, typer.Option(help="First season with archived lines.")] = 2015,
    last: Annotated[int, typer.Option(help="Last season with archived lines.")] = 2021,
) -> None:
    """Run the three market tests on every season, then pooled.

    The replication registered in docs/MARKET_TEST_2021.md: the multi-season
    store, one walk-forward, each season scored on its own and the seasons
    pooled. Fetch each season's lines first with `envbot ingest odds`.
    """
    from mlb_env_bot.betting.odds import run_replication

    record = run_replication(list(range(first, last + 1)))

    def line(label: str, item: dict[str, Any]) -> str:
        return (
            f"  {label:<30} {item['bets']:>5} bets  {item['wins']:>5} won  "
            f"{item['expected_wins']:>7.1f} priced  z {item['z']:+.2f}  ROI {item['roi']:+.1%}"
        )

    for key, entry in [*record["seasons"].items(), ("pooled", record["pooled"])]:
        typer.secho(f"\n{key}", bold=True)
        if entry.get("join_failed"):
            share = entry["join"]["mismatch_share"]
            typer.secho(f"  join failed: {share:.1%} of joined games disagree on score", fg="red")
            continue
        if "join" in entry:
            typer.echo(
                f"  {entry['join']['joined']:,} games joined, "
                f"{len(entry['join']['score_mismatches'])} excluded on score"
            )
        if "t1_flags_close" in entry:
            for item in entry["t1_flags_close"].values():
                typer.echo(line(item["label"], item))
            slope = entry["t2_carry_slope"]
            typer.echo(
                f"  T2 runs over the close per carry point {slope['slope']:+.4f}  "
                f"z {slope['z']:+.2f}  n {slope['n']:,}"
            )
        paired = entry["t3_against_close"]
        own = entry.get("t3_win_model") or {}
        typer.echo(
            f"  T3 model {paired['model_log_loss']:.4f}  close {paired['market_log_loss']:.4f}  "
            f"z {paired['z']:+.2f}  n {paired['games']:,}"
            + (f"   home rate alone {own['log_loss_always_home_rate']:.4f}" if own else "")
        )
        for item in entry["t3_disagreement_bets"].values():
            typer.echo(line(item["label"], item))


@odds_app.command("price")
def odds_price(
    probability: Annotated[float, typer.Argument(help="Home win probability.")],
    home: Annotated[int, typer.Option(help="Home moneyline, e.g. -130.")] = -110,
    away: Annotated[int, typer.Option(help="Away moneyline, e.g. +110.")] = -110,
) -> None:
    """Compare a probability with a moneyline, against the devigged price."""
    from mlb_env_bot.betting.market import Market
    from mlb_env_bot.betting.odds import fair_american

    if not 0.0 < probability < 1.0:
        typer.secho("probability must lie strictly between 0 and 1", fg="red")
        raise typer.Exit(1)
    market = Market(home_odds=home, away_odds=away)
    devig_home, devig_away = market.devig()
    typer.echo(
        f"fair price   home {_odds(fair_american(probability))}  "
        f"away {_odds(fair_american(1 - probability))}"
    )
    typer.echo(
        f"market       home {home:+5d} ({devig_home:.3f})  away {away:+5d} ({devig_away:.3f})  "
        f"margin {market.overround:.2%}"
    )
    typer.echo(f"difference   {probability - devig_home:+.3f} on the home side")


@profile_app.command("build")
def profile_build() -> None:
    """Aggregate every pitch-type and location slice into the gold table.

    Batters, pitchers and the pooled league baseline. Reads the pitch grain
    once; a page load must never do that.
    """
    from mlb_env_bot.features.pitch_profile import build_and_write

    counts = build_and_write()
    if not counts:
        typer.secho(
            "No pitch grain to aggregate. Run `envbot features build` first.",
            fg="yellow",
        )
        raise typer.Exit(1)

    typer.secho("gold.pitch_profile written", bold=True)
    for role, rows in sorted(counts.items()):
        typer.echo(f"  {role:<8} {rows:>9,} slices")


@profile_app.command("show")
def profile_show(
    name: Annotated[str, typer.Argument(help="Player name fragment.")],
    role: Annotated[str, typer.Option(help="batter or pitcher.")] = "batter",
    hand: Annotated[str, typer.Option(help="Opposing hand: L, R or all.")] = "all",
    metric: Annotated[str, typer.Option(help="Metric to lead with.")] = "xwoba",
) -> None:
    """One player by pitch type and by location, against the league.

    A rate is shown only where its own denominator supports one; a dash means
    too few, which is a different statement from zero.
    """
    from mlb_env_bot.dashboard.queries import pitch_profile_payload, player_search_payload

    found = player_search_payload(name, role=role).get("players") or []
    if not found:
        typer.secho(f"No player matching {name!r}.", fg="yellow")
        raise typer.Exit(1)

    player = found[0]
    player_id = int(player.get("batter_id") or player.get("player_id"))
    data = pitch_profile_payload(player_id, role=role, hand=hand, metric=metric)

    if data["state"] != "built":
        typer.secho(data.get("message", "No profile."), fg="yellow")
        if data.get("action"):
            typer.echo(f"Run `{data['action']}`.")
        raise typer.Exit(1)

    def show(value: Any, places: int = 3) -> str:
        """A number, or a dash meaning the denominator was too thin."""
        return "--" if value is None else f"{float(value):.{places}f}"

    overall = data["overall"] or {}
    typer.secho(
        f"{player.get('player_name', name)} -- {role}, {data['season']}, vs {data['hand_split']}",
        bold=True,
    )
    typer.echo(
        f"  {overall.get('pitches', 0):,} pitches, {overall.get('bip', 0):,} in play, "
        f"xwOBA {show(overall.get('xwoba'))}"
    )

    baseline = {r["pitch_type"]: r for r in data["league"]["by_pitch_type"]}
    typer.secho("\nby pitch type", bold=True)
    typer.echo(f"  {'pitch':<7}{'n':>7}{'xwOBA':>9}{'league':>9}{'whiff/sw':>10}{'RV/100':>9}")
    for row in data["by_pitch_type"]:
        league_row = baseline.get(row["pitch_type"], {})
        typer.echo(
            f"  {row['pitch_type']:<7}{row['pitches']:>7,}"
            f"{show(row['xwoba']):>9}{show(league_row.get('xwoba')):>9}"
            f"{show(row['whiff_per_swing']):>10}{show(row['run_value_per_100'], 2):>9}"
        )

    zone_baseline = {r["loc_bucket"]: r for r in data["league"]["by_attack_zone"]}
    typer.secho("\nby location", bold=True)
    typer.echo(f"  {'band':<9}{'n':>7}{'xwOBA':>9}{'league':>9}{'whiff/sw':>10}{'swing%':>9}")
    for band in ("heart", "shadow", "chase", "waste"):
        row = next((r for r in data["by_attack_zone"] if r["loc_bucket"] == band), None)
        if row is None:
            continue
        league_row = zone_baseline.get(band, {})
        typer.echo(
            f"  {band:<9}{row['pitches']:>7,}"
            f"{show(row['xwoba']):>9}{show(league_row.get('xwoba')):>9}"
            f"{show(row['whiff_per_swing']):>10}{show(row['swing_rate']):>9}"
        )

    typer.secho(
        f"\n  A dash is too few to say, not zero: rates need "
        f"{data['thresholds']['min_pitches']} pitches, contact quality "
        f"{data['thresholds']['min_bip']} batted balls.",
        fg="bright_black",
    )


@app.command("wind-transfer")
def wind_transfer(
    as_of: Annotated[str, typer.Option(help="Use games before this date only.")] = "",
) -> None:
    """How much of the forecast wind actually reaches each field.

    Measured against MLB's own in-park reading, never fitted to home runs.
    Open-Meteo answers for a grid cell at 10 m over open ground; a ball flies
    inside a bowl, and the two are not the same wind.
    """
    from mlb_env_bot.features.wind_transfer import measure_transfer

    measured = measure_transfer(as_of=as_of or None)
    if measured.empty:
        typer.secho("No open-air games with both readings.", fg="yellow")
        raise typer.Exit(1)

    league = float(measured["league_slope"].iloc[0])
    typer.secho(f"League: {league:.3f} of the forecast wind reaches the field", bold=True)
    typer.echo(f"  {'park':<26}{'games':>7}{'raw':>8}{'shrunk':>9}{'corr':>7}")
    for row in measured.itertuples():
        typer.echo(
            f"  {row.park_id:<26}{row.games:>7}{row.raw_slope:>8.3f}"
            f"{row.shrunk_slope:>9.3f}{row.correlation:>7.2f}"
        )

    typer.secho(
        "\n  Raw is this park alone; shrunk pulls it toward the league by "
        "n/(n+30),\n  because 40 to 75 games is not many and MLB's reading is "
        "eight directions\n  and whole miles per hour. Error in the predictor "
        "attenuates a slope, so\n  these are lower bounds on the sheltering, "
        "not point estimates.",
        fg="bright_black",
    )


@model_app.command("coverage")
def model_coverage() -> None:
    """Do the predictive intervals cover what they claim?

    The only test that makes an interval worth anything. Measured on the
    out-of-sample predictions the deployed model already persisted.
    """
    from mlb_env_bot.models.predictive import coverage

    measured = coverage()
    if measured.get("state") != "measured":
        typer.secho(str(measured.get("message", "not measurable")), fg="yellow")
        raise typer.Exit(1)

    typer.secho(f"{measured['games']:,} held-out games, home runs per game", bold=True)
    typer.echo(
        f"  {'asked':>7}{'interval holds':>16}{'actually covers':>17}{'gap':>8}{'independent':>14}"
    )
    for level in measured["levels"]:
        gap = float(level["observed"]) - float(level["observed_claimed"])
        typer.echo(
            f"  {level['nominal']:>7.2f}{level['observed_claimed']:>16.4f}"
            f"{level['observed']:>17.4f}{gap:>+8.4f}{level['independent']:>14.4f}"
        )

    typer.secho(
        f"\n  The shared-game factor widens the spread by "
        f"{measured['widening']:.3f}x, from {measured['mean_independent_sd']:.3f} "
        f"to {measured['mean_sd']:.3f} home runs.",
        fg="bright_black",
    )
    typer.secho(
        "\n  Asked-for and held differ because the total is a small whole "
        "number: a\n  narrowest interval covering at least half the mass "
        "lands nearer 0.70,\n  because the next count carries a large chunk. "
        "That is discreteness. The\n  calibration question is the GAP "
        "column, and it is inside half a point.",
        fg="bright_black",
    )


@model_app.command("forecast")
def model_forecast(
    game_pk: Annotated[int, typer.Argument(help="A game in the store.")],
) -> None:
    """The distribution of home runs in one game, not just the mean."""
    import pandas as pd

    from mlb_env_bot.config import get_settings
    from mlb_env_bot.models.predictive import predictive_distribution
    from mlb_env_bot.storage import table_path

    path = (
        table_path("gold", "batted_ball", get_settings()).parent.parent
        / "models"
        / "xhr"
        / "predictions.parquet"
    )
    if not path.exists():
        typer.secho("xhr has no persisted predictions; train it first.", fg="yellow")
        raise typer.Exit(1)

    predictions = pd.read_parquet(path)
    block = predictions[predictions["game_pk"] == game_pk]
    if block.empty:
        typer.secho(f"Game {game_pk} is not in the held-out predictions.", fg="yellow")
        raise typer.Exit(1)

    distribution = predictive_distribution(block["predicted"].to_numpy())
    low, high = distribution.interval(0.80)

    typer.secho(f"Game {game_pk}: {distribution.balls} batted balls", bold=True)
    typer.echo(
        f"  expected {distribution.mean:.2f} home runs, sd {distribution.sd:.2f} "
        f"(independence alone would say {distribution.independent_sd:.2f})"
    )
    typer.echo(f"  80% of the mass lies between {low} and {high}")
    typer.echo("")
    for count in range(min(8, len(distribution.pmf))):
        share = float(distribution.pmf[count])
        bar = "#" * round(share * 50)
        typer.echo(f"  {count:>2} {share:>7.3f}  {bar}")
    typer.secho(
        f"\n  P(3 or more) = {distribution.probability_at_least(3):.3f}",
        fg="bright_black",
    )


@sealed_app.command("write")
def sealed_write(
    start: Annotated[str, typer.Option(help="First date. Defaults to today.")] = "",
    days: Annotated[int, typer.Option(help="Days of schedule to seal.")] = 1,
    simulations: Annotated[int, typer.Option(help="Simulations per game.")] = 800,
) -> None:
    """Seal predictions for games that have not been played.

    Append-only and hash-chained. A game already in the log is skipped rather
    than sealed twice, because a second prediction for the same event is a
    revision and this log does not revise.
    """
    from mlb_env_bot.sealed.seal import seal_slate

    written = seal_slate(start or None, days, simulations=simulations)
    if not written:
        typer.secho(
            "Nothing new sealed. Either no games were scheduled or they are already in the log.",
            fg="yellow",
        )
        return

    typer.secho(f"Sealed {len(written)} predictions", bold=True)
    typer.echo(f"  {'game':<14}{'home win':>10}{'carry':>8}  flag")
    for record in written:
        prediction = record.prediction
        carry = prediction.get("carry_index")
        typer.echo(
            f"  {record.matchup:<14}{prediction['home_win_probability']:>10.3f}"
            f"{(f'{carry:.1f}' if carry is not None else '--'):>8}  "
            f"{prediction.get('carry_flag') or ''}"
        )
    typer.secho(f"\n  head: {written[-1].record_hash}", fg="bright_black")
    typer.secho(
        "  Write that hash down somewhere this repository cannot reach. It is "
        "what\n  makes a later edit detectable by anyone, including you.",
        fg="bright_black",
    )


@sealed_app.command("verify")
def sealed_verify() -> None:
    """Check every hash and every link in the chain."""
    from mlb_env_bot.sealed.log import verify

    status = verify()
    if status.records == 0:
        typer.secho("The log is empty. Nothing sealed yet.", fg="yellow")
        return

    if status.intact:
        typer.secho(f"Chain intact across {status.records} records.", fg="green")
        typer.echo(f"  head: {status.head}")
    else:
        typer.secho(f"CHAIN BROKEN at record {status.broken_at}: {status.reason}", fg="red")
        raise typer.Exit(1)

    if status.late_seals:
        typer.secho(
            f"  {status.late_seals} record(s) sealed AFTER first pitch. They are "
            "kept and\n  marked, and excluded from the headline score, because "
            "they are not prospective.",
            fg="yellow",
        )
    if status.duplicates:
        typer.secho(
            f"  {len(status.duplicates)} game(s) sealed more than once: {status.duplicates[:5]}",
            fg="yellow",
        )


@sealed_app.command("score")
def sealed_score() -> None:
    """Score every resolved sealed prediction. No filters, no exceptions."""
    from mlb_env_bot.sealed.score import score

    card = score()
    if not card.chain_intact:
        typer.secho(
            "The chain does not verify, so a score over it is worthless. Run "
            "`envbot sealed verify`.",
            fg="red",
        )
        raise typer.Exit(1)

    typer.secho(card.describe(), bold=True)
    typer.echo(
        f"  sealed {card.sealed}   resolved {card.resolved}   "
        f"unresolved {card.unresolved}   late {card.late}"
    )
    if card.resolved == 0:
        typer.secho(
            "\n  A log that starts today says nothing today. That is the cost "
            "of the only\n  validation hindsight cannot reach.",
            fg="bright_black",
        )
        return

    if card.win:
        w = card.win
        typer.secho("\nwinners", bold=True)
        typer.echo(
            f"  called {w['accuracy']:.3f} +/- {w['standard_error']:.3f} against "
            f"{w['always_home']:.3f} for always-home  (edge {w['edge_over_naive']:+.3f})"
        )
        typer.echo(f"  Brier {w['brier']:.4f}   log loss {w['log_loss']:.4f}")

    if card.flags:
        f = card.flags
        typer.secho("\npre-game carry flags", bold=True)
        if "gap" not in f:
            typer.echo(f"  {f.get('verdict')}")
        else:
            typer.echo(
                f"  carries {f['mean_when_carries']:.2f} home runs over "
                f"{f['carries']} games, holds up {f['mean_when_holds_up']:.2f} "
                f"over {f['holds_up']}"
            )
            typer.echo(f"  gap {f['gap']:+.2f} at z {f['z']}, not park-adjusted")

    if card.runs and card.runs.get("games"):
        r = card.runs
        typer.secho("\nrun intervals", bold=True)
        typer.echo(
            f"  the sealed 10-90 interval covered {r['observed']:.3f} of "
            f"{r['games']} games against a nominal {r['nominal']:.2f}"
        )

    typer.secho(
        "\n  Every resolved record is scored. There is no facility here for "
        "excluding\n  one, because a log whose scorer can drop records is a "
        "cherry-pick with a\n  hash chain attached.",
        fg="bright_black",
    )


if __name__ == "__main__":  # pragma: no cover
    app()
