"""Build, load and validate the stadium reference table.

The table is ground truth, so the build step is deliberately not a pipeline
stage: it turns an archived API response into a *candidate* CSV that a person
reads and commits. Nothing downstream writes here, and the CLI refuses to
overwrite a populated table without being told to.

Unit conversion happens here, at the boundary, and nowhere else. The API
publishes elevation in feet; the schema and every physics call take meters.
"""

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.physics.units import feet_to_meters
from mlb_env_bot.reference.crosscheck import (
    CROSSCHECK_SOURCE,
    ORIENTATION_BY_VENUE_ID,
    disagreement_deg,
    is_disputed,
)
from mlb_env_bot.schemas import RoofType, Stadium, Surface

log = get_logger(__name__)

STADIUM_CSV = "stadiums.csv"

CSV_COLUMNS: tuple[str, ...] = (
    "park_id",
    "name",
    "team_id",
    "team_abbr",
    "mlb_venue_id",
    "venue_role",
    "games_hosted",
    "latitude_deg",
    "longitude_deg",
    "elevation_m",
    "timezone",
    "center_field_bearing_deg",
    "roof_type",
    "surface",
    "has_humidor",
    "capacity",
    "foul_territory_sqft",
    "lf_line_ft",
    "lf_ft",
    "lf_power_alley_ft",
    "cf_ft",
    "rf_power_alley_ft",
    "rf_ft",
    "rf_line_ft",
    "lf_wall_height_ft",
    "cf_wall_height_ft",
    "rf_wall_height_ft",
    "opened_season",
    "closed_season",
    "todo_verify",
    "disputed",
    "source_notes",
)

UNSOURCED_FIELDS: tuple[str, ...] = (
    "lf_wall_height_ft",
    "cf_wall_height_ft",
    "rf_wall_height_ft",
    "foul_territory_sqft",
    "has_humidor",
    "opened_season",
)

PARK_ID_OVERRIDES: dict[int, str] = {
    22: "dodger_stadium",
}
"""Curated park ids, keyed by MLB venue id.

``park_id`` is OUR identifier, not MLB's, and it is the key every downstream
table joins on. Deriving it from the current park name bakes a naming-rights
deal into a join key, and most of the league carries a sponsor name. Once a
park is in the table its id never changes -- :func:`build_from_archive` reads
the ids already on disk -- so this map only steers the id a park gets the
first time it appears, for cases where the enduring name is obvious.
"""

_ROOF_MAP: dict[str, RoofType] = {
    "open": "open_air",
    "retractable": "retractable",
    "dome": "fixed_dome",
}

_SURFACE_MAP: dict[str, Surface] = {
    "grass": "grass",
    "artificial turf": "turf",
    "turf": "turf",
}


@dataclass(frozen=True, slots=True)
class BuildReport:
    """What a build run produced.

    Attributes:
        stadiums: The candidate records.
        unchecked: Park ids with no comparable cross-check entry.
        disputed: ``(park_id, primary, other, gap)`` for each disagreement.
        unmapped_roof: Raw roof strings the mapping did not recognise.
        unmapped_surface: Raw surface strings the mapping did not recognise.
    """

    stadiums: tuple[Stadium, ...]
    unchecked: tuple[str, ...]
    disputed: tuple[tuple[str, float, float, float], ...]
    unmapped_roof: tuple[str, ...]
    unmapped_surface: tuple[str, ...]


def _select_venues(
    venues: list[dict[str, Any]],
    teams: list[dict[str, Any]],
    hosted: dict[int, int],
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], set[int]]:
    """Decide which venues belong in the table.

    Every club's home park, plus any venue the season schedule says actually
    hosted a game. The venues endpoint also returns spring-training and
    historical parks, and carrying those would put venues that host no regular
    season games into park-factor denominators.

    Returns:
        ``(venues_to_keep, club_by_venue, neutral_site_ids)``.
    """
    by_id = {v["id"]: v for v in venues if "id" in v}
    keep: dict[int, dict[str, Any]] = {}
    club: dict[int, dict[str, Any]] = {}

    for team in teams:
        venue_id = team.get("venue", {}).get("id")
        if venue_id in by_id:
            keep[venue_id] = by_id[venue_id]
            club[venue_id] = team

    neutral: set[int] = set()
    for venue_id, games in hosted.items():
        if venue_id in keep:
            continue
        record = by_id.get(venue_id)
        if record is None:
            log.warning("hosted_venue_not_in_archive", venue_id=venue_id, games=games)
            continue
        keep[venue_id] = record
        neutral.add(venue_id)

    return keep, club, neutral


def slugify(name: str) -> str:
    """Turn a park name into a stable, filesystem-safe park id.

    The id is ours, not MLB's, and it is the key every downstream table joins
    on. It is derived from the name at build time but must not be regenerated
    for an existing park -- a renamed park keeps its original id, which is why
    :func:`build_from_archive` takes ``existing_ids``.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return re.sub(r"_+", "_", slug)


def _roof(raw: str | None) -> tuple[RoofType | None, str | None]:
    """Map an API roof string, returning the value and any unmapped input."""
    if not raw:
        return None, None
    mapped = _ROOF_MAP.get(raw.strip().lower())
    return (mapped, None) if mapped else (None, raw)


def _surface(raw: str | None) -> tuple[Surface | None, str | None]:
    """Map an API surface string, returning the value and any unmapped input."""
    if not raw:
        return None, None
    mapped = _SURFACE_MAP.get(raw.strip().lower())
    return (mapped, None) if mapped else (None, raw)


def _num(value: object) -> float | None:
    """Coerce an API number, treating anything non-numeric as absent."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _undeclared_gaps(
    coords: dict[str, Any], bearing: float | None, elevation_m: float | None
) -> list[str]:
    """Every field a venue record leaves unsourced, for its todo_verify."""
    todo = list(UNSOURCED_FIELDS)
    if _num(coords.get("latitude")) is None or _num(coords.get("longitude")) is None:
        todo.extend(("latitude_deg", "longitude_deg"))
    if bearing is None:
        todo.append("center_field_bearing_deg")
    if elevation_m is None:
        todo.append("elevation_m")
    return todo


def build_from_archive(
    venues: list[dict[str, Any]],
    teams: list[dict[str, Any]],
    season: int,
    existing_ids: dict[int, str] | None = None,
    hosted_counts: dict[int, int] | None = None,
) -> BuildReport:
    """Turn archived venue and team records into candidate stadium rows.

    Only venues that a 2026 club actually plays in are included. The venues
    endpoint also returns spring-training and historical parks, and carrying
    those would put parks into park-factor denominators that host no games.

    Args:
        venues: Parsed ``venues`` array from the archived response.
        teams: Parsed ``teams`` array.
        season: Season the mapping was taken for.
        existing_ids: ``{mlb_venue_id: park_id}`` from a table already on
            disk, so a park that was renamed keeps its original id.
        hosted_counts: ``{mlb_venue_id: games}`` from the season schedule. Any
            venue here that no club calls home is added as a neutral site.
            Without this the table covers only the thirty home parks and every
            special-event game lands with a null park.

    Returns:
        The build report.
    """
    hosted = hosted_counts or {}
    keep, club, neutral = _select_venues(venues, teams, hosted)

    existing = existing_ids or {}
    rows: list[Stadium] = []
    unchecked: list[str] = []
    disputes: list[tuple[str, float, float, float]] = []
    bad_roof: set[str] = set()
    bad_surface: set[str] = set()

    for venue_id, venue in sorted(keep.items(), key=lambda kv: kv[1].get("name", "")):
        loc = venue.get("location", {}) or {}
        field = venue.get("fieldInfo", {}) or {}
        coords = loc.get("defaultCoordinates", {}) or {}
        team = club.get(venue_id, {})
        is_neutral = venue_id in neutral

        name = venue.get("name", "")
        park_id = existing.get(venue_id) or PARK_ID_OVERRIDES.get(venue_id) or slugify(name)

        roof, roof_bad = _roof(field.get("roofType"))
        surface, surface_bad = _surface(field.get("turfType"))
        if roof_bad:
            bad_roof.add(roof_bad)
        if surface_bad:
            bad_surface.add(surface_bad)

        elevation_ft = _num(loc.get("elevation"))
        elevation_m = round(feet_to_meters(elevation_ft), 1) if elevation_ft is not None else None

        bearing = _num(loc.get("azimuthAngle"))
        notes = [f"MLB Stats API /venues season={season}, venue_id={venue_id}"]

        disputed: list[str] = []
        if bearing is not None:
            gap = disagreement_deg(bearing, venue_id)
            if gap is None:
                unchecked.append(park_id)
                notes.append(
                    "bearing has no comparable entry in the cross-check source "
                    "(that source lists a different building for this club)"
                )
            elif is_disputed(bearing, venue_id):
                other = ORIENTATION_BY_VENUE_ID[venue_id]
                disputed.append("center_field_bearing_deg")
                disputes.append((park_id, bearing, other, gap))
                notes.append(
                    f"bearing DISPUTED: {CROSSCHECK_SOURCE} gives {other:g} deg, "
                    f"a gap of {gap:.0f} deg; MLB value retained pending review"
                )
            else:
                notes.append(f"bearing agrees with {CROSSCHECK_SOURCE} within {gap:.0f} deg")

        todo = _undeclared_gaps(coords, bearing, elevation_m)
        if is_neutral:
            notes.append(f"neutral site, hosted {hosted.get(venue_id, 0)} game(s) in {season}")
        if elevation_m is not None:
            notes.append(f"elevation {elevation_ft:g} ft converted to {elevation_m:.1f} m")

        rows.append(
            Stadium(
                park_id=park_id,
                name=name,
                team_id=team.get("id"),
                team_abbr=team.get("abbreviation"),
                mlb_venue_id=venue_id,
                venue_role="neutral_site" if is_neutral else "home_park",
                games_hosted=hosted.get(venue_id),
                latitude_deg=_num(coords.get("latitude")),
                longitude_deg=_num(coords.get("longitude")),
                elevation_m=elevation_m,
                timezone=(venue.get("timeZone", {}) or {}).get("id"),
                center_field_bearing_deg=bearing,
                roof_type=roof,
                surface=surface,
                has_humidor=None,
                capacity=int(field["capacity"]) if _num(field.get("capacity")) else None,
                foul_territory_sqft=None,
                lf_line_ft=_num(field.get("leftLine")),
                lf_ft=_num(field.get("left")),
                lf_power_alley_ft=_num(field.get("leftCenter")),
                cf_ft=_num(field.get("center")),
                rf_power_alley_ft=_num(field.get("rightCenter")),
                rf_ft=_num(field.get("right")),
                rf_line_ft=_num(field.get("rightLine")),
                opened_season=None,
                closed_season=None,
                todo_verify=tuple(todo),
                disputed=tuple(disputed),
                source_notes="; ".join(notes),
            )
        )

    return BuildReport(
        stadiums=tuple(rows),
        unchecked=tuple(sorted(unchecked)),
        disputed=tuple(disputes),
        unmapped_roof=tuple(sorted(bad_roof)),
        unmapped_surface=tuple(sorted(bad_surface)),
    )


def extend_from_archive(
    existing: tuple[Stadium, ...],
    report: BuildReport,
    season: int,
    hosted_counts: dict[int, int],
) -> tuple[Stadium, ...]:
    """Venues a past season played in that the table does not hold yet.

    Append-only. A row already in the table is never touched, because the table
    is ground truth and a later season's response is not a reason to revise it.
    Only venues the season schedule says actually hosted a game are added, so
    a club's listed park that hosted nothing that year stays out.

    A park that was a club's home that season while the table already names a
    different home for the same club becomes ``former_home_park``: Turner Field
    for Atlanta, the Coliseum for the Athletics. Keeping it a ``home_park``
    would give one club two homes and let a lookup by team land on a park that
    is no longer played in.

    Returns:
        The rows to add, in park-id order.
    """
    held = {s.mlb_venue_id for s in existing if s.mlb_venue_id is not None}
    held_ids = {s.park_id for s in existing}
    current_homes = {s.team_id for s in existing if s.venue_role == "home_park"}
    additions: list[Stadium] = []
    for stadium in report.stadiums:
        venue_id = stadium.mlb_venue_id
        if venue_id is None or venue_id in held or not hosted_counts.get(venue_id):
            continue
        update: dict[str, object] = {}
        if stadium.park_id in held_ids:
            update["park_id"] = f"{stadium.park_id}_{venue_id}"
        if stadium.venue_role == "home_park" and stadium.team_id in current_homes:
            update["venue_role"] = "former_home_park"
            update["source_notes"] = (
                f"{stadium.source_notes}; home park of {stadium.team_abbr} in {season}, "
                f"hosted {hosted_counts[venue_id]} game(s) that season"
            )
        additions.append(stadium.model_copy(update=update) if update else stadium)
    return tuple(sorted(additions, key=lambda s: s.park_id))


def stadium_csv_path(settings: Settings | None = None) -> Path:
    """Absolute path to the committed stadium table."""
    return (settings or get_settings()).reference / STADIUM_CSV


def _to_row(stadium: Stadium) -> dict[str, str]:
    """Flatten a record to CSV cells. None becomes an empty cell, never 0."""
    row: dict[str, str] = {}
    for col in CSV_COLUMNS:
        value = getattr(stadium, col)
        if value is None:
            row[col] = ""
        elif isinstance(value, tuple):
            row[col] = "|".join(value)
        elif isinstance(value, bool):
            row[col] = "true" if value else "false"
        else:
            row[col] = str(value)
    return row


def _from_row(row: dict[str, str]) -> Stadium:
    """Parse one CSV row back into a record.

    An empty cell is None, not zero. That distinction is the whole point of
    the table: a park with no sourced bearing must not look like a park facing
    due north.

    Raises:
        ValueError: If a numeric cell cannot be parsed.
    """

    def text(col: str) -> str | None:
        raw = (row.get(col) or "").strip()
        return raw or None

    def number(col: str) -> float | None:
        raw = text(col)
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError as exc:
            msg = f"{row.get('park_id', '?')}: column {col} is not numeric: {raw!r}"
            raise ValueError(msg) from exc

    def integer(col: str) -> int | None:
        value = number(col)
        return int(value) if value is not None else None

    def flag(col: str) -> bool | None:
        raw = text(col)
        if raw is None:
            return None
        return raw.strip().lower() in {"true", "1", "yes", "y"}

    def names(col: str) -> tuple[str, ...]:
        raw = text(col)
        return tuple(p for p in (raw.split("|") if raw else []) if p)

    return Stadium(
        park_id=(text("park_id") or ""),
        name=(text("name") or ""),
        team_id=integer("team_id"),
        team_abbr=text("team_abbr"),
        mlb_venue_id=integer("mlb_venue_id"),
        venue_role=text("venue_role") or "home_park",  # type: ignore[arg-type]
        games_hosted=integer("games_hosted"),
        latitude_deg=number("latitude_deg"),
        longitude_deg=number("longitude_deg"),
        elevation_m=number("elevation_m"),
        timezone=text("timezone"),
        center_field_bearing_deg=number("center_field_bearing_deg"),
        roof_type=text("roof_type"),  # type: ignore[arg-type]
        surface=text("surface"),  # type: ignore[arg-type]
        has_humidor=flag("has_humidor"),
        capacity=integer("capacity"),
        foul_territory_sqft=number("foul_territory_sqft"),
        lf_line_ft=number("lf_line_ft"),
        lf_ft=number("lf_ft"),
        lf_power_alley_ft=number("lf_power_alley_ft"),
        cf_ft=number("cf_ft"),
        rf_power_alley_ft=number("rf_power_alley_ft"),
        rf_ft=number("rf_ft"),
        rf_line_ft=number("rf_line_ft"),
        lf_wall_height_ft=number("lf_wall_height_ft"),
        cf_wall_height_ft=number("cf_wall_height_ft"),
        rf_wall_height_ft=number("rf_wall_height_ft"),
        opened_season=integer("opened_season"),
        closed_season=integer("closed_season"),
        todo_verify=names("todo_verify"),
        disputed=names("disputed"),
        source_notes=(text("source_notes") or ""),
    )


def write_stadiums(
    stadiums: tuple[Stadium, ...], path: Path | None = None, settings: Settings | None = None
) -> Path:
    """Write the table, sorted by park id so diffs stay readable.

    Args:
        stadiums: Records to write.
        path: Destination, defaulting to reference/stadiums.csv.
        settings: Settings override.

    Returns:
        The path written.
    """
    target = path or stadium_csv_path(settings)
    target.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(stadiums, key=lambda s: s.park_id)

    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for stadium in ordered:
            writer.writerow(_to_row(stadium))

    log.info("stadiums_written", path=str(target), parks=len(ordered))
    return target


def load_stadiums(
    path: Path | None = None, settings: Settings | None = None
) -> tuple[Stadium, ...]:
    """Load the committed table.

    Returns:
        Records in park-id order. Empty when the table has no data rows, which
        is the legitimate pre-Phase-1 state.

    Raises:
        FileNotFoundError: If the table file is absent entirely.
        ValueError: If a row cannot be parsed.
    """
    target = path or stadium_csv_path(settings)
    if not target.exists():
        msg = (
            f"no stadium table at {target}. It is hand-curated ground truth "
            "and is not regenerated automatically; run `envbot reference build`."
        )
        raise FileNotFoundError(msg)

    with target.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    return tuple(sorted((_from_row(r) for r in rows), key=lambda s: s.park_id))


def stadium_index(
    stadiums: tuple[Stadium, ...] | None = None, settings: Settings | None = None
) -> dict[str, Stadium]:
    """Park id to record, for joins."""
    records = stadiums if stadiums is not None else load_stadiums(settings=settings)
    return {s.park_id: s for s in records}


@dataclass(frozen=True, slots=True)
class Finding:
    """One validation result.

    Attributes:
        level: ``error`` blocks use of the table; ``warn`` is a known gap that
            downstream code must handle by propagating null.
        park_id: Park the finding is about, empty for table-wide findings.
        field: Column involved, empty when not field-specific.
        message: What is wrong and what to do.
    """

    level: str
    park_id: str
    field: str
    message: str


def _check_identity(
    s: Stadium, seen_ids: dict[str, int], seen_venues: dict[int, str]
) -> list[Finding]:
    """Park id and venue id uniqueness."""
    out: list[Finding] = []
    if not s.park_id:
        return [Finding("error", "", "park_id", "row has an empty park_id")]
    if s.park_id in seen_ids:
        out.append(Finding("error", s.park_id, "park_id", "duplicate park_id in the table"))
    seen_ids[s.park_id] = 1

    if s.mlb_venue_id is not None:
        prior = seen_venues.get(s.mlb_venue_id)
        if prior:
            out.append(
                Finding(
                    "error",
                    s.park_id,
                    "mlb_venue_id",
                    f"venue id {s.mlb_venue_id} is already used by {prior}",
                )
            )
        seen_venues[s.mlb_venue_id] = s.park_id
    return out


def _check_bearing(s: Stadium) -> list[Finding]:
    """The field the whole project pivots on."""
    if s.center_field_bearing_deg is None:
        return [
            Finding(
                "warn",
                s.park_id,
                "center_field_bearing_deg",
                "no sourced bearing; this park is excluded from every wind and "
                "solar split rather than defaulted",
            )
        ]

    out: list[Finding] = []
    if not 0.0 <= s.center_field_bearing_deg < 360.0:
        out.append(
            Finding(
                "error",
                s.park_id,
                "center_field_bearing_deg",
                f"bearing {s.center_field_bearing_deg} is outside [0, 360)",
            )
        )
    if "center_field_bearing_deg" in s.disputed:
        out.append(
            Finding(
                "warn",
                s.park_id,
                "center_field_bearing_deg",
                "independent sources disagree beyond tolerance; the value is usable "
                "but wants a human eye on an aerial image",
            )
        )
    return out


def _check_location(s: Stadium) -> list[Finding]:
    """Coordinates, elevation and timezone."""
    out: list[Finding] = []

    if s.latitude_deg is None or s.longitude_deg is None:
        out.append(
            Finding("warn", s.park_id, "coordinates", "no coordinates; solar geometry unavailable")
        )

    if s.elevation_m is not None and not -100.0 <= s.elevation_m <= 3000.0:
        out.append(
            Finding(
                "error",
                s.park_id,
                "elevation_m",
                f"elevation {s.elevation_m:.0f} m is implausible; a feet value that "
                "was not converted at the boundary looks exactly like this",
            )
        )

    if s.timezone is None:
        out.append(Finding("warn", s.park_id, "timezone", "no IANA timezone"))
    elif "/" not in s.timezone:
        out.append(
            Finding(
                "error",
                s.park_id,
                "timezone",
                f"{s.timezone!r} is not an IANA zone name; a fixed UTC offset breaks "
                "at every daylight-saving transition",
            )
        )
    return out


def _check_geometry(s: Stadium) -> list[Finding]:
    """Fence distances describe a plausible outfield."""
    out: list[Finding] = []
    markers = {
        "lf_line_ft": s.lf_line_ft,
        "lf_power_alley_ft": s.lf_power_alley_ft,
        "cf_ft": s.cf_ft,
        "rf_power_alley_ft": s.rf_power_alley_ft,
        "rf_line_ft": s.rf_line_ft,
    }
    for field_name, value in markers.items():
        if value is None:
            out.append(Finding("warn", s.park_id, field_name, "no sourced distance"))
        elif not 250.0 <= value <= 500.0:
            out.append(
                Finding(
                    "error",
                    s.park_id,
                    field_name,
                    f"{value:.0f} ft is outside any plausible fence distance",
                )
            )

    if s.cf_ft is not None and s.lf_line_ft is not None and s.cf_ft <= s.lf_line_ft:
        out.append(
            Finding(
                "error",
                s.park_id,
                "cf_ft",
                "centre field is not deeper than the left field line, which means "
                "the markers are mislabelled",
            )
        )
    return out


KEY_FIELDS = ("latitude_deg", "longitude_deg", "elevation_m", "center_field_bearing_deg")
"""The fields weather and carry depend on. A null in any of them must be declared."""


def _check_provenance(s: Stadium) -> list[Finding]:
    """todo_verify means null, a key field that is null is listed, and every row has a source."""
    out: list[Finding] = []
    for field_name in KEY_FIELDS:
        if getattr(s, field_name, None) is None and field_name not in s.todo_verify:
            out.append(
                Finding(
                    "error",
                    s.park_id,
                    field_name,
                    "null but not listed in todo_verify; a gap has to be declared to be found",
                )
            )
    for field_name in s.todo_verify:
        if getattr(s, field_name, None) is not None:
            out.append(
                Finding(
                    "error",
                    s.park_id,
                    field_name,
                    "listed in todo_verify but holds a value; todo_verify means the "
                    "field is null pending a source",
                )
            )
    if not s.source_notes:
        out.append(Finding("warn", s.park_id, "source_notes", "no provenance recorded"))
    return out


def validate_stadiums(stadiums: tuple[Stadium, ...]) -> tuple[Finding, ...]:
    """Check the table for anything that would corrupt downstream features.

    Errors are conditions that make a row unusable or actively wrong. Warnings
    are honest gaps: a null that downstream code must propagate rather than
    default.

    Args:
        stadiums: Records to check.

    Returns:
        Findings, errors first.
    """
    if not stadiums:
        return (
            Finding(
                "error",
                "",
                "",
                "the stadium table has no rows; every park-relative feature is "
                "unavailable until Phase 1 populates it",
            ),
        )

    out: list[Finding] = []
    seen_ids: dict[str, int] = {}
    seen_venues: dict[int, str] = {}

    for s in stadiums:
        identity = _check_identity(s, seen_ids, seen_venues)
        out.extend(identity)
        if identity and identity[0].field == "park_id" and not s.park_id:
            continue
        out.extend(_check_bearing(s))
        out.extend(_check_location(s))
        out.extend(_check_geometry(s))
        out.extend(_check_provenance(s))

    out.extend(_summarise_gaps(stadiums))
    return tuple(sorted(out, key=lambda f: (f.level != "error", f.park_id, f.field)))


def _summarise_gaps(stadiums: tuple[Stadium, ...]) -> list[Finding]:
    """One table-level warning per unsourced field, not one per park.

    Thirty parks times six unsourced fields is a hundred and eighty warnings
    that say the same thing. Rolled up, the gaps stay visible without burying
    the findings that are about a specific park.
    """
    total = len(stadiums)
    out: list[Finding] = []
    for field_name in UNSOURCED_FIELDS:
        missing = sum(1 for s in stadiums if getattr(s, field_name, None) is None)
        if missing:
            scope = "every park" if missing == total else f"{missing} of {total} parks"
            out.append(
                Finding(
                    "warn",
                    "",
                    field_name,
                    f"unsourced for {scope}; the MLB Stats API does not publish it. "
                    "Downstream code propagates null rather than defaulting.",
                )
            )
    return out
