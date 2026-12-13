"""The stadium reference table (CLAUDE.md Phase 1).

Fixtures are committed trimmed copies of a real archived API response, so the
suite never touches the network. Six parks, each chosen for what it proves:

    Coors Field      highest elevation -- catches an unconverted feet value
    Wrigley Field    the bearing whose street grid confirms the convention
    Chase Field      a real 0.0 bearing that must not read as missing
    Tropicana Field  a cross-source dispute, and a fixed dome
    Target Field     the other dispute
    Truist Park      no comparable cross-check entry
"""

import json
from pathlib import Path

import pytest

from mlb_env_bot.physics import units, wind
from mlb_env_bot.reference.crosscheck import (
    CROSSCHECK_TOLERANCE_DEG,
    ORIENTATION_BY_VENUE_ID,
    disagreement_deg,
    is_disputed,
)
from mlb_env_bot.reference.stadiums import (
    UNSOURCED_FIELDS,
    build_from_archive,
    load_stadiums,
    slugify,
    stadium_index,
    validate_stadiums,
    write_stadiums,
)
from mlb_env_bot.schemas import Stadium

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def archive() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Trimmed venue and team records from a real archived response."""
    venues = json.loads((FIXTURES / "venues_2026.json").read_text())["venues"]
    teams = json.loads((FIXTURES / "teams_2026.json").read_text())["teams"]
    return venues, teams


@pytest.fixture
def built(archive) -> tuple[Stadium, ...]:
    """Stadium records built from the fixture."""
    return build_from_archive(archive[0], archive[1], 2026).stadiums


@pytest.fixture
def parks(built: tuple[Stadium, ...]) -> dict[str, Stadium]:
    """Built records keyed by park id."""
    return stadium_index(built)


def test_builds_one_row_per_club(built: tuple[Stadium, ...], archive) -> None:
    """Only venues a club actually plays in are kept.

    The venues endpoint also returns spring-training and historical parks.
    Carrying those would put parks with no games into park-factor denominators.
    """
    assert len(built) == len(archive[1])


def test_elevation_is_converted_to_meters(parks: dict[str, Stadium]) -> None:
    """The API publishes feet; the schema and physics take meters.

    Coors Field is the check that matters: 5190 ft is about 1582 m. If this
    ever reads 5190 the conversion was dropped, and every air-density value at
    altitude is then wrong in the direction that manufactures a carry effect.
    """
    coors = parks["coors_field"]
    assert coors.elevation_m is not None
    assert 1575.0 < coors.elevation_m < 1590.0
    assert coors.elevation_m == pytest.approx(units.feet_to_meters(5190.0), abs=0.1)


def test_elevation_ordering_survives_conversion(parks: dict[str, Stadium]) -> None:
    """Coors is far above the rest, and Tropicana is near sea level."""
    elevations = {k: v.elevation_m for k, v in parks.items() if v.elevation_m is not None}
    assert elevations["coors_field"] == max(elevations.values())
    assert elevations["tropicana_field"] < 10.0


def test_bearing_is_carried_through(parks: dict[str, Stadium]) -> None:
    """Wrigley's 37 degrees is the convention check.

    At 37 degrees the left-field line runs to about 352 and the right-field
    line to about 82, which puts Waveland Avenue north of left field and
    Sheffield Avenue east of right field. That is the real street grid, so the
    field means home plate toward centre field, clockwise from true north.
    """
    wrigley = parks["wrigley_field"]
    assert wrigley.center_field_bearing_deg == pytest.approx(37.0)

    lf_line = units.normalize_bearing_deg(37.0 - 45.0)
    rf_line = units.normalize_bearing_deg(37.0 + 45.0)
    assert 340.0 < lf_line < 360.0
    assert 70.0 < rf_line < 95.0


def test_zero_bearing_is_a_value_not_a_gap(parks: dict[str, Stadium]) -> None:
    """Chase Field really does point due north.

    Zero is also the natural empty value for a float, so this is exactly the
    case where a careless pipeline would drop a real measurement. Petco,
    Progressive and Chase are documented as the three parks with home plate
    due north.
    """
    chase = parks["chase_field"]
    assert chase.center_field_bearing_deg == 0.0
    assert chase.is_verified("center_field_bearing_deg")
    assert "center_field_bearing_deg" not in chase.todo_verify


def test_roof_and_surface_are_mapped(parks: dict[str, Stadium]) -> None:
    """API vocabulary is translated to the schema's."""
    assert parks["tropicana_field"].roof_type == "fixed_dome"
    assert parks["tropicana_field"].surface == "turf"
    assert parks["wrigley_field"].roof_type == "open_air"
    assert parks["wrigley_field"].surface == "grass"


def test_unmapped_roof_is_reported_not_guessed(archive) -> None:
    """An unfamiliar roof string yields null and is surfaced, never guessed."""
    venues, teams = archive
    mutated = json.loads(json.dumps(venues))
    mutated[0]["fieldInfo"]["roofType"] = "Partially Covered Pergola"

    report = build_from_archive(mutated, teams, 2026)
    assert "Partially Covered Pergola" in report.unmapped_roof
    target = next(s for s in report.stadiums if s.mlb_venue_id == mutated[0]["id"])
    assert target.roof_type is None


def test_unsourced_fields_are_null_and_flagged(built: tuple[Stadium, ...]) -> None:
    """Wall heights and the rest are null with an entry in todo_verify.

    CLAUDE.md rule 1: the alternative to a sourced wall height is null, never
    a plausible one.
    """
    for stadium in built:
        for field_name in UNSOURCED_FIELDS:
            assert getattr(stadium, field_name) is None, f"{stadium.park_id}.{field_name}"
            assert field_name in stadium.todo_verify
            assert not stadium.is_verified(field_name)


def test_every_row_records_its_provenance(built: tuple[Stadium, ...]) -> None:
    """Each row says where it came from."""
    for stadium in built:
        assert "MLB Stats API" in stadium.source_notes
        assert str(stadium.mlb_venue_id) in stadium.source_notes


def test_park_id_is_stable_across_a_rename(archive) -> None:
    """A renamed park keeps the id every downstream table joins on."""
    venues, teams = archive
    first = build_from_archive(venues, teams, 2026).stadiums
    ids = {s.mlb_venue_id: s.park_id for s in first if s.mlb_venue_id is not None}

    renamed = json.loads(json.dumps(venues))
    for v in renamed:
        if v["id"] == 17:
            v["name"] = "Some Sponsor Field at Wrigley"

    second = build_from_archive(renamed, teams, 2026, existing_ids=ids).stadiums
    after = {s.mlb_venue_id: s.park_id for s in second if s.mlb_venue_id is not None}
    assert after[17] == "wrigley_field"


def test_slugify_is_filesystem_safe() -> None:
    """Park ids are lowercase, underscore separated, no stray punctuation."""
    assert slugify("Oriole Park at Camden Yards") == "oriole_park_at_camden_yards"
    assert slugify("T-Mobile Park") == "t_mobile_park"
    assert slugify("loanDepot park") == "loandepot_park"


def test_disputed_bearings_are_flagged_not_averaged(built: tuple[Stadium, ...]) -> None:
    """Where two sources disagree, the primary value stands and is labelled.

    Averaging two bearings would invent a third number neither source
    published, which is the failure mode rule 1 exists to prevent.
    """
    disputed = {s.park_id for s in built if "center_field_bearing_deg" in s.disputed}
    assert disputed == {"target_field", "tropicana_field"}

    for stadium in built:
        if stadium.park_id in disputed:
            assert stadium.center_field_bearing_deg is not None
            assert stadium.is_verified("center_field_bearing_deg")
            assert stadium.is_disputed("center_field_bearing_deg")
            assert "DISPUTED" in stadium.source_notes


def test_agreeing_bearings_are_not_flagged(built: tuple[Stadium, ...]) -> None:
    """Parks inside tolerance carry no dispute."""
    for key in ("wrigley_field", "coors_field", "chase_field"):
        stadium = next(s for s in built if s.park_id == key)
        assert not stadium.is_disputed("center_field_bearing_deg")


def test_park_without_a_comparable_entry_is_unchecked_not_disputed(archive) -> None:
    """A club that changed buildings has no second source, and says so.

    Comparing Truist Park to Turner Field's orientation is not a check, it is
    a different stadium.
    """
    report = build_from_archive(archive[0], archive[1], 2026)
    assert "truist_park" in report.unchecked
    truist = next(s for s in report.stadiums if s.park_id == "truist_park")
    assert not truist.is_disputed("center_field_bearing_deg")
    assert "no comparable entry" in truist.source_notes


def test_disagreement_wraps_around_north() -> None:
    """Bearings either side of north are close, not 358 degrees apart.

    Coors Field's cross-check value is 0. A naive subtraction would call a
    reading of 359 a 359-degree disagreement and flag every near-north park as
    disputed.
    """
    assert disagreement_deg(359.0, 19) == pytest.approx(1.0)
    assert disagreement_deg(1.0, 19) == pytest.approx(1.0)
    assert not is_disputed(359.0, 19)
    assert disagreement_deg(180.0, 19) == pytest.approx(180.0)
    assert is_disputed(180.0, 19)


def test_disagreement_is_none_without_a_comparable_entry() -> None:
    """An absent cross-check entry is None, not zero."""
    assert disagreement_deg(100.0, 4705) is None
    assert not is_disputed(100.0, 4705)


def test_crosscheck_excludes_replaced_buildings() -> None:
    """The four clubs that changed parks are deliberately absent."""
    for venue_id in (5325, 4705, 4169, 2529):
        assert venue_id not in ORIENTATION_BY_VENUE_ID


def test_tolerance_exceeds_the_source_resolution() -> None:
    """Tolerance must clear the cross-check's own 15-degree rounding."""
    assert CROSSCHECK_TOLERANCE_DEG > 15.0


def test_csv_round_trip_preserves_everything(built, tmp_path: Path) -> None:
    """Writing then reading returns identical records."""
    path = tmp_path / "stadiums.csv"
    write_stadiums(built, path=path)
    back = load_stadiums(path=path)

    assert len(back) == len(built)
    for before, after in zip(sorted(built, key=lambda s: s.park_id), back, strict=True):
        assert before == after


def test_empty_cell_loads_as_none_not_zero(built, tmp_path: Path) -> None:
    """The distinction the whole table exists to preserve.

    A park with no sourced bearing must not come back looking like a park that
    faces due north.
    """
    path = tmp_path / "stadiums.csv"
    blank = built[0].model_copy(
        update={
            "center_field_bearing_deg": None,
            "elevation_m": None,
            "todo_verify": (*built[0].todo_verify, "center_field_bearing_deg", "elevation_m"),
        }
    )
    write_stadiums((blank, *built[1:]), path=path)

    loaded = load_stadiums(path=path)
    subject = next(s for s in loaded if s.park_id == blank.park_id)
    assert subject.center_field_bearing_deg is None
    assert subject.elevation_m is None
    assert not subject.is_verified("center_field_bearing_deg")


def test_missing_table_raises_rather_than_returning_empty(tmp_path: Path) -> None:
    """An absent table is an error, not silently zero parks."""
    with pytest.raises(FileNotFoundError, match="hand-curated"):
        load_stadiums(path=tmp_path / "nope.csv")


def test_unparseable_cell_raises(built, tmp_path: Path) -> None:
    """A corrupt numeric cell fails loudly and names the park and column."""
    path = tmp_path / "stadiums.csv"
    write_stadiums(built, path=path)
    text = path.read_text().replace("37.0", "north-ish")
    path.write_text(text)
    with pytest.raises(ValueError, match="not numeric"):
        load_stadiums(path=path)


def test_built_table_validates_clean(built: tuple[Stadium, ...]) -> None:
    """The build output has no errors."""
    errors = [f for f in validate_stadiums(built) if f.level == "error"]
    assert not errors, [f"{f.park_id}.{f.field}: {f.message}" for f in errors]


def test_empty_table_is_an_error() -> None:
    """Zero parks blocks every park-relative feature and says so."""
    findings = validate_stadiums(())
    assert findings[0].level == "error"


def test_unconverted_elevation_is_caught(built: tuple[Stadium, ...]) -> None:
    """A feet value left unconverted is implausible as metres, and is rejected."""
    broken = (built[0].model_copy(update={"elevation_m": 5190.0}), *built[1:])
    findings = validate_stadiums(broken)
    assert any(f.level == "error" and f.field == "elevation_m" for f in findings)


def test_out_of_range_bearing_is_caught(built: tuple[Stadium, ...]) -> None:
    """A bearing outside [0, 360) is an error."""
    broken = (built[0].model_copy(update={"center_field_bearing_deg": 412.0}), *built[1:])
    findings = validate_stadiums(broken)
    assert any(f.level == "error" and f.field == "center_field_bearing_deg" for f in findings)


def test_fixed_utc_offset_timezone_is_caught(built: tuple[Stadium, ...]) -> None:
    """A UTC offset breaks at every daylight-saving transition."""
    broken = (built[0].model_copy(update={"timezone": "-05:00"}), *built[1:])
    findings = validate_stadiums(broken)
    assert any(f.level == "error" and f.field == "timezone" for f in findings)


def test_todo_verify_holding_a_value_is_caught(built: tuple[Stadium, ...]) -> None:
    """todo_verify means null; a value there is a contradiction."""
    broken = (built[0].model_copy(update={"lf_wall_height_ft": 37.0}), *built[1:])
    findings = validate_stadiums(broken)
    assert any(f.level == "error" and f.field == "lf_wall_height_ft" for f in findings)


def test_duplicate_venue_id_is_caught(built: tuple[Stadium, ...]) -> None:
    """Two rows for one physical park would double-count its games."""
    clone = built[1].model_copy(update={"park_id": "clone"})
    findings = validate_stadiums((*built, clone))
    assert any(f.level == "error" and f.field == "mlb_venue_id" for f in findings)


def test_mislabelled_markers_are_caught(built: tuple[Stadium, ...]) -> None:
    """Centre field shallower than the foul line means the columns are swapped."""
    broken = (built[0].model_copy(update={"cf_ft": 300.0, "lf_line_ft": 340.0}), *built[1:])
    findings = validate_stadiums(broken)
    assert any(f.level == "error" and f.field == "cf_ft" for f in findings)


def test_unsourced_gaps_are_summarised_not_repeated(built: tuple[Stadium, ...]) -> None:
    """One table-level warning per unsourced field, not one per park."""
    warns = [f for f in validate_stadiums(built) if f.level == "warn" and not f.park_id]
    fields = {f.field for f in warns}
    assert "lf_wall_height_ft" in fields
    assert len(warns) == len(fields)


def test_bearing_drives_wind_resolution(parks: dict[str, Stadium]) -> None:
    """The reference table feeds the physics layer correctly.

    This is the join Phase 1 exists to make possible. Wrigley points at 37
    degrees, so a wind out of the southwest blows out to centre and a wind out
    of the northeast blows in. Without the bearing this is an unsigned speed
    that predicts nothing.
    """
    bearing = parks["wrigley_field"].center_field_bearing_deg
    assert bearing is not None

    blowing_out = wind.resolve_wind(
        wind_speed_m_s=8.0,
        wind_from_bearing_deg=units.normalize_bearing_deg(bearing + 180.0),
        park_center_field_bearing_deg=bearing,
    )
    assert blowing_out.out_to_center_m_s == pytest.approx(8.0, abs=1e-9)

    blowing_in = wind.resolve_wind(8.0, bearing, bearing)
    assert blowing_in.out_to_center_m_s == pytest.approx(-8.0, abs=1e-9)


def test_same_wind_is_out_at_one_park_and_in_at_another(parks: dict[str, Stadium]) -> None:
    """One weather reading, opposite consequences, purely from orientation.

    Truist Park faces 145 degrees and Coors Field faces 4. A wind out of the
    north helps carry at one and suppresses it at the other. This is exactly
    the signal that is invisible in any park-agnostic dataset.
    """
    truist = parks["truist_park"].center_field_bearing_deg
    coors = parks["coors_field"].center_field_bearing_deg
    assert truist is not None
    assert coors is not None

    at_truist = wind.resolve_wind(10.0, 0.0, truist)
    at_coors = wind.resolve_wind(10.0, 0.0, coors)
    assert at_truist.out_to_center_m_s > 5.0
    assert at_coors.out_to_center_m_s < -9.0


def test_committed_table_is_present_and_clean() -> None:
    """The table in the repo loads and validates.

    Guards against committing a half-built or corrupted table.
    """
    stadiums = load_stadiums()
    assert len(stadiums) >= 30

    errors = [f for f in validate_stadiums(stadiums) if f.level == "error"]
    assert not errors, [f"{f.park_id}.{f.field}: {f.message}" for f in errors]

    home_parks = [s for s in stadiums if s.venue_role == "home_park"]
    assert len(home_parks) == 30
    assert all(s.center_field_bearing_deg is not None for s in home_parks)


def test_published_dimensions_match_the_canonical_figures() -> None:
    """Spot-check the distance markers against dimensions anyone can verify.

    If the seven API markers were ever mapped onto the wrong columns, these
    four parks would show it immediately.
    """
    parks = stadium_index()
    expected = {
        "fenway_park": (310, 390, 420, 380, 302),
        "wrigley_field": (355, 368, 400, 368, 353),
        "yankee_stadium": (318, 399, 408, 385, 314),
        "dodger_stadium": (330, 385, 395, 385, 330),
    }
    for park_id, (lf, lcf, cf, rcf, rf) in expected.items():
        s = parks[park_id]
        assert (s.lf_line_ft, s.lf_power_alley_ft, s.cf_ft, s.rf_power_alley_ft, s.rf_line_ft) == (
            lf,
            lcf,
            cf,
            rcf,
            rf,
        ), park_id


def test_a_power_alley_may_exceed_center_field() -> None:
    """Six parks have a gap deeper than dead centre, and that is real.

    Oracle Park's right-centre Triples Alley is 415 feet against a 391 foot
    centre field. A validation rule requiring centre to be the deepest point
    would reject six correct parks, so no such rule exists and this test says
    why.
    """
    oracle = stadium_index()["oracle_park"]
    assert oracle.rf_power_alley_ft is not None
    assert oracle.cf_ft is not None
    assert oracle.rf_power_alley_ft > oracle.cf_ft

    findings = validate_stadiums(load_stadiums())
    assert not [f for f in findings if f.level == "error"]


def test_an_undeclared_missing_coordinate_is_caught(built: tuple[Stadium, ...]) -> None:
    """A coordinate left null without a todo_verify entry is a gap nobody will look for."""
    broken = (built[0].model_copy(update={"latitude_deg": None}), *built[1:])
    findings = validate_stadiums(broken)
    assert any(f.level == "error" and f.field == "latitude_deg" for f in findings)


def test_a_declared_missing_coordinate_is_not_an_error(built: tuple[Stadium, ...]) -> None:
    """The same gap, declared, is the correct state for an unsourced value."""
    declared = built[0].model_copy(
        update={
            "latitude_deg": None,
            "todo_verify": (*built[0].todo_verify, "latitude_deg"),
        }
    )
    findings = validate_stadiums((declared, *built[1:]))
    assert not any(f.level == "error" and f.field == "latitude_deg" for f in findings)


def test_the_committed_table_declares_every_key_gap() -> None:
    """Every null coordinate, elevation and bearing in the real table is listed."""
    stadiums = load_stadiums()
    errors = [f for f in validate_stadiums(stadiums) if f.level == "error"]
    assert errors == []
