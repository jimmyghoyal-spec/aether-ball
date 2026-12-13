"""An independent second source for park orientation.

CLAUDE.md rule 1 bans inventing a datum. It does not say a single source is
enough for the one field the whole project pivots on. A bearing that is wrong
by 180 degrees inverts every wind feature and nothing downstream would catch
it, so the primary value is checked against an unrelated publisher and
disagreements are surfaced rather than averaged away.

SOURCE
    ballparks.com, "MLB ballpark orientations"
    https://ballparks.com/baseball/general/facts/diamonds/index.htm
    Retrieved 2026-09-14.

CAVEATS, which is why this is a check and not the primary
    * Values are rounded to 15-degree increments, so agreement inside that
      band proves only that there is no gross error.
    * The list is roughly 2010-2012 vintage: it names AT&T Park, Safeco Field,
      Miller Park, U.S. Cellular Field, Turner Field, Sun Life Stadium,
      Oakland Coliseum and Rangers Ballpark.
    * Four entries describe buildings the club no longer occupies. Those are
      deliberately absent below rather than mapped across, because comparing a
      club's old park to its new one is not a check, it is a category error.

Keyed by MLB venue id, not by name, so a naming-rights change does not
silently break the mapping.
"""

from typing import Final

CROSSCHECK_SOURCE: Final[str] = "ballparks.com/baseball/general/facts/diamonds"
CROSSCHECK_RETRIEVED: Final[str] = "2026-09-14"

CROSSCHECK_TOLERANCE_DEG: Final[float] = 20.0
"""Disagreement above this is flagged for human adjudication.

Set from the source's own resolution: values are snapped to 15-degree
increments, so a true bearing and its rounded twin can legitimately differ by
7.5 degrees, and two roundings either side of a boundary by 15. Twenty leaves
a little room above that and still catches anything structural.
"""

ORIENTATION_BY_VENUE_ID: Final[dict[int, float]] = {
    2395: 90.0,
    1: 45.0,
    2889: 60.0,
    15: 0.0,
    3289: 30.0,
    2681: 15.0,
    2394: 150.0,
    19: 0.0,
    2392: 345.0,
    3: 45.0,
    2602: 120.0,
    7: 45.0,
    32: 135.0,
    3309: 30.0,
    2: 30.0,
    2680: 0.0,
    31: 120.0,
    5: 0.0,
    14: 0.0,
    680: 45.0,
    3312: 90.0,
    12: 45.0,
    4: 135.0,
    17: 30.0,
    3313: 75.0,
    22: 30.0,
}
"""Independent orientation, degrees clockwise from north, home plate to centre.

Absent on purpose -- the source's entry is a different building:
    5325  Globe Life Field      replaced Rangers Ballpark in Arlington (2020)
    4705  Truist Park           replaced Turner Field (2017)
    4169  loanDepot park        replaced Sun Life Stadium (2012)
    2529  Sutter Health Park    the Athletics no longer play at the Coliseum
"""


def disagreement_deg(primary_deg: float, venue_id: int) -> float | None:
    """Smallest absolute angular gap between the primary value and the check.

    Args:
        primary_deg: Bearing from the primary source.
        venue_id: MLB venue id.

    Returns:
        Absolute degrees of disagreement, or None when the cross-check has no
        comparable entry for this park.
    """
    other = ORIENTATION_BY_VENUE_ID.get(venue_id)
    if other is None:
        return None
    return abs((primary_deg - other + 180.0) % 360.0 - 180.0)


def is_disputed(primary_deg: float, venue_id: int) -> bool:
    """Whether the two sources disagree beyond tolerance.

    A park with no comparable cross-check entry is not disputed -- it is
    simply unchecked, which the build step records separately.
    """
    gap = disagreement_deg(primary_deg, venue_id)
    return gap is not None and gap > CROSSCHECK_TOLERANCE_DEG
