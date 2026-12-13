"""Where a pitch was, in two coordinate systems.

The grid is a view. The source of truth is ``plate_x`` and ``plate_z``, and
everything here is derived from them and from the batter's OWN strike zone, so
a 6'6" hitter and a 5'7" hitter are measured on the same scale.

TWO MODELS, BECAUSE THEY ANSWER DIFFERENT QUESTIONS
----------------------------------------------------
**Discrete** bands -- heart, shadow, chase, waste -- are what a reader already
has intuition for, and they collapse a 13-cell soup into four columns that fit
in a table.

**Continuous** polar coordinates -- how far from the middle, and in which
direction -- are what the discrete bands throw away. "Upper right" is not a
location primitive; it is one of eight arbitrary slices of an angle that was
measured exactly.

WHY THE BANDS ARE FRACTIONS OF THE BATTER'S ZONE, NOT INCHES
--------------------------------------------------------------
Savant publishes attack zones in absolute inches against a nominal zone.
Applied to a real batter that silently mis-bands the tails of the height
distribution: the same pitch is "heart" to a tall hitter and "shadow" to a
short one, and the error is largest exactly where a platoon or approach
difference would show up. These bands are fractions of each batter's own
``sz_top``/``sz_bot``, which is the quantity Statcast measures per plate
appearance for this purpose.

The constants below are therefore OURS and are stated rather than implied.
They reproduce the shape of Savant's bands -- a tight middle, a band
straddling the edge, a reachable band outside it, and everything beyond -- but
they are not claimed to be byte-identical to Savant's cuts, because the CSV
does not publish the cuts and a number that cannot be checked should not be
presented as sourced.
"""

from __future__ import annotations

import math
from typing import Final, Literal

PLATE_HALF_WIDTH_FT: Final[float] = 0.7083
"""Half of the 17-inch plate, in feet.

Statcast's own ``zone`` field uses the plate, not the plate plus a ball, so
the two stay comparable.
"""

BALL_RADIUS_FT: Final[float] = 0.1208
"""Radius of a baseball, 2.9 inches across the seams, halved."""

HEART_FRACTION: Final[float] = 0.67
"""Outer limit of the heart, as a fraction of the half-zone.

The middle two thirds in each axis. Inside this a hitter is being challenged
rather than expanded on.
"""

SHADOW_FRACTION: Final[float] = 1.33
"""Outer limit of the shadow. Straddles the boundary symmetrically.

0.67 to 1.33 puts a third of the half-zone on each side of the edge, which is
close to one ball either way on an average zone and scales with the batter.
"""

CHASE_FRACTION: Final[float] = 2.0
"""Outer limit of the chase band. Beyond this is waste."""

AttackZone = Literal["heart", "shadow", "chase", "waste"]

ATTACK_ZONES: Final[tuple[AttackZone, ...]] = ("heart", "shadow", "chase", "waste")
"""In order, middle outward. The display order too."""


def normalized_location(
    plate_x_ft: float,
    plate_z_ft: float,
    sz_top_ft: float,
    sz_bot_ft: float,
) -> tuple[float, float] | None:
    """Put a pitch on a scale where the batter's zone is the unit square.

    Args:
        plate_x_ft: Horizontal position, catcher's view, 0 at plate centre.
        plate_z_ft: Height above the ground.
        sz_top_ft: Top of this batter's zone for this plate appearance.
        sz_bot_ft: Bottom of it.

    Returns:
        ``(x, z)`` where each runs -1 to 1 across the zone and 0 is its
        centre, or None if the zone is degenerate or a value is missing.
        A None here must propagate as a null, never as a zero -- the centre
        of the zone is the most meaningful location on the plate and is the
        worst possible default.
    """
    for value in (plate_x_ft, plate_z_ft, sz_top_ft, sz_bot_ft):
        if value is None or not math.isfinite(float(value)):
            return None

    height = float(sz_top_ft) - float(sz_bot_ft)
    if height <= 0.0:
        return None

    middle = (float(sz_top_ft) + float(sz_bot_ft)) / 2.0
    return (
        float(plate_x_ft) / PLATE_HALF_WIDTH_FT,
        (float(plate_z_ft) - middle) / (height / 2.0),
    )


def attack_zone(
    plate_x_ft: float,
    plate_z_ft: float,
    sz_top_ft: float,
    sz_bot_ft: float,
) -> AttackZone | None:
    """Which band a pitch falls in.

    Banding is on the LARGER of the two normalized axes -- the Chebyshev
    distance, not the Euclidean one -- because the strike zone is a rectangle.
    A pitch a foot off the outside corner at belt height is not in the zone,
    and a radial measure would call it closer to the middle than a pitch that
    clipped the top.

    Returns:
        The band, or None when the location or the zone is missing.
    """
    normalized = normalized_location(plate_x_ft, plate_z_ft, sz_top_ft, sz_bot_ft)
    if normalized is None:
        return None

    x, z = normalized
    reach = max(abs(x), abs(z))
    if reach <= HEART_FRACTION:
        return "heart"
    if reach <= SHADOW_FRACTION:
        return "shadow"
    if reach <= CHASE_FRACTION:
        return "chase"
    return "waste"


def polar_location(
    plate_x_ft: float,
    plate_z_ft: float,
    sz_top_ft: float,
    sz_bot_ft: float,
) -> tuple[float, float] | None:
    """Distance from the heart of the zone, and the direction.

    Returns:
        ``(radius, theta_deg)``. Radius is in units of the half-zone, so 1.0
        sits on the boundary along whichever axis the pitch is on. Theta runs
        -180 to 180, measured counter-clockwise from the catcher's-view right
        (positive ``plate_x``), so 90 is straight up and -90 straight down.
        None if the location or zone is missing.

    Theta is stored RAW, in catcher's view. It is not flipped for a
    left-handed batter here, because "inside" is a display concept and baking
    it into the stored value makes two batters' numbers incomparable without
    knowing which convention each was written under. Flip at the edge.
    """
    normalized = normalized_location(plate_x_ft, plate_z_ft, sz_top_ft, sz_bot_ft)
    if normalized is None:
        return None

    x, z = normalized
    return math.hypot(x, z), math.degrees(math.atan2(z, x))


RADIUS_RINGS: Final[tuple[float, ...]] = (0.67, 1.33, 2.0)
"""Ring boundaries, matching the discrete bands so the two views agree.

A polar chart whose rings disagreed with the table's columns would be two
different answers to the same question on the same page.
"""

ANGULAR_SLICES: Final[int] = 8
"""Slices of the compass. Eight is the most a reader can label unambiguously."""


def polar_bin(radius: float, theta_deg: float) -> str:
    """Name the ring-and-slice cell a pitch lands in.

    The innermost ring is a single cell: at radius zero the angle is
    meaningless, and slicing the middle of the zone into eight wedges would
    invent a distinction the geometry does not support.
    """
    ring = next((i for i, edge in enumerate(RADIUS_RINGS) if radius <= edge), len(RADIUS_RINGS))
    if ring == 0:
        return "r0"

    width = 360.0 / ANGULAR_SLICES
    slice_index = int(((theta_deg + 180.0) % 360.0) // width)
    return f"r{ring}s{slice_index}"


def heatmap_bin(
    plate_x_ft: float, plate_z_ft: float, cell_ft: float = 0.15
) -> tuple[int, int] | None:
    """Snap a raw location to a fixed grid cell, for a pre-binned heatmap.

    Raw feet, deliberately, not the normalized scale: the heatmap is drawn
    over a single zone silhouette and a per-batter rescaling would make every
    player's picture a different shape. The normalized scale is what the
    BANDS use, and they are the thing that has to be comparable.

    Returns:
        ``(ix, iz)`` cell indices, or None if either coordinate is missing.
        Default 0.15 ft is about 1.8 inches, near the resolution the
        measurement supports and small enough that the grid reads as smooth.
    """
    if plate_x_ft is None or plate_z_ft is None:
        return None
    if not (math.isfinite(float(plate_x_ft)) and math.isfinite(float(plate_z_ft))):
        return None
    return (
        math.floor(float(plate_x_ft) / cell_ft),
        math.floor(float(plate_z_ft) / cell_ft),
    )
