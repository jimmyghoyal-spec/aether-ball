"""Empirical drag and lift coefficients for a baseball.

Since Phase 0 these were required arguments with no default, because this
project had not sourced them and a guessed coefficient would corrupt every
carry estimate invisibly. They are now measured.

PROVENANCE
----------
Not taken from a citation. Extracted from 658,252 pitches of the 2026 season
using the method in:

    Hall, I. N. and Nathan, A. M. (2009),
    "Determining the Drag Coefficient from PITCHf/x Data",
    https://baseball.physics.illinois.edu/LiftDrag-1.pdf

Statcast publishes the same nine-parameter constant-acceleration fit that
paper works from, so each pitch yields a direct measurement of both
coefficients. Crucially the air density is this project's own, computed per
game in Phase 4 from station pressure -- the paper notes that using a nominal
density is a significant source of error in the inferred coefficients, and at
Coors Field the real density is 19% below sea level.

WHAT THE NUMBERS ARE
--------------------
Drag is a shallow U in speed, the signature of the drag crisis: 0.353 at
70 mph, a minimum of 0.336 at 87, back to 0.347 at 100.

Lift saturates in the spin factor, Cl = 0.396 S / (0.221 + S), R^2 = 0.980
against binned means. A linear form manages only 0.596, so the saturation is
real and not an artefact of the fit.

THE SUBTLETY THAT MATTERS
-------------------------
Lift was fitted only on four-seam fastballs, sinkers, changeups and splitters.
Those convert nearly all their spin into Magnus force -- measured lift per unit
spin factor runs 0.91 to 1.01 for them, against 0.28 for a slider and 0.39 for
a cutter, because a slider's spin is largely gyroscopic and gyro spin produces
no Magnus force at all.

Fitting across all pitch types gives a non-monotonic curve that dips at
S = 0.25, which is not physics, it is the pitch mix. The fitted relation is
therefore Cl(S) for **transverse** spin, and callers must pass the transverse
spin factor. For a batted ball that is nearly all of it: a bat imparts backspin
and sidespin and essentially no gyro.

DOMAIN, AND WHAT HAPPENS OUTSIDE IT
-----------------------------------
Drag was measured over 68 to 98 mph, because that is the range pitches occupy.
A batted ball leaves the bat faster and lands slower, and spends roughly 77%
of its flight outside that window -- so what happens outside it matters a
great deal for carry and not at all for pitches.

Above the window the quadratic is not extrapolated. A curve fitted over a
30 mph span says nothing trustworthy at 120, so the value is held.

Below it the coefficient is allowed to rise, because holding it flat is known
to be wrong: beneath the drag crisis a sphere's drag coefficient climbs toward
its subcritical value of about 0.5. ``CD_LOW_SPEED_RISE`` is set so the curve
reaches that textbook value near 40 mph. It is chosen on physical grounds and
is deliberately NOT fitted to make predicted distances match observed ones --
three free parameters against fifteen cells would be curve-fitting, not
physics.

THE HONEST LIMITATION
---------------------
With this coefficient the engine still flies a batted ball roughly 15 to 20
feet further than the observed home run landing distance. Absolute batted-ball
distance from this engine is therefore NOT trustworthy and should not be
reported as a distance.

The carry *index* is, because it is a ratio. Sweeping the low-speed rise
across its whole plausible range moves absolute distance by 21 feet and moves
the index by about one point: the unmeasured part of the curve very largely
cancels between numerator and denominator. That is why Phase 6 ships an index
and not a distance.

:func:`drag_coefficient` reports whether it left the measured window, so a
caller can see how much of a trajectory ran on the extension.

Pure, like everything in this package.
"""

from dataclasses import dataclass
from typing import Final, NamedTuple

CD_QUADRATIC: Final[tuple[float, float, float]] = (
    0.792572,
    -1.054024e-02,
    6.086776e-05,
)
"""Cd = a + b*v + c*v^2, with v in mph. Fitted to binned means, R^2 = 0.585."""

CD_DOMAIN_MPH: Final[tuple[float, float]] = (68.0, 98.0)
"""Speed range the drag fit was measured over, set by the range pitches occupy."""

CD_LOW_SPEED_RISE: Final[float] = 1.198
"""Fractional rise in Cd from the 68 mph boundary down to a standstill.

HELD ON PHYSICAL GROUNDS. Cd at the measured boundary is 0.3573, so this value
puts Cd at 0.534 near 40 mph, against the textbook subcritical sphere value of
about 0.50. That is the anchor Phase 6 chose and the reason this number is
defensible.

PHASE 19 FITTED THIS NUMBER AND THAT JUSTIFICATION IS WITHDRAWN.

Phase 19 re-flew 5,092 home runs individually and solved for the parameter
that zeroed the mean distance error, getting 1.198 -- which sits on the
physical anchor, and that coincidence is what made the fit look validated. It
was not. Every one of those flights used ``spray_angle_deg`` from the data,
and at a non-zero azimuth the Magnus vector was wrong: the backspin axis was
held fixed instead of rotating with the heading, so lift fell off as
cos(2*azimuth) -- 64% of its correct value at 25 degrees, zero at 45, reversed
at 90. Home runs are struck across that whole range. The fit was therefore
compensating for missing lift, and it landed near the textbook value by luck.

Phase 20 corrected the Magnus vector. Refitting against the corrected engine
gives **2.584**, which implies Cd = 0.737 at 40 mph and 1.14 at 10. A sphere
does not do that. The selection check also now drifts downward -- 2.577, 2.424
and 1.890 at 340, 380 and 420 feet -- which is the direction selection bias
produces, where before it showed none. Both say the same thing: with the
physics right, one drag parameter can no longer absorb the residual, and
forcing it to is exactly the curve-fitting Phase 6 refused.

WHAT THIS COSTS, AND WHAT IT DOES NOT
--------------------------------------
Phase 19's claim that the engine can report an absolute batted-ball distance
is **withdrawn**. With physically anchored drag the engine runs about 19 ft
long, which is the same order as the 15-to-20 ft Phase 6 reported.

The carry INDEX is untouched, and that is measured rather than asserted.
Flying both the numerator and the denominator on the same curve and sweeping
the parameter from 0.97 to 2.584 -- a factor of 2.7, spanning physical to
absurd -- moves the index by at most 0.31 points and usually by 0.03:

    calm, sea level      99.94 -> 99.93     0.01 points
    Coors, calm         100.11 -> 100.14    0.03
    10 mph out          107.90 -> 107.91    0.02
    8 mph crosswind     100.94 -> 101.26    0.31

The unmeasured end of the curve very largely cancels in a ratio. That is why
Phase 6 shipped an index, why it was right to, and why every result in this
project that rests on the index survives this correction unchanged.

THE REAL UNMEASURED PARAMETER IS BACKSPIN, NOT DRAG. Statcast publishes no
per-ball spin, so every flight uses a stated reference value. Fitting drag to
absorb that is fitting the wrong parameter; see ``REFERENCE_BACKSPIN_RPM``.
"""

CL_SATURATION: Final[tuple[float, float]] = (0.3962, 0.2212)
"""Cl = a*S/(b+S). Fitted to binned means on transverse-spin pitches, R^2 = 0.980."""

FIT_PITCHES: Final[int] = 658_252
FIT_LIFT_PITCHES: Final[int] = 406_048
FIT_SEASON: Final[int] = 2026


class DragResult(NamedTuple):
    """A drag coefficient and whether it came from inside the measured range.

    Attributes:
        coefficient: The drag coefficient.
        extrapolated: True when the speed fell outside the 68-98 mph window
            the quadratic was fitted over, so the value comes from a stated
            extension rather than from measurement. Named for what it reports:
            until Phase 19 the boundary value really was substituted, and
            "clamped" described that. The curve is extended now.
    """

    coefficient: float
    extrapolated: bool


@dataclass(frozen=True, slots=True)
class DragExtension:
    """How the drag curve behaves outside the speeds it was measured at.

    The quadratic is real measurement over 68-98 mph, which is where pitches
    live. A batted ball is not a pitch: it leaves the bat above that range and
    spends most of its flight below it, so BOTH ends are extrapolation and
    both need a stated shape.

    Attributes:
        low_speed_rise: Fractional rise in Cd from the 68 mph boundary down to
            a standstill. 1.0 doubles it by 0 mph, reaching about 0.50 near
            40 mph -- the textbook subcritical sphere value.
        high_speed_rise: Fractional rise from the 98 mph boundary up to twice
            that speed. Zero holds the curve flat, which is what this project
            did before either end was fitted against measured batted-ball
            distances, and is known to be wrong: past the drag crisis Cd
            climbs gradually with Reynolds number.
    """

    low_speed_rise: float = CD_LOW_SPEED_RISE
    high_speed_rise: float = 0.0


DEFAULT_EXTENSION: Final["DragExtension"] = DragExtension()
"""The shape used unless a caller supplies a fitted one."""


def drag_coefficient(speed_mph: float, extension: DragExtension = DEFAULT_EXTENSION) -> DragResult:
    """Drag coefficient at a given speed through the air.

    Args:
        speed_mph: Speed relative to the air, miles per hour. Must be
            non-negative.
        extension: Behaviour outside the measured 68-98 mph window.

    Returns:
        The coefficient, and whether the speed was outside the measured range.

    Raises:
        ValueError: If the speed is negative.
    """
    if speed_mph < 0.0:
        msg = f"speed_mph must be non-negative, got {speed_mph}"
        raise ValueError(msg)

    low, high = CD_DOMAIN_MPH
    a, b, c = CD_QUADRATIC

    if speed_mph < low:
        boundary = a + b * low + c * low * low
        rise = 1.0 + extension.low_speed_rise * (low - speed_mph) / low
        return DragResult(boundary * rise, True)

    if speed_mph > high:
        boundary = a + b * high + c * high * high
        rise = 1.0 + extension.high_speed_rise * (speed_mph - high) / high
        return DragResult(boundary * rise, True)

    return DragResult(a + b * speed_mph + c * speed_mph * speed_mph, False)


def lift_coefficient(spin_factor: float) -> float:
    """Lift coefficient at a given TRANSVERSE spin factor.

    The argument is the spin factor of the component of spin perpendicular to
    the velocity. Passing a total spin factor for a gyro-heavy pitch overstates
    the Magnus force by up to a factor of three.

    Args:
        spin_factor: S = r*omega_transverse/v, dimensionless. Must be
            non-negative.

    Returns:
        The lift coefficient. Zero at zero spin, saturating toward 0.396.

    Raises:
        ValueError: If the spin factor is negative.
    """
    if spin_factor < 0.0:
        msg = f"spin_factor must be non-negative, got {spin_factor}"
        raise ValueError(msg)

    a, b = CL_SATURATION
    return a * spin_factor / (b + spin_factor)


def spin_factor_transverse(
    spin_rate_rad_s: float,
    speed_m_s: float,
    radius_m: float,
    transverse_fraction: float = 1.0,
) -> float:
    """Spin factor from the component of spin that produces Magnus force.

    Args:
        spin_rate_rad_s: Total spin magnitude.
        speed_m_s: Speed relative to the air. Must be positive.
        radius_m: Ball radius.
        transverse_fraction: Share of the spin perpendicular to the velocity.
            One for a batted ball, which carries essentially no gyro spin;
            well below one for a slider.

    Returns:
        The transverse spin factor.

    Raises:
        ValueError: If the speed is not positive or the fraction is outside
            ``[0, 1]``.
    """
    if speed_m_s <= 0.0:
        msg = f"speed_m_s must be positive, got {speed_m_s}"
        raise ValueError(msg)
    if not 0.0 <= transverse_fraction <= 1.0:
        msg = f"transverse_fraction must lie in [0, 1], got {transverse_fraction}"
        raise ValueError(msg)

    return radius_m * spin_rate_rad_s * transverse_fraction / speed_m_s
