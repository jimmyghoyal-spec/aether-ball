"""Aerodynamic forces on a baseball in flight.

The force *equations* here are exact. The *coefficients* they consume are not
in this repository yet.

Drag coefficient Cd and lift coefficient Cl for a baseball are empirical
functions of Reynolds number and spin factor, and a baseball sits near the
drag crisis where Cd changes sharply with speed and with seam orientation.
Published curves disagree with each other by more than the effect sizes this
project is trying to measure. So they are REQUIRED arguments with no default
(CLAUDE.md rule 1) until Phase 6 sources a specific curve, names it, and
commits it to reference/.

Pure. SI throughout.
"""

from math import pi, sqrt
from typing import NamedTuple

from mlb_env_bot.physics.constants import BALL_CIRCUMFERENCE_M


class Vector3(NamedTuple):
    """A 3-vector in the park frame, SI units.

    Axes, fixed once here so every downstream module agrees:
        x: toward centre field from home plate
        y: from the left-field line toward the right-field line
        z: up
    """

    x: float
    y: float
    z: float

    def magnitude(self) -> float:
        """Euclidean norm."""
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def scaled(self, factor: float) -> "Vector3":
        """This vector multiplied by a scalar."""
        return Vector3(self.x * factor, self.y * factor, self.z * factor)

    def minus(self, other: "Vector3") -> "Vector3":
        """Component-wise difference."""
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def plus(self, other: "Vector3") -> "Vector3":
        """Component-wise sum."""
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def cross(self, other: "Vector3") -> "Vector3":
        """Vector cross product, self x other."""
        return Vector3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )


def ball_radius_m(circumference_m: float = BALL_CIRCUMFERENCE_M) -> float:
    """Radius implied by a circumference, in meters."""
    return circumference_m / (2.0 * pi)


def ball_cross_section_m2(circumference_m: float = BALL_CIRCUMFERENCE_M) -> float:
    """Frontal area of the ball, in m^2."""
    r = ball_radius_m(circumference_m)
    return pi * r * r


def spin_factor(
    spin_rate_rad_s: float,
    speed_m_s: float,
    radius_m: float,
) -> float:
    """Spin factor S = r*omega / v, dimensionless.

    The other argument to the empirical lift curve. Typical major-league fly
    balls land around 0.1 to 0.3.

    Args:
        spin_rate_rad_s: Magnitude of the spin vector in rad/s.
        speed_m_s: Speed relative to the air. Must be positive.
        radius_m: Ball radius.

    Returns:
        Dimensionless spin factor.

    Raises:
        ValueError: If speed is not positive.
    """
    if speed_m_s <= 0.0:
        msg = f"speed_m_s must be positive to form a spin factor, got {speed_m_s}"
        raise ValueError(msg)

    return radius_m * spin_rate_rad_s / speed_m_s


def drag_force_n(
    velocity_rel_air_m_s: Vector3,
    air_density_kg_m3: float,
    drag_coefficient: float,
    cross_section_m2: float = ball_cross_section_m2(),
) -> Vector3:
    """Drag force vector, newtons. Opposes motion through the air.

    F_d = -0.5 * rho * Cd * A * |v| * v

    ``drag_coefficient`` has no default. See the module docstring: this
    project does not yet own a sourced Cd curve, and inventing one would
    corrupt every carry estimate invisibly.

    Args:
        velocity_rel_air_m_s: Ball velocity relative to the moving air, which
            is ball velocity minus wind velocity. Passing ground-frame
            velocity here silently drops the entire wind effect.
        air_density_kg_m3: Local air density.
        drag_coefficient: Cd at this Reynolds number and spin factor.
        cross_section_m2: Frontal area.

    Returns:
        Force vector in newtons.
    """
    speed = velocity_rel_air_m_s.magnitude()
    if speed == 0.0:
        return Vector3(0.0, 0.0, 0.0)

    scale = -0.5 * air_density_kg_m3 * drag_coefficient * cross_section_m2 * speed
    return velocity_rel_air_m_s.scaled(scale)


def magnus_force_n(
    velocity_rel_air_m_s: Vector3,
    spin_vector_rad_s: Vector3,
    air_density_kg_m3: float,
    lift_coefficient: float,
    cross_section_m2: float = ball_cross_section_m2(),
) -> Vector3:
    """Magnus (lift) force vector, newtons.

    F_m = 0.5 * rho * Cl * A * |v|^2 * (omega x v) / |omega x v|

    This is what keeps a backspun fly ball in the air long enough to leave the
    yard, and it is where air density cuts the other way from intuition: thin
    air reduces drag (good for carry) and reduces lift (bad for carry). The
    net is positive but much smaller than the drag term alone suggests. Any
    model that shows a large altitude effect should be checked for a dropped
    Magnus term before it is believed.

    ``lift_coefficient`` has no default, for the same reason as Cd.

    Args:
        velocity_rel_air_m_s: Ball velocity relative to the air.
        spin_vector_rad_s: Spin axis and rate, rad/s, right-hand rule. In
            this frame a ball travelling toward centre field carries
            backspin as a spin vector along NEGATIVE y. The sign is easy
            to get backwards and inverting it turns lift into downforce.
        air_density_kg_m3: Local air density.
        lift_coefficient: Cl at this spin factor.
        cross_section_m2: Frontal area.

    Returns:
        Force vector in newtons. Zero when spin is parallel to velocity, which
        is a gyroball and produces no Magnus force.
    """
    omega_cross_v = spin_vector_rad_s.cross(velocity_rel_air_m_s)
    cross_magnitude = omega_cross_v.magnitude()
    if cross_magnitude == 0.0:
        return Vector3(0.0, 0.0, 0.0)

    speed = velocity_rel_air_m_s.magnitude()
    scale = (
        0.5
        * air_density_kg_m3
        * lift_coefficient
        * cross_section_m2
        * speed
        * speed
        / cross_magnitude
    )
    return omega_cross_v.scaled(scale)


def aerodynamic_force_n(
    velocity_rel_air_m_s: Vector3,
    spin_vector_rad_s: Vector3,
    air_density_kg_m3: float,
    drag_coefficient_value: float,
    lift_coefficient_value: float,
    cross_section_m2: float = ball_cross_section_m2(),
) -> Vector3:
    """Total aerodynamic force: drag plus Magnus, excluding gravity.

    Gravity is deliberately absent. The trajectory integrator adds it, so a
    force model that also applied it would double-count.

    Args:
        velocity_rel_air_m_s: Ball velocity relative to the moving air.
        spin_vector_rad_s: Spin axis and rate.
        air_density_kg_m3: Local air density.
        drag_coefficient_value: Cd at this speed.
        lift_coefficient_value: Cl at this transverse spin factor.
        cross_section_m2: Frontal area.

    Returns:
        The summed force in newtons.
    """
    drag = drag_force_n(
        velocity_rel_air_m_s, air_density_kg_m3, drag_coefficient_value, cross_section_m2
    )
    magnus = magnus_force_n(
        velocity_rel_air_m_s,
        spin_vector_rad_s,
        air_density_kg_m3,
        lift_coefficient_value,
        cross_section_m2,
    )
    return drag.plus(magnus)
