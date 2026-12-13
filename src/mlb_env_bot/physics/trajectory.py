"""Ballistic integration of a batted ball under an explicit force model.

The integrator is exact numerics. The *forces* come in as a caller-supplied
callable, so this module never needs to know which drag curve is in use. That
keeps the coefficient question (see drag.py) at the caller's boundary where it
can be recorded in a training manifest.

Pure. SI throughout.
"""

from typing import NamedTuple, Protocol

from mlb_env_bot.physics.drag import Vector3


class ForceModel(Protocol):
    """Total aerodynamic force on the ball at a point in its flight.

    Implementations close over air density, wind, spin and the chosen drag and
    lift coefficients. Gravity is NOT included here -- the integrator adds it,
    so a force model that also applies gravity would double-count it.
    """

    def __call__(self, position_m: Vector3, velocity_m_s: Vector3) -> Vector3:
        """Return the aerodynamic force in newtons."""
        ...


class TrajectoryPoint(NamedTuple):
    """One sample of a flight path."""

    time_s: float
    position_m: Vector3
    velocity_m_s: Vector3


class FlightResult(NamedTuple):
    """Outcome of integrating a batted ball to a terminal condition.

    Attributes:
        points: Sampled path, first to last.
        landed: True if the flight reached ``terminal_height_m`` within the
            step budget. False means the integration ran out of steps, and the
            result must be treated as censored rather than as a short fly ball.
        carry_distance_m: Horizontal distance from origin to the final point.
        apex_height_m: Greatest height reached.
        hang_time_s: Time of the final point.
    """

    points: tuple[TrajectoryPoint, ...]
    landed: bool
    carry_distance_m: float
    apex_height_m: float
    hang_time_s: float


def _derivative(
    position_m: Vector3,
    velocity_m_s: Vector3,
    force_model: ForceModel,
    gravity_m_s2: float,
    mass_kg: float,
) -> tuple[Vector3, Vector3]:
    """State derivative: (d/dt position, d/dt velocity)."""
    force = force_model(position_m, velocity_m_s)
    accel = Vector3(
        force.x / mass_kg,
        force.y / mass_kg,
        force.z / mass_kg - gravity_m_s2,
    )
    return velocity_m_s, accel


def integrate_flight(
    initial_position_m: Vector3,
    initial_velocity_m_s: Vector3,
    force_model: ForceModel,
    gravity_m_s2: float,
    mass_kg: float,
    timestep_s: float,
    terminal_height_m: float,
    max_steps: int,
) -> FlightResult:
    """Integrate a batted ball with classical Runge-Kutta 4.

    RK4 rather than Euler because Euler at a 1 ms step accumulates several
    feet of error over a six-second fly ball, which is the same order as the
    environmental effects this project is trying to resolve. Measuring a
    two-foot carry difference with a four-foot integrator is not measurement.

    Args:
        initial_position_m: Contact point in the park frame. Typically about
            0.9 m above the plate, but the caller supplies it.
        initial_velocity_m_s: Velocity at contact, park frame.
        force_model: Aerodynamic force callable. Must not include gravity.
        gravity_m_s2: Local gravity, positive magnitude.
        mass_kg: Ball mass.
        timestep_s: Fixed step. Must be positive.
        terminal_height_m: Stop when the ball descends through this height.
            For a fence interaction this is the fence height at the ball's
            bearing, not ground level.
        max_steps: Step budget. Exceeding it returns ``landed=False``.

    Returns:
        The flight result. The final point is linearly interpolated onto the
        terminal height so carry distance is not quantised by the timestep.

    Raises:
        ValueError: If the timestep, mass, or step budget is not positive.
    """
    if timestep_s <= 0.0:
        msg = f"timestep_s must be positive, got {timestep_s}"
        raise ValueError(msg)
    if mass_kg <= 0.0:
        msg = f"mass_kg must be positive, got {mass_kg}"
        raise ValueError(msg)
    if max_steps <= 0:
        msg = f"max_steps must be positive, got {max_steps}"
        raise ValueError(msg)

    points: list[TrajectoryPoint] = [TrajectoryPoint(0.0, initial_position_m, initial_velocity_m_s)]
    position = initial_position_m
    velocity = initial_velocity_m_s
    apex = initial_position_m.z
    landed = False

    for step in range(max_steps):
        t = step * timestep_s
        h = timestep_s

        k1_p, k1_v = _derivative(position, velocity, force_model, gravity_m_s2, mass_kg)
        k2_p, k2_v = _derivative(
            position.plus(k1_p.scaled(h / 2.0)),
            velocity.plus(k1_v.scaled(h / 2.0)),
            force_model,
            gravity_m_s2,
            mass_kg,
        )
        k3_p, k3_v = _derivative(
            position.plus(k2_p.scaled(h / 2.0)),
            velocity.plus(k2_v.scaled(h / 2.0)),
            force_model,
            gravity_m_s2,
            mass_kg,
        )
        k4_p, k4_v = _derivative(
            position.plus(k3_p.scaled(h)),
            velocity.plus(k3_v.scaled(h)),
            force_model,
            gravity_m_s2,
            mass_kg,
        )

        next_position = position.plus(
            k1_p.plus(k2_p.scaled(2.0)).plus(k3_p.scaled(2.0)).plus(k4_p).scaled(h / 6.0)
        )
        next_velocity = velocity.plus(
            k1_v.plus(k2_v.scaled(2.0)).plus(k3_v.scaled(2.0)).plus(k4_v).scaled(h / 6.0)
        )

        apex = max(apex, next_position.z)

        if next_position.z <= terminal_height_m < position.z:
            span = position.z - next_position.z
            frac = (position.z - terminal_height_m) / span if span > 0.0 else 0.0
            crossing_position = position.plus(next_position.minus(position).scaled(frac))
            crossing_velocity = velocity.plus(next_velocity.minus(velocity).scaled(frac))
            points.append(TrajectoryPoint(t + frac * h, crossing_position, crossing_velocity))
            landed = True
            break

        position = next_position
        velocity = next_velocity
        points.append(TrajectoryPoint(t + h, position, velocity))

    final = points[-1]
    carry = (final.position_m.x**2 + final.position_m.y**2) ** 0.5

    return FlightResult(
        points=tuple(points),
        landed=landed,
        carry_distance_m=carry,
        apex_height_m=apex,
        hang_time_s=final.time_s,
    )
