"""Measured aerodynamic coefficients and the carry index (Phase 6).

The coefficients were extracted from 658,252 pitches of the 2026 season by the
Hall and Nathan (2009) method, using this project's own per-game air density.
They were required arguments with no default until now because the project had
not sourced them; these tests pin what the measurement says and, more
importantly, what it does not.
"""

import math

import pytest

from mlb_env_bot.physics.aero import (
    CD_DOMAIN_MPH,
    CD_LOW_SPEED_RISE,
    CL_SATURATION,
    FIT_PITCHES,
    drag_coefficient,
    lift_coefficient,
    spin_factor_transverse,
)
from mlb_env_bot.physics.carry import (
    LEAGUE_MEAN_AIR_DENSITY_KG_M3,
    REFERENCE_EXIT_VELOCITY_MPH,
    REFERENCE_LAUNCH_ANGLE_DEG,
    carry_index,
    fly_reference_ball,
)


def test_drag_is_in_the_published_range() -> None:
    """A baseball's drag coefficient sits near 0.33 to 0.36 over pitch speeds."""
    for speed in (70.0, 80.0, 90.0, 98.0):
        assert 0.32 < drag_coefficient(speed).coefficient < 0.37


def test_drag_has_a_shallow_minimum() -> None:
    """The drag-crisis signature: a dip, not a monotone curve.

    Measured minimum is near 87 mph. A monotone fit would have missed it, and
    the dip is the reason the fit is quadratic rather than linear.
    """
    low = drag_coefficient(70.0).coefficient
    middle = drag_coefficient(87.0).coefficient
    high = drag_coefficient(98.0).coefficient
    assert middle < low
    assert middle < high


def test_lift_saturates_rather_than_growing_without_bound() -> None:
    """Cl = a*S/(b+S). More spin buys progressively less Magnus force."""
    assert lift_coefficient(0.0) == 0.0
    ceiling, _ = CL_SATURATION
    assert lift_coefficient(1000.0) < ceiling
    assert lift_coefficient(1000.0) > ceiling * 0.99

    first = lift_coefficient(0.1) - lift_coefficient(0.0)
    second = lift_coefficient(0.4) - lift_coefficient(0.3)
    assert first > second > 0


def test_the_fit_used_a_real_sample() -> None:
    """Guards against the constants being quietly replaced by round numbers."""
    assert FIT_PITCHES > 500_000


def test_outside_the_measured_window_is_reported() -> None:
    """A caller must be able to see how much of a flight ran on an extension."""
    low, high = CD_DOMAIN_MPH
    assert not drag_coefficient((low + high) / 2).extrapolated
    assert drag_coefficient(low - 1).extrapolated
    assert drag_coefficient(high + 1).extrapolated


def test_drag_rises_below_the_measured_window() -> None:
    """Holding it flat is known to be wrong.

    Beneath the drag crisis a sphere's coefficient climbs toward its
    subcritical value of about 0.5. The rise is anchored on that physical
    value, not fitted to make distances come out right.
    """
    low, _ = CD_DOMAIN_MPH
    boundary = drag_coefficient(low).coefficient
    assert drag_coefficient(50.0).coefficient > boundary
    assert drag_coefficient(30.0).coefficient > drag_coefficient(50.0).coefficient
    assert 0.45 < drag_coefficient(40.0).coefficient < 0.60
    assert CD_LOW_SPEED_RISE > 0


def test_drag_is_held_above_the_measured_window() -> None:
    """A quadratic fitted over 30 mph says nothing trustworthy at 120."""
    _, high = CD_DOMAIN_MPH
    assert drag_coefficient(120.0).coefficient == drag_coefficient(high).coefficient


def test_negative_inputs_are_rejected() -> None:
    """Neither a speed nor a spin factor can be negative."""
    with pytest.raises(ValueError, match="non-negative"):
        drag_coefficient(-1.0)
    with pytest.raises(ValueError, match="non-negative"):
        lift_coefficient(-0.1)


def test_spin_factor_takes_only_the_transverse_component() -> None:
    """Gyro spin produces no Magnus force at all.

    Measured lift per unit spin factor runs 0.91 to 1.01 for four-seamers and
    sinkers, against 0.28 for a slider, because a slider's spin is largely
    gyroscopic. Passing a total spin factor for one overstates the Magnus force
    by up to a factor of three.
    """
    full = spin_factor_transverse(200.0, 40.0, 0.037, transverse_fraction=1.0)
    half = spin_factor_transverse(200.0, 40.0, 0.037, transverse_fraction=0.5)
    assert half == pytest.approx(full / 2)
    assert lift_coefficient(half) < lift_coefficient(full)


def test_transverse_fraction_is_bounded() -> None:
    """A fraction above one would be more spin than the ball has."""
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        spin_factor_transverse(200.0, 40.0, 0.037, transverse_fraction=1.5)


def test_thin_air_carries_further() -> None:
    """The effect the project exists to measure."""
    thin = fly_reference_ball(0.98)
    dense = fly_reference_ball(1.27)
    assert thin.distance_ft > dense.distance_ft
    assert (thin.distance_ft - dense.distance_ft) / dense.distance_ft > 0.08


def test_a_tailwind_carries_further_than_a_headwind() -> None:
    """Sign fixed by physics."""
    out = fly_reference_ball(LEAGUE_MEAN_AIR_DENSITY_KG_M3, 10.0)
    calm = fly_reference_ball(LEAGUE_MEAN_AIR_DENSITY_KG_M3, 0.0)
    into = fly_reference_ball(LEAGUE_MEAN_AIR_DENSITY_KG_M3, -10.0)
    assert into.distance_ft < calm.distance_ft < out.distance_ft


def test_a_crosswind_barely_changes_distance() -> None:
    """It moves the ball sideways, not further."""
    calm = fly_reference_ball(LEAGUE_MEAN_AIR_DENSITY_KG_M3, 0.0, 0.0)
    cross = fly_reference_ball(LEAGUE_MEAN_AIR_DENSITY_KG_M3, 0.0, 12.0)
    assert abs(cross.distance_ft - calm.distance_ft) < 8.0


def test_most_of_the_flight_is_outside_the_measured_window() -> None:
    """The honest limitation, pinned so it cannot be forgotten.

    This is why absolute distance from this engine is not trustworthy and why
    Phase 6 ships an index instead.
    """
    flight = fly_reference_ball(LEAGUE_MEAN_AIR_DENSITY_KG_M3)
    assert flight.drag_extrapolated_fraction > 0.5


def test_the_reference_ball_is_the_one_the_data_chose() -> None:
    """Medians of every 2026 batted ball carrying past 360 feet."""
    assert pytest.approx(102.4) == REFERENCE_EXIT_VELOCITY_MPH
    assert pytest.approx(28.0) == REFERENCE_LAUNCH_ANGLE_DEG


def test_unphysical_conditions_are_rejected() -> None:
    """Zero air density and a vertical launch are not flights."""
    with pytest.raises(ValueError, match="air_density"):
        fly_reference_ball(0.0)
    with pytest.raises(ValueError, match="launch_angle"):
        fly_reference_ball(1.2, launch_angle_deg=95.0)


def test_index_is_one_hundred_at_the_park_baseline() -> None:
    """By construction."""
    assert carry_index(400.0, 400.0) == pytest.approx(100.0)
    assert carry_index(420.0, 400.0) == pytest.approx(105.0)
    assert carry_index(380.0, 400.0) == pytest.approx(95.0)


def test_index_rejects_a_zero_baseline() -> None:
    """Dividing by a park that never flew a ball is not a neutral answer."""
    with pytest.raises(ValueError, match="must be positive"):
        carry_index(400.0, 0.0)


def test_the_index_survives_the_drag_uncertainty() -> None:
    """The reason Phase 6 ships an index and not a distance.

    Sweeping the unmeasured low-speed drag across its plausible range moves
    absolute distance by about twenty feet and the index by about one point,
    because a ratio cancels what is common to numerator and denominator.

    Phase 19 fitted that parameter, so the uncertainty is much smaller than it
    was -- but the robustness property is why the feature store still carries
    an index, and it is worth keeping pinned. The sweep now goes through the
    explicit DragExtension rather than by patching a module constant, which
    stopped working once the default was captured at import.
    """
    from mlb_env_bot.physics.aero import DragExtension

    distances: list[float] = []
    indices: list[float] = []
    for rise in (0.0, 0.5, 1.0, 1.5):
        extension = DragExtension(low_speed_rise=rise)
        baseline = fly_reference_ball(
            LEAGUE_MEAN_AIR_DENSITY_KG_M3, drag_extension=extension
        ).distance_ft
        thin = fly_reference_ball(0.98, drag_extension=extension).distance_ft
        distances.append(baseline)
        indices.append(carry_index(thin, baseline))

    assert max(distances) - min(distances) > 10.0
    assert max(indices) - min(indices) < 3.0


def test_backspin_sign_is_lift_not_downforce() -> None:
    """Inverting the spin vector would turn lift into downforce.

    A ball with backspin must out-carry one with none.
    """
    spinning = fly_reference_ball(LEAGUE_MEAN_AIR_DENSITY_KG_M3, backspin_rpm=2100.0)
    dead = fly_reference_ball(LEAGUE_MEAN_AIR_DENSITY_KG_M3, backspin_rpm=0.0)
    assert spinning.distance_ft > dead.distance_ft
    assert spinning.apex_ft > dead.apex_ft
    assert not math.isnan(spinning.distance_ft)
