"""Physics correctness: known values, signs, and the properties that matter."""

from datetime import UTC, datetime
from math import cos, isclose, radians

import pytest

from mlb_env_bot.physics import atmosphere, constants, drag, solar, trajectory, units, wind
from mlb_env_bot.physics.carry import fly_reference_ball


@pytest.mark.parametrize(
    ("temp_f", "expected_k"),
    [(32.0, 273.15), (212.0, 373.15), (-40.0, 233.15), (68.0, 293.15)],
)
def test_fahrenheit_to_kelvin(temp_f: float, expected_k: float) -> None:
    """Known fixed points."""
    assert isclose(units.fahrenheit_to_kelvin(temp_f), expected_k, abs_tol=1e-9)


def test_temperature_round_trip() -> None:
    """Conversions invert cleanly."""
    for f in (-20.0, 0.0, 55.5, 98.6, 110.0):
        assert isclose(units.kelvin_to_fahrenheit(units.fahrenheit_to_kelvin(f)), f, abs_tol=1e-9)


def test_length_and_speed_round_trip() -> None:
    """Length and speed conversions invert cleanly."""
    assert isclose(units.meters_to_feet(units.feet_to_meters(400.0)), 400.0, rel_tol=1e-12)
    assert isclose(units.m_s_to_mph(units.mph_to_m_s(95.0)), 95.0, rel_tol=1e-12)


def test_mph_to_m_s_known_value() -> None:
    """100 mph is 44.704 m/s exactly under the 1959 international agreement."""
    assert isclose(units.mph_to_m_s(100.0), 44.704, abs_tol=1e-9)


@pytest.mark.parametrize(
    ("from_deg", "to_deg", "expected"),
    [
        (0.0, 90.0, 90.0),
        (0.0, 270.0, -90.0),
        (350.0, 10.0, 20.0),
        (10.0, 350.0, -20.0),
        (0.0, 180.0, 180.0),
    ],
)
def test_signed_bearing_delta(from_deg: float, to_deg: float, expected: float) -> None:
    """Bearing differences wrap correctly and keep their sign."""
    assert isclose(units.signed_bearing_delta_deg(from_deg, to_deg), expected, abs_tol=1e-9)


def test_saturation_vapor_pressure_at_20c() -> None:
    """Buck 1981 gives about 2339 Pa at 20 degC."""
    e_s = atmosphere.saturation_vapor_pressure_pa(units.celsius_to_kelvin(20.0))
    assert 2330.0 < e_s < 2350.0


def test_saturation_vapor_pressure_increases_with_temperature() -> None:
    """Monotonic in temperature."""
    temps = [units.celsius_to_kelvin(c) for c in (-10.0, 0.0, 10.0, 20.0, 30.0, 40.0)]
    values = [atmosphere.saturation_vapor_pressure_pa(t) for t in temps]
    assert values == sorted(values)


def test_dry_air_density_at_standard_conditions() -> None:
    """ISA sea level dry air is about 1.225 kg/m^3."""
    rho = atmosphere.air_density_kg_m3(
        constants.STANDARD_SEA_LEVEL_TEMPERATURE_K,
        constants.STANDARD_SEA_LEVEL_PRESSURE_PA,
        0.0,
    )
    assert isclose(rho, 1.225, abs_tol=0.002)


def test_humid_air_is_less_dense_than_dry_air() -> None:
    """The counter-intuitive one, and the one most likely to be coded backwards.

    Water vapour has a lower molar mass than the nitrogen and oxygen it
    displaces, so humid air is lighter at the same temperature and pressure.
    """
    t = units.fahrenheit_to_kelvin(85.0)
    p = constants.STANDARD_SEA_LEVEL_PRESSURE_PA
    dry = atmosphere.air_density_kg_m3(t, p, 0.0)
    humid = atmosphere.air_density_kg_m3(t, p, 0.95)
    assert humid < dry


def test_warm_air_is_less_dense_than_cold_air() -> None:
    """Density falls with temperature at fixed pressure."""
    p = constants.STANDARD_SEA_LEVEL_PRESSURE_PA
    cold = atmosphere.air_density_kg_m3(units.fahrenheit_to_kelvin(45.0), p, 0.5)
    hot = atmosphere.air_density_kg_m3(units.fahrenheit_to_kelvin(95.0), p, 0.5)
    assert hot < cold


def test_pressure_falls_with_elevation() -> None:
    """Barometric formula is monotonic decreasing."""
    p0 = constants.STANDARD_SEA_LEVEL_PRESSURE_PA
    t0 = constants.STANDARD_SEA_LEVEL_TEMPERATURE_K
    sea = atmosphere.pressure_at_elevation_pa(0.0, p0, t0)
    mile_high = atmosphere.pressure_at_elevation_pa(1580.0, p0, t0)
    assert isclose(sea, p0, rel_tol=1e-12)
    assert mile_high < sea
    assert 0.80 < mile_high / sea < 0.86


def test_relative_humidity_as_percentage_is_rejected() -> None:
    """Passing 85 instead of 0.85 raises instead of silently 100x-ing vapour."""
    with pytest.raises(ValueError, match=r"fraction in \[0, 1\]"):
        atmosphere.vapor_pressure_pa(293.15, 85.0)


def test_unphysical_inputs_raise() -> None:
    """Zero or negative temperature and pressure are refused."""
    with pytest.raises(ValueError, match="temp_k must be positive"):
        atmosphere.air_density_kg_m3(0.0, 101325.0, 0.5)
    with pytest.raises(ValueError, match="pressure_pa must be positive"):
        atmosphere.air_density_kg_m3(293.15, 0.0, 0.5)


def test_wind_from_behind_home_plate_blows_out() -> None:
    """A wind FROM the south at a park facing north blows out to centre.

    Meteorological convention is the direction wind comes from. Inverting it
    flips the sign of the most important environmental feature in the project.
    """
    w = wind.resolve_wind(
        wind_speed_m_s=10.0, wind_from_bearing_deg=180.0, park_center_field_bearing_deg=0.0
    )
    assert w.out_to_center_m_s > 9.9
    assert abs(w.cross_l_to_r_m_s) < 1e-9


def test_wind_from_center_field_blows_in() -> None:
    """A wind FROM the same bearing as centre field blows in."""
    w = wind.resolve_wind(10.0, 0.0, 0.0)
    assert w.out_to_center_m_s < -9.9


def test_crosswind_is_perpendicular() -> None:
    """A wind at right angles to the park axis is pure crosswind."""
    w = wind.resolve_wind(10.0, 90.0, 0.0)
    assert abs(w.out_to_center_m_s) < 1e-9
    assert abs(w.cross_l_to_r_m_s) > 9.9


def test_wind_components_preserve_magnitude() -> None:
    """Components recombine to the original speed at any angle."""
    for bearing in (0.0, 37.0, 123.0, 250.0, 359.0):
        w = wind.resolve_wind(12.5, bearing, 45.0)
        magnitude = (w.out_to_center_m_s**2 + w.cross_l_to_r_m_s**2) ** 0.5
        assert isclose(magnitude, 12.5, rel_tol=1e-12)


def test_log_profile_increases_with_height() -> None:
    """Wind is faster higher up."""
    at_10 = wind.log_wind_profile_m_s(5.0, 10.0, 10.0, 0.5)
    at_30 = wind.log_wind_profile_m_s(5.0, 10.0, 30.0, 0.5)
    assert isclose(at_10, 5.0, rel_tol=1e-12)
    assert at_30 > at_10


def test_log_profile_requires_explicit_roughness() -> None:
    """Roughness has no default; it is not a datum this project has sourced."""
    import inspect

    sig = inspect.signature(wind.log_wind_profile_m_s)
    assert sig.parameters["roughness_length_m"].default is inspect.Parameter.empty


def test_closed_roof_zeroes_wind() -> None:
    """A closed roof means no ambient field wind."""
    assert wind.roof_attenuation(15.0, roof_is_closed=True) == 0.0
    assert wind.roof_attenuation(15.0, roof_is_closed=False) == 15.0


def test_drag_opposes_motion() -> None:
    """Drag points opposite the relative velocity."""
    v = drag.Vector3(40.0, 0.0, 10.0)
    f = drag.drag_force_n(v, 1.2, 0.35)
    assert f.x < 0.0
    assert f.z < 0.0


def test_drag_scales_with_density() -> None:
    """Halving density halves drag."""
    v = drag.Vector3(40.0, 0.0, 10.0)
    dense = drag.drag_force_n(v, 1.2, 0.35)
    thin = drag.drag_force_n(v, 0.6, 0.35)
    assert isclose(thin.x, dense.x / 2.0, rel_tol=1e-12)


def test_drag_is_quadratic_in_speed() -> None:
    """Doubling speed quadruples drag magnitude."""
    slow = drag.drag_force_n(drag.Vector3(20.0, 0.0, 0.0), 1.2, 0.35)
    fast = drag.drag_force_n(drag.Vector3(40.0, 0.0, 0.0), 1.2, 0.35)
    assert isclose(abs(fast.x), 4.0 * abs(slow.x), rel_tol=1e-12)


def test_drag_coefficient_has_no_default() -> None:
    """Cd is a required argument -- the project has not sourced a curve."""
    import inspect

    sig = inspect.signature(drag.drag_force_n)
    assert sig.parameters["drag_coefficient"].default is inspect.Parameter.empty


def test_backspin_lifts_a_ball_moving_out() -> None:
    """Backspin on a ball travelling toward centre field produces upward lift.

    Axes: x toward centre field, y left-field line to right-field line, z up.
    The frame is right-handed, so backspin on a ball moving along +x is a spin
    vector along **negative** y: the top of the ball moves backward, and by
    the right-hand rule that is -y. Getting this backwards turns lift into
    downforce and would make every carry estimate short.
    """
    velocity = drag.Vector3(40.0, 0.0, 15.0)
    backspin = drag.Vector3(0.0, -200.0, 0.0)
    f = drag.magnus_force_n(velocity, backspin, 1.2, 0.20)
    assert f.z > 0.0

    topspin = drag.Vector3(0.0, 200.0, 0.0)
    assert drag.magnus_force_n(velocity, topspin, 1.2, 0.20).z < 0.0


def test_gyroball_produces_no_magnus_force() -> None:
    """Spin parallel to velocity gives zero lift."""
    v = drag.Vector3(40.0, 0.0, 0.0)
    spin = drag.Vector3(200.0, 0.0, 0.0)
    f = drag.magnus_force_n(v, spin, 1.2, 0.20)
    assert f.magnitude() == 0.0


def test_ball_dimensions_match_the_rulebook() -> None:
    """Rule 3.01 mass and circumference bounds."""
    assert constants.BALL_MASS_MIN_KG < constants.BALL_MASS_KG < constants.BALL_MASS_MAX_KG
    radius = drag.ball_radius_m()
    assert 0.036 < radius < 0.038
    assert 0.0040 < drag.ball_cross_section_m2() < 0.0046


def _vacuum_force(position: drag.Vector3, velocity: drag.Vector3) -> drag.Vector3:
    """No aerodynamic force at all."""
    _ = position, velocity
    return drag.Vector3(0.0, 0.0, 0.0)


def test_vacuum_trajectory_matches_the_closed_form() -> None:
    """With no air, RK4 must reproduce the analytic parabola.

    This is the integrator's own correctness check, independent of any
    empirical coefficient.
    """
    v0 = 45.0
    angle_rad = 0.6981317
    from math import cos, sin

    result = trajectory.integrate_flight(
        initial_position_m=drag.Vector3(0.0, 0.0, 1.0),
        initial_velocity_m_s=drag.Vector3(v0 * cos(angle_rad), 0.0, v0 * sin(angle_rad)),
        force_model=_vacuum_force,
        gravity_m_s2=constants.STANDARD_GRAVITY_M_S2,
        mass_kg=constants.BALL_MASS_KG,
        timestep_s=0.001,
        terminal_height_m=0.0,
        max_steps=20000,
    )

    assert result.landed
    vz = v0 * sin(angle_rad)
    g = constants.STANDARD_GRAVITY_M_S2
    expected_t = (vz + (vz * vz + 2.0 * g * 1.0) ** 0.5) / g
    expected_range = v0 * cos(angle_rad) * expected_t

    assert isclose(result.hang_time_s, expected_t, rel_tol=1e-4)
    assert isclose(result.carry_distance_m, expected_range, rel_tol=1e-4)


def test_drag_shortens_the_flight() -> None:
    """Adding drag must reduce carry versus vacuum."""
    from math import cos, sin

    angle = 0.5235988
    v0 = 45.0
    start_v = drag.Vector3(v0 * cos(angle), 0.0, v0 * sin(angle))

    def with_drag(position: drag.Vector3, velocity: drag.Vector3) -> drag.Vector3:
        _ = position
        return drag.drag_force_n(velocity, 1.2, 0.35)

    common = {
        "initial_position_m": drag.Vector3(0.0, 0.0, 1.0),
        "initial_velocity_m_s": start_v,
        "gravity_m_s2": constants.STANDARD_GRAVITY_M_S2,
        "mass_kg": constants.BALL_MASS_KG,
        "timestep_s": 0.001,
        "terminal_height_m": 0.0,
        "max_steps": 20000,
    }
    vacuum = trajectory.integrate_flight(force_model=_vacuum_force, **common)
    dragged = trajectory.integrate_flight(force_model=with_drag, **common)

    assert dragged.landed
    assert dragged.carry_distance_m < vacuum.carry_distance_m


def test_thinner_air_carries_further() -> None:
    """Lower density gives more carry, with both drag and lift present.

    Both forces scale with density, so this is a genuine net-effect test
    rather than a restatement of the drag equation.
    """
    from math import cos, sin

    angle = 0.5061455
    v0 = 47.0
    spin = drag.Vector3(0.0, 190.0, 0.0)

    def model_for(density: float) -> trajectory.ForceModel:
        def model(position: drag.Vector3, velocity: drag.Vector3) -> drag.Vector3:
            _ = position
            d = drag.drag_force_n(velocity, density, 0.33)
            m = drag.magnus_force_n(velocity, spin, density, 0.20)
            return d.plus(m)

        return model

    common = {
        "initial_position_m": drag.Vector3(0.0, 0.0, 1.0),
        "initial_velocity_m_s": drag.Vector3(v0 * cos(angle), 0.0, v0 * sin(angle)),
        "gravity_m_s2": constants.STANDARD_GRAVITY_M_S2,
        "mass_kg": constants.BALL_MASS_KG,
        "timestep_s": 0.001,
        "terminal_height_m": 0.0,
        "max_steps": 20000,
    }
    dense = trajectory.integrate_flight(force_model=model_for(1.225), **common)
    thin = trajectory.integrate_flight(force_model=model_for(1.000), **common)

    assert dense.landed
    assert thin.landed
    assert thin.carry_distance_m > dense.carry_distance_m


def test_step_budget_exhaustion_is_reported_not_hidden() -> None:
    """Running out of steps returns landed=False rather than a short flight."""
    result = trajectory.integrate_flight(
        initial_position_m=drag.Vector3(0.0, 0.0, 1.0),
        initial_velocity_m_s=drag.Vector3(30.0, 0.0, 30.0),
        force_model=_vacuum_force,
        gravity_m_s2=constants.STANDARD_GRAVITY_M_S2,
        mass_kg=constants.BALL_MASS_KG,
        timestep_s=0.001,
        terminal_height_m=0.0,
        max_steps=10,
    )
    assert not result.landed


def test_sun_is_up_at_local_noon_in_summer() -> None:
    """Solar altitude is high at solar noon in July in the northern US."""
    pos = solar.solar_position(datetime(2026, 7, 4, 19, 0, tzinfo=UTC), 39.7561, -104.9942)
    assert pos.altitude_deg > 65.0
    assert solar.is_daylight(pos.altitude_deg)


def test_sun_is_down_at_local_midnight() -> None:
    """Solar altitude is negative in the middle of the local night."""
    pos = solar.solar_position(datetime(2026, 7, 5, 7, 0, tzinfo=UTC), 39.7561, -104.9942)
    assert pos.altitude_deg < 0.0
    assert not solar.is_daylight(pos.altitude_deg)


def test_declination_near_solstice() -> None:
    """Solar declination is near +23.4 degrees at the June solstice."""
    pos = solar.solar_position(datetime(2026, 6, 21, 12, 0, tzinfo=UTC), 0.0, 0.0)
    assert 23.0 < pos.declination_deg < 23.5


def test_declination_near_equinox() -> None:
    """Solar declination is near zero at the equinoxes."""
    pos = solar.solar_position(datetime(2026, 3, 20, 12, 0, tzinfo=UTC), 0.0, 0.0)
    assert abs(pos.declination_deg) < 1.0


def test_naive_datetime_is_rejected() -> None:
    """A naive timestamp would put the sun up to eight hours off."""
    with pytest.raises(ValueError, match="timezone-aware"):
        solar.solar_position(datetime(2026, 7, 4, 19, 0), 39.7561, -104.9942)  # noqa: DTZ001


def test_julian_day_known_value() -> None:
    """J2000.0 is JD 2451545.0."""
    jd = solar.julian_day(datetime(2000, 1, 1, 12, 0, tzinfo=UTC))
    assert isclose(jd, 2451545.0, abs_tol=1e-6)


def test_sun_relative_to_park_is_signed() -> None:
    """Sun bearing relative to the park axis wraps into (-180, 180]."""
    assert isclose(solar.sun_relative_to_park_deg(10.0, 350.0), 20.0, abs_tol=1e-9)
    assert isclose(solar.sun_relative_to_park_deg(350.0, 10.0), -20.0, abs_tol=1e-9)


def test_calm_air_carry_is_rotationally_symmetric() -> None:
    """Still air has no preferred direction, so spray angle cannot matter.

    This is the check that caught the Magnus vector being wrong off-axis. The
    spin vector must ROTATE with the azimuth so that omega x v stays vertical;
    an earlier form held it fixed, which produced no lift at 45 degrees and
    downforce at 90, and calm-air carry fell from 410 ft toward centre to 289
    ft down the line. Every existing result was unaffected only because the
    pipeline never asked for a non-zero spray angle.
    """
    reference = fly_reference_ball(1.15, 0.0, 0.0, spray_angle_deg=0.0).distance_ft

    for spray in (-90.0, -45.0, -20.0, 10.0, 30.0, 45.0, 90.0):
        flown = fly_reference_ball(1.15, 0.0, 0.0, spray_angle_deg=spray).distance_ft
        assert flown == pytest.approx(reference, abs=1e-6), f"asymmetry at {spray} deg"


def test_a_crosswind_helps_one_side_and_hurts_the_other() -> None:
    """A left-to-right wind must push balls to right field further.

    The whole point of directional carry: a single index applied to every
    batted ball in a game says a crosswind does nothing, when in fact it is
    worth tens of feet in opposite directions.
    """
    to_left = fly_reference_ball(1.15, 0.0, 10.0, spray_angle_deg=-30.0).distance_ft
    to_right = fly_reference_ball(1.15, 0.0, 10.0, spray_angle_deg=30.0).distance_ft
    calm = fly_reference_ball(1.15, 0.0, 0.0, spray_angle_deg=0.0).distance_ft

    assert to_right > calm > to_left
    assert to_right - to_left > 20.0


def test_a_crosswind_is_antisymmetric_about_centre() -> None:
    """Mirroring the spray angle and the crosswind must give the same flight.

    A physical symmetry the engine has to respect, and a check that the
    crosswind sign is not entangled with the azimuth sign.
    """
    right = fly_reference_ball(1.15, 0.0, 8.0, spray_angle_deg=25.0).distance_ft
    left = fly_reference_ball(1.15, 0.0, -8.0, spray_angle_deg=-25.0).distance_ft

    assert right == pytest.approx(left, abs=1e-6)


def test_an_out_wind_does_less_down_the_lines() -> None:
    """A wind out to centre reaches a ball down the line only in part.

    The component along the ball's own path goes as the cosine of the spray
    angle, so the gain should fall off roughly that way -- which is what the
    single-direction index misses by giving every ball in a game the same
    number. Asserting the cosine rather than a threshold makes this a test of
    the physics instead of a test of one measurement.
    """

    def gain(spray: float) -> float:
        windy = fly_reference_ball(1.15, 10.0, 0.0, spray_angle_deg=spray).distance_ft
        calm = fly_reference_ball(1.15, 0.0, 0.0, spray_angle_deg=spray).distance_ft
        return windy - calm

    assert gain(0.0) > gain(20.0) > gain(40.0)
    assert gain(40.0) / gain(0.0) == pytest.approx(cos(radians(40.0)), abs=0.2)
    assert gain(40.0) / gain(0.0) > cos(radians(40.0))


def test_carry_depends_only_on_wind_in_the_ball_frame() -> None:
    """Flying a ball at an angle equals flying it straight into rotated wind.

    A rotational-consistency property the engine did NOT have before the
    Magnus vector was fixed, and the reason the per-ball computation can cache
    on the resolved wind instead of on the spray angle as a separate
    dimension.
    """
    for out, cross, spray in ((10.0, 0.0, 30.0), (0.0, 10.0, 45.0), (8.0, -5.0, -25.0)):
        resolved = wind.resolve_to_ball_frame(out, cross, spray)
        direct = fly_reference_ball(1.15, out, cross, spray_angle_deg=spray).distance_ft
        rotated = fly_reference_ball(
            1.15, resolved.along_m_s, resolved.across_m_s, spray_angle_deg=0.0
        ).distance_ft

        assert direct == pytest.approx(rotated, abs=1e-6)


def test_resolving_to_the_ball_frame_preserves_magnitude() -> None:
    """A rotation cannot change the wind's speed."""
    resolved = wind.resolve_to_ball_frame(6.0, 8.0, 37.0)

    assert (resolved.along_m_s**2 + resolved.across_m_s**2) == pytest.approx(100.0)


def test_a_ball_to_centre_sees_the_park_wind_unchanged() -> None:
    """Spray zero is the identity, which is why nothing before this changed."""
    resolved = wind.resolve_to_ball_frame(7.0, -3.0, 0.0)

    assert resolved.along_m_s == pytest.approx(7.0)
    assert resolved.across_m_s == pytest.approx(-3.0)


def test_standard_carry_is_memoised() -> None:
    """The index denominator must not re-fly a trajectory per row.

    It is a deterministic function of one float and the league has about
    thirty distinct elevations, but callers ask per game and per batted ball.
    Uncached it was 78% of the runtime of the directional-carry build. The
    cache changes no answer; this pins that it exists.
    """
    from mlb_env_bot.physics.carry import standard_carry_ft

    standard_carry_ft.cache_clear()
    first = standard_carry_ft(182.0)
    again = standard_carry_ft(182.0)

    assert first == again
    info = standard_carry_ft.cache_info()
    assert info.hits >= 1
    assert info.misses == 1
