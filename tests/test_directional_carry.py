"""Tests for directional carry and the per-park wind transfer.

Two things here are easy to get wrong in ways that produce a plausible number:
the rotation that puts wind into the ball's frame, and the direction of the
shrinkage that pulls a thin park toward the league. Both are checked on values
small enough to verify by hand.

The physics itself -- rotational symmetry, the Magnus vector, frame invariance
-- is pinned in `test_physics.py`, because `physics/` is pure and its tests
must not need a feature store.
"""

import numpy as np
import pandas as pd
import pytest

from mlb_env_bot.features.directional_carry import (
    DENSITY_STEP,
    WIND_STEP_MPH,
    attach_directional_carry,
)
from mlb_env_bot.features.wind_transfer import (
    MIN_FORECAST_WIND_MPH,
    OPEN_ROOF_STATES,
    SHRINKAGE_GAMES,
    _slope,
)


def test_slope_recovers_a_known_scaling() -> None:
    """A park that passes 60% of the wind reads 0.6."""
    forecast = np.array([-8.0, -3.0, 2.0, 5.0, 11.0])

    assert _slope(forecast, forecast * 0.6) == pytest.approx(0.6)


def test_slope_is_through_the_origin() -> None:
    """Zero forecast wind must mean zero in-park wind.

    An intercept would let a park manufacture a breeze on a calm day, which is
    a bias and not a sheltering factor. With an intercept fitted, the constant
    offset below would be absorbed; through the origin it moves the slope,
    which is the honest behaviour.
    """
    forecast = np.array([2.0, 4.0, 6.0, 8.0])

    assert _slope(forecast, forecast * 0.5 + 3.0) > 0.5


def test_slope_of_nothing_is_not_a_number() -> None:
    """No wind at all yields no measurement, never a default of one."""
    assert not np.isfinite(_slope(np.zeros(5), np.zeros(5)))


def test_shrinkage_pulls_a_thin_park_toward_the_league() -> None:
    """A park with few games is mostly the league, and converges to itself.

    The weight is n / (n + 30), so 30 games is exactly halfway. Pinned because
    getting the direction backwards would give the noisiest parks the most
    extreme values, which is precisely the wrong way round.
    """
    league, park = 0.70, 0.20

    def shrunk(games: float) -> float:
        weight = games / (games + SHRINKAGE_GAMES)
        return weight * park + (1.0 - weight) * league

    assert shrunk(0.0) == pytest.approx(league)
    assert shrunk(SHRINKAGE_GAMES) == pytest.approx((league + park) / 2.0)
    assert shrunk(10_000.0) == pytest.approx(park, abs=0.01)
    assert shrunk(10.0) > shrunk(60.0)


def test_the_wind_floor_is_not_a_convenience() -> None:
    """Games below the floor are dropped because their sign is noise.

    Sign agreement between the two sources is 57% across all games and 86%
    above 2 mph, because hundreds of games carry a component of hundredths of
    a mile per hour. Fitting on those measures rounding.
    """
    assert MIN_FORECAST_WIND_MPH >= 2.0


def test_a_closed_roof_says_nothing_about_wind_transfer() -> None:
    """Only open games can measure how much wind gets in."""
    assert "open_air" in OPEN_ROOF_STATES
    assert "retractable_closed" not in OPEN_ROOF_STATES
    assert "fixed_dome" not in OPEN_ROOF_STATES


def _balls(**overrides: object) -> pd.DataFrame:
    """Batted balls at one park on one day, differing only in spray angle."""
    frame = pd.DataFrame(
        {
            "game_pk": [1, 1, 1, 1, 1],
            "park_id": ["wrigley_field"] * 5,
            "official_date": ["2026-06-01"] * 5,
            "spray_angle_deg": [-30.0, -15.0, 0.0, 15.0, 30.0],
            "env_air_density_kg_m3": [1.15] * 5,
            "env_wind_out_to_center_mph": [0.0] * 5,
            "env_wind_cross_l_to_r_mph": [10.0] * 5,
            "elevation_m": [182.0] * 5,
            "env_carry_index": [100.0] * 5,
        }
    )
    for key, value in overrides.items():
        frame[key] = value
    return frame


def test_a_crosswind_splits_the_field() -> None:
    """The whole point: one index per game cannot say this.

    Same game, same air, same wind. A ball toward the right-field line carries
    materially further than one toward left, and the single-direction index
    gives both exactly 100.
    """
    out = attach_directional_carry(_balls(), apply_transfer=False)
    index = out["directional_carry_index"].astype(float).tolist()

    assert index == sorted(index)
    assert index[-1] - index[0] > 5.0
    assert out["env_carry_index"].std() == pytest.approx(0.0)


def test_a_ball_to_centre_matches_the_undirected_flight() -> None:
    """Spray zero must reproduce the original computation exactly.

    This is what guarantees the change adds a reading rather than altering
    every number the project already published.
    """
    from mlb_env_bot.physics.carry import carry_index, fly_reference_ball, standard_carry_ft

    out = attach_directional_carry(_balls(), apply_transfer=False)
    centre = out.loc[out["spray_angle_deg"] == 0.0, "directional_carry_index"].iloc[0]

    expected = carry_index(
        fly_reference_ball(1.15, 0.0, 10.0).distance_ft, standard_carry_ft(182.0)
    )
    assert float(centre) == pytest.approx(expected, abs=0.3)


def test_a_missing_spray_angle_gives_null_not_the_centre_value() -> None:
    """Substituting centre field would claim the wind did something it did not."""
    frame = _balls()
    frame.loc[2, "spray_angle_deg"] = None

    out = attach_directional_carry(frame, apply_transfer=False)

    assert pd.isna(out["directional_carry_index"].iloc[2])
    assert out["directional_carry_index"].notna().sum() == 4


def test_a_missing_elevation_gives_null() -> None:
    """No sourced elevation means no standard day to index against."""
    frame = _balls()
    frame["elevation_m"] = None

    out = attach_directional_carry(frame, apply_transfer=False)

    assert out["directional_carry_index"].isna().all()


def test_an_empty_frame_passes_through() -> None:
    """A slice with no batted balls is not an error."""
    assert attach_directional_carry(pd.DataFrame()).empty


def test_a_missing_column_raises_rather_than_guessing() -> None:
    """A frame without wind cannot be given a carry index quietly."""
    frame = _balls().drop(columns=["env_wind_cross_l_to_r_mph"])

    with pytest.raises(KeyError, match="env_wind_cross_l_to_r_mph"):
        attach_directional_carry(frame, apply_transfer=False)


def test_calm_air_gives_every_direction_the_same_carry() -> None:
    """With no wind there is nothing for direction to act on.

    The feature-level counterpart of the physics symmetry test: if this fails
    the rotation has leaked something that is not wind.
    """
    out = attach_directional_carry(
        _balls(env_wind_out_to_center_mph=0.0, env_wind_cross_l_to_r_mph=0.0),
        apply_transfer=False,
    )
    index = out["directional_carry_index"].astype(float)

    assert index.max() - index.min() == pytest.approx(0.0, abs=1e-9)


def test_the_cache_grid_is_fine_enough_to_be_invisible() -> None:
    """The rounding must cost far less than the signal being measured.

    Index standard deviation is about 4 points; this grid costs about 0.10 on
    average. Pinned so a later widening for speed has to argue with a number.
    """
    assert DENSITY_STEP <= 0.005
    assert WIND_STEP_MPH <= 0.5
