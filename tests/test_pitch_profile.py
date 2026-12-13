"""Tests for the pitch-type and location profile.

Two things here are easy to get wrong in ways that produce a plausible number:
the banding of a location, and the denominator of a rate. Both are tested on
samples small enough to check by hand.

The league-scale values are pinned separately, in `test_reconciliations`-style
checks, because a metric can be right on six rows and wrong on six hundred
thousand.
"""

import math

import pandas as pd
import pytest

from mlb_env_bot.features.attack_zone import (
    ANGULAR_SLICES,
    CHASE_FRACTION,
    HEART_FRACTION,
    PLATE_HALF_WIDTH_FT,
    SHADOW_FRACTION,
    attack_zone,
    heatmap_bin,
    normalized_location,
    polar_bin,
    polar_location,
)
from mlb_env_bot.features.pitch_profile import (
    BARREL_CODE,
    MIN_BIP,
    MIN_PITCHES,
    attach_location,
    metrics_for,
)

TOP, BOT = 3.25, 1.75
MID = (TOP + BOT) / 2.0


def test_the_middle_of_the_zone_is_the_origin() -> None:
    """Dead centre normalizes to (0, 0) whatever the batter's height."""
    assert normalized_location(0.0, MID, TOP, BOT) == pytest.approx((0.0, 0.0))


def test_two_batters_of_different_height_share_a_scale() -> None:
    """The point of normalizing: the same relative pitch reads the same.

    A pitch at the top of a tall hitter's zone and one at the top of a short
    hitter's are both 1.0, so their profiles are comparable. Raw plate_z would
    call them 0.9 ft apart.
    """
    tall = normalized_location(0.0, 4.0, 4.0, 2.0)
    short = normalized_location(0.0, 3.1, 3.1, 1.7)

    assert tall is not None
    assert short is not None
    assert tall[1] == pytest.approx(1.0)
    assert short[1] == pytest.approx(1.0)
    assert tall[1] == pytest.approx(short[1])


def test_a_degenerate_zone_yields_nothing() -> None:
    """A zero-height zone cannot be normalized and must not divide by zero."""
    assert normalized_location(0.0, 2.5, 2.0, 2.0) is None
    assert normalized_location(0.0, 2.5, 1.0, 2.0) is None


def test_a_missing_coordinate_propagates_as_none() -> None:
    """Never a default. The centre of the zone is the worst possible one.

    A pitch with no location silently placed at (0, 0) would land in the
    heart, which is the most consequential bucket on the page.
    """
    assert normalized_location(float("nan"), 2.5, TOP, BOT) is None
    assert attack_zone(0.0, float("inf"), TOP, BOT) is None
    assert polar_location(0.0, 2.5, TOP, None) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("x", "z", "expected"),
    [
        (0.0, MID, "heart"),
        (0.4, MID, "heart"),
        (0.0, 3.0, "heart"),
        (0.65, MID, "shadow"),
        (0.0, 3.24, "shadow"),
        (0.9, MID, "shadow"),
        (1.2, MID, "chase"),
        (0.0, 4.0, "chase"),
        (2.0, MID, "waste"),
        (0.0, 5.0, "waste"),
    ],
)
def test_the_bands_run_middle_outward(x: float, z: float, expected: str) -> None:
    """Named locations land in the band a reader would name them."""
    assert attack_zone(x, z, TOP, BOT) == expected


def test_banding_is_rectangular_not_radial() -> None:
    """The strike zone is a rectangle, so the bands follow its corners.

    A pitch a foot outside at belt height and one that clipped the top are
    both off the plate; a radial measure would rank the first as nearer the
    middle than the second, which is backwards.
    """
    outside_low = attack_zone(0.9, MID, TOP, BOT)
    corner = attack_zone(0.7, 3.2, TOP, BOT)
    far_outside = attack_zone(1.0, MID, TOP, BOT)

    assert outside_low == "shadow"
    assert corner == "shadow"
    assert far_outside == "chase"


def test_the_band_edges_are_the_stated_constants() -> None:
    """The cut points are the documented fractions, not arbitrary.

    They are ours rather than Savant's, which is exactly why they have to be
    inspectable from a test.
    """
    assert attack_zone(HEART_FRACTION * PLATE_HALF_WIDTH_FT - 0.01, MID, TOP, BOT) == "heart"
    assert attack_zone(HEART_FRACTION * PLATE_HALF_WIDTH_FT + 0.01, MID, TOP, BOT) == "shadow"
    assert attack_zone(SHADOW_FRACTION * PLATE_HALF_WIDTH_FT + 0.01, MID, TOP, BOT) == "chase"
    assert attack_zone(CHASE_FRACTION * PLATE_HALF_WIDTH_FT + 0.01, MID, TOP, BOT) == "waste"


def test_polar_angle_points_where_the_pitch_is() -> None:
    """Zero is catcher's-view right, 90 is up, 180 is left, -90 is down."""

    def angle(x: float, z: float) -> float:
        polar = polar_location(x, z, TOP, BOT)
        assert polar is not None
        return polar[1]

    assert angle(0.0, TOP) == pytest.approx(90.0)
    assert angle(PLATE_HALF_WIDTH_FT, MID) == pytest.approx(0.0)
    assert angle(0.0, BOT) == pytest.approx(-90.0)


def test_polar_radius_is_one_on_the_boundary() -> None:
    """Radius is in half-zones, so the edge reads 1.0 on either axis."""

    def radius(x: float, z: float) -> float:
        polar = polar_location(x, z, TOP, BOT)
        assert polar is not None
        return polar[0]

    assert radius(PLATE_HALF_WIDTH_FT, MID) == pytest.approx(1.0)
    assert radius(0.0, TOP) == pytest.approx(1.0)


def test_the_innermost_ring_is_one_cell() -> None:
    """At radius zero the angle means nothing, so it is not sliced.

    Eight wedges through the middle of the zone would invent a distinction
    the geometry cannot support.
    """
    assert polar_bin(0.0, 0.0) == "r0"
    assert polar_bin(0.1, 170.0) == "r0"
    assert polar_bin(0.66, -20.0) == "r0"


def test_polar_bins_cover_every_angle() -> None:
    """Every direction lands in exactly one slice, with none left over."""
    found = {polar_bin(1.0, angle) for angle in range(-180, 180, 5)}
    assert len(found) == ANGULAR_SLICES


def test_heatmap_bins_are_raw_feet_not_normalized() -> None:
    """The heatmap is drawn over one silhouette, so cells must be absolute.

    Per-batter rescaling would make every player's picture a different shape
    and the grid would stop being a picture of the plate.
    """
    assert heatmap_bin(0.0, 0.0, 0.15) == (0, 0)
    assert heatmap_bin(0.16, 0.31, 0.15) == (1, 2)
    assert heatmap_bin(-0.16, 2.5, 0.15) == (-2, 16)
    assert heatmap_bin(None, 2.5) is None  # type: ignore[arg-type]


def _pitches(rows: list[dict[str, object]]) -> pd.DataFrame:
    """A pitch frame with every column the metrics read."""
    defaults: dict[str, object] = {
        "is_swing": False,
        "is_contact": False,
        "is_called_strike": False,
        "in_abs_zone": True,
        "launch_speed_mph": None,
        "launch_angle_deg": None,
        "launch_speed_angle": None,
        "spray_angle_pull_deg": None,
        "woba_value": None,
        "woba_denom": None,
        "estimated_woba_using_speedangle": None,
        "delta_run_exp": 0.0,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_an_empty_slice_reports_zero_not_an_error() -> None:
    """N=0 is a state the page has to render, not a crash."""
    out = metrics_for(_pitches([]))

    assert out["pitches"] == 0
    assert out["bip"] == 0


def test_whiff_rate_is_over_swings_not_pitches() -> None:
    """The denominator that is easiest to get wrong.

    Twenty pitches, sixteen swings, four whiffs. Whiff/swing is 4/16 = .250.
    Over pitches it would read .200, which is a real number for a different
    question and is not what anyone means by whiff rate.
    """
    rows = [{"is_swing": True, "is_contact": True} for _ in range(12)]
    rows += [{"is_swing": True, "is_contact": False} for _ in range(4)]
    rows += [{"is_swing": False} for _ in range(4)]

    out = metrics_for(_pitches(rows))

    assert out["swings"] == 16
    assert out["whiffs"] == 4
    assert out["whiff_per_swing"] == pytest.approx(0.25)
    assert out["swing_rate"] == pytest.approx(0.8)


def test_chase_rate_is_over_pitches_outside_the_zone() -> None:
    """Chase is a decision about balls, so in-zone swings are not chases.

    Ten out of zone, three swung at: .300. Pooling the in-zone pitches into
    the denominator would give 3/20 and understate it by half.
    """
    rows = [{"in_abs_zone": True, "is_swing": True} for _ in range(20)]
    rows += [{"in_abs_zone": False, "is_swing": True} for _ in range(6)]
    rows += [{"in_abs_zone": False, "is_swing": False} for _ in range(14)]

    out = metrics_for(_pitches(rows))

    assert out["chase_rate"] == pytest.approx(0.3)
    assert out["in_zone_rate"] == pytest.approx(0.5)
    assert out["swing_rate"] == pytest.approx(26 / 40)


def test_woba_uses_its_own_denominator_not_the_pitch_count() -> None:
    """wOBA belongs to the plate appearance, not to each pitch of it.

    One home run on the sixth pitch of an at bat is one wOBA event worth 2.0,
    not six. Averaging the column per pitch is how it becomes six.
    """
    rows = [{} for _ in range(5)]
    rows.append({"woba_value": 2.0, "woba_denom": 1.0})
    rows += [{"woba_value": 0.0, "woba_denom": 1.0} for _ in range(9)]

    out = metrics_for(_pitches(rows))

    assert out["plate_appearances"] == 10
    assert out["woba"] == pytest.approx(0.2)


def test_a_rate_below_threshold_is_withheld() -> None:
    """Too few pitches returns None, which the page renders as "not enough".

    Zero would be a claim. None is the absence of one.
    """
    thin = metrics_for(_pitches([{"is_swing": True} for _ in range(MIN_PITCHES - 1)]))
    enough = metrics_for(_pitches([{"is_swing": True} for _ in range(MIN_PITCHES)]))

    assert thin["swing_rate"] is None
    assert thin["pitches"] == MIN_PITCHES - 1
    assert enough["swing_rate"] == pytest.approx(1.0)


def test_contact_quality_needs_batted_balls_not_pitches() -> None:
    """Its own threshold, because BIP are far rarer than pitches."""
    rows: list[dict[str, object]] = [{} for _ in range(200)]
    rows += [
        {"launch_speed_mph": 100.0, "launch_angle_deg": 20.0, "launch_speed_angle": BARREL_CODE}
        for _ in range(MIN_BIP - 1)
    ]

    out = metrics_for(_pitches(rows))

    assert out["bip"] == MIN_BIP - 1
    assert out["barrel_rate"] is None
    assert out["avg_exit_velocity"] is None


def test_barrels_and_sweet_spot_on_a_known_sample() -> None:
    """Eight batted balls: two barrels, five in the sweet spot."""
    rows = [
        {"launch_speed_mph": 105.0, "launch_angle_deg": 26.0, "launch_speed_angle": BARREL_CODE},
        {"launch_speed_mph": 104.0, "launch_angle_deg": 28.0, "launch_speed_angle": BARREL_CODE},
        {"launch_speed_mph": 95.0, "launch_angle_deg": 10.0, "launch_speed_angle": 5},
        {"launch_speed_mph": 92.0, "launch_angle_deg": 15.0, "launch_speed_angle": 4},
        {"launch_speed_mph": 88.0, "launch_angle_deg": 30.0, "launch_speed_angle": 3},
        {"launch_speed_mph": 80.0, "launch_angle_deg": -5.0, "launch_speed_angle": 2},
        {"launch_speed_mph": 75.0, "launch_angle_deg": 50.0, "launch_speed_angle": 1},
        {"launch_speed_mph": 70.0, "launch_angle_deg": 60.0, "launch_speed_angle": 1},
    ]

    out = metrics_for(_pitches(rows))

    assert out["bip"] == 8
    assert out["barrels"] == 2
    assert out["barrel_rate"] == pytest.approx(0.25)
    assert out["sweet_spot_rate"] == pytest.approx(5 / 8)
    assert out["avg_exit_velocity"] == pytest.approx(88.625)


def test_run_value_is_per_hundred_pitches() -> None:
    """Twenty pitches worth 0.4 runs total is +2.0 per hundred."""
    rows = [{"delta_run_exp": 0.02} for _ in range(20)]

    out = metrics_for(_pitches(rows))

    assert out["run_value_per_100"] == pytest.approx(2.0)


def test_attach_location_adds_every_derived_column() -> None:
    """The frame gains the four columns the aggregation groups by."""
    frame = pd.DataFrame(
        {
            "plate_x_ft": [0.0, 2.0, None],
            "plate_z_ft": [MID, MID, MID],
            "strike_zone_top_ft": [TOP, TOP, TOP],
            "strike_zone_bottom_ft": [BOT, BOT, BOT],
        }
    )

    out = attach_location(frame)

    assert list(out["attack_zone"][:2]) == ["heart", "waste"]
    assert pd.isna(out["attack_zone"].iloc[2])
    assert out["radius"].iloc[0] == pytest.approx(0.0)
    assert out["polar_bin"].iloc[0] == "r0"
    assert pd.isna(out["polar_bin"].iloc[2])


def test_attach_location_on_an_empty_frame() -> None:
    """An empty slice still gains the columns, so a groupby does not raise."""
    out = attach_location(pd.DataFrame())

    assert "attack_zone" in out.columns
    assert len(out) == 0


def test_nothing_is_invented_when_a_field_is_absent() -> None:
    """A slice with no Savant outcome data reports counts and no rates."""
    out = metrics_for(_pitches([{"is_swing": True} for _ in range(50)]))

    assert out["pitches"] == 50
    assert out["woba"] is None
    assert out["xwoba"] is None
    assert not math.isnan(out["run_value_per_100"] or 0.0)


def test_hit_by_pitch_fixes_the_handedness_convention() -> None:
    """A ball that hits the batter is on the batter's own side of the plate.

    That makes hit-by-pitch the unambiguous way to settle which sign of
    `plate_x` is inside, rather than reasoning about whose left is whose. The
    polar view's inside/outside labels depend on getting this right, and
    getting it backwards would mirror every left-handed batter's chart while
    leaving every number in it correct.

    Measured: left-handers are hit at plate_x +1.97 ft, right-handers at
    -1.90. So positive plate_x is inside to a left-handed batter.
    """
    from mlb_env_bot.config import get_settings
    from mlb_env_bot.storage import read_table, table_path

    settings = get_settings()
    if not table_path("gold", "pitch_event", settings).exists():
        pytest.skip("pitch grain not built")

    hbp = read_table(
        "gold",
        "pitch_event",
        settings,
        columns=("bat_side", "plate_x_ft"),
        where="sc_events = 'hit_by_pitch' AND plate_x_ft IS NOT NULL",
    )
    if len(hbp) < 200:
        pytest.skip("too few hit batsmen to settle the convention")

    by_side = hbp.groupby("bat_side")["plate_x_ft"].mean()

    assert by_side["L"] > 1.0, "left-handers must be hit on the positive plate_x side"
    assert by_side["R"] < -1.0, "right-handers must be hit on the negative plate_x side"


def test_pitchers_work_away_which_confirms_the_same_convention() -> None:
    """A second, independent check on the same fact.

    Pitchers live on the outer half. If positive plate_x is inside to a
    left-hander then their mean location must sit NEGATIVE, and a
    right-hander's positive -- the opposite of where each stands.
    """
    from mlb_env_bot.config import get_settings
    from mlb_env_bot.storage import read_table, table_path

    settings = get_settings()
    if not table_path("gold", "pitch_event", settings).exists():
        pytest.skip("pitch grain not built")

    pitches = read_table(
        "gold",
        "pitch_event",
        settings,
        columns=("bat_side", "plate_x_ft"),
        where="plate_x_ft IS NOT NULL",
    )
    by_side = pitches.groupby("bat_side")["plate_x_ft"].mean()

    assert by_side["L"] < 0.0
    assert by_side["R"] > 0.0
