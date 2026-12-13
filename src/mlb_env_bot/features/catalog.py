"""The tracked-statistic catalog: what is measured, and under what conditions.

This file is the source of truth. docs/STATISTICS.md is generated from it by
``envbot catalog export-doc``, and the dashboard builds its filters from it.
Edit here, regenerate there.

Two halves:

  STATS       every quantity tracked, with a precise definition
  CONDITIONS  every dimension those quantities are split by

The second half is the point of the project. A league-wide on-base percentage
is available anywhere. On-base percentage for this batter, in this park, with
the wind blowing in at 12 mph and the shadow line across the plate, measured
against that same batter's rate in that same park -- that is not, and it is
where the signal lives.

Effect sizes here are small. A few points of home run probability, not double
digits. Anything larger is a bug hypothesis before it is a discovery.
"""

from mlb_env_bot.features.catalog_types import (
    Baseline,
    Bin,
    Catalog,
    Condition,
    Direction,
    Entity,
    Phase,
    Source,
    SplitPolicy,
    Stat,
    Unit,
)

_HI = Direction.HIGHER
_LO = Direction.LOWER
_NE = Direction.NEUTRAL


_BATTING: tuple[Stat, ...] = (
    Stat(
        "pa",
        "Plate Appearances",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Completed trips to the plate. The denominator for "
        "OBP, wOBA and every rate below unless stated.",
        _NE,
        Phase.P2_MLB_API,
        splittable=False,
    ),
    Stat(
        "ab",
        "At Bats",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Plate appearances less walks, hit by pitch, sacrifices and catcher's interference.",
        _NE,
        Phase.P2_MLB_API,
        splittable=False,
    ),
    Stat(
        "h",
        "Hits",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Singles plus doubles plus triples plus home runs.",
        _HI,
        Phase.P2_MLB_API,
    ),
    Stat(
        "singles",
        "Singles",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Hits on which the batter reached first only.",
        _HI,
        Phase.P2_MLB_API,
    ),
    Stat(
        "doubles",
        "Doubles",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Hits on which the batter reached second.",
        _HI,
        Phase.P2_MLB_API,
    ),
    Stat(
        "triples",
        "Triples",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Hits on which the batter reached third.",
        _HI,
        Phase.P2_MLB_API,
        notes="Heavily park-dependent. Splits need a park-relative baseline or "
        "they mostly measure outfield geometry.",
    ),
    Stat(
        "hr",
        "Home Runs",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Fair balls leaving the field of play in flight, plus inside-the-park home runs.",
        _HI,
        Phase.P2_MLB_API,
        notes="The primary environmental target. Inside-the-park home runs are "
        "flagged separately -- they are a fielding event, not a carry event.",
    ),
    Stat(
        "bb",
        "Walks",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Bases on balls, intentional included.",
        _HI,
        Phase.P2_MLB_API,
    ),
    Stat(
        "ibb",
        "Intentional Walks",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Intentional bases on balls.",
        _NE,
        Phase.P2_MLB_API,
        notes="Removed from plate-discipline denominators. An intentional walk is "
        "a managerial decision, not a batter outcome.",
    ),
    Stat(
        "hbp",
        "Hit By Pitch",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Times awarded first after being struck by a pitch.",
        _NE,
        Phase.P2_MLB_API,
    ),
    Stat(
        "so",
        "Strikeouts",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Plate appearances ending in a third strike.",
        _LO,
        Phase.P2_MLB_API,
    ),
    Stat(
        "sf",
        "Sacrifice Flies",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Fly outs scoring a runner. In the OBP denominator, not the AB denominator.",
        _NE,
        Phase.P2_MLB_API,
    ),
    Stat(
        "sh",
        "Sacrifice Bunts",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Bunt outs advancing a runner.",
        _NE,
        Phase.P2_MLB_API,
    ),
    Stat(
        "gdp",
        "Grounded Into Double Play",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Ground balls producing two outs.",
        _LO,
        Phase.P2_MLB_API,
    ),
    Stat(
        "r",
        "Runs",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Times the batter scored.",
        _HI,
        Phase.P2_MLB_API,
    ),
    Stat(
        "rbi",
        "Runs Batted In",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Runs scoring as a direct result of the batter's plate appearance.",
        _HI,
        Phase.P2_MLB_API,
        notes="Opportunity-dependent. Never used as a model target.",
    ),
    Stat(
        "tb",
        "Total Bases",
        Entity.BATTER,
        "batting_counting",
        Unit.COUNT,
        Source.DERIVED,
        "Singles + 2x doubles + 3x triples + 4x home runs.",
        _HI,
        Phase.P2_MLB_API,
    ),
)

_BATTING_RATE: tuple[Stat, ...] = (
    Stat(
        "avg",
        "Batting Average",
        Entity.BATTER,
        "batting_rate",
        Unit.AVERAGE,
        Source.DERIVED,
        "Hits divided by at bats.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=75,
    ),
    Stat(
        "obp",
        "On Base Percentage",
        Entity.BATTER,
        "batting_rate",
        Unit.AVERAGE,
        Source.DERIVED,
        "(H + BB + HBP) / (AB + BB + HBP + SF). Note the "
        "denominator excludes sacrifice bunts and catcher's interference.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=75,
    ),
    Stat(
        "slg",
        "Slugging Percentage",
        Entity.BATTER,
        "batting_rate",
        Unit.AVERAGE,
        Source.DERIVED,
        "Total bases divided by at bats.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=75,
    ),
    Stat(
        "ops",
        "On Base Plus Slugging",
        Entity.BATTER,
        "batting_rate",
        Unit.AVERAGE,
        Source.DERIVED,
        "OBP + SLG. Kept for familiarity; wOBA is used for "
        "modelling because OPS weights the two terms wrongly.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=75,
    ),
    Stat(
        "iso",
        "Isolated Power",
        Entity.BATTER,
        "batting_rate",
        Unit.AVERAGE,
        Source.DERIVED,
        "SLG minus AVG. Extra bases per at bat.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=75,
    ),
    Stat(
        "babip",
        "BABIP",
        Entity.BATTER,
        "batting_rate",
        Unit.AVERAGE,
        Source.DERIVED,
        "(H - HR) / (AB - SO - HR + SF). Batting average on balls in play.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=100,
        notes="High variance. A conditional BABIP split needs a large denominator "
        "before it means anything.",
    ),
    Stat(
        "bb_pct",
        "Walk Rate",
        Entity.BATTER,
        "batting_rate",
        Unit.RATE,
        Source.DERIVED,
        "Walks divided by plate appearances.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=75,
    ),
    Stat(
        "k_pct",
        "Strikeout Rate",
        Entity.BATTER,
        "batting_rate",
        Unit.RATE,
        Source.DERIVED,
        "Strikeouts divided by plate appearances.",
        _LO,
        Phase.P2_MLB_API,
        min_denominator=75,
    ),
    Stat(
        "woba",
        "wOBA",
        Entity.BATTER,
        "batting_rate",
        Unit.AVERAGE,
        Source.DERIVED,
        "Weighted on base average, using the season's own linear "
        "weights. Weights are refit per season, never carried forward.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=75,
    ),
    Stat(
        "wrc_plus",
        "wRC+",
        Entity.BATTER,
        "batting_rate",
        Unit.INDEX,
        Source.DERIVED,
        "Runs created per plate appearance, park and league "
        "adjusted, scaled so 100 is league average.",
        _HI,
        Phase.P7_FEATURES,
        min_denominator=100,
        notes="Already park-adjusted. Splitting it by a park-linked condition "
        "double-counts the park. Use raw wOBA for environmental splits.",
    ),
    Stat(
        "hr_per_fb",
        "HR per Fly Ball",
        Entity.BATTER,
        "batting_rate",
        Unit.RATE,
        Source.DERIVED,
        "Home runs divided by fly balls.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
        notes="The most environment-sensitive traditional rate. Primary sanity "
        "check on any carry model.",
    ),
)

_BATTED_BALL: tuple[Stat, ...] = (
    Stat(
        "exit_velocity_mph",
        "Exit Velocity",
        Entity.BATTED_BALL,
        "batted_ball",
        Unit.SPEED_MPH,
        Source.BASEBALL_SAVANT,
        "Speed of the ball off the bat, measured at contact.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
        notes="Measured at contact, so it is upstream of every atmospheric effect. "
        "If exit velocity correlates with air density in your data, that is a "
        "leak or a calibration artefact, not physics.",
    ),
    Stat(
        "max_exit_velocity_mph",
        "Max Exit Velocity",
        Entity.BATTER,
        "batted_ball",
        Unit.SPEED_MPH,
        Source.BASEBALL_SAVANT,
        "Hardest batted ball in the sample.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=20,
    ),
    Stat(
        "launch_angle_deg",
        "Launch Angle",
        Entity.BATTED_BALL,
        "batted_ball",
        Unit.ANGLE_DEG,
        Source.BASEBALL_SAVANT,
        "Vertical angle of the ball off the bat. Zero is horizontal.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "bat_speed_mph",
        "Bat Speed",
        Entity.BATTER,
        "batted_ball",
        Unit.SPEED_MPH,
        Source.BASEBALL_SAVANT,
        "Swing speed at the sweet spot, measured on competitive swings.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
        notes="Measured at the bat, so like exit velocity it is upstream of every "
        "atmospheric effect. A correlation with air density would be a leak, "
        "not physics.",
    ),
    Stat(
        "swing_length_ft",
        "Swing Length",
        Entity.BATTER,
        "batted_ball",
        Unit.DISTANCE_FT,
        Source.BASEBALL_SAVANT,
        "Distance the barrel travels through the swing.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "attack_angle_deg",
        "Attack Angle",
        Entity.BATTER,
        "batted_ball",
        Unit.ANGLE_DEG,
        Source.BASEBALL_SAVANT,
        "Vertical angle of the barrel's path at contact.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "spray_angle_deg",
        "Spray Angle",
        Entity.BATTED_BALL,
        "batted_ball",
        Unit.ANGLE_DEG,
        Source.DERIVED,
        "Horizontal angle off the bat, signed so positive is toward the pull side "
        "for that batter's handedness.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
        notes="TWO forms are stored and they are not interchangeable. "
        "spray_angle_deg is signed toward the right-field side and is the one "
        "that pairs with wind, because a crosswind pushes one way regardless "
        "of who is batting. spray_angle_pull_deg is signed toward the "
        "batter's pull side and is the one that pairs with batter tendency. "
        "Unsigned, left-handed and right-handed pull average to roughly zero "
        "and both signals vanish. Derived from Savant hc_x/hc_y in Phase 3; "
        "the coordinate origin was validated against where the ball actually "
        "went, not assumed.",
    ),
    Stat(
        "hit_distance_ft",
        "Hit Distance",
        Entity.BATTED_BALL,
        "batted_ball",
        Unit.DISTANCE_FT,
        Source.BASEBALL_SAVANT,
        "Measured landing distance, or projected distance for balls that hit a wall or are caught.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "hang_time_s",
        "Hang Time",
        Entity.BATTED_BALL,
        "batted_ball",
        Unit.TIME_S,
        Source.BASEBALL_SAVANT,
        "Flight time from contact to landing or catch.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "barrel_pct",
        "Barrel Rate",
        Entity.BATTER,
        "batted_ball",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of batted balls in the exit-velocity and launch-angle band Statcast "
        "defines as barrels.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
        notes="Sourced from launch_speed_angle, where 6 is a barrel. Savant "
        "publishes the classification directly rather than the band, so "
        "the definition never has to be reimplemented.",
    ),
    Stat(
        "hard_hit_pct",
        "Hard Hit Rate",
        Entity.BATTER,
        "batted_ball",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of batted balls at 95 mph or more.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "sweet_spot_pct",
        "Sweet Spot Rate",
        Entity.BATTER,
        "batted_ball",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of batted balls launched between 8 and 32 degrees.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "gb_pct",
        "Ground Ball Rate",
        Entity.BATTER,
        "batted_ball",
        Unit.RATE,
        Source.DERIVED,
        "Share of batted balls classified ground balls.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "ld_pct",
        "Line Drive Rate",
        Entity.BATTER,
        "batted_ball",
        Unit.RATE,
        Source.DERIVED,
        "Share classified line drives.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "fb_pct",
        "Fly Ball Rate",
        Entity.BATTER,
        "batted_ball",
        Unit.RATE,
        Source.DERIVED,
        "Share classified fly balls.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "pull_pct",
        "Pull Rate",
        Entity.BATTER,
        "batted_ball",
        Unit.RATE,
        Source.DERIVED,
        "Share hit to the pull third of the field.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "oppo_pct",
        "Opposite Field Rate",
        Entity.BATTER,
        "batted_ball",
        Unit.RATE,
        Source.DERIVED,
        "Share hit to the opposite third.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "xba",
        "Expected Batting Average",
        Entity.BATTER,
        "batted_ball",
        Unit.AVERAGE,
        Source.BASEBALL_SAVANT,
        "Hit probability from exit velocity and launch angle, summed.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
        notes="Savant's expected stats are environment-blind by construction -- "
        "they do not know the air the ball flew through. That is exactly why "
        "actual-minus-expected is a usable environmental residual. SOURCED "
        "from Phase 3 as estimated_ba_using_speedangle, on balls in play.",
    ),
    Stat(
        "xslg",
        "Expected Slugging",
        Entity.BATTER,
        "batted_ball",
        Unit.AVERAGE,
        Source.BASEBALL_SAVANT,
        "Expected total bases per at bat from batted-ball quality.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "xwoba",
        "Expected wOBA",
        Entity.BATTER,
        "batted_ball",
        Unit.AVERAGE,
        Source.BASEBALL_SAVANT,
        "wOBA implied by batted-ball quality plus walks and strikeouts.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=40,
    ),
    Stat(
        "woba_minus_xwoba",
        "wOBA less xwOBA",
        Entity.BATTER,
        "batted_ball",
        Unit.AVERAGE,
        Source.DERIVED,
        "Actual minus expected. The residual this project tries to explain with environment.",
        _NE,
        Phase.P7_FEATURES,
        min_denominator=75,
    ),
)

_DISCIPLINE: tuple[Stat, ...] = (
    Stat(
        "swing_pct",
        "Swing Rate",
        Entity.BATTER,
        "plate_discipline",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of pitches swung at.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=200,
    ),
    Stat(
        "z_swing_pct",
        "In-Zone Swing Rate",
        Entity.BATTER,
        "plate_discipline",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of in-zone pitches swung at.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=150,
    ),
    Stat(
        "o_swing_pct",
        "Chase Rate",
        Entity.BATTER,
        "plate_discipline",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of out-of-zone pitches swung at.",
        _LO,
        Phase.P3_STATCAST,
        min_denominator=150,
    ),
    Stat(
        "contact_pct",
        "Contact Rate",
        Entity.BATTER,
        "plate_discipline",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of swings making contact.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=150,
    ),
    Stat(
        "z_contact_pct",
        "In-Zone Contact Rate",
        Entity.BATTER,
        "plate_discipline",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Contact rate on in-zone swings.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=150,
    ),
    Stat(
        "o_contact_pct",
        "Chase Contact Rate",
        Entity.BATTER,
        "plate_discipline",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Contact rate on out-of-zone swings.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
    Stat(
        "whiff_pct",
        "Whiff Rate",
        Entity.BATTER,
        "plate_discipline",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Swings and misses divided by swings.",
        _LO,
        Phase.P3_STATCAST,
        min_denominator=150,
    ),
    Stat(
        "csw_pct",
        "Called Strike + Whiff Rate",
        Entity.PITCHER,
        "plate_discipline",
        Unit.RATE,
        Source.DERIVED,
        "(Called strikes + whiffs) / pitches. Under ABS this is partly a "
        "challenge-outcome statistic, not purely a pitching one.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=200,
    ),
    Stat(
        "zone_pct",
        "Zone Rate",
        Entity.PITCHER,
        "plate_discipline",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of pitches in the strike zone. From 2026 "
        "the ABS rectangle is the reference zone, not the umpire's.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=200,
    ),
    Stat(
        "first_pitch_strike_pct",
        "First Pitch Strike Rate",
        Entity.PITCHER,
        "plate_discipline",
        Unit.RATE,
        Source.DERIVED,
        "Share of plate appearances starting 0-1.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
)

_PITCHING: tuple[Stat, ...] = (
    Stat(
        "ip",
        "Innings Pitched",
        Entity.PITCHER,
        "pitching_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Outs recorded divided by three.",
        _NE,
        Phase.P2_MLB_API,
        splittable=False,
    ),
    Stat(
        "er",
        "Earned Runs",
        Entity.PITCHER,
        "pitching_counting",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Runs charged excluding those following errors.",
        _LO,
        Phase.P2_MLB_API,
    ),
    Stat(
        "era",
        "Earned Run Average",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RUNS,
        Source.DERIVED,
        "Earned runs per nine innings.",
        _LO,
        Phase.P2_MLB_API,
        min_denominator=90,
        notes="Denominator is outs, so a conditional ERA on a small split is "
        "dominated by one bad inning. FIP splits are steadier.",
    ),
    Stat(
        "fip",
        "Fielding Independent Pitching",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RUNS,
        Source.DERIVED,
        "ERA-scaled from home runs, walks, hit batters and strikeouts only.",
        _LO,
        Phase.P7_FEATURES,
        min_denominator=90,
        notes="Contains a home run term, so it is environment-sensitive. That is a "
        "feature here, not a flaw -- it is the cleanest pitcher-side carry "
        "signal available.",
    ),
    Stat(
        "xfip",
        "Expected FIP",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RUNS,
        Source.DERIVED,
        "FIP with home runs replaced by fly balls times the league HR/FB rate.",
        _LO,
        Phase.P7_FEATURES,
        min_denominator=90,
        notes="Normalises away the home run rate, so FIP-minus-xFIP isolates what "
        "environment did to the fly balls.",
    ),
    Stat(
        "whip",
        "WHIP",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RATIO,
        Source.DERIVED,
        "Walks plus hits per inning pitched.",
        _LO,
        Phase.P2_MLB_API,
        min_denominator=90,
    ),
    Stat(
        "k_per_9",
        "Strikeouts per Nine",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RATIO,
        Source.DERIVED,
        "Strikeouts per nine innings.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=90,
    ),
    Stat(
        "bb_per_9",
        "Walks per Nine",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RATIO,
        Source.DERIVED,
        "Walks per nine innings.",
        _LO,
        Phase.P2_MLB_API,
        min_denominator=90,
    ),
    Stat(
        "hr_per_9",
        "Home Runs per Nine",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RATIO,
        Source.DERIVED,
        "Home runs allowed per nine innings.",
        _LO,
        Phase.P2_MLB_API,
        min_denominator=90,
    ),
    Stat(
        "k_minus_bb_pct",
        "K-BB Rate",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RATE,
        Source.DERIVED,
        "Strikeout rate minus walk rate, per batter faced.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=100,
    ),
    Stat(
        "lob_pct",
        "Strand Rate",
        Entity.PITCHER,
        "pitching_rate",
        Unit.RATE,
        Source.DERIVED,
        "Share of baserunners allowed who did not score.",
        _HI,
        Phase.P7_FEATURES,
        min_denominator=100,
    ),
)

_PITCH: tuple[Stat, ...] = (
    Stat(
        "release_speed_mph",
        "Velocity",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.SPEED_MPH,
        Source.BASEBALL_SAVANT,
        "Pitch speed out of the hand.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
    Stat(
        "plate_speed_mph",
        "Plate Speed",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.SPEED_MPH,
        Source.DERIVED,
        "Pitch speed crossing the front of the plate.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=100,
        notes="Release-to-plate speed loss is a direct drag measurement on a "
        "60-foot flight. It is the cleanest air-density probe in the dataset "
        "because both endpoints are measured.",
    ),
    Stat(
        "spin_rate_rpm",
        "Spin Rate",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.SPIN_RPM,
        Source.BASEBALL_SAVANT,
        "Total spin at release.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
    Stat(
        "spin_axis_deg",
        "Spin Axis",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.ANGLE_DEG,
        Source.BASEBALL_SAVANT,
        "Spin axis as a clock angle.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
    Stat(
        "active_spin_pct",
        "Active Spin",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.RATE,
        Source.BASEBALL_SAVANT,
        "Share of spin contributing to movement.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
    Stat(
        "induced_vertical_break_in",
        "Induced Vertical Break",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.DISTANCE_FT,
        Source.BASEBALL_SAVANT,
        "Vertical movement relative to a spinless pitch, inches.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=100,
        notes="Magnus-driven, so it scales with air density. Movement changes at "
        "Coors are a real, measurable, well-documented effect and a good "
        "validation target for the physics engine.",
    ),
    Stat(
        "horizontal_break_in",
        "Horizontal Break",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.DISTANCE_FT,
        Source.BASEBALL_SAVANT,
        "Horizontal movement relative to a spinless pitch, inches.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
    Stat(
        "release_extension_ft",
        "Extension",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.DISTANCE_FT,
        Source.BASEBALL_SAVANT,
        "Distance in front of the rubber at release.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
    Stat(
        "release_pos_x_ft",
        "Release Side",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.DISTANCE_FT,
        Source.BASEBALL_SAVANT,
        "Horizontal release point.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
    Stat(
        "release_pos_z_ft",
        "Release Height",
        Entity.PITCH,
        "pitch_characteristics",
        Unit.DISTANCE_FT,
        Source.BASEBALL_SAVANT,
        "Vertical release point.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=100,
    ),
)

_FIELDING: tuple[Stat, ...] = (
    Stat(
        "oaa",
        "Outs Above Average",
        Entity.FIELDER,
        "fielding",
        Unit.COUNT,
        Source.BASEBALL_SAVANT,
        "Outs made above what an average fielder makes on the same opportunities.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=50,
    ),
    Stat(
        "catch_probability",
        "Catch Probability",
        Entity.FIELDER,
        "fielding",
        Unit.PROBABILITY,
        Source.BASEBALL_SAVANT,
        "Modelled probability an average fielder catches this ball.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=50,
        notes="Savant's model is environment-blind. Catch probability minus actual "
        "catch rate, split by wind, is a direct test of whether wind moves "
        "fly balls after the fielder has committed.",
    ),
    Stat(
        "arm_strength_mph",
        "Arm Strength",
        Entity.FIELDER,
        "fielding",
        Unit.SPEED_MPH,
        Source.BASEBALL_SAVANT,
        "Peak velocity on a competitive throw, taken over the season's hardest "
        "throws rather than averaged over every throw.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=20,
    ),
    Stat(
        "pop_time_s",
        "Pop Time",
        Entity.CATCHER,
        "fielding",
        Unit.TIME_S,
        Source.BASEBALL_SAVANT,
        "Catcher release to fielder glove on steal attempts.",
        _LO,
        Phase.P3_STATCAST,
        min_denominator=15,
    ),
    Stat(
        "framing_runs",
        "Framing Runs",
        Entity.CATCHER,
        "fielding",
        Unit.RUNS,
        Source.BASEBALL_SAVANT,
        "Runs saved by turning borderline pitches into called strikes.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=200,
        notes="Structurally compressed from 2026. Under ABS a stolen edge strike "
        "can be challenged back. Pre-2026 framing values are not comparable "
        "and must not be pooled.",
    ),
    Stat(
        "blocks_above_average",
        "Blocks Above Average",
        Entity.CATCHER,
        "fielding",
        Unit.COUNT,
        Source.BASEBALL_SAVANT,
        "Wild pitches and passed balls prevented relative to average.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=50,
    ),
)

_BASERUNNING: tuple[Stat, ...] = (
    Stat(
        "sprint_speed_ft_s",
        "Sprint Speed",
        Entity.RUNNER,
        "baserunning",
        Unit.SPEED_MPH,
        Source.BASEBALL_SAVANT,
        "Feet per second in the fastest one-second window of a maximum-effort run.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=10,
    ),
    Stat(
        "home_to_first_s",
        "Home to First",
        Entity.RUNNER,
        "baserunning",
        Unit.TIME_S,
        Source.BASEBALL_SAVANT,
        "Time from contact to first base.",
        _LO,
        Phase.P3_STATCAST,
        min_denominator=10,
    ),
    Stat(
        "sb",
        "Stolen Bases",
        Entity.RUNNER,
        "baserunning",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Bases advanced on a steal attempt that succeeded, excluding defensive indifference.",
        _HI,
        Phase.P2_MLB_API,
    ),
    Stat(
        "cs",
        "Caught Stealing",
        Entity.RUNNER,
        "baserunning",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Times thrown out stealing.",
        _LO,
        Phase.P2_MLB_API,
    ),
    Stat(
        "sb_success_pct",
        "Stolen Base Success",
        Entity.RUNNER,
        "baserunning",
        Unit.RATE,
        Source.DERIVED,
        "Stolen bases divided by total attempts, SB / (SB + CS). "
        "Pickoffs are not attempts and are excluded.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=15,
    ),
    Stat(
        "extra_bases_taken_pct",
        "Extra Bases Taken",
        Entity.RUNNER,
        "baserunning",
        Unit.RATE,
        Source.DERIVED,
        "Share of opportunities on which the runner advanced more than the minimum.",
        _HI,
        Phase.P7_FEATURES,
        min_denominator=20,
    ),
)

_TEAM: tuple[Stat, ...] = (
    Stat(
        "runs_per_game",
        "Runs per Game",
        Entity.TEAM,
        "team",
        Unit.RUNS,
        Source.DERIVED,
        "Runs scored divided by games played.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=20,
    ),
    Stat(
        "runs_allowed_per_game",
        "Runs Allowed per Game",
        Entity.TEAM,
        "team",
        Unit.RUNS,
        Source.DERIVED,
        "Runs allowed divided by games played.",
        _LO,
        Phase.P2_MLB_API,
        min_denominator=20,
    ),
    Stat(
        "run_differential",
        "Run Differential",
        Entity.TEAM,
        "team",
        Unit.RUNS,
        Source.DERIVED,
        "Runs scored minus runs allowed.",
        _HI,
        Phase.P2_MLB_API,
    ),
    Stat(
        "pythag_win_pct",
        "Pythagorean Win Rate",
        Entity.TEAM,
        "team",
        Unit.RATE,
        Source.DERIVED,
        "Win rate implied by runs scored and allowed.",
        _HI,
        Phase.P7_FEATURES,
        min_denominator=20,
    ),
    Stat(
        "team_woba",
        "Team wOBA",
        Entity.TEAM,
        "team",
        Unit.AVERAGE,
        Source.DERIVED,
        "wOBA across all team plate appearances.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=200,
    ),
    Stat(
        "team_hr_per_game",
        "Team Home Runs per Game",
        Entity.TEAM,
        "team",
        Unit.RATIO,
        Source.DERIVED,
        "Home runs divided by games played.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=20,
    ),
)

_UMPIRE_ABS: tuple[Stat, ...] = (
    Stat(
        "called_strike_pct",
        "Called Strike Rate",
        Entity.UMPIRE,
        "umpire_abs",
        Unit.RATE,
        Source.DERIVED,
        "Share of taken pitches called strikes.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=300,
    ),
    Stat(
        "zone_accuracy_pct",
        "Zone Accuracy",
        Entity.UMPIRE,
        "umpire_abs",
        Unit.RATE,
        Source.DERIVED,
        "Share of taken pitches called correctly against the ABS rectangle.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=300,
        notes="From 2026 the reference zone is the ABS rectangle: 17 inches wide "
        "at the plate midpoint, top at 53.5% and bottom at 27% of batter "
        "height. Batter height enters the zone definition, so a height error "
        "in the roster is a zone error.",
    ),
    Stat(
        "edge_call_accuracy_pct",
        "Edge Call Accuracy",
        Entity.UMPIRE,
        "umpire_abs",
        Unit.RATE,
        Source.DERIVED,
        "Accuracy on pitches within one ball radius of a zone boundary.",
        _HI,
        Phase.P3_STATCAST,
        min_denominator=150,
        notes="The only region where framing and challenges matter. Whole-zone "
        "accuracy is dominated by easy calls and hides the interesting tail.",
    ),
    Stat(
        "challenge_rate",
        "Challenge Rate",
        Entity.TEAM,
        "umpire_abs",
        Unit.RATE,
        Source.MLB_STATS_API,
        "Challenges used per eligible taken pitch.",
        _NE,
        Phase.P2_MLB_API,
        min_denominator=100,
    ),
    Stat(
        "challenge_success_pct",
        "Challenge Success Rate",
        Entity.TEAM,
        "umpire_abs",
        Unit.RATE,
        Source.MLB_STATS_API,
        "Share of challenges overturning the call. Successful challenges are "
        "retained, so this rate directly sets how many a team gets to use.",
        _HI,
        Phase.P2_MLB_API,
        min_denominator=20,
    ),
    Stat(
        "challenges_remaining",
        "Challenges Remaining",
        Entity.GAME,
        "umpire_abs",
        Unit.COUNT,
        Source.MLB_STATS_API,
        "Challenges a team still holds. Two per team, retained on success, "
        "exhausted after two failures.",
        _NE,
        Phase.P2_MLB_API,
        splittable=False,
        notes="A game state variable, not a season statistic. It changes pitcher "
        "and batter behaviour on edge pitches within a game.",
    ),
    Stat(
        "overturn_rate_by_zone_region",
        "Overturn Rate by Zone Region",
        Entity.UMPIRE,
        "umpire_abs",
        Unit.RATE,
        Source.DERIVED,
        "Share of challenges overturned, split by which edge of the zone the pitch was near.",
        _NE,
        Phase.P7_FEATURES,
        min_denominator=50,
    ),
    Stat(
        "framing_runs_edge_only",
        "Edge Framing Runs",
        Entity.CATCHER,
        "umpire_abs",
        Unit.RUNS,
        Source.DERIVED,
        "Framing value restricted to challengeable edge pitches.",
        _HI,
        Phase.P7_FEATURES,
        min_denominator=150,
        notes="The compressed part of framing under ABS. Tracked separately from "
        "total framing so the compression can be measured rather than "
        "assumed.",
    ),
)

_PARK: tuple[Stat, ...] = (
    Stat(
        "park_factor_runs",
        "Park Factor, Runs",
        Entity.PARK,
        "park",
        Unit.INDEX,
        Source.DERIVED,
        "Run scoring at this park relative to league, 100 average, regressed for sample.",
        _NE,
        Phase.P7_FEATURES,
        min_denominator=100,
    ),
    Stat(
        "park_factor_hr_lhb",
        "Park Factor, HR vs LHB",
        Entity.PARK,
        "park",
        Unit.INDEX,
        Source.DERIVED,
        "Home run factor for left-handed batters.",
        _NE,
        Phase.P7_FEATURES,
        min_denominator=100,
        notes="Split by handedness because asymmetric parks have opposite factors "
        "by side and a combined number averages them into meaninglessness.",
    ),
    Stat(
        "park_factor_hr_rhb",
        "Park Factor, HR vs RHB",
        Entity.PARK,
        "park",
        Unit.INDEX,
        Source.DERIVED,
        "Home run factor for right-handed batters.",
        _NE,
        Phase.P7_FEATURES,
        min_denominator=100,
    ),
    Stat(
        "park_factor_residual",
        "Park Factor Residual",
        Entity.PARK,
        "park",
        Unit.INDEX,
        Source.DERIVED,
        "Park factor after the physics engine's environmental prediction is "
        "removed. What is left is geometry and whatever the model missed.",
        _NE,
        Phase.P11_ANOMALY,
        min_denominator=100,
        notes="The headline output of the whole project. If environmental "
        "modelling works, this is closer to 100 and lower variance than the "
        "raw park factor.",
    ),
)

_MODEL: tuple[Stat, ...] = (
    Stat(
        "carry_index",
        "Carry Index",
        Entity.GAME,
        "model_output",
        Unit.INDEX,
        Source.PHYSICS,
        "Modelled flight distance for a reference batted ball under these "
        "conditions, relative to a STANDARD DAY at that park's own elevation. "
        "100 is neutral.",
        _NE,
        Phase.P6_PHYSICS,
        splittable=False,
        notes="COMPUTED as of Phase 6 for 2,243 games. Park-relative by "
        "construction, so it does not smuggle park identity into an "
        "environmental coefficient. P(HR) is constrained monotonic "
        "non-decreasing in this. An INDEX, not a distance, and "
        "deliberately: a batted ball spends about 77% of its flight "
        "outside the speed range the drag coefficient could be measured "
        "over. Phase 19 fitted that end against measured home run "
        "distances and Phase 20 WITHDREW the fit: those flights carried "
        "a spray angle and the Magnus vector was wrong off-axis, so the "
        "parameter was absorbing missing lift. Absolute distance is NOT "
        "reportable and runs about 19 ft long. The index is, and that is "
        "measured: sweeping the drag assumption from 0.97 to 2.584 moves "
        "it by at most 0.31 points. Observed range across 2026 is "
        "roughly 91 to 108.",
    ),
    Stat(
        "air_density_kg_m3",
        "Air Density",
        Entity.GAME,
        "model_output",
        Unit.DENSITY_KG_M3,
        Source.PHYSICS,
        "Humid air density at field level from temperature, station pressure and "
        "relative humidity.",
        _NE,
        Phase.P6_PHYSICS,
        splittable=False,
    ),
    Stat(
        "xhr",
        "Expected Home Runs",
        Entity.BATTED_BALL,
        "model_output",
        Unit.PROBABILITY,
        Source.MODEL,
        "Calibrated home run probability for this batted ball in these conditions "
        "at this park. Monotonic non-decreasing in exit velocity and carry index.",
        _NE,
        Phase.P8_XHR,
        min_denominator=40,
    ),
    Stat(
        "hr_minus_xhr",
        "Home Runs less Expected",
        Entity.BATTER,
        "model_output",
        Unit.COUNT,
        Source.DERIVED,
        "Actual home runs minus the sum of xHR. The residual the anomaly layer attributes.",
        _NE,
        Phase.P8_XHR,
        min_denominator=40,
    ),
    Stat(
        "p_called_strike",
        "Called Strike Probability",
        Entity.PITCH,
        "model_output",
        Unit.PROBABILITY,
        Source.MODEL,
        "Calibrated probability a taken pitch is called a strike, given location, "
        "count, catcher, umpire and ABS regime.",
        _NE,
        Phase.P9_COMPONENTS,
        min_denominator=200,
    ),
    Stat(
        "p_contact",
        "Contact Probability",
        Entity.PITCH,
        "model_output",
        Unit.PROBABILITY,
        Source.MODEL,
        "Calibrated probability a swing makes contact.",
        _NE,
        Phase.P9_COMPONENTS,
        min_denominator=200,
    ),
    Stat(
        "p_field_out",
        "Field Out Probability",
        Entity.BATTED_BALL,
        "model_output",
        Unit.PROBABILITY,
        Source.MODEL,
        "Calibrated probability a ball in play becomes an out, given trajectory, "
        "conditions and defensive alignment.",
        _NE,
        Phase.P9_COMPONENTS,
        min_denominator=100,
    ),
    Stat(
        "delta_run_exp",
        "Run Expectancy Change",
        Entity.PITCH,
        "model_output",
        Unit.RUNS,
        Source.BASEBALL_SAVANT,
        "Change in expected runs attributable to this pitch.",
        _NE,
        Phase.P3_STATCAST,
        min_denominator=200,
        notes="Savant's own leverage measure. Used as a weight so blowout plate "
        "appearances do not carry the same influence as high-leverage ones, "
        "rather than dropping them outright.",
    ),
    Stat(
        "carry_distance_ft",
        "Reference Carry Distance",
        Entity.GAME,
        "model_output",
        Unit.DISTANCE_FT,
        Source.PHYSICS,
        "Raw modelled flight of the reference batted ball, before indexing.",
        _NE,
        Phase.P6_PHYSICS,
        splittable=False,
        notes="Kept only so carry_index is auditable. NOT a distance to report: "
        "biased long by 15 to 20 feet because most of a fly ball's flight "
        "happens outside the speed range the drag coefficient was measured "
        "over. Use carry_index.",
    ),
    Stat(
        "sun_shadow_length_ratio",
        "Shadow Length Ratio",
        Entity.GAME,
        "model_output",
        Unit.RATIO,
        Source.PHYSICS,
        "Feet of shadow cast per foot of structure height, 1/tan(solar altitude). "
        "Null when the sun is below the horizon, where everything is in shadow.",
        _NE,
        Phase.P5_SOLAR,
        splittable=False,
        notes="Stored instead of a shadow state because rim height is not sourced. "
        "Multiply by a rim height to get the shadow distance; until then it "
        "is a usable continuous proxy for how shadow-prone a moment is.",
    ),
    Stat(
        "condition_anomaly_score",
        "Condition Anomaly Score",
        Entity.GAME,
        "model_output",
        Unit.INDEX,
        Source.MODEL,
        "How unusual this game's condition vector is for this park and calendar "
        "date, as a standardised distance.",
        _NE,
        Phase.P11_ANOMALY,
        splittable=False,
        notes="Pre-game. Flags where the model is extrapolating, which is where it "
        "should be least trusted and most interesting.",
    ),
)


STATS: tuple[Stat, ...] = (
    *_BATTING,
    *_BATTING_RATE,
    *_BATTED_BALL,
    *_DISCIPLINE,
    *_PITCHING,
    *_PITCH,
    *_FIELDING,
    *_BASERUNNING,
    *_TEAM,
    *_UMPIRE_ABS,
    *_PARK,
    *_MODEL,
)


_ATMOSPHERE: tuple[Condition, ...] = (
    Condition(
        "temp_f",
        "Temperature",
        "atmosphere",
        Source.OPEN_METEO,
        "Dry-bulb air temperature at field level at first pitch, degrees "
        "Fahrenheit. Forecast value when backtesting a pre-game prediction, "
        "observed value when attributing a completed game.",
        bins=(
            Bin("cold", "Under 50F", None, 50),
            Bin("cool", "50-64F", 50, 65),
            Bin("mild", "65-74F", 65, 75),
            Bin("warm", "75-84F", 75, 85),
            Bin("hot", "85F and up", 85, None),
        ),
        null_policy="null and added to todo_verify. SOURCED for 2,243 of 2,245 "
        "games as of Phase 4, both observed and forecast, kept in "
        "separate columns. The two are never merged: a backtest of a "
        "pre-game prediction must use the forecast.",
        hypothesis="Warmer air is less dense, so drag falls and carry rises. Sign "
        "is fixed by physics. Magnitude is small -- low single-digit "
        "percent on home run rate across the full range, not more. "
        "A warmer ball is also livelier, which is a separate mechanism "
        "in the same direction and is not separable from this split.",
        phase=Phase.P4_WEATHER,
        confounds=(
            "season month",
            "roof parks never see the tails",
            "warm cities have different rosters",
        ),
    ),
    Condition(
        "relative_humidity_pct",
        "Relative Humidity",
        "atmosphere",
        Source.OPEN_METEO,
        "Relative humidity at field level, percent. Converted to a fraction at "
        "the physics boundary.",
        bins=(
            Bin("dry", "Under 35%", None, 35),
            Bin("moderate", "35-59%", 35, 60),
            Bin("humid", "60-79%", 60, 80),
            Bin("saturated", "80% and up", 80, None),
        ),
        hypothesis="Humid air is LESS dense than dry air at the same temperature "
        "and pressure, because water vapour is lighter than the nitrogen "
        "it displaces. So humidity should help carry slightly. This is "
        "the opposite of the common intuition that humid air is 'heavy', "
        "and a model that finds the intuitive sign is probably picking up "
        "temperature or the ball's moisture content instead.",
        phase=Phase.P4_WEATHER,
        confounds=(
            "correlated with temperature",
            "correlated with precipitation",
            "ball moisture content is a separate mechanism with the opposite sign",
        ),
    ),
    Condition(
        "station_pressure_inhg",
        "Barometric Pressure",
        "atmosphere",
        Source.OPEN_METEO,
        "Station pressure, not sea-level-adjusted altimeter setting. Using the "
        "altimeter setting at a high-elevation park overstates density by several "
        "percent and would wipe out the elevation effect.",
        bins=(
            Bin("low", "Under 29.7 inHg", None, 29.7),
            Bin("normal", "29.7-30.1 inHg", 29.7, 30.1),
            Bin("high", "Over 30.1 inHg", 30.1, None),
        ),
        hypothesis="Higher pressure means denser air, more drag, less carry. Sign "
        "fixed by physics. Day-to-day pressure variation is a much "
        "smaller density lever than elevation or temperature.",
        phase=Phase.P4_WEATHER,
        confounds=(
            "strongly determined by elevation -- must be residualised "
            "against park before use as a weather variable",
        ),
    ),
    Condition(
        "air_density_kg_m3",
        "Air Density",
        "atmosphere",
        Source.PHYSICS,
        "Humid air density computed from temperature, station pressure and "
        "relative humidity. The composite that actually enters the drag force, "
        "and the preferred single atmospheric covariate.",
        bins=(
            Bin("very_thin", "Under 1.10", None, 1.10),
            Bin("thin", "1.10-1.16", 1.10, 1.16),
            Bin("normal", "1.16-1.22", 1.16, 1.22),
            Bin("dense", "1.22 and up", 1.22, None),
        ),
        null_policy="propagate null. COMPUTED as of Phase 4 from temperature, "
        "station pressure and humidity. Observed range across the 2026 "
        "season is 0.946 to 1.302 kg/m3, thinnest at Coors Field and "
        "densest at Oracle Park -- a spread of 19%.",
        hypothesis="Lower density means less drag AND less Magnus lift. The net is "
        "more carry, but noticeably less than the drag term alone "
        "implies. A model showing a large thin-air effect has probably "
        "dropped the lift term.",
        phase=Phase.P6_PHYSICS,
        confounds=("collinear with elevation, so use the park-centred ratio",),
    ),
    Condition(
        "dew_point_f",
        "Dew Point",
        "atmosphere",
        Source.OPEN_METEO,
        "Dew point temperature, degrees Fahrenheit. Absolute moisture content, "
        "unlike relative humidity which is temperature-dependent.",
        bins=(
            Bin("dry", "Under 50F", None, 50),
            Bin("comfortable", "50-64F", 50, 65),
            Bin("muggy", "65F and up", 65, None),
        ),
        hypothesis="Tracked as the cleaner moisture variable for separating the "
        "air-density mechanism from the ball-moisture mechanism, which "
        "relative humidity confounds.",
        phase=Phase.P4_WEATHER,
    ),
)

_WIND: tuple[Condition, ...] = (
    Condition(
        "wind_out_mph",
        "Wind, Out to Center",
        "wind",
        Source.DERIVED,
        "Wind component along the home-plate-to-centre-field axis, mph. Positive "
        "blows out. Requires a sourced park bearing; where the stadium table has "
        "none, this is null and the park is excluded from the split rather than "
        "assigned zero.",
        bins=(
            Bin("strong_in", "In over 10 mph", None, -10),
            Bin("in", "In 4-10 mph", -10, -4),
            Bin("calm", "Within 4 mph", -4, 4),
            Bin("out", "Out 4-10 mph", 4, 10),
            Bin("strong_out", "Out over 10 mph", 10, None),
        ),
        null_policy="null when park bearing or wind direction is unsourced; "
        "zero only when the roof is confirmed closed. COMPUTED as of "
        "Phase 4 by resolving Open-Meteo's compass bearing onto the "
        "park axis. Cross-checked against MLB's own park-relative "
        "call: on games with 2 mph or more of out-or-in component the "
        "two agree on direction 86% of the time, rising to 92% above "
        "10 mph.",
        hypothesis="The largest single environmental lever on home run rate after "
        "elevation, and still small in absolute terms. Sign is obvious; "
        "the open question is how much of a 10 mph station wind reaches "
        "a ball 100 feet above a stadium bowl, which is why the height "
        "and roughness correction is a Phase 6 fitting problem rather "
        "than an assumed constant.",
        phase=Phase.P4_WEATHER,
        confounds=(
            "station anemometer is outside the bowl",
            "measured at 10 m, ball flies at 10-40 m",
            "some parks have known swirl patterns not captured by a single vector",
        ),
    ),
    Condition(
        "wind_cross_mph",
        "Crosswind, Left to Right",
        "wind",
        Source.DERIVED,
        "Wind component perpendicular to the centre-field axis, mph. Positive "
        "pushes from the left-field line toward the right-field line.",
        bins=(
            Bin("strong_r_to_l", "R-to-L over 8 mph", None, -8),
            Bin("r_to_l", "R-to-L 3-8 mph", -8, -3),
            Bin("calm", "Within 3 mph", -3, 3),
            Bin("l_to_r", "L-to-R 3-8 mph", 3, 8),
            Bin("strong_l_to_r", "L-to-R over 8 mph", 8, None),
        ),
        hypothesis="Should interact with batter handedness and spray angle rather "
        "than acting alone. A crosswind that helps a pulled ball from a "
        "left-handed batter hurts the same ball from a right-handed one, "
        "so an unconditioned crosswind term should be near zero. If it "
        "is not, the spray angle is probably unsigned.",
        phase=Phase.P4_WEATHER,
        confounds=("batter handedness", "park asymmetry"),
    ),
    Condition(
        "wind_speed_mph",
        "Wind Speed",
        "wind",
        Source.OPEN_METEO,
        "Scalar wind speed at the 10 m station height, mph.",
        bins=(
            Bin("calm", "Under 5 mph", None, 5),
            Bin("light", "5-11 mph", 5, 12),
            Bin("moderate", "12-19 mph", 12, 20),
            Bin("strong", "20 mph and up", 20, None),
        ),
        hypothesis="Direction-free magnitude. Mainly useful for fly-ball catch "
        "probability and fielder positioning, where any strong wind "
        "hurts regardless of direction.",
        phase=Phase.P4_WEATHER,
    ),
    Condition(
        "wind_gust_mph",
        "Wind Gust",
        "wind",
        Source.OPEN_METEO,
        "Peak gust, mph. Gust minus sustained speed indexes turbulence.",
        bins=(
            Bin("steady", "Gust within 5 mph of sustained", None, 5),
            Bin("gusty", "Gust 5-14 mph above sustained", 5, 15),
            Bin("very_gusty", "Gust 15 mph or more above sustained", 15, None),
        ),
        hypothesis="Gustiness should degrade fielder catch rates and widen the "
        "residual distribution without shifting its mean. A mean shift "
        "here would be surprising and worth a second look at the data.",
        phase=Phase.P4_WEATHER,
    ),
)

_ALTITUDE: tuple[Condition, ...] = (
    Condition(
        "elevation_m",
        "Park Elevation",
        "altitude",
        Source.STADIUM_TABLE,
        "Field-level elevation above mean sea level, meters. Hand-verified per "
        "park. Null where unverified -- never interpolated from the city.",
        bins=(
            Bin("sea_level", "Under 100 m", None, 100),
            Bin("low", "100-300 m", 100, 300),
            Bin("moderate", "300-800 m", 300, 800),
            Bin("high", "Over 800 m", 800, None),
        ),
        null_policy="null and recorded in the park's todo_verify; the park is "
        "dropped from elevation splits, never assigned zero. "
        "SOURCED for all 30 parks as of Phase 1, converted from the "
        "MLB Stats API's feet at the boundary.",
        hypothesis="The single largest environmental effect in baseball, and "
        "essentially one park. That makes any elevation coefficient a "
        "park coefficient in disguise unless the model already carries "
        "park identity. Treat a large elevation effect as confounded "
        "until shown otherwise.",
        phase=Phase.P1_STADIUM,
        confounds=(
            "almost perfectly collinear with park identity",
            "the high-elevation park also runs a humidor",
        ),
    ),
    Condition(
        "density_altitude_m",
        "Density Altitude",
        "altitude",
        Source.PHYSICS,
        "The altitude at which standard-atmosphere density equals today's actual "
        "density. Folds elevation, temperature, pressure and humidity into one "
        "number.",
        bins=(
            Bin("low", "Under 300 m", None, 300),
            Bin("moderate", "300-900 m", 300, 900),
            Bin("high", "900-1800 m", 900, 1800),
            Bin("very_high", "Over 1800 m", 1800, None),
        ),
        hypothesis="Should out-predict raw elevation, because a hot day at a "
        "moderate park can exceed a cold day at a high one. If it does "
        "not, the atmospheric inputs are probably wrong.",
        phase=Phase.P6_PHYSICS,
    ),
)

_ENCLOSURE: tuple[Condition, ...] = (
    Condition(
        "roof_state",
        "Roof State",
        "enclosure",
        Source.MLB_STATS_API,
        "Roof configuration at first pitch: open air, retractable open, "
        "retractable closed, or fixed dome.",
        bins=(
            Bin("open_air", "Open air, no roof"),
            Bin("retractable_open", "Retractable, open"),
            Bin("retractable_closed", "Retractable, closed"),
            Bin("fixed_dome", "Fixed dome"),
        ),
        null_policy="null when the feed does not report it; never assumed open",
        hypothesis="A closed roof removes wind and stabilises temperature, so the "
        "residual variance should be materially lower and the "
        "environmental features should carry near-zero weight. That "
        "makes closed-roof games the natural control group for the whole "
        "project -- if environmental features still appear to predict "
        "there, something is leaking.",
        phase=Phase.P2_MLB_API,
        confounds=(
            "roof decisions are endogenous -- roofs close because of the "
            "weather, so roof state is not randomly assigned",
        ),
    ),
    Condition(
        "precipitation_mm",
        "Precipitation",
        "enclosure",
        Source.OPEN_METEO,
        "Accumulated precipitation over the game window, millimeters.",
        bins=(
            Bin("none", "None", None, 0.1),
            Bin("trace", "Trace, under 1 mm", 0.1, 1.0),
            Bin("rain", "1 mm and up", 1.0, None),
        ),
        hypothesis="Wet balls and a wet mound should reduce spin and command. "
        "Sample will be thin, because games that would produce the "
        "interesting values are postponed.",
        phase=Phase.P4_WEATHER,
        confounds=("survivorship -- the heaviest conditions never produce a game",),
    ),
)

_SOLAR_COND: tuple[Condition, ...] = (
    Condition(
        "sun_altitude_deg",
        "Sun Altitude",
        "solar",
        Source.PHYSICS,
        "Degrees of the sun above the horizon at the moment of the pitch, from "
        "park latitude, longitude and the UTC timestamp.",
        bins=(
            Bin("night", "Below horizon", None, 0),
            Bin("twilight", "0-10 deg", 0, 10),
            Bin("low", "10-30 deg", 10, 30),
            Bin("high", "Over 30 deg", 30, None),
        ),
        hypothesis="Replaces the blunt day/night flag. The interesting band is low "
        "sun during twilight, where the shadow line crosses the infield "
        "mid-game and hitters lose the ball. A day/night flag cannot see "
        "that at all because it is constant within a game. CONFIRMED in "
        "Phase 5: 46% of plate appearances in scheduled NIGHT games "
        "happen in daylight, and 1,375 games of 2,245 began in daylight "
        "and ended after sunset.",
        phase=Phase.P5_SOLAR,
        confounds=("start time is scheduled, not random", "day games cluster on getaway days"),
    ),
    Condition(
        "sun_relative_to_cf_deg",
        "Sun Bearing Relative to Center Field",
        "solar",
        Source.PHYSICS,
        "Signed angle between the sun's compass bearing and the park's "
        "home-plate-to-centre-field bearing. Zero means the sun sits beyond centre "
        "field, in the batter's line of sight.",
        bins=(
            Bin("behind_batter", "Beyond 135 deg", None, -135),
            Bin("third_base_side", "-135 to -45 deg", -135, -45),
            Bin("batters_eye", "Within 45 deg of centre", -45, 45),
            Bin("first_base_side", "45 to 135 deg", 45, 135),
        ),
        null_policy="null when the park bearing is unsourced. COMPUTED as of "
        "Phase 5. Only 3,779 plate appearances of 170,393 have the sun "
        "within 45 degrees of centre field -- rare by design, since "
        "MLB Rule 1.04 orients parks to avoid it.",
        hypothesis="Sun near the batter's eye during a day game should depress "
        "contact quality. This is the clearest case in the project where "
        "a condition only exists once park orientation is joined -- it is "
        "invisible in any park-agnostic dataset.",
        phase=Phase.P5_SOLAR,
    ),
    Condition(
        "shadow_state",
        "Shadow State",
        "solar",
        Source.PHYSICS,
        "Whether the plate, the mound, both, or neither sits in stadium shadow. "
        "Requires park geometry including rim height, which is not yet sourced.",
        bins=(
            Bin("full_sun", "Plate and mound both in sun"),
            Bin("plate_shadow", "Plate shaded, mound in sun"),
            Bin("mound_shadow", "Mound shaded, plate in sun"),
            Bin("full_shade", "Both shaded"),
        ),
        null_policy="null for every park; rim geometry is still unsourced, so "
        "this condition is defined but NOT computable. Phase 5 stores "
        "sun_shadow_length_ratio instead -- the feet of shadow cast "
        "per foot of structure height, which is pure trigonometry and "
        "park-independent, and is exactly the factor a rim height "
        "would be multiplied by once someone sources one.",
        hypothesis="Plate shaded with mound in sun is the classic hard-to-hit "
        "state. Listed here with an explicit null policy rather than "
        "approximated, because approximating rim height per park would "
        "be exactly the kind of invented datum this project bans.",
        phase=Phase.P5_SOLAR,
        confounds=(
            "requires per-park rim geometry that does not exist in any "
            "public source the project has found",
        ),
    ),
    Condition(
        "day_night",
        "Day or Night",
        "solar",
        Source.MLB_STATS_API,
        "The scheduled day/night designation. Kept for comparability with "
        "conventional splits, superseded by sun altitude for modelling.",
        bins=(Bin("day", "Day game"), Bin("night", "Night game")),
        hypothesis="Expected to add nothing once sun altitude is in the model. "
        "If it does add something, the extra is schedule effects -- "
        "lineups, bullpen usage, travel -- not light.",
        phase=Phase.P2_MLB_API,
    ),
)

_GEOMETRY: tuple[Condition, ...] = (
    Condition(
        "wall_distance_ft",
        "Wall Distance at Bearing",
        "geometry",
        Source.STADIUM_TABLE,
        "Fence distance from home plate at the ball's own spray bearing, feet. "
        "Not the posted foul-line or centre-field markers, which describe three "
        "points of a curve.",
        bins=(
            Bin("short", "Under 340 ft", None, 340),
            Bin("standard", "340-390 ft", 340, 390),
            Bin("deep", "390-420 ft", 390, 420),
            Bin("very_deep", "Over 420 ft", 420, None),
        ),
        null_policy="null unless the park has a sourced distance profile. Five "
        "posted markers are sourced for all 30 parks as of Phase 1, but "
        "five points are not a curve: the fence distance at an arbitrary "
        "spray bearing is still unavailable and is not interpolated.",
        hypothesis="The direct geometric term in home run probability. Must be "
        "paired with wall height -- a 330-foot fence 37 feet high plays "
        "deeper than a 380-foot fence 8 feet high.",
        phase=Phase.P1_STADIUM,
    ),
    Condition(
        "wall_height_ft",
        "Wall Height at Bearing",
        "geometry",
        Source.STADIUM_TABLE,
        "Fence height at the ball's spray bearing, feet.",
        bins=(
            Bin("low", "Under 10 ft", None, 10),
            Bin("standard", "10-16 ft", 10, 16),
            Bin("tall", "16-25 ft", 16, 25),
            Bin("very_tall", "Over 25 ft", 25, None),
        ),
        null_policy="UNSOURCED for all 30 parks; the MLB Stats API does not publish "
        "wall heights. Every park carries this in todo_verify, so any "
        "split on it is empty rather than wrong.",
        hypothesis="Converts would-be home runs into doubles. Interacts with "
        "carry -- a tall wall truncates exactly the marginal flight "
        "distances that environment moves, so environmental effects "
        "should be SMALLER at tall-wall bearings.",
        phase=Phase.P1_STADIUM,
    ),
    Condition(
        "foul_territory_sqft",
        "Foul Territory",
        "geometry",
        Source.STADIUM_TABLE,
        "Approximate fair-adjacent foul ground area, square feet.",
        bins=(
            Bin("small", "Under 22000 sqft", None, 22000),
            Bin("average", "22000-28000 sqft", 22000, 28000),
            Bin("large", "Over 28000 sqft", 28000, None),
        ),
        null_policy="UNSOURCED for all 30 parks; not published by the MLB Stats API.",
        hypothesis="More foul ground means more foul-out opportunities and a lower "
        "batting average on balls in play. Independent of carry, so it "
        "is a useful placebo: a genuine carry model should show no "
        "sensitivity to this.",
        phase=Phase.P1_STADIUM,
    ),
    Condition(
        "park_bearing_deg",
        "Park Orientation",
        "geometry",
        Source.STADIUM_TABLE,
        "Compass bearing from home plate toward centre field, degrees clockwise "
        "from true north. The join key that makes wind and sun park-relative.",
        null_policy="null and recorded in the park's todo_verify; the park is "
        "excluded from every wind and solar split. SOURCED for all 30 "
        "parks as of Phase 1 from the MLB Stats API, cross-checked "
        "against an independent publisher; two parks disputed.",
        hypothesis="Not an effect in itself. Without it, every wind and sun feature "
        "in this catalog collapses to noise, which is why it is the "
        "highest-priority field in the stadium table. Three parks read "
        "exactly zero degrees and that is a real measurement, not a "
        "missing value.",
        phase=Phase.P1_STADIUM,
    ),
    Condition(
        "surface",
        "Playing Surface",
        "geometry",
        Source.STADIUM_TABLE,
        "Natural grass or artificial turf.",
        bins=(Bin("grass", "Natural grass"), Bin("turf", "Artificial turf")),
        null_policy="null where unverified; SOURCED for all 30 parks as of Phase 1.",
        hypothesis="Affects ground ball speed and hop, not carry. A second placebo "
        "for carry models.",
        phase=Phase.P1_STADIUM,
    ),
)

_BALL: tuple[Condition, ...] = (
    Condition(
        "humidor_state",
        "Humidor",
        "ball",
        Source.STADIUM_TABLE,
        "Whether baseballs at this park are stored in a controlled-humidity "
        "environment, and at what setpoint where published.",
        bins=(Bin("humidor", "Humidor in use"), Bin("none", "No humidor")),
        null_policy="UNSOURCED for all 30 parks; storage practice is not published "
        "by the MLB Stats API and needs a per-park source.",
        hypothesis="A humidor raises ball moisture, which lowers the coefficient of "
        "restitution and shortens flight. Directly opposes the "
        "elevation effect at the one park where both are largest, which "
        "makes that park's data hard to use for either.",
        phase=Phase.P1_STADIUM,
        confounds=("adoption dates differ by park and are a step change in time",),
    ),
    Condition(
        "season",
        "Season",
        "ball",
        Source.MLB_STATS_API,
        "Calendar season. Proxies ball construction, which has changed measurably "
        "between seasons and is not directly observable.",
        hypothesis="A regime indicator, not a mechanism. Any model pooling across "
        "seasons without it will attribute ball changes to whatever "
        "environmental variable happens to trend with them.",
        phase=Phase.P2_MLB_API,
    ),
)

_GAME_STATE: tuple[Condition, ...] = (
    Condition(
        "inning",
        "Inning",
        "game_state",
        Source.MLB_STATS_API,
        "Inning number. Extra innings bucketed together.",
        bins=(
            Bin("early", "Innings 1-3", 1, 4),
            Bin("middle", "Innings 4-6", 4, 7),
            Bin("late", "Innings 7-9", 7, 10),
            Bin("extras", "Extra innings", 10, None),
        ),
        hypothesis="Carries bullpen quality, fatigue and, in day games, the moving "
        "shadow line. Not an environmental variable itself but a "
        "necessary control for one.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "times_through_order",
        "Times Through the Order",
        "game_state",
        Source.DERIVED,
        "How many times the batter has faced this pitcher in this game.",
        bins=(
            Bin("first", "First time", 1, 2),
            Bin("second", "Second time", 2, 3),
            Bin("third_plus", "Third time or later", 3, None),
        ),
        hypothesis="A well-established offensive effect, larger than anything "
        "environmental in this catalog. Included so that it is "
        "controlled rather than absorbed into a weather coefficient.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "score_margin",
        "Score Margin",
        "game_state",
        Source.MLB_STATS_API,
        "Batting team's score minus fielding team's, at the pitch.",
        bins=(
            Bin("trailing_big", "Down 5 or more", None, -5),
            Bin("trailing", "Down 1-4", -5, 0),
            Bin("tied", "Tied", 0, 1),
            Bin("leading", "Up 1-4", 1, 5),
            Bin("leading_big", "Up 5 or more", 5, None),
        ),
        hypothesis="Blowouts change effort, defensive alignment and pitcher "
        "selection. Low-leverage plate appearances should be "
        "down-weighted rather than dropped.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "fielding_alignment",
        "Fielding Alignment",
        "game_state",
        Source.BASEBALL_SAVANT,
        "Infield and outfield alignment as Statcast classifies it: standard, "
        "shift, strategic, or a boxed infield.",
        bins=(
            Bin("standard", "Standard"),
            Bin("shift", "Shift"),
            Bin("strategic", "Strategic"),
            Bin("infield_shade", "Infield shade"),
        ),
        null_policy="null where Statcast does not classify the alignment; "
        "SOURCED for essentially every pitch as of Phase 3",
        hypothesis="Alignment changes where a batted ball has to go to be a hit, "
        "so it belongs in any field-out model and is a confounder for "
        "BABIP splits. It cannot affect carry, which makes it a third "
        "placebo alongside foul territory and surface.",
        phase=Phase.P3_STATCAST,
        confounds=(
            "alignment is chosen in response to the batter, so it is not randomly assigned",
        ),
    ),
    Condition(
        "base_out_state",
        "Base-Out State",
        "game_state",
        Source.MLB_STATS_API,
        "The 24 combinations of occupied bases and out count.",
        hypothesis="Sets defensive positioning and pitcher approach. A control, not an effect.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "count",
        "Ball-Strike Count",
        "game_state",
        Source.MLB_STATS_API,
        "The twelve ball-strike counts.",
        hypothesis="The dominant driver of swing decisions. Any plate-discipline "
        "statistic split by a weather variable without a count control "
        "is measuring count distribution.",
        phase=Phase.P2_MLB_API,
    ),
)

_ABS: tuple[Condition, ...] = (
    Condition(
        "challenges_remaining_batting",
        "Challenges Remaining, Batting Team",
        "abs",
        Source.MLB_STATS_API,
        "Challenges the batting team still holds. Starts at two, retained on a "
        "successful challenge, exhausted after two failures.",
        bins=(Bin("two", "Two", 2, 3), Bin("one", "One", 1, 2), Bin("zero", "None", 0, 1)),
        hypothesis="A batter with no challenges left must accept a bad call. Take "
        "rates on edge pitches should differ between the two-remaining "
        "and zero-remaining states. This is new for 2026 and has no "
        "pre-2026 analogue.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "challenges_remaining_pitching",
        "Challenges Remaining, Pitching Team",
        "abs",
        Source.MLB_STATS_API,
        "Challenges the pitching team still holds.",
        bins=(Bin("two", "Two", 2, 3), Bin("one", "One", 1, 2), Bin("zero", "None", 0, 1)),
        hypothesis="Should shift pitch location aggression on the edges late in games.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "abs_regime",
        "ABS Regime",
        "abs",
        Source.DERIVED,
        "Whether the game was played under the league-wide ABS challenge system.",
        bins=(Bin("pre_abs", "Before 2026"), Bin("abs_challenge", "2026 onward")),
        hypothesis="A hard regime break for umpire and framing models, not a "
        "continuous covariate. Umpire miss-rate tails are truncated and "
        "catcher framing value is compressed on edge pitches. Pooling "
        "across it produces a blended zone that describes no season.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "zone_region",
        "Zone Region",
        "abs",
        Source.DERIVED,
        "Where a taken pitch sits relative to the ABS rectangle: well inside, on "
        "an edge, or well outside. Edge is within one ball radius of a boundary.",
        bins=(
            Bin("heart", "Well inside the zone"),
            Bin("edge_top", "Near the top boundary"),
            Bin("edge_bottom", "Near the bottom boundary"),
            Bin("edge_side", "Near a side boundary"),
            Bin("chase", "Well outside"),
        ),
        hypothesis="Challenge and framing effects live entirely in the edge bins. "
        "The top and bottom boundaries scale with batter height, so "
        "those two bins are the ones sensitive to roster height errors.",
        phase=Phase.P3_STATCAST,
    ),
)

_SCHEDULE: tuple[Condition, ...] = (
    Condition(
        "rest_days",
        "Days of Rest",
        "schedule",
        Source.DERIVED,
        "Days since the team's previous game.",
        bins=(
            Bin("none", "No days off", 0, 1),
            Bin("one", "One day", 1, 2),
            Bin("two_plus", "Two or more", 2, None),
        ),
        hypothesis="Fatigue. Small and hard to separate from lineup changes that accompany it.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "timezones_crossed",
        "Time Zones Crossed",
        "schedule",
        Source.DERIVED,
        "Signed time zone change since the team's previous game. Negative is westward.",
        bins=(
            Bin("west_2plus", "Two or more west", None, -2),
            Bin("west_1", "One west", -2, 0),
            Bin("none", "None", 0, 1),
            Bin("east_1", "One east", 1, 2),
            Bin("east_2plus", "Two or more east", 2, None),
        ),
        hypothesis="Eastward travel is generally harder on circadian rhythm than "
        "westward. Effect on baseball outcomes is small and easily "
        "confounded with home-away status.",
        phase=Phase.P2_MLB_API,
        confounds=("travel is nearly collinear with home versus away",),
    ),
    Condition(
        "consecutive_games",
        "Consecutive Games Played",
        "schedule",
        Source.DERIVED,
        "Games played without a day off.",
        bins=(
            Bin("fresh", "1-6", 1, 7),
            Bin("stretch", "7-12", 7, 13),
            Bin("grind", "13 or more", 13, None),
        ),
        hypothesis="Cumulative fatigue, mostly on bullpens.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "home_away",
        "Home or Away",
        "schedule",
        Source.MLB_STATS_API,
        "Whether the batting team is at home.",
        bins=(Bin("home", "Home"), Bin("away", "Away")),
        hypothesis="Absorbs last-licks batting structure, familiarity and travel. "
        "A required control on every park-linked split.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "series_game_number",
        "Game in Series",
        "schedule",
        Source.MLB_STATS_API,
        "Which game of the current series this is. A series is consecutive "
        "games between the same two clubs at the same park, derived from the "
        "schedule rather than fetched.",
        bins=(
            Bin("g1", "Opener", upper=2),
            Bin("g2", "Game 2", lower=2, upper=3),
            Bin("g3", "Game 3", lower=3, upper=4),
            Bin("g4plus", "Game 4 or later", lower=4),
        ),
        hypothesis="Bullpens thin and starters turn over through a series, so "
        "late games face different pitching than openers.",
        confounds=(
            "series length is not random: better clubs draw more "
            "four-game sets against divisional opponents",
        ),
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "series_position",
        "Series Position",
        "schedule",
        Source.MLB_STATS_API,
        "Where the batting club stood in the series BEFORE this game: level, "
        "leading, trailing, or the opener.",
        bins=(
            Bin("opener", "Series opener"),
            Bin("leading", "Leading the series"),
            Bin("level", "Series level"),
            Bin("trailing", "Trailing the series"),
        ),
        hypothesis="The closest thing a regular season offers to leverage. If "
        "performance under pressure exists as a stable trait, this "
        "is where it should appear.",
        confounds=(
            "a club trails a series partly because the opponent is "
            "better, so the split is confounded with opposition quality",
        ),
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "is_decider",
        "Decisive Game",
        "schedule",
        Source.MLB_STATS_API,
        "The last game of a series with the clubs level going into it. NOT a "
        "postseason Game 7 -- this archive is regular season, and the label is "
        "kept literal rather than borrowed.",
        bins=(Bin("decider", "Decisive game"), Bin("not_decider", "Other")),
        hypothesis="The regular season's nearest analogue to an elimination "
        "game. Expected to show nothing: a June rubber game is not "
        "October, and a positive result here is more likely a "
        "multiple-comparison artefact than a clutch trait.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "month",
        "Month",
        "schedule",
        Source.MLB_STATS_API,
        "Calendar month of the game.",
        bins=(
            Bin("mar_apr", "March-April", upper=5),
            Bin("may", "May", lower=5, upper=6),
            Bin("jun", "June", lower=6, upper=7),
            Bin("jul", "July", lower=7, upper=8),
            Bin("aug", "August", lower=8, upper=9),
            Bin("sep_oct", "September-October", lower=9),
        ),
        hypothesis="Absorbs weather, fatigue and roster churn together. Useful "
        "as a control, weak as an explanation.",
        confounds=(
            "month is collinear with temperature, so a month split is "
            "partly an air-density split wearing a calendar",
        ),
        phase=Phase.P2_MLB_API,
    ),
)

_MATCHUP: tuple[Condition, ...] = (
    Condition(
        "handedness_matchup",
        "Handedness Matchup",
        "matchup",
        Source.MLB_STATS_API,
        "Batter and pitcher handedness pair, switch hitters resolved to the side actually used.",
        bins=(
            Bin("rhb_rhp", "RHB vs RHP"),
            Bin("rhb_lhp", "RHB vs LHP"),
            Bin("lhb_rhp", "LHB vs RHP"),
            Bin("lhb_lhp", "LHB vs LHP"),
        ),
        hypothesis="A first-order effect, far larger than anything environmental. "
        "Also the necessary interaction partner for crosswind and for "
        "asymmetric park geometry.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "pitch_type",
        "Pitch Type",
        "matchup",
        Source.BASEBALL_SAVANT,
        "Classified pitch type.",
        hypothesis="Different spin profiles respond differently to air density, so "
        "movement-versus-density should be estimated per pitch type "
        "rather than pooled.",
        phase=Phase.P3_STATCAST,
    ),
    Condition(
        "umpire_id",
        "Home Plate Umpire",
        "matchup",
        Source.MLB_STATS_API,
        "Identity of the home plate umpire.",
        hypothesis="A meaningful fixed effect pre-2026, compressed under ABS. "
        "Kept mainly so that residual umpire variance can be measured "
        "rather than assumed to be zero.",
        phase=Phase.P2_MLB_API,
    ),
    Condition(
        "catcher_id",
        "Catcher",
        "matchup",
        Source.MLB_STATS_API,
        "Identity of the receiving catcher.",
        hypothesis="Framing fixed effect. Expected to shrink toward zero on edge "
        "pitches from 2026 onward.",
        phase=Phase.P2_MLB_API,
    ),
)

CONDITIONS: tuple[Condition, ...] = (
    *_ATMOSPHERE,
    *_WIND,
    *_ALTITUDE,
    *_ENCLOSURE,
    *_SOLAR_COND,
    *_GEOMETRY,
    *_BALL,
    *_GAME_STATE,
    *_ABS,
    *_SCHEDULE,
    *_MATCHUP,
)


POLICIES: tuple[SplitPolicy, ...] = (
    SplitPolicy(
        stat_families=("batting_rate", "batted_ball", "model_output"),
        condition_keys=(
            "temp_f",
            "relative_humidity_pct",
            "air_density_kg_m3",
            "dew_point_f",
            "station_pressure_inhg",
        ),
        baseline=Baseline.ENTITY_PARK_SEASON,
        min_denominator=75,
        rationale="The core atmospheric question. Baselined against the same batter "
        "in the same park so that talent and geometry are differenced "
        "out and only the air is left.",
    ),
    SplitPolicy(
        stat_families=("batting_rate", "batted_ball", "model_output"),
        condition_keys=("wind_out_mph", "wind_cross_mph", "wind_gust_mph"),
        baseline=Baseline.ENTITY_PARK_SEASON,
        min_denominator=75,
        rationale="Wind is only meaningful park-relative, so the baseline must be "
        "park-fixed too. Crosswind splits are additionally interacted "
        "with handedness -- pooled, they cancel.",
    ),
    SplitPolicy(
        stat_families=("batting_rate", "batted_ball", "pitching_rate"),
        condition_keys=("roof_state", "precipitation_mm"),
        baseline=Baseline.ENTITY_SEASON,
        min_denominator=50,
        rationale="Closed-roof games are the project's control group. Environmental "
        "features should carry no weight there, and if they do, the "
        "pipeline is leaking.",
    ),
    SplitPolicy(
        stat_families=("batting_rate", "batted_ball", "plate_discipline"),
        condition_keys=("sun_altitude_deg", "sun_relative_to_cf_deg", "shadow_state", "day_night"),
        baseline=Baseline.ENTITY_PARK_SEASON,
        min_denominator=60,
        rationale="Light conditions are the least-studied family here and the one "
        "most dependent on park orientation, which is why the stadium "
        "table is Phase 1 and not an afterthought.",
    ),
    SplitPolicy(
        stat_families=("batting_rate", "batted_ball", "model_output"),
        condition_keys=("elevation_m", "density_altitude_m", "humidor_state"),
        baseline=Baseline.MATCHED,
        min_denominator=100,
        rationale="Elevation is nearly collinear with a single park, so a simple "
        "baseline cannot separate air from geometry. Matched controls on "
        "batted-ball quality are the minimum defensible design here.",
    ),
    SplitPolicy(
        stat_families=("batted_ball", "pitch_characteristics"),
        condition_keys=("air_density_kg_m3", "elevation_m", "pitch_type"),
        baseline=Baseline.ENTITY_SEASON,
        min_denominator=100,
        rationale="Pitch movement versus air density is the cleanest validation "
        "target the project has: both ends of the flight are measured, "
        "the distance is fixed, and the physics is unambiguous. If the "
        "engine cannot reproduce this, it will not reproduce carry.",
    ),
    SplitPolicy(
        stat_families=("plate_discipline", "umpire_abs"),
        condition_keys=(
            "abs_regime",
            "zone_region",
            "count",
            "challenges_remaining_batting",
            "challenges_remaining_pitching",
        ),
        baseline=Baseline.LEAGUE_SEASON,
        min_denominator=200,
        rationale="The 2026 rule change is a regime break, not a covariate. These "
        "splits are computed within regime only; pooling across the break "
        "describes a zone that never existed.",
    ),
    SplitPolicy(
        stat_families=("fielding",),
        condition_keys=(
            "wind_speed_mph",
            "wind_gust_mph",
            "sun_altitude_deg",
            "sun_relative_to_cf_deg",
        ),
        baseline=Baseline.ENTITY_PARK_SEASON,
        min_denominator=50,
        rationale="Catch probability is modelled without knowing the air or the "
        "light. Catch rate minus catch probability, split by wind and "
        "sun, isolates exactly what those models omit.",
    ),
    SplitPolicy(
        stat_families=("batting_rate", "pitching_rate", "team"),
        condition_keys=(
            "home_away",
            "rest_days",
            "timezones_crossed",
            "consecutive_games",
            "times_through_order",
        ),
        baseline=Baseline.ENTITY_SEASON,
        min_denominator=75,
        rationale="Not environmental. Tracked so these effects are controlled "
        "explicitly rather than absorbed into a weather coefficient, "
        "which is the most likely way this project fools itself.",
    ),
    SplitPolicy(
        stat_families=("batting_rate", "batted_ball"),
        condition_keys=(
            "wall_distance_ft",
            "wall_height_ft",
            "foul_territory_sqft",
            "surface",
            "park_bearing_deg",
        ),
        baseline=Baseline.LEAGUE_SEASON,
        min_denominator=100,
        rationale="Geometry splits. Foul territory and surface double as placebos: "
        "a carry model that responds to either is picking up something "
        "other than carry.",
    ),
)

_ADDITIONAL: tuple[SplitPolicy, ...] = (
    SplitPolicy(
        stat_families=("batting_counting", "pitching_counting"),
        condition_keys=("temp_f", "wind_out_mph", "roof_state", "day_night", "home_away"),
        baseline=Baseline.ENTITY_SEASON,
        min_denominator=50,
        rationale="Counting statistics under conditions are EXPOSURE-confounded: more "
        "home runs in warm weather partly means more games in warm weather. "
        "They are tracked anyway because they are what a person actually "
        "asks for, and every cell ships with its denominator so the "
        "exposure is visible. Never model on these -- model on the rate.",
    ),
    SplitPolicy(
        stat_families=("baserunning",),
        condition_keys=("surface", "temp_f", "precipitation_mm", "roof_state", "inning"),
        baseline=Baseline.ENTITY_SEASON,
        min_denominator=20,
        rationale="Surface and footing, not carry. A useful independent check: sprint "
        "speed should respond to surface and temperature and should NOT "
        "respond to air density. If it does, the density variable is "
        "picking up something else.",
    ),
    SplitPolicy(
        stat_families=("park",),
        condition_keys=(
            "temp_f",
            "air_density_kg_m3",
            "wind_out_mph",
            "elevation_m",
            "humidor_state",
            "roof_state",
        ),
        baseline=Baseline.LEAGUE_SEASON,
        min_denominator=100,
        rationale="Park factors conditioned on the environment. The headline test of "
        "the whole project: if environmental modelling works, the residual "
        "park factor is closer to 100 and lower variance than the raw one.",
    ),
)

POLICIES = (*POLICIES, *_ADDITIONAL)

CATALOG = Catalog(stats=STATS, conditions=CONDITIONS, policies=POLICIES)
