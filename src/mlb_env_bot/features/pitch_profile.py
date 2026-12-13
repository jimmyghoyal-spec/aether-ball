"""How a batter or pitcher fares, by pitch type and by location.

One slice is a player, a season, a handedness split, a pitch type and a
location bucket. This module computes the metrics for a slice, aggregates
every slice into a gold table, and supplies the league baseline without which
a number like a .410 xwOBA is unreadable.

THE DENOMINATOR IS THE WHOLE PROBLEM
-------------------------------------
Five different rates here are computed over five different populations, and
using the wrong one produces a number that looks entirely reasonable:

- swing rate is over every pitch
- whiff rate is over SWINGS, not over pitches
- chase rate is over pitches OUT OF the zone
- contact quality is over BATTED BALLS
- wOBA is over PLATE APPEARANCES, and is populated only on the pitch that
  ended one -- averaging it per pitch counts a home run once for each pitch of
  the at bat

Every metric here names its denominator in the output, and `MIN_PITCHES` /
`MIN_BIP` suppress a rate rather than show one computed on four pitches.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from mlb_env_bot.features.attack_zone import (
    attack_zone,
    polar_bin,
    polar_location,
)
from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

MIN_PITCHES = 15
"""Pitches below which a rate is withheld rather than shown.

Not a display preference. A whiff rate over eight swings has a standard error
near 18 points, so the difference between two players is noise at any sample
this small, and a table that shows it invites exactly the wrong reading.
"""

MIN_BIP = 8
"""Batted balls below which contact quality is withheld."""

MIN_PA = 10
"""Plate appearances below which a plate-appearance rate is withheld.

wOBA and xwOBA are plate-appearance values, so they get their own floor. It is
not MIN_BIP: their denominator is larger than the batted-ball count, because
strikeouts and walks are plate appearances too.
"""

SWEET_SPOT_RANGE = (8.0, 32.0)
"""Launch angles counted as the sweet spot, inclusive. Savant's definition."""

BARREL_CODE = 6
"""``launch_speed_angle`` value that marks a barrel.

Verified against the data rather than taken on trust: code 6 averages 104.5
mph at 26.2 degrees and covers 7.7% of batted balls, which is the barrel
definition and the league barrel rate.
"""

LOCATION_GRAINS = ("all", "attack_zone", "zone", "polar_bin")
"""Location groupings a profile can be cut by, coarsest first."""


def attach_location(frame: pd.DataFrame) -> pd.DataFrame:
    """Add attack zone, polar coordinates and the polar bin to a pitch frame.

    Computed per row rather than vectorised because the banding is a handful
    of comparisons and the frame is built once, offline. A pitch with no
    location gets nulls in every derived column -- never a default, since the
    centre of the zone is the most meaningful place on the plate and is the
    worst possible stand-in for a missing one.
    """
    if frame.empty:
        return frame.assign(attack_zone=None, radius=None, theta_deg=None, polar_bin=None)

    zones: list[str | None] = []
    radii: list[float | None] = []
    thetas: list[float | None] = []
    bins: list[str | None] = []

    columns = ("plate_x_ft", "plate_z_ft", "strike_zone_top_ft", "strike_zone_bottom_ft")
    for x, z, top, bottom in zip(*(frame[c] for c in columns), strict=True):
        band = attack_zone(x, z, top, bottom)
        polar = polar_location(x, z, top, bottom)
        zones.append(band)
        if polar is None:
            radii.append(None)
            thetas.append(None)
            bins.append(None)
        else:
            radius, theta = polar
            radii.append(radius)
            thetas.append(theta)
            bins.append(polar_bin(radius, theta))

    out = frame.copy()
    out["attack_zone"] = pd.array(zones, dtype="string")
    out["radius"] = pd.array(radii, dtype="Float64")
    out["theta_deg"] = pd.array(thetas, dtype="Float64")
    out["polar_bin"] = pd.array(bins, dtype="string")
    return out


def _rate(numerator: float, denominator: float, minimum: int) -> float | None:
    """A rate, or None when its denominator is too thin to support one."""
    if denominator < minimum or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def metrics_for(frame: pd.DataFrame) -> dict[str, Any]:
    """Every metric for one slice of pitches.

    Args:
        frame: Pitches already narrowed to the slice being described.

    Returns:
        Counts, which are always present, and rates, which are None where the
        denominator is below threshold. A None means "not enough to say", and
        the caller must render it as that rather than as zero.
    """
    pitches = len(frame)
    if pitches == 0:
        return {"pitches": 0, "swings": 0, "bip": 0, "barrels": 0}

    swings = int(frame["is_swing"].sum())
    contact = int(frame["is_contact"].sum())
    called = int(frame["is_called_strike"].sum())
    in_zone = int(frame["in_abs_zone"].fillna(False).astype(bool).sum())
    out_zone = pitches - in_zone

    batted = frame[frame["launch_speed_mph"].notna()]
    bip = len(batted)
    barrels = int((batted["launch_speed_angle"] == BARREL_CODE).sum()) if bip else 0

    woba_denom = float(frame["woba_denom"].fillna(0).sum())
    woba_value = float(frame["woba_value"].fillna(0).sum())
    expected = frame["estimated_woba_using_speedangle"]
    expected_n = int(expected.notna().sum())

    out: dict[str, Any] = {
        "pitches": pitches,
        "swings": swings,
        "whiffs": swings - contact,
        "called_strikes": called,
        "bip": bip,
        "barrels": barrels,
        "in_zone": in_zone,
        "plate_appearances": int(woba_denom),
        "swing_rate": _rate(swings, pitches, MIN_PITCHES),
        "whiff_per_swing": _rate(swings - contact, swings, MIN_PITCHES),
        "called_strike_rate": _rate(called, pitches, MIN_PITCHES),
        "in_zone_rate": _rate(in_zone, pitches, MIN_PITCHES),
        "chase_rate": _rate(
            int(frame.loc[~frame["in_abs_zone"].fillna(False).astype(bool), "is_swing"].sum()),
            out_zone,
            MIN_PITCHES,
        ),
        "woba": _rate(woba_value, woba_denom, MIN_PA),
        "xwoba": float(expected.mean()) if expected_n >= MIN_PA else None,
        "xwoba_contact": (
            float(expected[frame["launch_speed_mph"].notna()].mean())
            if int(expected[frame["launch_speed_mph"].notna()].notna().sum()) >= MIN_BIP
            else None
        ),
        "run_value_per_100": (
            float(frame["delta_run_exp"].fillna(0).sum()) / pitches * 100.0
            if pitches >= MIN_PITCHES
            else None
        ),
    }

    if bip >= MIN_BIP:
        angles = batted["launch_angle_deg"]
        low, high = SWEET_SPOT_RANGE
        out.update(
            {
                "avg_exit_velocity": float(batted["launch_speed_mph"].mean()),
                "avg_launch_angle": float(angles.mean()) if angles.notna().any() else None,
                "sweet_spot_rate": _rate(
                    int(((angles >= low) & (angles <= high)).sum()), bip, MIN_BIP
                ),
                "barrel_rate": _rate(barrels, bip, MIN_BIP),
                "pull_rate": _rate(
                    int((batted["spray_angle_pull_deg"] > 15.0).sum()), bip, MIN_BIP
                ),
                "oppo_rate": _rate(
                    int((batted["spray_angle_pull_deg"] < -15.0).sum()), bip, MIN_BIP
                ),
            }
        )
    else:
        out.update(
            {
                "avg_exit_velocity": None,
                "avg_launch_angle": None,
                "sweet_spot_rate": None,
                "barrel_rate": None,
                "pull_rate": None,
                "oppo_rate": None,
            }
        )

    return out


ALL = "all"
"""The bucket meaning "not cut on this dimension".

A literal rather than a null, so "sliders, every location" and "sliders,
location unknown" are different rows. Collapsing them would silently fold
untracked pitches into the total.
"""


def _prepare(frame: pd.DataFrame, role: str) -> pd.DataFrame:
    """Add the derived columns every aggregation sums.

    Computed once over the whole frame rather than per group. The nested-loop
    version called into pandas about fifteen times per slice, and there are
    hundreds of thousands of slices -- correct, and far too slow to run daily.
    """
    hand_column = "pitch_hand" if role == "batter" else "bat_side"
    own_column = "bat_side" if role == "batter" else "pitch_hand"

    out = pd.DataFrame(
        {
            "player_id": frame["batter_id" if role == "batter" else "pitcher_id"],
            "season": frame["season"],
            "hand": frame[hand_column].fillna("unknown").astype(str),
            "player_hand": frame[own_column].fillna("unknown").astype(str),
            "pitch_type": frame["pitch_type_code"].fillna("unknown").astype(str),
            "attack_zone": frame["attack_zone"]
            .astype("object")
            .where(frame["attack_zone"].notna(), "unknown"),
            "zone": frame["zone"].astype("object").where(frame["zone"].notna(), "unknown"),
            "polar_bin": frame["polar_bin"]
            .astype("object")
            .where(frame["polar_bin"].notna(), "unknown"),
        }
    )

    def mask(series: pd.Series) -> pd.Series:
        return series.fillna(False).astype(bool)

    in_zone = mask(frame["in_abs_zone"])
    swing = mask(frame["is_swing"])
    batted = frame["launch_speed_mph"].notna()
    angle = frame["launch_angle_deg"]
    low, high = SWEET_SPOT_RANGE

    out["pitches"] = 1
    out["swings"] = swing.astype(int)
    out["contact"] = mask(frame["is_contact"]).astype(int)
    out["called_strikes"] = mask(frame["is_called_strike"]).astype(int)
    out["in_zone"] = in_zone.astype(int)
    out["out_zone_swings"] = (swing & ~in_zone).astype(int)
    out["bip"] = batted.astype(int)
    out["barrels"] = (batted & mask(frame["launch_speed_angle"] == BARREL_CODE)).astype(int)
    out["woba_value"] = frame["woba_value"].fillna(0.0).astype(float)
    out["woba_denom"] = frame["woba_denom"].fillna(0.0).astype(float)
    expected = frame["estimated_woba_using_speedangle"]
    out["xwoba_sum"] = expected.fillna(0.0).astype(float)
    out["xwoba_n"] = expected.notna().astype(int)
    out["xwoba_contact_sum"] = expected.where(batted).fillna(0.0).astype(float)
    out["xwoba_contact_n"] = (batted & expected.notna()).astype(int)
    out["run_value"] = frame["delta_run_exp"].fillna(0.0).astype(float)
    out["ev_sum"] = frame["launch_speed_mph"].fillna(0.0).astype(float)
    out["la_sum"] = angle.fillna(0.0).astype(float)
    out["la_n"] = (batted & angle.notna()).astype(int)
    out["sweet_spot"] = (batted & mask(angle.between(low, high))).astype(int)
    pull = frame["spray_angle_pull_deg"]
    out["pulled"] = (batted & mask(pull > 15.0)).astype(int)
    out["oppo"] = (batted & mask(pull < -15.0)).astype(int)
    return out


_SUMS: tuple[str, ...] = (
    "pitches",
    "swings",
    "contact",
    "called_strikes",
    "in_zone",
    "out_zone_swings",
    "bip",
    "barrels",
    "woba_value",
    "woba_denom",
    "xwoba_sum",
    "xwoba_n",
    "xwoba_contact_sum",
    "xwoba_contact_n",
    "run_value",
    "ev_sum",
    "la_sum",
    "la_n",
    "sweet_spot",
    "pulled",
    "oppo",
)


def _finalise(grouped: pd.DataFrame) -> pd.DataFrame:
    """Turn summed counters into the rates a reader sees.

    Every rate is masked where its OWN denominator is thin, which is why the
    sums are carried this far rather than being divided as they are computed.
    """
    out = grouped.copy()
    pitches = out["pitches"]
    swings = out["swings"]
    out_zone = pitches - out["in_zone"]
    bip = out["bip"]

    def masked(numerator: pd.Series, denominator: pd.Series, minimum: int) -> pd.Series:
        rate = numerator / denominator.where(denominator > 0)
        return rate.where(denominator >= minimum)

    out["whiffs"] = swings - out["contact"]
    out["plate_appearances"] = out["woba_denom"].astype(int)
    out["swing_rate"] = masked(swings, pitches, MIN_PITCHES)
    out["whiff_per_swing"] = masked(out["whiffs"], swings, MIN_PITCHES)
    out["called_strike_rate"] = masked(out["called_strikes"], pitches, MIN_PITCHES)
    out["in_zone_rate"] = masked(out["in_zone"], pitches, MIN_PITCHES)
    out["chase_rate"] = masked(out["out_zone_swings"], out_zone, MIN_PITCHES)
    out["woba"] = masked(out["woba_value"], out["woba_denom"], MIN_PA)
    out["xwoba"] = masked(out["xwoba_sum"], out["xwoba_n"], MIN_PA)
    out["xwoba_contact"] = masked(out["xwoba_contact_sum"], out["xwoba_contact_n"], MIN_BIP)
    out["run_value_per_100"] = (out["run_value"] / pitches * 100.0).where(pitches >= MIN_PITCHES)
    out["avg_exit_velocity"] = masked(out["ev_sum"], bip, MIN_BIP)
    out["avg_launch_angle"] = masked(out["la_sum"], out["la_n"], MIN_BIP)
    out["sweet_spot_rate"] = masked(out["sweet_spot"], bip, MIN_BIP)
    out["barrel_rate"] = masked(out["barrels"], bip, MIN_BIP)
    out["pull_rate"] = masked(out["pulled"], bip, MIN_BIP)
    out["oppo_rate"] = masked(out["oppo"], bip, MIN_BIP)
    return out.drop(
        columns=[
            "ev_sum",
            "la_sum",
            "la_n",
            "xwoba_sum",
            "xwoba_contact_sum",
            "run_value",
        ]
    )


def build_profile(
    pitches: pd.DataFrame,
    *,
    role: str = "batter",
    loc_grains: tuple[str, ...] = LOCATION_GRAINS,
) -> pd.DataFrame:
    """Aggregate every slice a profile page can ask for.

    Pre-computed rather than scanned per request: a page load must not touch
    660,000 rows, and the cut is the same handful of groupings every time.

    WHICH CROSSES ARE EMITTED, AND WHY NOT ALL OF THEM
    ---------------------------------------------------
    Pitch type is crossed with the four attack zones, which is the matrix the
    page is built around. The fine location grains -- Statcast's 13 zones and
    the polar bins -- are emitted only at "every pitch type", because a
    13-zone cut of one pitch type for one batter against one hand runs a few
    pitches per cell and every rate in it would be suppressed anyway.
    Emitting them would multiply the table twentyfold to store nulls.

    Args:
        pitches: The pitch grain, with location columns already attached.
        role: ``batter`` or ``pitcher``. Selects which id identifies the
            player and which side's handedness forms the split.
        loc_grains: Which location groupings to emit.

    Returns:
        One row per (player, season, hand split, pitch type, location grain,
        location bucket), with an ``all`` bucket at every level so a total is
        a row rather than something a caller has to re-sum.
    """
    if pitches.empty:
        return pd.DataFrame()

    prepared = _prepare(pitches, role)
    frames: list[pd.DataFrame] = []

    for hand_split in (ALL, "split"):
        base = prepared.copy()
        if hand_split == ALL:
            base["hand"] = ALL

        for grain in loc_grains:
            pitch_levels = (ALL,) if grain in ("zone", "polar_bin") else (ALL, "split")
            for pitch_level in pitch_levels:
                cut = base.copy()
                if pitch_level == ALL:
                    cut["pitch_type"] = ALL
                cut["loc_bucket"] = ALL if grain == "all" else cut[grain].astype(str)

                keys = ["player_id", "season", "hand", "pitch_type", "loc_bucket"]
                grouped = cut.groupby(keys, observed=True)[list(_SUMS)].sum().reset_index()
                hands = (
                    cut.groupby(keys, observed=True)["player_hand"]
                    .agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "unknown")
                    .reset_index()
                )
                grouped = grouped.merge(hands, on=keys, how="left")
                grouped["loc_grain"] = grain
                frames.append(grouped)

    out = _finalise(pd.concat(frames, ignore_index=True))
    out = out.rename(columns={"hand": "hand_split"})
    out["role"] = role

    sides = prepared[["player_id", "player_hand"]].drop_duplicates()
    both_sides = sides.groupby("player_id", observed=True).size() > 1
    out["switch"] = out["player_id"].map(both_sides).fillna(False).astype(bool)
    out = out.drop_duplicates(
        subset=[
            "player_id",
            "season",
            "hand_split",
            "pitch_type",
            "loc_grain",
            "loc_bucket",
        ]
    )

    log.info(
        "pitch_profile_built",
        role=role,
        rows=len(out),
        players=int(out["player_id"].nunique()) if len(out) else 0,
    )
    return out


def league_baseline(
    pitches: pd.DataFrame, *, loc_grains: tuple[str, ...] = LOCATION_GRAINS
) -> pd.DataFrame:
    """The same slices, pooled over every player.

    Without this a .410 xwOBA on sliders in the heart is unreadable -- the
    reader has no way to know whether that is exceptional or ordinary. It is
    computed on identical groupings so a comparison is like for like.
    """
    if pitches.empty:
        return pd.DataFrame()

    framed = pitches.copy()
    framed["batter_id"] = 0
    framed["pitcher_id"] = 0
    out = build_profile(framed, role="batter", loc_grains=loc_grains)
    if not out.empty:
        out["role"] = "league"
    return out


def build_and_write(
    settings: Any = None, *, roles: tuple[str, ...] = ("batter", "pitcher")
) -> dict[str, int]:
    """Build every profile slice and write the gold table, a season at a time.

    Every slice is keyed by season, so nothing crosses a season boundary and
    each season's pitches can be read, aggregated and released in turn. A
    batter is marked a switch hitter for the seasons he batted both ways.

    Batters, pitchers and the league pooled baseline all land in one table,
    separated by ``role``. One table rather than three because every consumer
    wants a player row and its baseline side by side, and a join across three
    tables to draw one number is a page-load cost paid on every request.

    Returns:
        Row counts by role.
    """
    from mlb_env_bot.config import get_settings
    from mlb_env_bot.storage import clear_table, read_table, write_table_part

    resolved = settings or get_settings()
    seasons = read_table("gold", "pitch_event", resolved, columns=("season",))
    if seasons.empty:
        log.warning("pitch_profile_no_source")
        return {}

    clear_table("gold", "pitch_profile", resolved)
    counts: dict[str, int] = {}
    for season in sorted(int(y) for y in seasons["season"].dropna().unique()):
        pitches = attach_location(
            read_table("gold", "pitch_event", resolved, where=f"season = {season}")
        )
        frames = [build_profile(pitches, role=role) for role in roles]
        frames.append(league_baseline(pitches))
        del pitches
        out = pd.concat([f for f in frames if not f.empty], ignore_index=True)
        if out.empty:
            continue
        write_table_part(out, "gold", "pitch_profile", str(season), resolved)
        for role, n in out["role"].value_counts().items():
            counts[str(role)] = counts.get(str(role), 0) + int(n)
        log.info("pitch_profile_season_written", season=season, rows=len(out))

    log.info("pitch_profile_written", **counts)
    return counts
