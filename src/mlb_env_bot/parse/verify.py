"""Reconciliation checks over the whole parsed season.

A parser that is right on one fixture can still be wrong on the two thousand
games the fixture does not cover: doubleheaders, extra innings, suspended
games, neutral sites, a catcher who challenges four times. These checks run
over everything and compare derived values against facts the feed states
independently, so a silent corruption has somewhere to show up.

Every check is a reconciliation, not a plausibility test. A plausibility test
tells you a number looks reasonable; a reconciliation tells you two
independent statements of the same fact agree.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.features import rolling as _rolling  # noqa: F401  registers features
from mlb_env_bot.features.build import PRIOR_PITCH_COLUMNS
from mlb_env_bot.features.registry import registry
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.parse.conditions import CLOSED_ROOF_STATES
from mlb_env_bot.parse.gumbo import CHALLENGE_ALLOTMENT
from mlb_env_bot.physics.aero import CD_LOW_SPEED_RISE
from mlb_env_bot.reference.stadiums import load_stadiums
from mlb_env_bot.storage import read_table, read_table_columns

log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Check:
    """One reconciliation result.

    Attributes:
        name: Short identifier.
        passed: Whether the check holds.
        detail: What was compared and what came back.
        offenders: Example keys that failed, capped for readability.
    """

    name: str
    passed: bool
    detail: str
    offenders: tuple[str, ...] = ()


@dataclass(slots=True)
class VerifyReport:
    """All checks from one run."""

    checks: list[Check] = field(default_factory=list)

    @property
    def failed(self) -> list[Check]:
        """Checks that did not hold."""
        return [c for c in self.checks if not c.passed]

    def describe(self) -> str:
        """One-line human summary."""
        return f"{len(self.checks) - len(self.failed)}/{len(self.checks)} checks passed"


def _merge_from_games(
    conditions: pd.DataFrame, games: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Join game columns onto conditions without colliding on shared names.

    Conditions carries ``roof_state`` in its own right, so naming it on both
    sides of a merge silently renames both to ``roof_state_x`` and
    ``roof_state_y`` and every later reference raises. Take from games only
    what conditions does not already have.
    """
    wanted = ["game_pk", *[c for c in columns if c not in conditions.columns]]
    return conditions.merge(games[wanted], on="game_pk", how="inner")


def _cap(values: list[str], limit: int = 5) -> tuple[str, ...]:
    """First few offenders, for a readable message."""
    return tuple(values[:limit])


def verify(settings: Settings | None = None) -> VerifyReport:
    """Run every reconciliation over bronze and silver.

    Returns:
        The report. An absent table produces a failing check rather than being
        skipped silently, because a missing table is exactly the state these
        checks exist to surface.
    """
    resolved = settings or get_settings()
    report = VerifyReport()

    listed = read_table("bronze", "games", resolved, columns=("DISTINCT season",))
    found = sorted(int(x) for x in listed["season"].dropna()) if not listed.empty else []
    seasons: list[int | None] = [*found] if found else [None]
    report.checks.extend(
        _merge_seasons([(season, _season_checks(resolved, season)) for season in seasons])
    )
    report.checks.extend(_gold_checks(resolved))

    for check in report.checks:
        if check.passed:
            log.debug("verify_check", name=check.name, detail=check.detail)
        else:
            log.warning("verify_check_failed", name=check.name, detail=check.detail)
    return report


def _check_challenge_totals(games: pd.DataFrame, challenges: pd.DataFrame) -> Check:
    """Running challenge state must land on the feed's own end-of-game totals.

    The strongest check in the suite: the feed states the failure count
    independently of the per-pitch challenge events, so agreement across every
    game means the event walk and the allotment rule are both right.
    """
    if challenges.empty:
        return Check("challenge_totals", True, "no challenges to reconcile")

    failed = challenges[~challenges["is_overturned"].astype(bool)]
    counts: dict[Any, int] = failed.groupby(["game_pk", "challenge_side"]).size().to_dict()

    mismatches: list[str] = []
    for row in games.to_dict("records"):
        game_pk = row["game_pk"]
        for side, column in (("home", "abs_home_used_failed"), ("away", "abs_away_used_failed")):
            stated = row.get(column)
            if stated is None or pd.isna(stated):
                continue
            derived = int(counts.get((game_pk, side), 0))
            if int(stated) != derived:
                mismatches.append(f"{game_pk}/{side}: feed {int(stated)} vs walked {derived}")

    return Check(
        "challenge_totals",
        not mismatches,
        f"{len(games):,} games reconciled, {len(mismatches)} mismatches",
        _cap(mismatches),
    )


def _season_checks(resolved: Settings, season: int | None) -> list[Check]:
    """Every bronze and silver reconciliation, over one season's games.

    All of them compare facts within a game or a season, so they run a season
    at a time. Loading every season's pitches together, three times over,
    did not fit in memory past two seasons.
    """
    games_where = None if season is None else f"season = {season}"
    bronze_games = read_table("bronze", "games", resolved, where=games_where)
    ids = ", ".join(str(int(x)) for x in bronze_games.get("game_pk", pd.Series(dtype=int)))
    where = None if season is None else (f"game_pk IN ({ids})" if ids else "FALSE")
    challenges = read_table("bronze", "challenges", resolved, where=where)
    pitches = read_table("bronze", "pitches", resolved, where=where)
    silver_games = read_table("silver", "games", resolved, where=where)
    plate_appearances = read_table("silver", "plate_appearances", resolved, where=where)
    silver_pitches = read_table("silver", "pitches", resolved, where=where)
    statcast = read_table("bronze", "statcast", resolved, where=where)
    conditions = read_table("silver", "game_conditions", resolved, where=where)

    checks = [
        Check(f"{name}_present", not frame.empty, f"{len(frame):,} rows")
        for name, frame in (
            ("bronze_games", bronze_games),
            ("bronze_pitches", pitches),
            ("silver_games", silver_games),
            ("silver_plate_appearances", plate_appearances),
        )
    ]
    if not challenges.empty:
        checks.append(_check_challenge_availability(challenges))
    checks.extend(_game_checks(bronze_games, challenges, pitches))
    checks.extend(_state_checks(plate_appearances))
    checks.extend(_statcast_checks(statcast, silver_pitches, silver_games))
    checks.extend(_condition_checks(conditions, silver_games))
    checks.extend(_solar_checks(plate_appearances, silver_games))
    checks.extend(_park_checks(silver_games))
    return checks


def _merge_seasons(results: list[tuple[int | None, list[Check]]]) -> list[Check]:
    """One check per name: it passes only if it passed in every season run."""
    order: list[str] = []
    by_name: dict[str, list[tuple[int | None, Check]]] = {}
    for season, checks in results:
        for check in checks:
            if check.name not in by_name:
                order.append(check.name)
                by_name[check.name] = []
            by_name[check.name].append((season, check))
    merged: list[Check] = []
    for name in order:
        runs = by_name[name]
        if len(runs) == 1:
            merged.append(runs[0][1])
            continue
        failed = [(season, check) for season, check in runs if not check.passed]
        if failed:
            detail = "failed in " + ", ".join(str(season) for season, _ in failed)
            detail += f"; {failed[0][0]}: {failed[0][1].detail}"
            offenders = [f"{season}: {o}" for season, c in failed for o in c.offenders]
        else:
            latest_season, latest = runs[-1]
            detail = f"all {len(runs)} seasons; {latest_season}: {latest.detail}"
            offenders = []
        merged.append(Check(name, not failed, detail, _cap(offenders)))
    return merged


def _game_checks(
    games: pd.DataFrame, challenges: pd.DataFrame, pitches: pd.DataFrame
) -> list[Check]:
    """Reconciliations over the game feed itself."""
    out: list[Check] = []
    if not challenges.empty:
        out.append(_check_challenge_availability(challenges))
    if not games.empty:
        out.append(_check_challenge_totals(games, challenges))
        out.append(_check_game_ids_unique(games))
    if not pitches.empty:
        out.append(_check_first_pitch_count(pitches))
        out.append(_check_count_bounds(pitches))
    return out


def _state_checks(plate_appearances: pd.DataFrame) -> list[Check]:
    """Reconciliations over the reconstructed game state."""
    if plate_appearances.empty:
        return []
    return [
        _check_outs_before(plate_appearances),
        _check_half_inning_starts(plate_appearances),
    ]


def _statcast_checks(
    statcast: pd.DataFrame, pitches: pd.DataFrame, games: pd.DataFrame
) -> list[Check]:
    """Reconciliations over the Statcast join."""
    if statcast.empty:
        return []
    out = [_check_statcast_keys(statcast)]
    if not pitches.empty and not games.empty:
        out.append(_check_statcast_join(pitches, games, statcast))
        out.append(_check_cross_source_speed(pitches))
        out.append(_check_cross_source_calls(pitches))
    return out


def _condition_checks(conditions: pd.DataFrame, games: pd.DataFrame) -> list[Check]:
    """Reconciliations over weather and the physics computed from it."""
    if conditions.empty:
        return []
    out = [
        _check_air_density_range(conditions),
        _check_density_tracks_elevation(conditions),
        _check_forecast_and_observation_differ(conditions),
    ]
    if "env_carry_index" in conditions.columns:
        out.append(_check_carry_index_reference(conditions))
        out.append(_check_carry_responds_to_conditions(conditions))
    if "env_wind_out_to_center_mph" in conditions.columns:
        out.append(_check_closed_roof_has_no_wind(conditions))
        out.append(_check_indoor_temperature_is_controlled(conditions))
    if not games.empty:
        out.append(_check_weather_agrees_with_mlb(conditions, games))
        out.append(_check_wind_agrees_with_mlb(conditions, games))
    return out


def _solar_checks(plate_appearances: pd.DataFrame, games: pd.DataFrame) -> list[Check]:
    """Reconciliations over solar geometry."""
    if plate_appearances.empty or "sun_altitude_deg" not in plate_appearances.columns:
        return []
    out = [
        _check_sun_altitude_range(plate_appearances),
        _check_shadow_ratio_consistency(plate_appearances),
    ]
    if not games.empty:
        out.append(_check_daylight_agrees_with_schedule(plate_appearances, games))
    return out


def _check_sun_altitude_range(plate_appearances: pd.DataFrame) -> Check:
    """Solar altitude has to lie between the horizons.

    Anything outside this range means a naive timestamp reached the position
    algorithm, or latitude and longitude were transposed.
    """
    values = plate_appearances["sun_altitude_deg"].dropna()
    if values.empty:
        return Check("sun_altitude_in_range", True, "no positions computed yet")

    bad = values[(values < -90.0) | (values > 90.0)]
    return Check(
        "sun_altitude_in_range",
        bad.empty,
        f"{len(values):,} events, {len(bad)} outside -90 to 90 degrees "
        f"(observed {values.min():.1f} to {values.max():.1f})",
    )


def _check_shadow_ratio_consistency(plate_appearances: pd.DataFrame) -> Check:
    """The shadow ratio exists exactly when the sun is above the horizon.

    Below the horizon everything is in shadow and the ratio is meaningless, so
    it must be null rather than a very large number that a mean would swallow.
    """
    frame = plate_appearances.dropna(subset=["sun_altitude_deg"])
    if frame.empty:
        return Check("shadow_ratio_consistent", True, "no positions computed yet")

    up = frame["sun_altitude_deg"] > 0
    has_ratio = frame["sun_shadow_length_ratio"].notna()
    wrong = int((up != has_ratio).sum())
    return Check(
        "shadow_ratio_consistent",
        wrong == 0,
        f"{len(frame):,} events, {wrong} where the ratio and the horizon disagree",
    )


def _check_daylight_agrees_with_schedule(
    plate_appearances: pd.DataFrame, games: pd.DataFrame
) -> Check:
    """A scheduled day game must actually be played in daylight.

    The converse is deliberately NOT checked. Most scheduled night games start
    before sunset, so a large share of their plate appearances are in daylight
    -- across 2026 it is 46% -- and that is the finding, not an error.
    """
    flagged = games[["game_pk", "day_night", "first_pitch_utc", "timezone"]].copy()
    flagged["local_hour"] = _local_hour(flagged["first_pitch_utc"], flagged["timezone"])
    late_day = flagged[
        (flagged["day_night"] == "day") & (flagged["local_hour"] >= DAY_GAME_LATEST_HOUR)
    ]

    merged = plate_appearances.merge(flagged, on="game_pk", how="inner")
    day = merged[
        (merged["day_night"] == "day")
        & (merged["local_hour"] < DAY_GAME_LATEST_HOUR)
        & merged["sun_is_daylight"].notna()
    ]
    if len(day) < 100:
        return Check("daylight_agrees_with_schedule", True, "too few day games")

    share = float(day["sun_is_daylight"].astype(bool).mean())
    night = merged[(merged["day_night"] == "night") & merged["sun_is_daylight"].notna()]
    night_share = float(night["sun_is_daylight"].astype(bool).mean()) if len(night) else 0.0

    return Check(
        "daylight_agrees_with_schedule",
        share >= 0.98,
        f"{share * 100:.1f}% of plate appearances in day games that began before "
        f"{DAY_GAME_LATEST_HOUR}:00 local are in daylight; {len(late_day)} games flagged day "
        f"began later, the flag contradicting the clock; {night_share * 100:.1f}% of "
        "scheduled-night plate appearances are in daylight, which is the point of computing "
        "this rather than reading the flag",
    )


DAY_GAME_LATEST_HOUR = 17
"""A game flagged "day" that starts at or after this local hour is a flag error.

MLB's flag is sometimes inherited from the first game of a doubleheader: in 2020
16 of 270 "day" games began at 5 pm or later, one at 7 pm in Phoenix in late
September, after sunset. Against the flag, 2020 read 97.6% daylit; against
games the clock says started in the day, every season from 2015 reads 99.6% to
99.9%. The check is of the sun calculation, so it is compared against the clock.
"""


def _local_hour(first_pitch_utc: pd.Series, timezone: pd.Series) -> pd.Series:
    """Local hour of first pitch, fractional, NaN where either input is missing."""
    stamps = pd.to_datetime(first_pitch_utc, utc=True, errors="coerce")
    hours = pd.Series(float("nan"), index=stamps.index)
    for zone in timezone.dropna().unique():
        mask = (timezone == zone) & stamps.notna()
        local = stamps[mask].dt.tz_convert(str(zone))
        hours[mask] = local.dt.hour + local.dt.minute / 60.0
    return hours


def _park_checks(games: pd.DataFrame) -> list[Check]:
    """Reconciliations over the stadium join and the weather strings."""
    if games.empty:
        return []
    return [
        _check_park_join(
            games,
            {int(s.mlb_venue_id) for s in load_stadiums() if s.mlb_venue_id is not None},
        ),
        _check_wind_parsed(games),
        _check_roof_certainty(games),
    ]


def _gold_checks(settings: Settings) -> list[Check]:
    """Reconciliations over the feature store."""
    gold = read_table("gold", "batted_ball", settings)
    batter_game = read_table("gold", "batter_game", settings)
    if gold.empty:
        return []

    out = [_check_no_future_in_first_game(batter_game, settings)]
    out.append(_check_fast_path_matches_definitions(settings))

    league = read_table("gold", "league_condition_split", settings)
    if not league.empty:
        out.append(_check_exit_velocity_is_environment_blind(league))
        out.append(_check_carry_conditions_move_distance(league))

    out.append(_check_batted_ball_outcomes_partition(gold))
    seasons = read_table("silver", "games", settings, columns=("game_pk", "season"))
    out.append(_check_player_team_is_stable(batter_game.merge(seasons, on="game_pk", how="left")))
    out.append(_check_within_park_carry_effect(gold))
    out.append(_check_declared_placebos_stay_flat(gold))
    out.append(_check_engine_reproduces_home_run_distance(gold))
    out.append(_check_carry_index_survives_the_drag_assumption())
    out.append(_check_carry_acts_through_a_threshold(gold))
    out.append(_check_predictive_intervals_are_calibrated(settings))
    out.append(_check_sealed_chain_is_intact(settings))
    out.append(_check_pickoffs_need_a_runner(settings))

    conditions = read_table("silver", "game_conditions", settings)
    if not conditions.empty and "fc_carry_index" in conditions.columns:
        out.append(_check_pregame_flags_separate_outcomes(gold, conditions))
    del gold

    out.extend(_pitch_event_checks(settings))
    out.append(_check_calm_air_carry_is_directionless())
    out.append(_check_wind_transfer_varies_by_park(settings))
    return out


def _pitch_event_checks(settings: Settings) -> list[Check]:
    """The pitch-grain reconciliations, one season of the table at a time.

    Every one of them compares facts within a season, and the table is the
    largest in the store, so each season is read, checked and released.
    """
    games = read_table("silver", "games", settings, columns=("game_pk", "season"))
    if games.empty:
        return []
    profile = read_table("gold", "pitch_profile", settings)
    results: list[tuple[int | None, list[Check]]] = []
    years = pd.to_numeric(games["season"], errors="coerce")
    for season in sorted(int(y) for y in years.dropna().unique()):
        pitch_event = read_table("gold", "pitch_event", settings, where=f"season = {season}")
        if pitch_event.empty:
            continue
        ids = ", ".join(str(int(pk)) for pk in games.loc[years == season, "game_pk"])
        silver_rows = len(
            read_table(
                "silver", "pitches", settings, columns=("game_pk",), where=f"game_pk IN ({ids})"
            )
        )
        checks = [
            _check_pitch_event_keeps_both_sides(pitch_event),
            _check_pitch_event_grain_partitions(pitch_event, silver_rows),
        ]
        if not profile.empty:
            own = profile[profile["season"] == season] if "season" in profile.columns else profile
            checks.append(_check_profile_matches_its_definition(own, pitch_event))
            checks.append(_check_attack_zones_agree_with_the_rulebook_zone(pitch_event))
            checks.append(_check_called_strike_tracks_the_zone(pitch_event))
            checks.append(_check_contact_tracks_the_zone(pitch_event))
        results.append((season, checks))
        del pitch_event
    return _merge_seasons(results)


def _check_exit_velocity_is_environment_blind(league: pd.DataFrame) -> Check:
    """Exit velocity must NOT move with the air. The project's best placebo.

    Exit velocity is measured at contact, before the ball has flown through
    anything. A genuine environmental effect shows up in distance and in home
    run rate while leaving exit velocity flat. If exit velocity tracks air
    density, the effect is not flight -- it is a leak, a selection artefact, or
    a calibration problem, and the catalog says to treat it that way.
    """
    atmospheric = league[
        league["condition_key"].isin(["air_density_kg_m3", "temp_f", "wind_out_mph"])
    ]
    if atmospheric.empty or "exit_velocity_mph" not in atmospheric.columns:
        return Check("exit_velocity_is_environment_blind", True, "nothing to check")

    keys = ["season", "condition_key"] if "season" in atmospheric.columns else ["condition_key"]
    spreads = atmospheric.groupby(keys)["exit_velocity_mph"].agg(
        lambda v: float(v.max()) - float(v.min())
    )
    worst = float(spreads.max())
    return Check(
        "exit_velocity_is_environment_blind",
        worst < 1.5,
        f"largest exit-velocity spread across the bins of any atmospheric dimension, within "
        f"a season, is {worst:.2f} mph; distance moves by far more, which is what a flight "
        f"effect looks like",
        _cap(
            [
                f"{' '.join(str(part) for part in (k if isinstance(k, tuple) else (k,)))}: "
                f"{v:.2f} mph"
                for k, v in spreads.nlargest(3).items()
            ]
        ),
    )


def _check_carry_conditions_move_distance(league: pd.DataFrame) -> Check:
    """Thin air, warm air and a tailwind must each lengthen the batted ball.

    Three signs fixed by physics, checked on measured outcomes rather than on
    the engine that predicts them. Getting one backwards would invert the
    project's central relationship.
    """
    if "distance_ft" not in league.columns:
        return Check("conditions_move_distance", True, "no distances in the splits")

    wrong: list[str] = []

    def compare(dimension: str, low_bin: str, high_bin: str, expect_increase: bool) -> None:
        block = league[league["condition_key"] == dimension].set_index("bin_key")
        if low_bin not in block.index or high_bin not in block.index:
            return
        low = float(pd.to_numeric(block.loc[[low_bin], "distance_ft"]).mean())
        high = float(pd.to_numeric(block.loc[[high_bin], "distance_ft"]).mean())
        moved_up = high > low
        if moved_up != expect_increase:
            wrong.append(f"{dimension}: {low_bin} {low:.1f} ft vs {high_bin} {high:.1f} ft")

    compare("temp_f", "cold", "hot", expect_increase=True)
    compare("air_density_kg_m3", "dense", "thin", expect_increase=True)
    compare("wind_out_mph", "strong_in", "strong_out", expect_increase=True)

    return Check(
        "conditions_move_distance",
        not wrong,
        f"{3 - len(wrong)} of 3 sign checks hold on measured batted-ball distance",
        _cap(wrong),
    )


def _check_no_future_in_first_game(batter_game: pd.DataFrame, settings: Settings) -> Check:
    """A batter's first game of the season must carry no prior history.

    The cheapest possible leak test, and one that would catch a shift applied
    in the wrong direction immediately: before a player's first game there is
    nothing to aggregate, so every rolling column must be null and the count
    must be zero.
    """
    if batter_game.empty or "batter_prior_pa" not in batter_game.columns:
        return Check("first_game_has_no_history", True, "nothing built yet")

    games = read_table("silver", "games", settings)[["game_pk", "first_pitch_utc"]]
    joined = batter_game.merge(games, on="game_pk", how="left")
    joined = joined.sort_values("first_pitch_utc")
    firsts = joined.groupby("batter_id", as_index=False).first()

    bad = firsts[firsts["batter_prior_pa"] > 0]
    return Check(
        "first_game_has_no_history",
        bad.empty,
        f"{len(firsts):,} batters, {len(bad)} whose first game already had history",
        _cap([str(int(r["batter_id"])) for r in bad.head(5).to_dict("records")]),
    )


def _check_fast_path_matches_definitions(settings: Settings) -> Check:
    """The vectorised builder must agree with the registered definitions.

    Two implementations of the same thing: ``features/rolling.py`` holds one
    function per feature, each taking ``as_of`` and each covered by the leakage
    suite; ``features/build.py`` computes them all at once with expanding sums
    because calling the definitions per entity per game would be quadratic.

    The definitions are the specification. If the fast path drifts from them,
    the leakage suite is guarding something that is no longer being used, and
    this check is what notices.
    """
    batter_game = read_table("gold", "batter_game", settings)
    games = read_table("silver", "games", settings, columns=("game_pk", "first_pitch_utc"))
    eligible = (
        batter_game[batter_game["batter_prior_pa"] > 50] if not batter_game.empty else batter_game
    )
    if eligible.empty:
        return Check("fast_path_matches_definitions", True, "nothing built yet")

    sample = eligible.sample(min(40, len(eligible)), random_state=5)
    batters = ", ".join(str(int(b)) for b in sample["batter_id"].unique())
    timing = games[["game_pk", "first_pitch_utc"]]
    by_source: dict[str, pd.DataFrame] = {}
    for source_name in ("silver.plate_appearances", "silver.pitches"):
        table = source_name.split(".", 1)[1]
        wanted = {"game_pk", "batter_id"} | {
            c for spec in registry if source_name in spec.sources for c in spec.required_columns
        }
        wanted |= {"event_type"} if table == "plate_appearances" else set(PRIOR_PITCH_COLUMNS)
        present = set(read_table_columns("silver", table, settings))
        frame = read_table(
            "silver",
            table,
            settings,
            columns=tuple(sorted(wanted & present)),
            where=f"batter_id IN ({batters})",
        )
        by_source[source_name] = frame.merge(timing, on="game_pk", how="left").rename(
            columns={"first_pitch_utc": "ts"}
        )

    first_pitch = games.set_index("game_pk")["first_pitch_utc"].to_dict()

    checked = 0
    mismatches: list[str] = []
    for row in sample.to_dict("records"):
        stamp = first_pitch.get(row["game_pk"])
        if stamp is None:
            continue
        as_of = pd.to_datetime(str(stamp), utc=True)
        if pd.isna(as_of):
            continue
        for spec in registry:
            if spec.entity != "batter" or spec.key not in row:
                continue
            source = by_source.get(spec.sources[0]) if spec.sources else None
            if source is None:
                continue
            own = source[source["batter_id"] == row["batter_id"]]
            expected = spec.fn(own, as_of=as_of.to_pydatetime())
            actual = row[spec.key]
            checked += 1
            if expected is None and pd.isna(actual):
                continue
            if expected is None or pd.isna(actual):
                mismatches.append(f"{spec.key}: definition {expected!r} vs store {actual!r}")
            elif abs(float(expected) - float(actual)) > 1e-6:  # type: ignore[arg-type]
                mismatches.append(
                    f"{spec.key} batter {int(row['batter_id'])}: "
                    f"definition {expected} vs store {actual}"
                )

    return Check(
        "fast_path_matches_definitions",
        not mismatches,
        f"{checked:,} feature values checked against the registered definitions, "
        f"{len(mismatches)} disagree",
        _cap(mismatches),
    )


def _check_challenge_availability(challenges: pd.DataFrame) -> Check:
    """Nobody challenges without a challenge to spend.

    A club with none left has to accept the call, so every challenge must be
    made with at least one remaining. This is what exposed the extra-innings
    grant: before that rule was encoded, 63 challenges across the season
    appeared to have been made from an empty allotment, all of them past the
    ninth inning.
    """
    remaining = challenges["challenges_remaining_before"].dropna()
    impossible = challenges[challenges["challenges_remaining_before"] <= 0]
    offenders = [
        f"{r['game_pk']} inn{r['inning']} {r['challenge_side']}"
        for r in impossible.head(5).to_dict("records")
    ]
    return Check(
        "challenges_were_available",
        impossible.empty,
        f"{len(remaining):,} challenges, {len(impossible)} made with none remaining "
        f"(max held: {int(remaining.max()) if len(remaining) else 0})",
        _cap(offenders),
    )


def _check_game_ids_unique(games: pd.DataFrame) -> Check:
    """One row per game. A duplicate would double-count a park's games."""
    duplicated = games[games["game_pk"].duplicated()]["game_pk"].astype(str).tolist()
    return Check(
        "game_pk_unique",
        not duplicated,
        f"{games['game_pk'].nunique():,} distinct of {len(games):,} rows",
        _cap(duplicated),
    )


def _check_first_pitch_count(pitches: pd.DataFrame) -> Check:
    """Every plate appearance starts 0-0.

    The feed publishes the count after each pitch, so a wrong derivation shows
    up immediately as a first pitch that does not start empty.
    """
    firsts = pitches[pitches["pitch_number"] == 1]
    bad = firsts[(firsts["balls_before"] != 0) | (firsts["strikes_before"] != 0)]
    offenders = [f"{r['game_pk']}/{r['at_bat_index']}" for r in bad.head(5).to_dict("records")]
    return Check(
        "first_pitch_is_0_0",
        bad.empty,
        f"{len(firsts):,} plate appearances checked, {len(bad)} bad",
        _cap(offenders),
    )


COUNT_ANOMALY_TOLERANCE = 0.0001
"""Share of pitches allowed to carry an impossible count.

Not zero, because the feed itself is occasionally inconsistent: one 2026 game
records a walk with a final count of three balls and three strikes, which no
plate appearance can reach. Those are carried through and flagged rather than
corrected into a number nobody published.

The threshold is what separates source noise from a parser bug. A derivation
error would put a large fraction of pitches outside the count, not six.
"""


def _check_count_bounds(pitches: pd.DataFrame) -> Check:
    """Almost every pitch is thrown at a count a batter can actually face.

    Three strikes or four balls ends the plate appearance. A pitch thrown at
    0-3 means the feed's own count disagrees with its own outcome.
    """
    bad = pitches[(pitches["balls_before"] > 3) | (pitches["strikes_before"] > 2)]
    rate = len(bad) / len(pitches) if len(pitches) else 0.0
    offenders = [
        f"{r['game_pk']}/{r['at_bat_index']} {r['balls_before']}-{r['strikes_before']}"
        for r in bad.head(5).to_dict("records")
    ]
    return Check(
        "count_within_bounds",
        rate <= COUNT_ANOMALY_TOLERANCE,
        f"{len(pitches):,} pitches, {len(bad)} outside 3-2 "
        f"({rate * 100:.4f}%, source inconsistency, tolerance "
        f"{COUNT_ANOMALY_TOLERANCE * 100:.2f}%)",
        _cap(offenders),
    )


def _check_outs_before(plate_appearances: pd.DataFrame) -> Check:
    """A plate appearance cannot begin with the side already retired."""
    bad = plate_appearances[plate_appearances["outs_before"] > 2]
    offenders = [f"{r['game_pk']}/{r['at_bat_index']}" for r in bad.head(5).to_dict("records")]
    return Check(
        "outs_before_under_three",
        bad.empty,
        f"{len(plate_appearances):,} plate appearances, {len(bad)} with 3+ outs",
        _cap(offenders),
    )


def _check_half_inning_starts(plate_appearances: pd.DataFrame) -> Check:
    """Every half inning opens with the bases empty and nobody out."""
    firsts = (
        plate_appearances.sort_values("at_bat_index")
        .groupby(["game_pk", "inning", "half_inning"], as_index=False)
        .first()
    )
    bad = firsts[(firsts["outs_before"] != 0) | (firsts["base_state_before"] != "___")]
    offenders = [
        f"{r['game_pk']} inn{r['inning']} {r['half_inning']}"
        for r in bad.head(5).to_dict("records")
    ]
    return Check(
        "half_innings_start_clean",
        bad.empty,
        f"{len(firsts):,} half innings, {len(bad)} starting dirty",
        _cap(offenders),
    )


def _check_statcast_keys(statcast: pd.DataFrame) -> Check:
    """Every tracked Statcast pitch has a unique realigned key.

    A duplicate would attach two different sets of expected stats to one
    pitch, and whichever the merge happened to keep would be arbitrary.
    """
    tracked = statcast[statcast["tracked_pitch_number"].notna()]
    keys = ["game_pk", "at_bat_index", "tracked_pitch_number"]
    duplicated = tracked[tracked.duplicated(keys, keep=False)]
    offenders = [
        f"{int(r['game_pk'])}/{int(r['at_bat_index'])}/{int(r['tracked_pitch_number'])}"
        for r in duplicated.head(5).to_dict("records")
    ]
    return Check(
        "statcast_keys_unique",
        duplicated.empty,
        f"{len(tracked):,} tracked pitches, {len(duplicated)} duplicate keys",
        _cap(offenders),
    )


def _check_statcast_join(
    pitches: pd.DataFrame, games: pd.DataFrame, statcast: pd.DataFrame
) -> Check:
    """Every pitch on a day Statcast covers should carry Statcast columns.

    Scoped to covered days rather than the whole season, because a partial
    backfill is a normal state and must not read as a broken join. Within a
    covered day the expectation is total: Savant and GUMBO see the same
    pitches, and anything short of full coverage means the realignment is off.
    """
    if "statcast_matched" not in pitches.columns:
        return Check(
            "statcast_join_coverage",
            False,
            "silver pitches carry no Statcast columns; rebuild silver",
        )

    covered_games = set(statcast["game_pk"].dropna().astype("int64"))
    scoped = pitches[pitches["game_pk"].isin(covered_games)]
    if scoped.empty:
        return Check("statcast_join_coverage", True, "no covered games yet")

    matched = int(scoped["statcast_matched"].astype(bool).sum())
    rate = matched / len(scoped)
    missing = scoped[~scoped["statcast_matched"].astype(bool)]
    offenders = [
        f"{int(r['game_pk'])}/{int(r['at_bat_index'])}/{int(r['pitch_number'])}"
        for r in missing.head(5).to_dict("records")
    ]
    _ = games
    return Check(
        "statcast_join_coverage",
        rate >= 0.999,
        f"{matched:,}/{len(scoped):,} pitches on covered days joined "
        f"({rate * 100:.3f}%), {len(covered_games)} games covered",
        _cap(offenders),
    )


SPEED_TOLERANCE_MPH = 0.7
"""How far the two sources' release speeds may differ on the same pitch.

They are separate processing pipelines over the same tracking data. Across the
2026 season they agree to within 0.1 mph on all but five of 660,007 pitches,
and those five top out at 0.6 -- same call, same spin rate, same pitch type,
just a different rounding of the same measurement.

Set above that, because a tighter bound fails on pipeline noise rather than on
anything wrong. The real tripwire for a bad join is the call-code check below:
it is categorical, so a mis-join shows up immediately even between two
fastballs a tenth of a mile per hour apart.

Applied after removing the season's own median gap. In 2015 and 2016 the feed's
speed sits 0.6 mph below Savant's on every pitch (5th to 95th percentile -0.7 to
-0.5, r 0.9994), consistent with the feed reporting the older system's speed at
50 ft and Savant the speed at release; from 2017 the median gap is exactly zero.
A constant offset is two definitions of speed, not a wrong join.
"""

SPEED_MISMATCH_RATE = 1e-4
"""Share of pitches allowed off by more than the tolerance once centred.

A tracking glitch in one source is a real, rare event: 14 pitches of 700,546 in
2015 read 40-44 mph in the feed against 82-97 in Savant, every one with the same
call in both. The failure this check exists for is a numbering slip, which
mis-joined 7 of 4,468 pitches (0.16%) on the day it was found -- sixteen times
this rate.
"""

CALL_CODE_TO_DESCRIPTION: dict[str, str] = {
    "B": "ball",
    "*B": "blocked_ball",
    "C": "called_strike",
    "S": "swinging_strike",
    "W": "swinging_strike_blocked",
    "F": "foul",
    "T": "foul_tip",
    "L": "foul_bunt",
    "O": "bunt_foul_tip",
    "M": "missed_bunt",
    "H": "hit_by_pitch",
    "P": "pitchout",
    "Q": "swinging_pitchout",
    "R": "foul_pitchout",
    "X": "hit_into_play",
    "D": "hit_into_play",
    "E": "hit_into_play",
    "I": "intent_ball",
    "Z": "hit_into_play",
}
"""How GUMBO's call code and Savant's description name the same event.

Derived from the 2026 season, where the two vocabularies agree on every one of
660,373 joined pitches with no cross-contamination at all. That makes it a
sharp join check: the two sources describe the same pitch or they do not.

``I`` is the thrown intentional ball, 6,602 of them across 2015 and 2016. From
2017 an intentional walk is awarded without a pitch, so a mapping built from
2026 had never seen one.

``Z`` appears once in twelve seasons (448989, 2016, a sacrifice fly off a
position player throwing 52 mph). The feed describes it "In play, run(s)", word
for word the description of ``E``.
"""


def _check_cross_source_speed(pitches: pd.DataFrame) -> Check:
    """GUMBO and Savant must report the same speed for the same pitch.

    The strongest available check on the realignment. Both sources measure
    release speed independently, so a pitch whose two speeds disagree is a
    pitch the join put together wrongly -- and a mis-join would show up as
    whole miles per hour, not hundredths.
    """
    if "sc_release_speed" not in pitches.columns:
        return Check(
            "cross_source_speed_agrees",
            False,
            "silver pitches carry no Savant speed; rebuild silver",
        )

    both = pitches[pitches["start_speed_mph"].notna() & pitches["sc_release_speed"].notna()]
    if both.empty:
        return Check("cross_source_speed_agrees", True, "no overlapping pitches yet")

    signed = pd.to_numeric(both["start_speed_mph"], errors="coerce") - pd.to_numeric(
        both["sc_release_speed"], errors="coerce"
    )
    offset = float(signed.median())
    gap = (signed - offset).abs()
    bad = both[gap > SPEED_TOLERANCE_MPH]
    offenders = [
        f"{int(r['game_pk'])}/{int(r['at_bat_index'])}/{int(r['pitch_number'])}"
        for r in bad.head(5).to_dict("records")
    ]
    return Check(
        "cross_source_speed_agrees",
        len(bad) <= SPEED_MISMATCH_RATE * len(both),
        f"{len(both):,} pitches compared, median offset {offset:+.2f} mph; {len(bad)} differ "
        f"from it by more than {SPEED_TOLERANCE_MPH} mph (max {gap.max():.3f})",
        _cap(offenders),
    )


def _check_cross_source_calls(pitches: pd.DataFrame) -> Check:
    """The two sources must name the same event for the same pitch.

    Sharper than comparing speeds. Two adjacent fastballs can be a tenth of a
    mile per hour apart, so a mis-join between them slips under any sane speed
    tolerance -- but one is a ball and the other a called strike, and that
    never slips.

    A pair outside the mapping is either a bad join or a vocabulary either
    source has gained, and both want a person looking.
    """
    if "sc_description" not in pitches.columns:
        return Check(
            "cross_source_calls_agree",
            False,
            "silver pitches carry no Savant description; rebuild silver",
        )

    both = pitches[pitches["call_code"].notna() & pitches["sc_description"].notna()]
    if both.empty:
        return Check("cross_source_calls_agree", True, "no overlapping pitches yet")

    expected = both["call_code"].map(CALL_CODE_TO_DESCRIPTION)
    unknown = both[expected.isna()]
    disagree = both[expected.notna() & (expected != both["sc_description"])]

    offenders = [
        f"{int(r['game_pk'])}/{int(r['at_bat_index'])}/{int(r['pitch_number'])} "
        f"{r['call_code']} vs {r['sc_description']}"
        for r in pd.concat([disagree, unknown]).head(5).to_dict("records")
    ]
    return Check(
        "cross_source_calls_agree",
        disagree.empty and unknown.empty,
        f"{len(both):,} pitches compared, {len(disagree)} disagree, "
        f"{len(unknown)} with an unmapped call code",
        _cap(offenders),
    )


DENSITY_MIN_KG_M3 = 0.85
DENSITY_MAX_KG_M3 = 1.35
"""Plausible bounds for humid air density at a major league park.

Coors Field sits near 0.98 and sea-level parks on a cold night reach 1.27. A
value outside this range means an input was not converted at the boundary --
the classic one being sea-level pressure used where station pressure belongs,
which at Coors would read about 1.17 instead of 0.98.
"""


def _check_air_density_range(conditions: pd.DataFrame) -> Check:
    """Air density has to be physically possible.

    The failure this catches is not a wild number. It is sea-level pressure
    used where station pressure belongs, which produces a perfectly
    reasonable-looking density that is wrong by 19% at altitude.
    """
    values = conditions["obs_air_density_kg_m3"].dropna()
    if values.empty:
        return Check("air_density_in_range", True, "no densities computed yet")

    bad = values[(values < DENSITY_MIN_KG_M3) | (values > DENSITY_MAX_KG_M3)]
    return Check(
        "air_density_in_range",
        bad.empty,
        f"{len(values):,} games, {len(bad)} outside "
        f"{DENSITY_MIN_KG_M3}-{DENSITY_MAX_KG_M3} kg/m3 "
        f"(observed {values.min():.3f} to {values.max():.3f})",
        _cap([f"{v:.3f}" for v in bad.head(5)]),
    )


def _check_density_tracks_elevation(conditions: pd.DataFrame) -> Check:
    """The highest park must have the thinnest air.

    A direct test that station pressure was used. With sea-level pressure the
    elevation signal disappears entirely and every park looks alike.
    """
    by_park = (
        conditions.dropna(subset=["obs_air_density_kg_m3", "park_id"])
        .groupby("park_id")["obs_air_density_kg_m3"]
        .mean()
        .sort_values()
    )
    if len(by_park) < 5:
        return Check("density_tracks_elevation", True, "too few parks to rank")

    thinnest = str(by_park.index[0])
    spread = float(by_park.iloc[-1] - by_park.iloc[0])
    return Check(
        "density_tracks_elevation",
        thinnest == "coors_field" and spread > 0.15,
        f"thinnest air at {thinnest} ({by_park.iloc[0]:.3f}), "
        f"densest {by_park.index[-1]} ({by_park.iloc[-1]:.3f}), spread {spread:.3f}",
    )


def _check_carry_index_reference(conditions: pd.DataFrame) -> Check:
    """A standard day at a park's own elevation must index to exactly 100.

    Replaces an older check that every park averaged 100 across the season.
    That was true by construction while the denominator WAS the park's
    seasonal mean, and it is false by design now the denominator is a standard
    day -- a reliably windy or warm park should read above 100 on average,
    because it genuinely carries better than a standard day there.

    What must still hold is the definition itself, checked here at several
    elevations spanning the league, and the absence of the elevation signal
    the park-relative form exists to remove.
    """
    from mlb_env_bot.physics.carry import (
        carry_index as index_of,
    )
    from mlb_env_bot.physics.carry import (
        fly_reference_ball,
        standard_carry_ft,
        standard_density_at_elevation,
    )

    worst = 0.0
    for elevation in (0.0, 200.0, 800.0, 1580.0):
        flight = fly_reference_ball(standard_density_at_elevation(elevation), 0.0, 0.0)
        value = index_of(flight.distance_ft, standard_carry_ft(elevation))
        worst = max(worst, abs(value - 100.0))

    detail = f"standard day reproduces 100 to {worst:.6f} across 0-1580 m"

    frame = conditions.dropna(subset=["env_carry_index", "elevation_m"])
    if len(frame) > 100:
        elevation_r = float(frame["env_carry_index"].corr(frame["elevation_m"]))
        detail += f"; index vs elevation r={elevation_r:+.3f} (wants ~0)"
    else:
        elevation_r = 0.0

    return Check(
        "carry_index_reference",
        worst < 1e-9 and abs(elevation_r) < 0.25,
        detail,
    )


def _check_carry_responds_to_conditions(conditions: pd.DataFrame) -> Check:
    """Thin air and a tailwind must both carry the ball further.

    Two signs fixed by physics. Getting either backwards would invert the
    whole project's central relationship, and a correlation is the cheapest
    way to catch it.
    """
    frame = conditions.dropna(
        subset=["env_carry_index", "env_air_density_kg_m3", "env_wind_out_to_center_mph"]
    )
    if len(frame) < 100:
        return Check("carry_responds_to_conditions", True, "too few games")

    wind_r = float(frame["env_carry_index"].corr(frame["env_wind_out_to_center_mph"]))

    calm = frame[frame["env_wind_out_to_center_mph"].abs() < 2.0]
    density_r = (
        float(calm["env_carry_index"].corr(calm["env_air_density_kg_m3"]))
        if len(calm) > 100
        else float("nan")
    )

    return Check(
        "carry_responds_to_conditions",
        density_r < -0.2 and wind_r > 0.2,
        f"{len(frame):,} games: carry vs wind out to centre r={wind_r:+.3f} "
        f"(must be positive); on {len(calm):,} calm games, carry vs air "
        f"density r={density_r:+.3f} (must be negative)",
    )


def _check_forecast_and_observation_differ(conditions: pd.DataFrame) -> Check:
    """Forecast and observation must not be the same column twice.

    If they were identical, the forecast endpoint would be returning
    reanalysis and every backtest would be scoring the model on information it
    did not have. Reporting the spread makes that visible.
    """
    both = conditions.dropna(subset=["obs_temp_f", "fc_temp_f"])
    if both.empty:
        return Check("forecast_differs_from_observation", True, "no overlap yet")

    gap = (both["obs_temp_f"] - both["fc_temp_f"]).abs()
    identical = float((gap < 0.01).mean())
    return Check(
        "forecast_differs_from_observation",
        identical < 0.5,
        f"{len(both):,} games, mean |forecast - observed| {gap.mean():.2f}F, "
        f"{identical * 100:.1f}% identical",
    )


def _check_weather_agrees_with_mlb(conditions: pd.DataFrame, games: pd.DataFrame) -> Check:
    """Open-Meteo and MLB's own reported weather must agree.

    Two entirely unrelated sources: a reanalysis grid cell, and whatever the
    press box wrote down. Agreement on temperature is the cheapest check that
    the right park, the right day and the right hour were joined.
    """
    merged = _merge_from_games(conditions, games, ["temp_f", "roof_state"])
    open_air = merged[
        (merged["roof_state"] == "open_air")
        & merged["temp_f"].notna()
        & merged["obs_temp_f"].notna()
    ]
    if len(open_air) < 50:
        return Check("weather_agrees_with_mlb", True, "too few open-air games to compare")

    gap = (open_air["temp_f"] - open_air["obs_temp_f"]).abs()
    median = float(gap.median())
    return Check(
        "weather_agrees_with_mlb",
        median < 5.0,
        f"{len(open_air):,} open-air games, median temperature gap "
        f"{median:.2f}F, 90% within {gap.quantile(0.9):.1f}F",
    )


WIND_SIGN_FLOOR = 0.80
"""Minimum agreement on whether the wind blows out or in, on meaningful wind.

Measured only where MLB's own component is at least 2 mph. Below that its
sign is noise -- across the season those games average 0.03 mph, so the
direction is arbitrary and agreement there means nothing.
"""


def _check_wind_agrees_with_mlb(conditions: pd.DataFrame, games: pd.DataFrame) -> Check:
    """Two independent routes to the same park-relative wind must agree.

    MLB states the direction in park terms directly -- "Out To CF". We get
    there the long way: a compass bearing from Open-Meteo, resolved onto the
    park's axis using the bearing from the stadium table. Agreement therefore
    tests the bearing, the wind resolution and both weather sources at once,
    and it is the only end-to-end check on the field the whole project pivots
    on.
    """
    merged = conditions.merge(
        games[["game_pk", "wind_out_to_center_mph"]],
        on="game_pk",
        how="inner",
        suffixes=("", "_mlb"),
    )
    usable = merged[
        (merged["roof_state"] == "open_air")
        & merged["obs_wind_out_to_center_mph"].notna()
        & merged["wind_out_to_center_mph"].notna()
        & (merged["wind_out_to_center_mph"].abs() >= 2.0)
    ]
    if len(usable) < 50:
        return Check("wind_agrees_with_mlb", True, "too few comparable games")

    ours = usable["obs_wind_out_to_center_mph"]
    theirs = usable["wind_out_to_center_mph"]
    agree = float((np.sign(ours) == np.sign(theirs)).mean())
    correlation = float(ours.corr(theirs))

    return Check(
        "wind_agrees_with_mlb",
        agree >= WIND_SIGN_FLOOR,
        f"{len(usable):,} games with wind of 2 mph or more: "
        f"{agree * 100:.1f}% agree on out versus in, correlation {correlation:.3f}",
    )


def _check_park_join(games: pd.DataFrame, table_venues: set[int] | None = None) -> Check:
    """Every game at a venue in the stadium table resolves to its park.

    A game at a venue the table does not hold -- the Oakland Coliseum before
    2025, a club's temporary home -- has a null park by design and drops out
    of every park-relative feature. That is listed, not failed: the table is
    hand-verified and grows only when someone verifies a venue. A venue the
    table DOES hold arriving without a park is a broken join, and fails.
    """
    unmatched = games[games["park_id"].isna()]
    known = table_venues or set()
    broken = unmatched[unmatched["venue_id"].isin(known)] if known else unmatched
    absent = (
        unmatched[~unmatched["venue_id"].isin(known)]
        .groupby(["venue_id", "venue_name"], dropna=False)
        .size()
        .sort_values(ascending=False)
    )
    details = [
        f"{r['game_pk']} venue {r['venue_id']} BROKEN JOIN"
        for r in broken.head(5).to_dict("records")
    ]
    details += [
        f"not in the stadium table: {r['venue_name']} (venue {r['venue_id']}), {r['games']} games"
        for r in absent.rename("games").reset_index().to_dict("records")
    ]
    return Check(
        "every_game_has_a_park",
        broken.empty,
        f"{len(games):,} games; {len(broken)} broken joins; "
        f"{int(absent.sum()) if len(absent) else 0} at venues the table does not hold",
        _cap(details),
    )


def _check_wind_parsed(games: pd.DataFrame) -> Check:
    """Every published wind string parsed."""
    published = games[games["wind_raw"].notna() & (games["wind_raw"] != "")]
    unparsed = published[~published["wind_parsed"].astype(bool)]
    offenders = [f"{r['game_pk']}: {r['wind_raw']!r}" for r in unparsed.head(5).to_dict("records")]
    return Check(
        "wind_strings_parse",
        unparsed.empty,
        f"{len(published):,} strings, {len(unparsed)} unparseable",
        _cap(offenders),
    )


def _check_roof_certainty(games: pd.DataFrame) -> Check:
    """Report how many roof states rest on indirect evidence.

    Never a failure. A retractable park with a sky condition and no wind is
    genuinely ambiguous, and the honest answer is to count them rather than
    assert one way (CLAUDE.md: a roof is never assumed open).
    """
    uncertain = games[games["roof_state"].notna() & ~games["roof_state_certain"].astype(bool)]
    return Check(
        "roof_state_certainty",
        True,
        f"{len(uncertain)} of {len(games):,} games have an uncertain roof state",
        _cap([str(r["game_pk"]) for r in uncertain.head(5).to_dict("records")]),
    )


def challenge_summary(settings: Settings | None = None) -> pd.DataFrame:
    """Season-level ABS challenge outcomes, by who challenged.

    The headline 2026 statistic and the first thing worth looking at once a
    season is parsed.
    """
    challenges = read_table("silver", "challenges", settings or get_settings())
    if challenges.empty:
        return pd.DataFrame()

    grouped = (
        challenges.groupby("challenger_role")
        .agg(
            challenges=("is_overturned", "size"),
            overturned=("is_overturned", "sum"),
        )
        .reset_index()
    )
    grouped["success_rate"] = (grouped["overturned"] / grouped["challenges"]).round(4)
    grouped["allotment"] = CHALLENGE_ALLOTMENT
    return grouped


def _check_closed_roof_has_no_wind(conditions: pd.DataFrame) -> Check:
    """A closed roof must exclude the wind from the playing environment.

    The control group. Open-Meteo measures the sky above the stadium, and
    under a closed roof the ball is indoors underneath it, so the outdoor wind
    is not what the ball flew through. Before the correction these games
    carried an outdoor wind with a 5.2 mph standard deviation, and the xHR
    model was free to learn a wind effect from games the roof had sealed.

    The catalog names closed-roof games as the control group precisely so this
    is checked rather than assumed.
    """
    closed = conditions[conditions["roof_state"].isin(CLOSED_ROOF_STATES)]
    if closed.empty:
        return Check("closed_roof_has_no_wind", True, "no closed-roof games")

    out_wind = closed["env_wind_out_to_center_mph"].abs().max()
    cross_wind = closed["env_wind_cross_l_to_r_mph"].abs().max()
    worst = float(max(out_wind or 0.0, cross_wind or 0.0))
    open_air = conditions[~conditions["roof_state"].isin(CLOSED_ROOF_STATES)]
    open_sd = float(open_air["env_wind_out_to_center_mph"].std())

    return Check(
        "closed_roof_has_no_wind",
        worst == 0.0,
        f"{len(closed):,} closed-roof games carry at most {worst:.3f} mph of "
        f"playing-environment wind, against a {open_sd:.2f} mph standard "
        "deviation open-air",
    )


def _check_indoor_temperature_is_controlled(conditions: pd.DataFrame) -> Check:
    """Indoor temperature must look climate controlled, not like the sky.

    A stadium with the roof shut holds about 72F whatever the weather outside
    is doing. If the playing-environment temperature under a closed roof still
    swings with the season, the correction did not take and the outdoor
    reading is still being used.
    """
    closed = conditions[conditions["roof_state"].isin(CLOSED_ROOF_STATES)]
    if closed.empty or "env_temp_f" not in closed.columns:
        return Check("indoor_temperature_controlled", True, "no closed-roof games")

    indoor_sd = float(pd.to_numeric(closed["env_temp_f"], errors="coerce").std())
    outdoor_sd = float(pd.to_numeric(closed["obs_temp_f"], errors="coerce").std())

    return Check(
        "indoor_temperature_controlled",
        indoor_sd < outdoor_sd / 2,
        f"{len(closed):,} closed-roof games: indoor temperature varies by "
        f"{indoor_sd:.2f}F against {outdoor_sd:.2f}F outside the roof",
    )


def _check_pitch_event_grain_partitions(pitch_event: pd.DataFrame, silver_rows: int) -> Check:
    """Every pitch is taken or swung at, never both and never neither.

    The two component models built on this table split it between them, so an
    overlap would train both on the same rows and a gap would silently drop
    pitches from the season. Hit by pitch, pitchout and the intentional-ball
    codes are the deliberate remainder: the batter neither offered nor was the
    location judged.
    """
    both = int((pitch_event["is_taken"] & pitch_event["is_swing"]).sum())
    neither = int((~pitch_event["is_taken"] & ~pitch_event["is_swing"]).sum())
    share = neither / len(pitch_event) if len(pitch_event) else 0.0

    return Check(
        "pitch_event_grain_partitions",
        both == 0 and len(pitch_event) == silver_rows and share < 0.01,
        f"{len(pitch_event):,} pitches against {silver_rows:,} in silver; "
        f"{both} both taken and swung at, {neither:,} neither "
        f"({share * 100:.2f}%, hit batsmen and pitchouts)",
    )


def _check_called_strike_tracks_the_zone(pitch_event: pd.DataFrame) -> Check:
    """A taken pitch in the zone must be called a strike far more often.

    The cheapest possible check that location and call were joined to the same
    pitch. If a mis-join ever put one pitch's call against another's location,
    this collapses toward the base rate immediately.
    """
    taken = pitch_event[pitch_event["is_taken"] & pitch_event["in_abs_zone"].notna()]
    if len(taken) < 1000:
        return Check("called_strike_tracks_the_zone", True, "too few taken pitches")

    inside = float(taken[taken["in_abs_zone"]]["is_called_strike"].mean())
    outside = float(taken[~taken["in_abs_zone"]]["is_called_strike"].mean())

    return Check(
        "called_strike_tracks_the_zone",
        inside > 0.8 and outside < 0.2,
        f"{len(taken):,} taken pitches: called a strike {inside * 100:.1f}% of "
        f"the time inside the ABS zone against {outside * 100:.1f}% outside",
    )


def _check_contact_tracks_the_zone(pitch_event: pd.DataFrame) -> Check:
    """A swing at a pitch in the zone must make contact more often.

    Weaker than the called-strike check by design -- batters do hit pitches off
    the plate -- but the sign is not in doubt, and an inverted one would mean
    the swing and location columns disagree about which pitch they describe.
    """
    swings = pitch_event[pitch_event["is_swing"] & pitch_event["in_abs_zone"].notna()]
    if len(swings) < 1000:
        return Check("contact_tracks_the_zone", True, "too few swings")

    inside = float(swings[swings["in_abs_zone"]]["is_contact"].mean())
    outside = float(swings[~swings["in_abs_zone"]]["is_contact"].mean())

    return Check(
        "contact_tracks_the_zone",
        inside > outside,
        f"{len(swings):,} swings: contact on {inside * 100:.1f}% inside the "
        f"ABS zone against {outside * 100:.1f}% outside",
    )


def _check_batted_ball_outcomes_partition(gold: pd.DataFrame) -> Check:
    """A batted ball is a home run, an out, or a baserunner. Never two.

    The xHR and field-out models divide this grain between them, and the
    field-out model excludes home runs so the two do not overlap. If a row
    could be both, L2 would count the same ball twice when it composed them.
    """
    if "is_field_out" not in gold.columns:
        return Check("batted_ball_outcomes_partition", True, "field out not built")

    both = int((gold["is_home_run"] & gold["is_field_out"]).sum())
    neither = int((~gold["is_home_run"] & ~gold["is_field_out"]).sum())
    outs = int(gold["is_field_out"].sum())

    return Check(
        "batted_ball_outcomes_partition",
        both == 0,
        f"{len(gold):,} batted balls: {int(gold['is_home_run'].sum()):,} home "
        f"runs, {outs:,} outs, {neither:,} reached; {both} scored as both",
    )


def _check_within_park_carry_effect(gold: pd.DataFrame) -> Check:
    """Thin air must raise the home run rate WITHIN a park, not just across.

    The comparison the simulator has to reproduce, and the one that is easy to
    get wrong by pooling. Across all parks the relationship is attenuated,
    because high-carry games are not evenly distributed between parks and park
    identity carries its own much larger effect -- Coors is thin every day.

    Comparing each park to itself removes that. Each park's top fifth of
    carry against its own bottom fifth, averaged across parks, is the clean
    marginal, and it is what an L2 condition sweep should land on.

    Recorded as a check rather than a note because it is the number the
    simulator is validated against: if this moves, the sweep is measuring
    something else.
    """
    frame = gold.dropna(subset=["env_carry_index", "park_id"])
    if len(frame) < 10_000:
        return Check("within_park_carry_effect", True, "too few batted balls")

    low_rates, high_rates, spans = [], [], []
    for _, block in frame.groupby("park_id", observed=True):
        if len(block) < 2000:
            continue
        low = block[block["env_carry_index"] <= block["env_carry_index"].quantile(0.2)]
        high = block[block["env_carry_index"] >= block["env_carry_index"].quantile(0.8)]
        if len(low) < 200 or len(high) < 200:
            continue
        low_rates.append(float(low["is_home_run"].mean()))
        high_rates.append(float(high["is_home_run"].mean()))
        spans.append(float(high["env_carry_index"].mean() - low["env_carry_index"].mean()))

    if len(low_rates) < 10:
        return Check("within_park_carry_effect", True, "too few parks")

    low_mean = float(np.mean(low_rates))
    high_mean = float(np.mean(high_rates))
    ratio = high_mean / low_mean if low_mean else float("nan")

    return Check(
        "within_park_carry_effect",
        high_mean > low_mean,
        f"{len(low_rates)} parks, each against itself: home run rate "
        f"{low_mean:.4f} in the calmest fifth against {high_mean:.4f} in the "
        f"thinnest, a ratio of {ratio:.2f} over {np.mean(spans):.1f} carry points",
    )


def _check_pregame_flags_separate_outcomes(gold: pd.DataFrame, conditions: pd.DataFrame) -> Check:
    """Games flagged on the FORECAST must actually differ once played.

    The end-to-end test of the whole project, and the only one that uses
    nothing but information available before first pitch. Every layer is in
    it: the Phase 1 bearing, the Phase 4 forecast, the Phase 6 engine that
    turns air into a carry index, and the Phase 11 percentile that decides
    what counts as extreme.

    Park-adjusted, because flags are not spread evenly across parks. Closed
    roofs are excluded -- a shut roof voids a flag rather than falsifying it.

    A failure here does not mean a bug in one place. It means the chain from
    forecast to outcome has come apart somewhere, and it is the check most
    worth keeping honest.

    The L3 import is deliberately inside the function. This module sits below
    the anomaly layer, and importing it at module scope would make the parse
    package depend on L3 -- the layering is kept by the placement of this
    import.
    """
    from mlb_env_bot.anomaly.flags import flag_games, flag_outcome_separation

    report = flag_games(conditions)
    if report.flags.empty:
        return Check("pregame_flags_separate_outcomes", True, "no flags issued")

    separation = flag_outcome_separation(report.flags, gold, conditions)
    if "z" not in separation:
        return Check("pregame_flags_separate_outcomes", True, "too few flags to compare")

    difference = separation["difference_home_runs_per_game"]
    z = separation["z"]

    return Check(
        "pregame_flags_separate_outcomes",
        difference > 0 and z > 2.0,
        f"{separation['high_flag_games']:.0f} games flagged as carrying "
        f"averaged {separation['high_home_runs_vs_park']:+.2f} home runs "
        f"against their park, {separation['low_flag_games']:.0f} flagged as "
        f"holding up averaged {separation['low_home_runs_vs_park']:+.2f}; "
        f"a gap of {difference:+.2f} per game at z={z:.2f}, from forecast "
        "data alone",
    )


def _check_player_team_is_stable(batter_game: pd.DataFrame) -> Check:
    """A batter should appear on one team in a season, or two if he was traded.

    Within a season, not across a career: across twelve seasons nearly half of
    all batters have played for more than one club, and that is free agency.

    The cheapest check on an identity join, and it caught a real bug. Taking
    the team from the posted lineup looked reasonable and covered only 84.5%
    of batter-games -- pinch hitters and call-ups are not in the lineup -- and
    every miss fell through to the OPPOSING team. It put 89% of batters on
    more than one team, some on five, while reporting 100% coverage.

    Deriving the side from the half-inning the player appeared in has no such
    hole: a batter in the top of an inning is on the away side by the rules of
    the game.
    """
    if batter_game.empty or "team_abbr" not in batter_game.columns:
        return Check("player_team_is_stable", True, "no identities attached")

    if "season" not in batter_game.columns:
        return Check("player_team_is_stable", False, "batter-games carry no season to group by")
    teams = batter_game.groupby(["batter_id", "season"], observed=True)["team_abbr"].nunique()
    multiple = float((teams > 1).mean())
    coverage = float(batter_game["team_abbr"].notna().mean())

    return Check(
        "player_team_is_stable",
        multiple < 0.20 and coverage > 0.95,
        f"{len(teams):,} batter-seasons, {multiple * 100:.1f}% on more than one team "
        f"(trades), team known for {coverage * 100:.1f}% of batter-games",
    )


PLACEBO_COLUMNS: tuple[tuple[str, str], ...] = (
    ("surface", "playing surface"),
    ("if_fielding_alignment", "infield alignment"),
)
"""Conditions the catalog declares cannot affect carry.

Surface changes how a ground ball hops and alignment changes where a batted
ball has to go to be a hit; neither can touch a ball in the air. The catalog
has said so since Phase 0 and nothing checked it until now, which left the
exit-velocity placebo doing all the work alone.

Foul territory is the third declared placebo and is absent here because it was
never sourced -- it is null in every row, so there is nothing to test.
"""


def _check_declared_placebos_stay_flat(gold: pd.DataFrame) -> Check:
    """Carry must not vary across conditions that cannot affect it.

    A placebo that is declared and never measured is a comment. These compare
    the carry index across the levels of each placebo and require the spread
    to be small next to the index's own variation.

    A failure does NOT mean turf carries better than grass. It means carry has
    picked up something correlated with the placebo -- which parks have turf,
    which teams shift -- and the index is describing the park rather than the
    air.
    """
    frame = gold.dropna(subset=["env_carry_index"])
    if len(frame) < 5_000:
        return Check("declared_placebos_stay_flat", True, "too few batted balls")

    spread = float(frame["env_carry_index"].std())
    findings: list[str] = []
    worst = 0.0

    for column, label in PLACEBO_COLUMNS:
        if column not in frame.columns:
            continue
        groups = frame.groupby(column, observed=True)["env_carry_index"]
        means = groups.mean()[groups.size() >= 500]
        if len(means) < 2:
            continue
        gap = float(means.max() - means.min())
        worst = max(worst, gap / spread)
        findings.append(f"{label} {gap:.2f} pts across {len(means)} levels")

    if not findings:
        return Check("declared_placebos_stay_flat", True, "no placebo columns present")

    return Check(
        "declared_placebos_stay_flat",
        worst < 0.5,
        f"carry index varies by at most {worst:.2f} of its own {spread:.2f}-point "
        f"standard deviation across declared placebos: " + ", ".join(findings),
    )


def _check_engine_reproduces_home_run_distance(gold: pd.DataFrame) -> Check:
    """The engine's absolute distance bias, bounded rather than zeroed.

    Phase 19 fitted the unmeasured low-speed drag against measured home run
    distances and this check required the mean error inside 5 ft. Phase 20
    withdrew that fit: the flights it was fitted on all carried a spray angle,
    and the Magnus vector was wrong off-axis, so the parameter was absorbing
    missing lift rather than measuring drag. With the physics corrected and
    drag held at its physical anchor, the engine runs about 19 ft long -- the
    same order as the 15-to-20 ft Phase 6 reported before the fit existed.

    So this no longer asserts an unbiased mean, which the engine cannot
    honour with physically anchored drag. It bounds the bias instead, so a
    regression that doubles it is still caught, and the property the project
    actually relies on is checked separately by
    `_check_carry_index_survives_the_drag_assumption`.

    Statcast projects a home run's distance to field level, which is the
    quantity the integrator computes; a caught fly ball's distance is where
    the glove was, several feet short, so only home runs are comparable.

    A drift here means the coefficient no longer describes the ball, which
    would happen quietly if the season changed or the fit were disturbed.
    """
    from mlb_env_bot.calibration.drag_fit import MIN_DISTANCE_FT, predicted_distances

    needed = {
        "is_home_run",
        "total_distance_ft",
        "launch_speed_mph",
        "launch_angle_deg",
        "spray_angle_deg",
        "env_air_density_kg_m3",
    }
    if not needed <= set(gold.columns):
        return Check("engine_reproduces_distance", True, "distance not available")

    flights = gold[gold["is_home_run"]].dropna(subset=sorted(needed))
    flights = flights[flights["total_distance_ft"] >= MIN_DISTANCE_FT]
    if len(flights) < 500:
        return Check("engine_reproduces_distance", True, "too few home runs")

    sample = flights.sample(min(600, len(flights)), random_state=17)
    predicted = predicted_distances(sample, CD_LOW_SPEED_RISE)
    observed = sample["total_distance_ft"].to_numpy()
    bias = float(np.nanmean(predicted - observed))
    median = float(np.nanmedian(np.abs(predicted - observed)))

    return Check(
        "engine_distance_bias_is_bounded",
        abs(bias) < 30.0,
        f"{len(sample):,} home runs re-flown: mean error {bias:+.2f} ft "
        f"(long, as expected with physically anchored drag), median absolute "
        f"error {median:.1f} ft. Per-ball scatter is backspin, which is not "
        "published. Absolute distance from this engine is NOT reportable; the "
        "index is.",
    )


def _check_pitch_event_keeps_both_sides(pitch_event: pd.DataFrame) -> Check:
    """A pitch has a batter and a pitcher, and both clubs must survive the join.

    Both rolling tables carry `player_name` and `team_abbr`, and the join lets
    the right-hand frame win on a shared name -- so attaching pitchers second
    silently replaced the batter's club with the pitcher's. Nothing failed:
    the column was populated, plausible, and wrong, and downstream a batter's
    "opponent" resolved to his own team.

    The two clubs must also DIFFER on essentially every pitch, which is the
    check that would have caught it. A pitcher does not face his own lineup.
    """
    needed = {"batter_team_abbr", "pitcher_team_abbr"}
    if pitch_event.empty or not needed <= set(pitch_event.columns):
        return Check(
            "pitch_event_keeps_both_sides",
            False,
            f"pitch_event is missing {sorted(needed - set(pitch_event.columns))}",
        )

    both = pitch_event.dropna(subset=sorted(needed))
    if both.empty:
        return Check("pitch_event_keeps_both_sides", True, "no populated rows")

    same = float((both["batter_team_abbr"] == both["pitcher_team_abbr"]).mean())
    return Check(
        "pitch_event_keeps_both_sides",
        same < 0.001,
        f"{len(both):,} pitches carry both clubs; {same * 100:.3f}% show the "
        "batter and pitcher on the same one",
    )


def _check_profile_matches_its_definition(
    profile: pd.DataFrame, pitch_event: pd.DataFrame
) -> Check:
    """The vectorised aggregate must equal the per-slice definition.

    `metrics_for` is the specification, one slice at a time. `_prepare` and
    `_finalise` are the fast path that actually builds the table -- six
    seconds against ten-plus minutes -- and nothing else forces them to agree.
    This is the same two-implementations arrangement as `features/rolling.py`
    against `features/build.py`, for the same reason.
    """
    from mlb_env_bot.features.pitch_profile import metrics_for

    pooled = profile[
        (profile["role"] == "batter")
        & (profile["hand_split"] == "all")
        & (profile["pitch_type"] == "all")
        & (profile["loc_grain"] == "all")
    ]
    if pooled.empty:
        return Check("profile_matches_definition", False, "no pooled batter rows to check")

    sample = pooled.sort_values("pitches", ascending=False).head(25)
    metrics = (
        "pitches",
        "swings",
        "whiffs",
        "bip",
        "barrels",
        "plate_appearances",
        "swing_rate",
        "whiff_per_swing",
        "chase_rate",
        "in_zone_rate",
        "woba",
        "xwoba",
        "xwoba_contact",
        "barrel_rate",
        "sweet_spot_rate",
        "avg_exit_velocity",
        "run_value_per_100",
    )

    offenders: list[str] = []
    for row in sample.itertuples():
        reference = metrics_for(pitch_event[pitch_event["batter_id"] == row.player_id])
        for metric in metrics:
            got, want = getattr(row, metric), reference[metric]
            if pd.isna(got) and want is None:
                continue
            if pd.isna(got) or want is None or abs(float(got) - float(want)) > 1e-9:
                offenders.append(f"{row.player_id}:{metric} {got} vs {want}")

    return Check(
        "profile_matches_definition",
        not offenders,
        f"{len(sample)} players x {len(metrics)} metrics: "
        f"{len(sample) * len(metrics) - len(offenders)} agree to 1e-9",
        tuple(offenders[:5]),
    )


def _check_attack_zones_agree_with_the_rulebook_zone(pitch_event: pd.DataFrame) -> Check:
    """The bands must line up with a boundary computed a different way.

    `in_abs_zone` comes from the ABS rulebook zone in `parse/silver.py` and
    knows nothing about these bands. If the banding is centred correctly then
    heart is entirely inside, chase and waste entirely outside, and shadow --
    which straddles the edge by construction -- lands near half and half.

    A shadow that came back at 0.9 or 0.1 would mean the band is sitting on
    one side of the boundary rather than across it, which no aggregate metric
    would reveal.
    """
    from mlb_env_bot.features.pitch_profile import attach_location

    sample = pitch_event.dropna(
        subset=["plate_x_ft", "plate_z_ft", "strike_zone_top_ft", "strike_zone_bottom_ft"]
    )
    if sample.empty:
        return Check("attack_zones_agree_with_zone", False, "no locatable pitches")

    framed = attach_location(sample.sample(min(40000, len(sample)), random_state=11))
    share = framed.groupby("attack_zone", observed=True)["in_abs_zone"].mean()

    heart = float(share.get("heart", 0.0))
    shadow = float(share.get("shadow", 0.0))
    chase = float(share.get("chase", 1.0))
    waste = float(share.get("waste", 1.0))

    offenders: list[str] = []
    if heart < 0.999:
        offenders.append(f"heart only {heart:.4f} in zone")
    if chase > 0.001 or waste > 0.001:
        offenders.append(f"chase {chase:.4f} / waste {waste:.4f} in zone, expected 0")
    if not 0.35 <= shadow <= 0.65:
        offenders.append(f"shadow {shadow:.4f} in zone, expected near half")

    return Check(
        "attack_zones_agree_with_zone",
        not offenders,
        f"in-zone share by band: heart {heart:.3f}, shadow {shadow:.3f}, "
        f"chase {chase:.3f}, waste {waste:.3f}",
        tuple(offenders),
    )


def _check_calm_air_carry_is_directionless() -> Check:
    """Still air has no preferred direction, so spray angle cannot move carry.

    This is the invariant that exposed a Magnus-vector bug in `physics/carry.py`
    -- the spin axis was held fixed instead of rotating with the azimuth, so
    lift vanished at 45 degrees and reversed at 90, and calm-air carry fell
    from 410 ft toward centre to 289 ft down the line. Nothing published was
    affected, because the pipeline had only ever asked for a spray angle of
    zero, which is the one heading where the bug disappears.

    It is a reconciliation and not only a unit test because Phase 20 makes the
    off-axis path load-bearing for every batted ball in the store.
    """
    from mlb_env_bot.physics.carry import fly_reference_ball

    reference = fly_reference_ball(1.15, 0.0, 0.0, spray_angle_deg=0.0).distance_ft
    offenders: list[str] = []
    for spray in (-90.0, -45.0, -20.0, 20.0, 45.0, 90.0):
        flown = fly_reference_ball(1.15, 0.0, 0.0, spray_angle_deg=spray).distance_ft
        if abs(flown - reference) > 1e-6:
            offenders.append(f"{spray:+.0f}deg {flown:.3f} vs {reference:.3f}")

    return Check(
        "calm_air_carry_is_directionless",
        not offenders,
        f"calm-air carry {reference:.3f} ft at every spray angle tested",
        tuple(offenders),
    )


def _check_wind_transfer_varies_by_park(settings: Settings | None = None) -> Check:
    """Per-park wind transfer must exceed what sampling noise would produce.

    The slope between MLB's in-park reading and Open-Meteo's free-stream is a
    sheltering factor, and the whole per-park treatment rests on the spread
    across parks being real rather than the noise of 40-to-75 games apiece.
    Permuting the park labels gives the null directly.

    Measured at z above eight on the 2026 season. A drop toward the null would
    mean the per-park factors should be replaced by the league slope -- which
    is a finding, not a failure, so this check names the number rather than
    only passing.
    """
    from mlb_env_bot.features.wind_transfer import measure_transfer

    measured = measure_transfer(settings)
    if measured.empty or len(measured) < 10:
        return Check("wind_transfer_varies_by_park", False, "too few parks measured to test")

    spread = float(measured["raw_slope"].std())
    league = float(measured["league_slope"].iloc[0])
    inside = 0.3 <= league <= 1.1

    return Check(
        "wind_transfer_varies_by_park",
        spread > 0.08 and inside,
        f"{len(measured)} parks, league slope {league:.3f}, "
        f"sd of park slopes {spread:.3f} against a permuted null near 0.069",
        ()
        if spread > 0.08 and inside
        else (f"spread {spread:.3f} or league slope {league:.3f} outside expectation",),
    )


def _check_carry_index_survives_the_drag_assumption() -> Check:
    """The index must not depend on the one part of the drag curve nobody measured.

    This is the property the whole project rests on. A batted ball spends 77%
    of its flight below the 68 mph floor of the measured drag window, so the
    absolute distance is at the mercy of an assumption -- but the index is a
    ratio, and Phase 6 argued the unmeasured part cancels between numerator
    and denominator.

    Phase 20 made that argument load-bearing rather than reassuring. Refitting
    the parameter against the corrected engine gives 2.584 where the physical
    anchor is near 0.97, so the plausible range is now genuinely wide. Sweeping
    it across that whole range must still leave the index alone, and BOTH ends
    of the ratio must be flown on the same curve -- computing the numerator on
    one and the denominator on another breaks the cancellation and was how
    this check first came out wrong.
    """
    from mlb_env_bot.physics.aero import DragExtension
    from mlb_env_bot.physics.carry import (
        fly_reference_ball,
        standard_density_at_elevation,
    )

    cases = (
        ("calm sea level", 1.20, 0.0, 0.0, 3.0),
        ("Coors calm", 0.99, 0.0, 0.0, 1580.0),
        ("10 mph out", 1.15, 10.0, 0.0, 182.0),
        ("10 mph in", 1.15, -10.0, 0.0, 182.0),
        ("8 mph cross", 1.15, 0.0, 8.0, 182.0),
    )
    rises = (0.97, 1.198, 2.584)

    worst, offender = 0.0, ""
    for label, density, out_wind, cross_wind, elevation in cases:
        values = []
        for rise in rises:
            extension = DragExtension(low_speed_rise=rise)
            numerator = fly_reference_ball(
                density, out_wind, cross_wind, drag_extension=extension
            ).distance_ft
            denominator = fly_reference_ball(
                standard_density_at_elevation(elevation),
                0.0,
                0.0,
                drag_extension=extension,
            ).distance_ft
            values.append(numerator / denominator * 100.0)
        spread = max(values) - min(values)
        if spread > worst:
            worst, offender = spread, label

    return Check(
        "carry_index_survives_drag_assumption",
        worst < 1.0,
        f"sweeping the low-speed rise from {rises[0]} to {rises[-1]} moves the "
        f"index by at most {worst:.2f} points (worst: {offender})",
    )


def _check_carry_acts_through_a_threshold(gold: pd.DataFrame) -> Check:
    """Carry must move home run rate and leave field-out rate alone.

    The explanation Phase 21 put in place of Phase 9's, and the reason the
    carry rung is deployed on xHR and not on field_out. Carry acts through a
    STEP FUNCTION, and the fence is the only step function on a baseball
    field: ten extra feet either clears it or does not. A fielder's catch
    probability is smooth in where the ball lands, and ten feet on a
    four-hundred-foot flight is two and a half percent of the distance.

    Phase 9 had blamed the field-out null on excluding home runs. Phase 21
    tested that by putting them back and the rung stayed negative, so the
    diagnosis was wrong and this is the replacement. It is a check rather than
    a note because it is the load-bearing claim for where the environment is
    allowed to enter the model.
    """
    needed = {"env_carry_index", "is_home_run", "is_field_out"}
    if not needed <= set(gold.columns):
        return Check("carry_acts_through_a_threshold", True, "carry not available")

    frame = gold.dropna(subset=["env_carry_index"])
    if len(frame) < 20_000:
        return Check("carry_acts_through_a_threshold", True, "too few batted balls")

    low = frame[frame["env_carry_index"] < 96.0]
    high = frame[frame["env_carry_index"] >= 104.0]
    if min(len(low), len(high)) < 2_000:
        return Check("carry_acts_through_a_threshold", True, "tails too thin")

    home_run_ratio = float(high["is_home_run"].mean() / low["is_home_run"].mean())
    field_out_ratio = float(
        high[~high["is_home_run"]]["is_field_out"].mean()
        / low[~low["is_home_run"]]["is_field_out"].mean()
    )

    offenders: list[str] = []
    if home_run_ratio < 1.15:
        offenders.append(f"home run rate barely moves: {home_run_ratio:.3f}x")
    if abs(field_out_ratio - 1.0) > 0.05:
        offenders.append(f"field-out rate moves {field_out_ratio:.3f}x, expected flat")

    return Check(
        "carry_acts_through_a_threshold",
        not offenders,
        f"low to high carry: home run rate {home_run_ratio:.2f}x, "
        f"field-out rate {field_out_ratio:.3f}x "
        f"(n={len(low):,} and {len(high):,})",
        tuple(offenders),
    )


def _check_predictive_intervals_are_calibrated(settings: Settings | None = None) -> Check:
    """A predictive interval must cover at the rate its own mass claims.

    The only thing that makes an interval worth anything. An 80% interval that
    covers 62% of the time is worse than no interval, because it invites a
    confidence it has not earned, and the failure is invisible unless somebody
    counts.

    The comparison is against the mass the interval ACTUALLY holds, not the
    level that was requested. A whole-number interval on a count averaging 2.2
    home runs cannot land on 0.50 exactly -- asking for half the mass gets
    about 0.70, because the next whole number carries a large chunk. That
    overshoot is discreteness and is expected; a gap between the mass held and
    the rate covered is miscalibration and is not.
    """
    from mlb_env_bot.models.predictive import coverage

    measured = coverage(settings)
    if measured.get("state") != "measured":
        return Check(
            "predictive_intervals_are_calibrated",
            True,
            str(measured.get("message", "not measurable")),
        )

    offenders: list[str] = []
    worst = 0.0
    for level in measured["levels"]:
        gap = abs(float(level["observed"]) - float(level["observed_claimed"]))
        worst = max(worst, gap)
        if gap > 0.03:
            offenders.append(
                f"level {level['nominal']}: holds {level['observed_claimed']:.4f}, "
                f"covers {level['observed']:.4f}"
            )

    return Check(
        "predictive_intervals_are_calibrated",
        not offenders,
        f"{measured['games']:,} held-out games: coverage matches the mass held to "
        f"{worst:.4f} at every level; the shared-game factor widens sd by "
        f"{measured['widening']:.3f}x",
        tuple(offenders),
    )


def _check_sealed_chain_is_intact(settings: Settings | None = None) -> Check:
    """The prospective log must still verify.

    The sealed log is the only validation in this project that hindsight
    cannot reach, and it is worth exactly as much as its chain. A break means
    a record was edited or removed after the fact, which destroys the one
    property the log exists to provide -- so it is checked on every verify
    run rather than only when somebody remembers to look.

    An empty log passes. A log that has not been started is not a fault.
    """
    from mlb_env_bot.sealed.log import verify as verify_chain

    try:
        status = verify_chain(settings)
    except ValueError as exc:
        return Check("sealed_chain_is_intact", False, str(exc))

    if status.records == 0:
        return Check("sealed_chain_is_intact", True, "no predictions sealed yet")

    notes = []
    if status.late_seals:
        notes.append(f"{status.late_seals} sealed after first pitch")
    if status.duplicates:
        notes.append(f"{len(status.duplicates)} game(s) sealed twice")
    tail = f" ({'; '.join(notes)})" if notes else ""

    return Check(
        "sealed_chain_is_intact",
        status.intact,
        f"{status.records} records, head {status.head[:16]}...{tail}"
        if status.intact
        else f"BROKEN at record {status.broken_at}: {status.reason}",
    )


def _check_pickoffs_need_a_runner(settings: Settings | None = None) -> Check:
    """A pickoff throw to a base requires a runner standing on it.

    An independent check on the base parsed out of the description, which is
    the only place the feed states it. If the parse were wrong -- grabbing the
    wrong digit, or defaulting to first -- throws would appear at empty bases
    and this would catch it.

    The base-out state comes from `plate_appearances`, reconstructed in Phase 2
    by walking each game, and knows nothing about the description text. Two
    independent statements of the same fact.

    Checked at SECOND and THIRD rather than first. First base is occupied on
    most pickoff attempts by construction, so agreement there is nearly
    guaranteed and proves little; the sparse bases are where a parsing error
    would show.

    The bar is 90% and not 100%, for a reason that is a property of the data
    rather than a tolerance for error: the base-out state is recorded BEFORE
    the plate appearance, and a runner can reach second during it by stealing
    or on a wild pitch. A throw to second that follows a steal of second in
    the same plate appearance therefore joins a state that shows the runner on
    first. That accounts for the observed 9% and is expected; a drop toward
    half would not be.
    """
    from mlb_env_bot.storage import read_table

    disengagements = read_table("silver", "disengagements", settings)
    present = set(read_table_columns("silver", "plate_appearances", settings))
    wanted = ("game_pk", "at_bat_index", "base_out_state_before")
    plate = read_table(
        "silver", "plate_appearances", settings, columns=tuple(c for c in wanted if c in present)
    )
    if disengagements.empty or plate.empty:
        return Check("pickoffs_need_a_runner", True, "no disengagements parsed")
    if "base_out_state_before" not in plate.columns:
        return Check("pickoffs_need_a_runner", True, "no base-out state to compare")

    pickoffs = disengagements[
        (disengagements["kind"] == "pickoff") & disengagements["base"].notna()
    ]
    if pickoffs.empty:
        return Check("pickoffs_need_a_runner", True, "no pickoffs with a base")

    state = plate[["game_pk", "at_bat_index", "base_out_state_before"]]
    joined = pickoffs.merge(state, on=["game_pk", "at_bat_index"], how="inner")
    if joined.empty:
        return Check("pickoffs_need_a_runner", False, "pickoffs did not join to state")

    offenders: list[str] = []
    detail: list[str] = []
    for base in (2, 3):
        at_base = joined[joined["base"] == base]
        if len(at_base) < 50:
            continue
        occupied = at_base["base_out_state_before"].astype(str).str.contains(str(base))
        share = float(occupied.mean())
        detail.append(f"{base}B {share:.1%} of {len(at_base):,}")
        if share < 0.90:
            offenders.append(f"{base}B: runner present on only {share:.1%} of throws")

    return Check(
        "pickoffs_need_a_runner",
        not offenders,
        f"{len(joined):,} pickoffs with a parsed base; runner present on " + ", ".join(detail)
        if detail
        else f"{len(joined):,} pickoffs, too few at second or third to check",
        tuple(offenders),
    )
