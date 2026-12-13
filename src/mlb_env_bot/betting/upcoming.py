"""Games that have not been played yet, and what the simulator says about them.

Everything else in this package looks backwards at games whose outcome is
known. This module is the only one that looks forward, and forward is a
materially harder problem than the validation suggests -- the validation was
run with a deliberate look-ahead, using the lineups that actually batted.

THREE THINGS ARE KNOWN LESS WELL HERE THAN IN THE VALIDATION
-------------------------------------------------------------
1. **The lineup is not posted.** A card goes up a few hours before first
   pitch. What is used instead is a PROJECTION: the nine batters who have
   taken the most plate appearances for that club over a trailing window. It
   will be wrong about rest days, platoon splits and September call-ups.

2. **The starter is probable, not confirmed.** MLB publishes a probable
   pitcher and it changes. Where none is published the field is null and the
   game is reported as such rather than given a plausible substitute.

3. **The weather is a live forecast**, which is the right source -- a game
   tomorrow has no observation -- but a forecast three days out is much
   weaker than one three hours out, and nothing here pretends otherwise.

None of that is the reason to distrust the output. The reason is in
`validate.py`: measured over 350 held-out games WITH the real lineups, this
system called 54.6% of winners against 58.9% for backing the home side. The
extra uncertainty above can only make that worse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.ingest.base import RawArchive
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.physics import atmosphere, units, wind
from mlb_env_bot.physics.carry import carry_index, fly_reference_ball, standard_carry_ft
from mlb_env_bot.reference.stadiums import load_stadiums
from mlb_env_bot.schemas import Stadium
from mlb_env_bot.sim.engine import GameConditions

if TYPE_CHECKING:
    import pandas as pd

log = get_logger(__name__)

LINEUP_WINDOW_DAYS = 21
"""Trailing days used to project a lineup.

Long enough that a day off does not drop a regular out of the nine, short
enough that a player traded or called up in September is represented. It is a
projection either way and is labelled as one everywhere it surfaces.
"""

LINEUP_SIZE = 9

FIXED_DOME = "fixed_dome"
RETRACTABLE = "retractable"
"""The stadium table's own roof vocabulary.

Spelled out rather than matched loosely. The first version tested for "dome"
and the table says `fixed_dome`, so Tropicana Field -- the league's one fixed
roof -- was handed the outdoor forecast wind. That is precisely the bug the
closed-roof control group caught in Phase 8: Open-Meteo answers for the sky
above the building, and the ball is indoors underneath it.
"""

SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"

SCHEDULE_HYDRATE = "venue,team,probablePitcher"
"""``probablePitcher`` is the field this module exists for.

Without it the schedule names two clubs and a park, which is not enough to
simulate anything: the starter is the single largest input a handicapper has.
"""


@dataclass(slots=True)
class Matchup:
    """One scheduled game, before it is played.

    Attributes:
        game_pk: MLB game identifier.
        official_date: Local calendar date the game counts for.
        first_pitch_utc: Scheduled first pitch.
        status: Detailed state from the feed.
        park_id: Our park identifier, or None for a venue not in the table.
        park_name: Venue name as the feed reports it.
        home_abbr: Home club abbreviation.
        away_abbr: Away club abbreviation.
        home_pitcher_id: Probable home starter, or None if unpublished.
        away_pitcher_id: Probable away starter, or None if unpublished.
        home_pitcher_name: Probable home starter's name, or None.
        away_pitcher_name: Probable away starter's name, or None.
        roof_type: From the stadium table, or None for an unknown venue.
    """

    game_pk: int
    official_date: str
    first_pitch_utc: str | None
    status: str
    park_id: str | None
    park_name: str | None
    home_abbr: str | None
    away_abbr: str | None
    home_pitcher_id: int | None = None
    away_pitcher_id: int | None = None
    home_pitcher_name: str | None = None
    away_pitcher_name: str | None = None
    roof_type: str | None = None

    @property
    def starters_known(self) -> bool:
        """Whether both probable starters were published."""
        return self.home_pitcher_id is not None and self.away_pitcher_id is not None

    @property
    def label(self) -> str:
        """``AWY @ HOM``, for display."""
        return f"{self.away_abbr or '???'} @ {self.home_abbr or '???'}"


@dataclass(slots=True)
class UpcomingPrediction:
    """What the simulator says about a game that has not happened.

    Attributes:
        matchup: The fixture.
        home_win_probability: Share of simulations the home side won.
        monte_carlo_error: Simulation noise only. Not the useful uncertainty.
        home_runs_mean: Mean simulated runs, home side.
        away_runs_mean: Mean simulated runs, away side.
        simulations: How many games were run.
        carry_index: Forecast carry at the park, or None.
        conditions_source: Where the air came from.
        projected: Always True. The lineups are projections, not cards.
        caveats: Everything the reader needs attached to this number.
    """

    matchup: Matchup
    home_win_probability: float
    monte_carlo_error: float
    home_runs_mean: float
    away_runs_mean: float
    simulations: int
    carry_index: float | None
    conditions_source: str
    total_runs_quantiles: dict[str, float] = field(default_factory=dict)
    projected: bool = True
    caveats: list[str] = field(default_factory=list)

    @property
    def favourite(self) -> str:
        """The side the simulation prefers, by abbreviation."""
        m = self.matchup
        if self.home_win_probability >= 0.5:
            return m.home_abbr or "home"
        return m.away_abbr or "away"

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        return {
            "game_pk": self.matchup.game_pk,
            "date": self.matchup.official_date,
            "first_pitch_utc": self.matchup.first_pitch_utc,
            "matchup": self.matchup.label,
            "park": self.matchup.park_name,
            "home_win_probability": self.home_win_probability,
            "away_win_probability": 1.0 - self.home_win_probability,
            "monte_carlo_error": self.monte_carlo_error,
            "home_runs_mean": self.home_runs_mean,
            "away_runs_mean": self.away_runs_mean,
            "simulations": self.simulations,
            "carry_index": self.carry_index,
            "conditions_source": self.conditions_source,
            "total_runs_quantiles": dict(self.total_runs_quantiles),
            "home_pitcher": self.matchup.home_pitcher_name,
            "away_pitcher": self.matchup.away_pitcher_name,
            "starters_known": self.matchup.starters_known,
            "projected_lineups": self.projected,
            "caveats": list(self.caveats),
        }


def _parks_by_venue(settings: Settings | None = None) -> dict[int, Stadium]:
    """MLB venue id to our park record."""
    return {
        park.mlb_venue_id: park
        for park in load_stadiums(settings=settings)
        if park.mlb_venue_id is not None
    }


def parse_matchups(payload: dict[str, Any], parks: dict[int, Stadium]) -> list[Matchup]:
    """Turn a schedule response into fixtures.

    A venue not in the stadium table keeps a null ``park_id`` rather than
    being dropped or guessed at. It can still be listed; it cannot be
    simulated, because there is no elevation or bearing to fly a ball through.
    """
    out: list[Matchup] = []
    for day in payload.get("dates") or []:
        for game in day.get("games") or []:
            venue_id = (game.get("venue") or {}).get("id")
            park = parks.get(int(venue_id)) if venue_id is not None else None
            teams = game.get("teams") or {}

            def _side(name: str, teams: dict[str, Any] = teams) -> dict[str, Any]:
                return teams.get(name) or {}

            def _pitcher(name: str) -> tuple[int | None, str | None]:
                probable = _side(name).get("probablePitcher") or {}
                pid = probable.get("id")
                return (int(pid) if pid is not None else None, probable.get("fullName"))

            home_pid, home_name = _pitcher("home")
            away_pid, away_name = _pitcher("away")

            out.append(
                Matchup(
                    game_pk=int(game["gamePk"]),
                    official_date=str(game.get("officialDate") or day.get("date") or ""),
                    first_pitch_utc=game.get("gameDate"),
                    status=str((game.get("status") or {}).get("detailedState") or ""),
                    park_id=park.park_id if park else None,
                    park_name=(game.get("venue") or {}).get("name"),
                    home_abbr=(_side("home").get("team") or {}).get("abbreviation"),
                    away_abbr=(_side("away").get("team") or {}).get("abbreviation"),
                    home_pitcher_id=home_pid,
                    away_pitcher_id=away_pid,
                    home_pitcher_name=home_name,
                    away_pitcher_name=away_name,
                    roof_type=park.roof_type if park else None,
                )
            )
    return out


def fetch_schedule(start: str, end: str, settings: Settings | None = None) -> list[Matchup]:
    """Fetch the schedule for a date range, with probable starters.

    The response is archived under the date it was fetched. A future
    schedule is not immutable -- starters change, games are postponed -- so
    unlike a completed game feed it is a snapshot, and it is stored as one.

    Raises:
        httpx.HTTPStatusError: On a non-2xx from the Stats API.
    """
    import httpx

    resolved = settings or get_settings()
    archive = RawArchive("mlb_stats", resolved)
    fetched_on = datetime.now(UTC).date().isoformat()
    key = f"upcoming-{start}-to-{end}-asof-{fetched_on}"

    if archive.exists("schedule", key, str(date.fromisoformat(start).year)):
        body = archive.read("schedule", key, str(date.fromisoformat(start).year))
    else:
        response = httpx.get(
            SCHEDULE_URL,
            params={
                "sportId": "1",
                "startDate": start,
                "endDate": end,
                "hydrate": SCHEDULE_HYDRATE,
            },
            timeout=60.0,
        )
        response.raise_for_status()
        body = response.content
        archive.write("schedule", key, body, str(date.fromisoformat(start).year))

    matchups = parse_matchups(json.loads(body), _parks_by_venue(resolved))
    log.info(
        "upcoming_schedule",
        start=start,
        end=end,
        games=len(matchups),
        with_both_starters=sum(1 for m in matchups if m.starters_known),
    )
    return matchups


def projected_lineup(
    team_abbr: str,
    as_of: str,
    settings: Settings | None = None,
    *,
    window_days: int = LINEUP_WINDOW_DAYS,
    size: int = LINEUP_SIZE,
) -> list[int]:
    """The batters a club has most often sent up lately.

    This is a projection standing in for a lineup card that does not exist
    yet. It is ordered by plate appearances in the window, which is a
    reasonable proxy for "regular" and is not a batting order -- the simulator
    does not use the order as such, but a reader should not mistake this for
    one.

    Returns:
        Up to ``size`` batter ids, most-used first. Empty if the club has no
        plate appearances in the window, which is the honest answer for a
        club that has not played.
    """
    from mlb_env_bot.storage import read_table

    resolved = settings or get_settings()
    cutoff = (date.fromisoformat(as_of) - timedelta(days=window_days)).isoformat()
    games = read_table(
        "silver",
        "games",
        resolved,
        columns=("game_pk", "official_date"),
        where=(
            f"CAST(official_date AS DATE) >= DATE '{cutoff}' "
            f"AND CAST(official_date AS DATE) < DATE '{as_of}'"
        ),
    )
    if games.empty:
        return []
    ids = ", ".join(str(int(pk)) for pk in games["game_pk"])
    plate = read_table("silver", "plate_appearances", resolved, where=f"game_pk IN ({ids})")
    batters = read_table("gold", "batter_game", resolved, where=f"game_pk IN ({ids})")
    if plate.empty or batters.empty:
        return []

    dates = games[["game_pk", "official_date"]].copy()
    dates["official_date"] = dates["official_date"].astype(str)
    recent = dates[(dates["official_date"] >= cutoff) & (dates["official_date"] < as_of)]

    roster = batters[["batter_id", "game_pk", "team_abbr"]].merge(recent, on="game_pk", how="inner")
    roster = roster[roster["team_abbr"] == team_abbr]
    if roster.empty:
        return []

    counts = (
        plate[plate["game_pk"].isin(set(roster["game_pk"]))]
        .merge(
            roster[["batter_id", "game_pk"]].drop_duplicates(),
            on=["batter_id", "game_pk"],
            how="inner",
        )
        .groupby("batter_id", observed=True)
        .size()
        .sort_values(ascending=False)
    )
    return [int(x) for x in counts.head(size).index]


def _hour_index(times: list[str], target: datetime) -> int | None:
    """Index of the forecast hour nearest a timestamp, or None if far off.

    Refuses anything more than 90 minutes away rather than reaching for the
    closest available hour: a forecast from the wrong day is worse than no
    forecast, and it would look identical in the output.
    """
    best: tuple[float, int] | None = None
    for i, stamp in enumerate(times):
        try:
            when = datetime.fromisoformat(stamp).replace(tzinfo=UTC)
        except ValueError:
            continue
        gap = abs((when - target).total_seconds())
        if best is None or gap < best[0]:
            best = (gap, i)
    if best is None or best[0] > 5400:
        return None
    return best[1]


def fetch_forecast(
    park: Stadium, start: str, end: str, settings: Settings | None = None
) -> dict[str, Any]:
    """Pull one park's hourly forecast across a date range.

    One request per park for the whole slate rather than one per game-day:
    Open-Meteo returns the range in a single response, and the per-day form
    made every date in a multi-day slate collide on one archive key.

    Raises:
        httpx.HTTPStatusError: On a non-2xx from Open-Meteo.
    """
    from mlb_env_bot.ingest.open_meteo import OpenMeteoIngest

    if park.latitude_deg is None or park.longitude_deg is None:
        msg = f"{park.name} has no sourced coordinates"
        raise ValueError(msg)

    resolved = settings or get_settings()
    season = date.fromisoformat(start).year
    end = (date.fromisoformat(end) + timedelta(days=1)).isoformat()

    ingest = OpenMeteoIngest(resolved)
    ingest.fetch_park_season(
        park.park_id, park.latitude_deg, park.longitude_deg, season, "live", start, end
    )

    archive = RawArchive("open_meteo", resolved)
    key = f"{park.park_id}-{start}-to-{end}-asof-{datetime.now(UTC).date().isoformat()}"
    payload: dict[str, Any] = json.loads(archive.read("live", key, str(season)))
    return payload


def conditions_from_forecast(
    park: Stadium, payload: dict[str, Any], first_pitch_utc: str
) -> tuple[GameConditions | None, list[str]]:
    """Fly the reference ball through a park's forecast air at first pitch.

    The same physics path the feature store uses -- humid-air density from
    station pressure, park-relative wind from the stadium bearing, the
    reference ball integrated through both, indexed against a standard day at
    this park's own elevation.

    Returns:
        ``(conditions, caveats)``. Conditions are None when the forecast could
        not be resolved; the caveats say why, and are worth surfacing even
        when the conditions came back fine.
    """
    if park.elevation_m is None:
        return None, [f"{park.name} has no sourced elevation, so no carry index"]

    caveats: list[str] = []
    when = datetime.fromisoformat(str(first_pitch_utc).replace("Z", "+00:00"))

    hourly = payload.get("hourly") or {}
    times = [str(x) for x in (hourly.get("time") or [])]
    index = _hour_index(times, when)
    if index is None:
        return None, [f"no forecast hour within 90 minutes of first pitch at {park.name}"]

    def _at(name: str) -> float | None:
        values = hourly.get(name) or []
        if index >= len(values) or values[index] is None:
            return None
        return float(values[index])

    temp_f = _at("temperature_2m")
    pressure_hpa = _at("surface_pressure")
    humidity_pct = _at("relative_humidity_2m")
    if temp_f is None or pressure_hpa is None or humidity_pct is None:
        return None, [f"forecast at {park.name} is missing temperature or pressure"]

    density = atmosphere.air_density_kg_m3(
        units.fahrenheit_to_kelvin(temp_f),
        pressure_hpa * 100.0,
        humidity_pct / 100.0,
    )

    out_mph = 0.0
    cross_mph: float | None = None
    speed_mph = _at("wind_speed_10m")
    from_deg = _at("wind_direction_10m")
    if park.center_field_bearing_deg is None:
        caveats.append(
            f"{park.name} has no sourced bearing, so the wind cannot be resolved "
            "and the index reflects air density alone"
        )
    elif speed_mph is None or from_deg is None:
        caveats.append(f"no forecast wind at {park.name}; index is air density alone")
    else:
        components = wind.resolve_wind(
            units.mph_to_m_s(speed_mph), from_deg, park.center_field_bearing_deg
        )
        out_mph = units.m_s_to_mph(components.out_to_center_m_s)
        cross_mph = units.m_s_to_mph(components.cross_l_to_r_m_s)

    roof = str(park.roof_type or "")
    if roof == FIXED_DOME:
        out_mph, cross_mph = 0.0, 0.0
        caveats.append(f"{park.name} is a fixed roof, so the forecast wind is excluded")
    elif roof == RETRACTABLE:
        caveats.append(
            f"{park.name} has a retractable roof; whether it is shut is decided on "
            "the day and no forecast contains it, so this prediction is conditional "
            "on the game being played outdoors"
        )

    flight = fly_reference_ball(density, out_mph, cross_mph or 0.0)
    index_value = (
        carry_index(flight.distance_ft, standard_carry_ft(park.elevation_m))
        if flight.landed
        else None
    )

    return (
        GameConditions(
            park_id=park.park_id,
            carry_index=index_value,
            wind_cross_l_to_r_mph=cross_mph,
            source="forecast",
            wind_out_to_center_mph=out_mph,
            wind_speed_mph=speed_mph,
            air_density_kg_m3=density,
            elevation_m=float(park.elevation_m) if park.elevation_m is not None else None,
            center_field_bearing_deg=(
                float(park.center_field_bearing_deg)
                if park.center_field_bearing_deg is not None
                else None
            ),
        ),
        caveats,
    )


def _forecast_for(
    park: Stadium,
    start: str,
    end: str,
    cache: dict[str, dict[str, Any]],
    settings: Settings | None,
) -> dict[str, Any]:
    """One park's forecast, fetched at most once per slate.

    A failed fetch caches an empty payload so a park with no coordinates or a
    park Open-Meteo rejects is not retried once per game.
    """
    if park.park_id not in cache:
        try:
            cache[park.park_id] = fetch_forecast(park, start, end, settings)
        except (ValueError, OSError) as exc:
            cache[park.park_id] = {}
            log.warning("forecast_failed", park=park.park_id, error=str(exc))
    return cache[park.park_id]


def _recent_batted(start: str, settings: Settings) -> pd.DataFrame:
    """The year of batted balls before a slate, oldest first.

    What a lineup's handedness and plate-discipline priors are read from: the
    same window the simulator draws its pools from, ordered so that the latest
    prior is the last row for each batter.
    """
    from mlb_env_bot.sim.run import SIM_HISTORY_DAYS
    from mlb_env_bot.storage import read_table

    floor = (date.fromisoformat(start) - timedelta(days=SIM_HISTORY_DAYS)).isoformat()
    columns = ("batter_id", "official_date", "bat_side", "batter_k_rate_prior")
    batted = read_table(
        "gold",
        "batted_ball",
        settings,
        columns=(*columns, "batter_bb_rate_prior"),
        where=(
            f"CAST(official_date AS DATE) >= DATE '{floor}' "
            f"AND CAST(official_date AS DATE) < DATE '{start}'"
        ),
    )
    return batted.sort_values("official_date", kind="stable") if not batted.empty else batted


def _schedulable(
    fixture: Matchup, parks: dict[str, Stadium]
) -> tuple[Stadium, str, str, str] | str:
    """The park, first pitch and both clubs, or the reason the fixture cannot be simulated."""
    if fixture.park_id is None or fixture.park_id not in parks:
        return f"venue {fixture.park_name!r} is not in the stadium table"
    if fixture.first_pitch_utc is None:
        return "no scheduled first pitch"
    if not fixture.home_abbr or not fixture.away_abbr:
        return "the feed did not name both clubs"
    return parks[fixture.park_id], fixture.first_pitch_utc, fixture.home_abbr, fixture.away_abbr


def _starter_caveat(fixture: Matchup) -> str | None:
    """What a missing probable starter does to the simulation, or None if both are known."""
    if fixture.starters_known:
        return None
    missing = [
        side
        for side, pid in (
            (fixture.home_abbr, fixture.home_pitcher_id),
            (fixture.away_abbr, fixture.away_pitcher_id),
        )
        if pid is None
    ]
    return (
        f"no probable starter published for {', '.join(str(x) for x in missing)}; "
        "that side is simulated against a league-average arm"
    )


def _attach_win_probabilities(
    predictions: list[UpcomingPrediction],
    lineups_used: dict[int, dict[str, list[int]]],
    win_model: Any,
    settings: Settings,
) -> None:
    """Price each simulated game with the walk-forward win model, in place."""
    import pandas as pd

    from mlb_env_bot.models.win import fixture_frame

    fixtures_frame = pd.DataFrame(
        [
            {
                "game_pk": item.matchup.game_pk,
                "official_date": item.matchup.official_date,
                "home_team_abbr": item.matchup.home_abbr,
                "away_team_abbr": item.matchup.away_abbr,
                "home_pitcher_id": item.matchup.home_pitcher_id,
                "away_pitcher_id": item.matchup.away_pitcher_id,
                "home_lineup": lineups_used[item.matchup.game_pk]["home"],
                "away_lineup": lineups_used[item.matchup.game_pk]["away"],
            }
            for item in predictions
        ]
    )
    rows = fixture_frame(fixtures_frame, settings)
    probabilities = dict(zip(rows["game_pk"], win_model.predict(rows), strict=True))
    for item in predictions:
        item.home_win_probability = float(probabilities[item.matchup.game_pk])


def predict_upcoming(
    start: str,
    end: str,
    *,
    simulations: int = 800,
    settings: Settings | None = None,
    matchups: list[Matchup] | None = None,
) -> tuple[list[UpcomingPrediction], list[tuple[Matchup, str]]]:
    """Simulate every scheduled game in a date range.

    Models are fitted strictly before ``start``, which is the same rule the
    backtest runs under. Nothing here may see a game it is predicting.

    Args:
        start: First date, ISO.
        end: Last date, ISO.
        simulations: Games simulated per matchup. Lower than the validation
            default because a full slate is fifteen games.
        settings: Settings override.
        matchups: Pre-fetched fixtures, so a caller can avoid a second
            request. Fetched when omitted.

    Returns:
        ``(predictions, skipped)``. A skipped game carries the reason, because
        a fixture silently missing from a slate is indistinguishable from one
        the system had no opinion on.
    """
    from mlb_env_bot.betting.predict import simulate_matchup
    from mlb_env_bot.models import win
    from mlb_env_bot.sim.run import build_tables, lineup_from_ids

    resolved = settings or get_settings()
    win_model = win.load(resolved)
    if win_model is None:
        msg = "no win model has been trained; run `envbot odds train` first"
        raise RuntimeError(msg)
    fixtures = matchups if matchups is not None else fetch_schedule(start, end, resolved)

    parks = {park.park_id: park for park in load_stadiums(settings=resolved)}
    batted = _recent_batted(start, resolved)
    tables, predictors, _ = build_tables(start, settings=resolved)

    predictions: list[UpcomingPrediction] = []
    skipped: list[tuple[Matchup, str]] = []
    lineup_cache: dict[tuple[str, str], list[int]] = {}
    lineups_used: dict[int, dict[str, list[int]]] = {}
    forecasts: dict[str, dict[str, Any]] = {}

    for fixture in fixtures:
        ready = _schedulable(fixture, parks)
        if isinstance(ready, str):
            skipped.append((fixture, ready))
            continue

        park, first_pitch_utc, home_abbr, away_abbr = ready
        payload = _forecast_for(park, start, end, forecasts, resolved)
        if not payload:
            skipped.append((fixture, f"no forecast could be fetched for {park.name}"))
            continue

        conditions, caveats = conditions_from_forecast(park, payload, first_pitch_utc)
        if conditions is None:
            skipped.append((fixture, caveats[0] if caveats else "no forecast"))
            continue

        sides: dict[str, list[int]] = {}
        for role, abbr in (("home", home_abbr), ("away", away_abbr)):
            cached = lineup_cache.get((abbr, fixture.official_date))
            if cached is None:
                cached = projected_lineup(abbr, fixture.official_date, resolved)
                lineup_cache[(abbr, fixture.official_date)] = cached
            sides[role] = cached

        if len(sides["home"]) < 5 or len(sides["away"]) < 5:
            thin = home_abbr if len(sides["home"]) < 5 else away_abbr
            skipped.append(
                (fixture, f"{thin} has too few recent plate appearances to project a lineup")
            )
            continue

        starter_caveat = _starter_caveat(fixture)
        game_caveats = [*caveats, starter_caveat] if starter_caveat else list(caveats)

        prediction = simulate_matchup(
            lineup_from_ids(sides["home"], fixture.home_pitcher_id or 0, batted),
            lineup_from_ids(sides["away"], fixture.away_pitcher_id or 0, batted),
            conditions,
            tables,
            predictors,
            simulations=simulations,
            game_pk=fixture.game_pk,
        )
        predictions.append(
            UpcomingPrediction(
                matchup=fixture,
                home_win_probability=float("nan"),
                monte_carlo_error=prediction.monte_carlo_error,
                home_runs_mean=prediction.home_runs_mean,
                away_runs_mean=prediction.away_runs_mean,
                simulations=prediction.simulations,
                carry_index=conditions.carry_index,
                conditions_source="live forecast",
                total_runs_quantiles=dict(prediction.total_runs_quantiles),
                caveats=game_caveats,
            )
        )
        lineups_used[fixture.game_pk] = sides

    if predictions:
        _attach_win_probabilities(predictions, lineups_used, win_model, resolved)

    log.info(
        "upcoming_predicted",
        start=start,
        end=end,
        predicted=len(predictions),
        skipped=len(skipped),
    )
    return predictions, skipped


UPCOMING_FILE = "slate.json"


def upcoming_path(settings: Settings | None = None) -> Any:
    """Where a predicted slate is written."""
    return (settings or get_settings()).models / "odds" / UPCOMING_FILE
