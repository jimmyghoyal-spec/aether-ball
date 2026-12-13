"""Validated records that cross layer boundaries.

Every field that can be unverified is ``| None``, and every record carries a
``todo_verify`` list. That is CLAUDE.md rule 1 made structural: there is
nowhere to put a guessed value, because the only alternative to a sourced
number is null plus an entry in todo_verify.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RoofType = Literal["open_air", "retractable", "fixed_dome"]
RoofState = Literal["open_air", "retractable_open", "retractable_closed", "fixed_dome"]
Surface = Literal["grass", "turf"]


class Verifiable(BaseModel):
    """Base for any record with fields that may not yet be sourced."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    todo_verify: tuple[str, ...] = Field(
        default=(),
        description="Field names that are null because no source has been verified. "
        "Never populate a field listed here with a plausible value.",
    )

    disputed: tuple[str, ...] = Field(
        default=(),
        description="Field names that DO hold a sourced value, but where an "
        "independent source disagrees by more than tolerance. Distinct from "
        "todo_verify: the value is present and usable, and a human should "
        "adjudicate it. Collapsing the two would either hide a real "
        "disagreement or throw away a usable value.",
    )

    def is_verified(self, field_name: str) -> bool:
        """Whether a field holds a sourced value.

        A disputed field is still verified -- it has a source. Use
        :meth:`is_disputed` to find the ones worth a second look.
        """
        return field_name not in self.todo_verify and getattr(self, field_name) is not None

    def is_disputed(self, field_name: str) -> bool:
        """Whether independent sources disagree about a field."""
        return field_name in self.disputed


class Stadium(Verifiable):
    """One ballpark. Hand-curated, human-verified ground truth.

    CLAUDE.md: do not modify the stadium table without telling the user.

    ``center_field_bearing_deg`` is the highest-value field here. Without it,
    every wind and solar feature in the catalog collapses to noise.
    """

    park_id: str = Field(description="Stable internal identifier.")
    name: str
    team_id: int | None = Field(default=None, description="Primary MLB team id.")
    team_abbr: str | None = Field(default=None, description="Primary club abbreviation.")
    mlb_venue_id: int | None = Field(
        default=None, description="MLB Stats API venue id, the join key back to raw."
    )
    venue_role: Literal["home_park", "former_home_park", "neutral_site"] = Field(
        default="home_park",
        description="A season is not played at thirty parks. Neutral-site and "
        "special-event games add venues no club calls home, and those games are "
        "as real as any other. They are kept, flagged, and usually carry fewer "
        "sourced fields. A former home park is one a club played in during an "
        "earlier season and no longer does; it stays so those seasons can join.",
    )
    games_hosted: int | None = Field(
        default=None, description="Games hosted in the season the table was built for."
    )
    capacity: int | None = None

    latitude_deg: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude_deg: float | None = Field(
        default=None,
        ge=-180.0,
        le=180.0,
        description="Positive east. US parks are negative.",
    )
    elevation_m: float | None = Field(
        default=None, description="Field level above mean sea level, meters."
    )
    timezone: str | None = Field(default=None, description="IANA zone name, e.g. America/Denver.")

    center_field_bearing_deg: float | None = Field(
        default=None,
        ge=0.0,
        lt=360.0,
        description="Home plate toward centre field, degrees clockwise from true "
        "north. The join key for every wind and sun feature.",
    )

    roof_type: RoofType | None = None
    surface: Surface | None = None
    has_humidor: bool | None = None

    foul_territory_sqft: float | None = None

    lf_line_ft: float | None = None
    lf_ft: float | None = Field(default=None, description="Sparse intermediate marker.")
    lf_power_alley_ft: float | None = None
    cf_ft: float | None = None
    rf_power_alley_ft: float | None = None
    rf_ft: float | None = Field(default=None, description="Sparse intermediate marker.")
    rf_line_ft: float | None = None

    lf_wall_height_ft: float | None = None
    cf_wall_height_ft: float | None = None
    rf_wall_height_ft: float | None = None

    opened_season: int | None = None
    closed_season: int | None = Field(default=None, description="None while in use.")

    source_notes: str = Field(default="", description="Where each verified value came from.")

    @field_validator("center_field_bearing_deg")
    @classmethod
    def _bearing_is_true_north(cls, v: float | None) -> float | None:
        """Reject a magnetic bearing passed as true.

        There is no way to detect this from the number alone, so the check is
        a range check only. The docstring is the real enforcement: bearings
        are true, not magnetic, and the difference is up to 15 degrees in the
        continental US -- enough to flip a crosswind's sign.
        """
        return v


class WeatherObservation(Verifiable):
    """Atmospheric state at one park at one instant.

    ``is_forecast`` is not cosmetic. Backtesting a pre-game prediction against
    observed weather grades the model on information it did not have, and the
    resulting accuracy is fiction.
    """

    park_id: str
    observed_at_utc: datetime
    is_forecast: bool = Field(
        description="True for forecast values, False for archive observations. "
        "Pre-game predictions must use forecast rows."
    )
    forecast_issued_at_utc: datetime | None = Field(
        default=None,
        description="When the forecast was issued. Required when is_forecast is "
        "True, so lead time is auditable.",
    )

    temp_f: float | None = None
    relative_humidity_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    dew_point_f: float | None = None
    station_pressure_inhg: float | None = None
    sea_level_pressure_inhg: float | None = None
    wind_speed_mph: float | None = Field(default=None, ge=0.0)
    wind_gust_mph: float | None = Field(default=None, ge=0.0)
    wind_from_bearing_deg: float | None = Field(default=None, ge=0.0, lt=360.0)
    precipitation_mm: float | None = Field(default=None, ge=0.0)
    cloud_cover_pct: float | None = Field(default=None, ge=0.0, le=100.0)

    raw_weather_string: str | None = Field(
        default=None,
        description="The unparsed source string, kept verbatim. Formats like "
        "'8 mph, L To R' are logged rather than defaulted when they fail to parse.",
    )


class GameContext(Verifiable):
    """Everything known about a game's conditions, before any modelling."""

    game_pk: int
    park_id: str
    season: int
    game_date_local: str = Field(description="ISO date in the park's local zone.")
    first_pitch_utc: datetime | None = None

    home_team_id: int
    away_team_id: int

    roof_state: RoofState | None = Field(
        default=None,
        description="Null when the feed does not report it. Never assumed open.",
    )
    day_night: Literal["day", "night"] | None = None
    umpire_hp_id: int | None = None

    abs_regime: Literal["pre_abs", "abs_challenge"] = Field(
        description="Regime indicator. Umpire and framing models train within "
        "regime, never pooled across it."
    )

    weather: WeatherObservation | None = None
