"""Weather strings from the MLB Stats API game feed.

CLAUDE.md singles this out: strings like ``"8 mph, L To R"`` need parsing, and
unparseable formats are logged, never defaulted. A silently defaulted wind is
the worst possible failure here, because zero wind is a perfectly plausible
value that no downstream check would ever flag.

The wind direction MLB publishes is already **park relative** -- "Out To CF",
"In From LF" -- not a compass bearing. That is more useful than a bearing for
this project's purposes and it needs no stadium join, but it also means these
values cannot be mixed with Open-Meteo's compass directions without conversion.

Roof state is not a field. It arrives disguised as a weather condition: a
closed retractable roof reports ``condition="Roof Closed"`` and
``wind="0 mph, None"``.
"""

import re
from dataclasses import dataclass
from math import cos, radians, sin
from typing import Final, Literal

from mlb_env_bot.logging_setup import get_logger

log = get_logger(__name__)

RoofState = Literal["open_air", "retractable_open", "retractable_closed", "fixed_dome"]

WIND_DIRECTION_DEG: Final[dict[str, float]] = {
    "out to cf": 0.0,
    "out to rf": 45.0,
    "l to r": 90.0,
    "in from lf": 135.0,
    "in from cf": 180.0,
    "in from rf": 225.0,
    "r to l": 270.0,
    "out to lf": 315.0,
}

WIND_DIRECTION_NULL: Final[frozenset[str]] = frozenset({"none", "varies", "calm"})

CONDITION_ROOF_CLOSED: Final[str] = "roof closed"
CONDITION_DOME: Final[str] = "dome"

KNOWN_CONDITIONS: Final[frozenset[str]] = frozenset(
    {
        "clear",
        "sunny",
        "partly cloudy",
        "cloudy",
        "overcast",
        "drizzle",
        "rain",
        "showers",
        "snow",
        "sleet",
        "hazy",
        "fog",
        "windy",
        "dome",
        "roof closed",
    }
)

_WIND_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?P<speed>\d+(?:\.\d+)?)\s*mph\s*,\s*(?P<direction>.+?)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class WindReading:
    """A parsed wind string.

    Attributes:
        speed_mph: Speed, or None when the string could not be parsed at all.
        direction_key: Normalised direction, e.g. ``out_to_cf``. None when the
            direction is absent, "None", or "Varies".
        out_to_center_frac: Fraction of the speed acting along the
            home-plate-to-centre-field axis. Positive blows out. None when the
            direction carries no vector.
        cross_l_to_r_frac: Fraction acting across that axis, positive from the
            left-field line toward the right-field line.
        raw: The original string, always kept.
        parsed: Whether speed came out of the string.
    """

    speed_mph: float | None
    direction_key: str | None
    out_to_center_frac: float | None
    cross_l_to_r_frac: float | None
    raw: str | None
    parsed: bool

    @property
    def out_to_center_mph(self) -> float | None:
        """Signed component along the centre-field axis, mph."""
        if self.speed_mph is None or self.out_to_center_frac is None:
            return None
        return self.speed_mph * self.out_to_center_frac

    @property
    def cross_l_to_r_mph(self) -> float | None:
        """Signed crosswind component, mph."""
        if self.speed_mph is None or self.cross_l_to_r_frac is None:
            return None
        return self.speed_mph * self.cross_l_to_r_frac


@dataclass(frozen=True, slots=True)
class WeatherReading:
    """Everything parsed out of a game feed's weather block.

    Attributes:
        condition_raw: The condition string exactly as published.
        condition_key: Normalised condition, or None if unrecognised.
        is_known_condition: Whether the condition is in the known vocabulary.
        temp_f: Temperature in Fahrenheit, or None.
        wind: The parsed wind.
        roof_state: Inferred roof state, or None when it cannot be determined.
        roof_state_certain: False when the state was inferred from indirect
            evidence and could be wrong.
    """

    condition_raw: str | None
    condition_key: str | None
    is_known_condition: bool
    temp_f: float | None
    wind: WindReading
    roof_state: RoofState | None
    roof_state_certain: bool


def _normalise(text: str | None) -> str | None:
    """Lowercase and collapse whitespace, or None for a blank."""
    if text is None:
        return None
    squashed = re.sub(r"\s+", " ", text).strip().lower()
    return squashed or None


def parse_wind(raw: str | None, *, game_pk: int | None = None) -> WindReading:
    """Parse a wind string such as ``"8 mph, L To R"``.

    Args:
        raw: The published string, or None when the feed omits it.
        game_pk: Included in the log line when parsing fails, so an
            unparseable format can be traced to a specific game.

    Returns:
        The reading. A failure carries ``parsed=False``, a null speed and the
        original string. It never carries a zero speed, because zero is a
        legitimate value and would be indistinguishable from a parse failure.
    """
    if raw is None or not raw.strip():
        return WindReading(None, None, None, None, raw, parsed=False)

    match = _WIND_RE.match(raw)
    if match is None:
        log.warning("wind_unparseable", raw=raw, game_pk=game_pk)
        return WindReading(None, None, None, None, raw, parsed=False)

    speed = float(match.group("speed"))
    direction = _normalise(match.group("direction")) or ""

    if direction in WIND_DIRECTION_NULL:
        return WindReading(speed, None, None, None, raw, parsed=True)

    if direction not in WIND_DIRECTION_DEG:
        log.warning("wind_direction_unknown", raw=raw, direction=direction, game_pk=game_pk)
        return WindReading(speed, None, None, None, raw, parsed=True)

    theta = radians(WIND_DIRECTION_DEG[direction])
    key = direction.replace(" ", "_")
    return WindReading(
        speed_mph=speed,
        direction_key=key,
        out_to_center_frac=round(cos(theta), 12),
        cross_l_to_r_frac=round(sin(theta), 12),
        raw=raw,
        parsed=True,
    )


def parse_temp_f(raw: str | None, *, game_pk: int | None = None) -> float | None:
    """Parse the temperature string, which the feed publishes as text.

    Returns:
        Degrees Fahrenheit, or None when absent or unparseable.
    """
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(str(raw).strip())
    except ValueError:
        log.warning("temp_unparseable", raw=raw, game_pk=game_pk)
        return None


def infer_roof_state(  # noqa: PLR0911
    roof_type: str | None,
    condition_key: str | None,
    wind_speed_mph: float | None,
) -> tuple[RoofState | None, bool]:
    """Work out the roof state at first pitch.

    Several early returns on purpose: each is a distinct, named piece of
    evidence, and collapsing them into one expression would hide which one
    fired.

    The feed has no roof-state field. What it has is a venue roof *type* and a
    weather condition that says "Roof Closed" when a retractable roof is shut.

    CLAUDE.md forbids assuming a roof is open. So a retractable park that does
    not say "Roof Closed" is only called open when the feed also reports moving
    air, which a closed roof does not produce. Without that corroboration the
    state is returned as uncertain, and downstream code treats it as unknown.

    Args:
        roof_type: Venue roof type from the stadium table: ``open_air``,
            ``retractable`` or ``fixed_dome``.
        condition_key: Normalised weather condition.
        wind_speed_mph: Parsed wind speed.

    Returns:
        ``(state, certain)``. ``certain`` is False when the state rests on
        indirect evidence.
    """
    if roof_type == "open_air":
        return "open_air", True
    if roof_type == "fixed_dome":
        return "fixed_dome", True

    if condition_key == CONDITION_ROOF_CLOSED:
        return "retractable_closed", True

    if roof_type == "retractable":
        if wind_speed_mph is not None and wind_speed_mph > 0.0:
            return "retractable_open", True
        return "retractable_open", False

    if condition_key == CONDITION_DOME:
        return "fixed_dome", False

    return None, False


def parse_weather(
    weather: dict[str, str | None] | None,
    roof_type: str | None,
    *,
    game_pk: int | None = None,
) -> WeatherReading:
    """Parse a game feed's ``gameData.weather`` block.

    Args:
        weather: The block, or None when the feed omits it. Individual keys
            may also be absent, which is why the values are optional.
        roof_type: Venue roof type from the stadium table, used only to
            interpret the condition.
        game_pk: For log lines.

    Returns:
        The parsed reading.
    """
    block = weather or {}
    condition_raw = block.get("condition")
    condition_key = _normalise(condition_raw)
    known = condition_key in KNOWN_CONDITIONS if condition_key else False

    if condition_key and not known:
        log.warning("weather_condition_unknown", raw=condition_raw, game_pk=game_pk)

    wind = parse_wind(block.get("wind"), game_pk=game_pk)
    temp = parse_temp_f(block.get("temp"), game_pk=game_pk)
    roof_state, certain = infer_roof_state(roof_type, condition_key, wind.speed_mph)

    return WeatherReading(
        condition_raw=condition_raw,
        condition_key=condition_key,
        is_known_condition=known,
        temp_f=temp,
        wind=wind,
        roof_state=roof_state,
        roof_state_certain=certain,
    )
