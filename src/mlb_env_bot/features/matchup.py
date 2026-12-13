"""Two players, compared against the same opposition.

The question this answers is "who hits this better", and the reason it needs a
module rather than two lookups is that a raw comparison of two players is
mostly a comparison of their schedules.

COMMON OPPOSITION IS THE WHOLE POINT
------------------------------------
Two batters in different divisions face different pitchers, in different parks,
in different weather. Put their season lines side by side and the difference
includes all of that. A National League hitter who never sees a particular
bullpen is not being compared with someone who saw it eleven times.

So every comparison here is computed on the INTERSECTION: the pitchers both
batters actually faced, or the clubs both actually played. The sample gets
smaller -- often much smaller -- and that is the price of the comparison
meaning what it appears to mean. The size of the common set is always reported
next to the result, because a difference over nine shared plate appearances is
not a finding and the reader has to be able to see that.

WHAT AN OUTCOME IS ATTACHED TO
------------------------------
A plate appearance has one result and several pitches. Rates that describe
pitches -- swing, contact, called strike -- are computed over every pitch.
Rates that describe outcomes -- average, slugging -- belong to the pitch that
ENDED the turn, because that is the pitch the result happened on. Attributing a
home run to all six pitches of the at bat would count it six times.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.features.context import build_context
from mlb_env_bot.features.stat_lines import aggregate, prepare
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.storage import read_table

log = get_logger(__name__)

DIMENSIONS: dict[str, str] = {
    "pitch_type": "pitch_type_code",
    "zone": "zone",
    "zone_region": "zone_region",
    "pitcher": "pitcher_id",
    "pitcher_hand": "pitch_hand",
    "count": "count_before",
    "opponent": "opponent_abbr",
}
"""What a comparison can be cut by.

``zone`` is Statcast's grid as seen from behind the plate: 1-9 inside the
strike zone, 11-14 the chase quadrants outside it. That is what "location in
reference to the catcher's box" means in the data.
"""

MIN_COMMON = 10
"""Shared events below which a cell is reported but not ranked.

Not suppressed: a reader asking about a specific pitcher against two batters
deserves to see six plate appearances labelled as six, rather than a blank.
"""


@dataclass(slots=True)
class MatchupResult:
    """Two players over their common opposition.

    Attributes:
        players: The two player ids, in the order given.
        names: Their display names.
        dimension: What the comparison was cut by.
        common_pitchers: Pitchers both actually faced.
        common_teams: Clubs both actually played.
        rows: One row per level of the dimension.
        totals: The same comparison, uncut, keyed by player id as a string.
    """

    players: tuple[int, int]
    names: tuple[str, str]
    dimension: str
    common_pitchers: int
    common_teams: int
    rows: pd.DataFrame
    totals: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"{self.names[0]} against {self.names[1]} over "
            f"{self.common_pitchers} shared pitchers, by {self.dimension}"
        )


def latest_season(settings: Settings | None = None) -> int | None:
    """The most recent season in the store, or None before anything is built."""
    games = read_table("silver", "games", settings or get_settings(), columns=("season",))
    years = pd.to_numeric(games.get("season", pd.Series(dtype=float)), errors="coerce").dropna()
    return int(years.max()) if not years.empty else None


def build_batting_pitches(
    settings: Settings | None = None,
    *,
    batter_ids: list[int] | None = None,
    season: int | None = None,
) -> pd.DataFrame:
    """Every pitch, with the plate appearance's outcome on its final pitch.

    Args:
        settings: Settings override.
        batter_ids: Only these batters. A plate appearance belongs to one
            batter, so filtering by him keeps every one of them whole.
        season: Only this season.

    Returns:
        Pitch-level rows carrying swing and contact flags for all pitches, and
        the plate appearance result only on the pitch that ended it.
    """
    resolved = settings or get_settings()
    clauses: list[str] = []
    if batter_ids:
        clauses.append(f"batter_id IN ({', '.join(str(int(b)) for b in batter_ids)})")
    pitch_clauses = [*clauses, f"season = {int(season)}"] if season else clauses
    pitches = read_table("gold", "pitch_event", resolved, where=" AND ".join(pitch_clauses) or None)
    if season and not pitches.empty:
        ids = ", ".join(str(int(pk)) for pk in pitches["game_pk"].unique())
        clauses.append(f"game_pk IN ({ids})")
    plate = read_table("silver", "plate_appearances", resolved, where=" AND ".join(clauses) or None)
    if pitches.empty or plate.empty:
        msg = "pitch_event or plate_appearances is empty; build the store first"
        raise ValueError(msg)

    keys = ["game_pk", "at_bat_index"]
    terminal = (
        pitches.groupby(keys, observed=True)["pitch_number"].transform("max")
        == pitches["pitch_number"]
    )
    frame = pitches.assign(is_terminal=terminal)

    outcomes = prepare(plate)[
        [*keys, "event_type", "is_pa", "is_hit", "is_bb", "is_so", "bases", "is_hr"]
    ]
    frame = frame.merge(outcomes, on=keys, how="left")

    context, _ = build_context(read_table("silver", "games", resolved))
    if not context.empty and "batter_team_abbr" in frame.columns:
        frame = frame.merge(
            context[["game_pk", "team_abbr", "opponent_abbr"]].rename(
                columns={"team_abbr": "batter_team_abbr"}
            ),
            on=["game_pk", "batter_team_abbr"],
            how="left",
        )

    for column in ("is_pa", "is_hit", "is_bb", "is_so", "is_hr", "bases"):
        frame[column] = frame[column].where(frame["is_terminal"], other=np.nan)

    log.info("batting_pitches_built", rows=len(frame))
    return frame


def _aggregate(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pitch-level and outcome-level rates over a grouping."""
    grouped = frame.groupby(by, observed=True)
    out = grouped.agg(
        pitches=("is_swing", "size"),
        swings=("is_swing", "sum"),
        contacts=("is_contact", "sum"),
        called_strikes=("is_called_strike", "sum"),
        pa=("is_pa", "sum"),
        hits=("is_hit", "sum"),
        walks=("is_bb", "sum"),
        strikeouts=("is_so", "sum"),
        home_runs=("is_hr", "sum"),
        total_bases=("bases", "sum"),
    ).reset_index()

    swings = out["swings"].replace(0, np.nan)
    at_bats = (out["pa"] - out["walks"]).replace(0, np.nan)

    out["swing_rate"] = out["swings"] / out["pitches"].replace(0, np.nan)
    out["contact_rate"] = out["contacts"] / swings
    out["whiff_rate"] = 1.0 - out["contact_rate"]
    out["avg"] = out["hits"] / at_bats
    out["slg"] = out["total_bases"] / at_bats
    out["k_rate"] = out["strikeouts"] / out["pa"].replace(0, np.nan)
    return out


def compare(
    player_a: int,
    player_b: int,
    *,
    dimension: str = "pitch_type",
    frame: pd.DataFrame | None = None,
    match_on: str = "pitcher",
    season: int | None = None,
    settings: Settings | None = None,
) -> MatchupResult:
    """Compare two batters over the opposition they both faced, in one season.

    Args:
        player_a: First batter id.
        player_b: Second batter id.
        dimension: What to cut the comparison by. See :data:`DIMENSIONS`.
        frame: Pre-built batting pitches, for repeated calls.
        match_on: ``pitcher`` restricts to pitchers both faced; ``team`` to
            clubs both played; ``none`` compares full seasons and is the
            unfair version, offered because sometimes that is the question.
        season: Season to compare in; the latest in the store when None.
        settings: Settings override.

    Returns:
        The comparison.

    Raises:
        ValueError: If the dimension is unknown.
    """
    if dimension not in DIMENSIONS:
        msg = f"unknown dimension {dimension!r}; expected one of {sorted(DIMENSIONS)}"
        raise ValueError(msg)

    events = (
        build_batting_pitches(
            settings,
            batter_ids=[player_a, player_b],
            season=season or latest_season(settings),
        )
        if frame is None
        else frame
    )
    both = events[events["batter_id"].isin([player_a, player_b])]

    faced_a = set(both[both["batter_id"] == player_a]["pitcher_id"].dropna())
    faced_b = set(both[both["batter_id"] == player_b]["pitcher_id"].dropna())
    shared_pitchers = faced_a & faced_b

    teams_column = "opponent_abbr" if "opponent_abbr" in both.columns else None
    shared_teams: set[Any] = set()
    if teams_column:
        teams_a = set(both[both["batter_id"] == player_a][teams_column].dropna())
        teams_b = set(both[both["batter_id"] == player_b][teams_column].dropna())
        shared_teams = teams_a & teams_b

    if match_on == "pitcher":
        both = both[both["pitcher_id"].isin(shared_pitchers)]
    elif match_on == "team" and teams_column:
        both = both[both[teams_column].isin(shared_teams)]

    column = DIMENSIONS[dimension]
    if column not in both.columns:
        msg = f"dimension {dimension!r} needs column {column!r}, which is absent"
        raise ValueError(msg)

    rows = _aggregate(both.dropna(subset=[column]), ["batter_id", column])
    totals = _aggregate(both, ["batter_id"])

    names = _names(settings)
    result = MatchupResult(
        players=(player_a, player_b),
        names=(names.get(player_a, str(player_a)), names.get(player_b, str(player_b))),
        dimension=dimension,
        common_pitchers=len(shared_pitchers),
        common_teams=len(shared_teams),
        rows=rows,
        totals={
            str(record["batter_id"]): {
                k: (None if pd.isna(v) else float(v)) for k, v in record.items() if k != "batter_id"
            }
            for record in totals.to_dict(orient="records")
        },
    )
    log.info("matchup_compared", **{"summary": result.describe()})
    return result


def _names(settings: Settings | None = None) -> dict[int, str]:
    """Player id to display name."""
    frame = read_table("gold", "batter_game", settings or get_settings())
    if frame.empty or "player_name" not in frame.columns:
        return {}
    unique = frame[["batter_id", "player_name"]].drop_duplicates("batter_id")
    return {int(k): str(v) for k, v in zip(unique["batter_id"], unique["player_name"], strict=True)}


_ROSTERS: dict[str, tuple[str, str, str]] = {
    "batter": ("batter_game", "batter_id", "batter_id"),
    "pitcher": ("pitcher_game", "pitcher_id", "player_id"),
}


def find_players(
    query: str, settings: Settings | None = None, *, role: str = "batter"
) -> list[dict[str, Any]]:
    """Look a player up by name, as a batter or as a pitcher.

    One row per player, not one per game -- the store is keyed by player and
    game, and a naive search returns the same person six hundred times.

    Pitchers are searched in their own table. Since the universal designated
    hitter most of them never bat, so a batter lookup cannot find them: it found
    Tarik Skubal only because he batted twice, and never found Paul Skenes.
    """
    table, key, field_name = _ROSTERS[role]
    frame = read_table(
        "gold",
        table,
        settings or get_settings(),
        columns=(key, "game_pk", "player_name", "team_abbr"),
    )
    if frame.empty or "player_name" not in frame.columns:
        return []

    matches = frame[frame["player_name"].str.contains(query, case=False, na=False)]
    if matches.empty:
        return []

    grouped = (
        matches.groupby([key, "player_name"], observed=True)
        .agg(games=("game_pk", "nunique"), team_abbr=("team_abbr", _most_common))
        .reset_index()
        .sort_values("games", ascending=False)
    )
    return [
        {
            field_name: int(str(record[key])),
            "player_name": str(record["player_name"]),
            "team_abbr": None if pd.isna(record["team_abbr"]) else str(record["team_abbr"]),
            "games": int(str(record["games"])),
        }
        for record in grouped.to_dict(orient="records")
    ]


def _most_common(values: pd.Series) -> Any:
    """The most frequent value, for a player who changed clubs mid-season."""
    counts = values.dropna().value_counts()
    return counts.index[0] if len(counts) else None


def time_series(
    player_ids: list[int],
    *,
    stat: str = "ops",
    window: int = 20,
    season: int | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """A statistic over the season, as a rolling window.

    Rolling rather than cumulative. A cumulative line converges and flattens,
    so by August it cannot move and a hot month is invisible; a rolling window
    keeps the same resolution all season. The cost is that the first window is
    undefined, which is shown as a gap rather than back-filled.

    Args:
        player_ids: Batters to plot.
        stat: Which statistic to track.
        window: Games in the rolling window.
        season: Season to plot; the latest in the store when None. One
            season, because a rolling window that runs across the winter
            joins September to April as if they were consecutive games.
        settings: Settings override.

    Returns:
        One series per player, plus the league line for context.
    """
    resolved = settings or get_settings()
    chosen = season or latest_season(resolved)
    games = read_table(
        "silver", "games", resolved, where=f"season = {int(chosen)}" if chosen else None
    )
    ids = ", ".join(str(int(pk)) for pk in games.get("game_pk", pd.Series(dtype=int)))
    plate = (
        read_table("silver", "plate_appearances", resolved, where=f"game_pk IN ({ids})")
        if ids
        else pd.DataFrame()
    )
    if plate.empty or games.empty:
        return {"available": False, "detail": "silver has not been built yet."}

    dated = plate.merge(games[["game_pk", "official_date"]], on="game_pk", how="left")
    prepared = prepare(dated)
    per_game = aggregate(prepared, ["batter_id", "official_date"]).sort_values("official_date")

    names = _names(resolved)
    series: list[dict[str, Any]] = []
    for player_id in player_ids:
        block = per_game[per_game["batter_id"] == player_id]
        if block.empty:
            continue
        rolled = _rolling_rate(block, stat, window)
        series.append(
            {
                "batter_id": int(player_id),
                "name": names.get(player_id, str(player_id)),
                "points": [
                    {"date": str(d)[:10], "value": None if pd.isna(v) else round(float(v), 4)}
                    for d, v in zip(block["official_date"], rolled, strict=True)
                ],
            }
        )

    return {
        "available": bool(series),
        "stat": stat,
        "window": window,
        "series": series,
    }


def _rolling_rate(block: pd.DataFrame, stat: str, window: int) -> pd.Series:
    """A rate over a rolling window, rebuilt from its own components.

    Averaging per-game rates would weight a one-plate-appearance game as
    heavily as a six-plate-appearance one. These sum the numerator and the
    denominator across the window and divide once, which is the rate the
    window actually produced.
    """
    numerators = {
        "avg": ("h", "ab"),
        "obp": (None, None),
        "slg": ("tb", "ab"),
        "ops": (None, None),
        "k_rate": ("so", "pa"),
        "bb_rate": ("bb", "pa"),
    }
    rolling = block.rolling(window, min_periods=max(3, window // 3))

    if stat in ("obp", "ops"):
        on_base = (
            (block["h"] + block["bb"] + block["hbp"])
            .rolling(window, min_periods=max(3, window // 3))
            .sum()
        )
        chances = (
            (block["ab"] + block["bb"] + block["hbp"] + block["sf"])
            .rolling(window, min_periods=max(3, window // 3))
            .sum()
        )
        obp = on_base / chances.where(chances > 0)
        if stat == "obp":
            return obp
        bases = rolling["tb"].sum()
        at_bats = rolling["ab"].sum()
        slg = bases / at_bats.where(at_bats > 0)
        return pd.Series(obp + slg, index=block.index)

    numerator, denominator = numerators.get(stat, ("h", "ab"))
    if numerator is None or denominator is None:
        return pd.Series(np.nan, index=block.index)
    top = rolling[numerator].sum()
    bottom = rolling[denominator].sum()
    return pd.Series(top / bottom.where(bottom > 0), index=block.index)
