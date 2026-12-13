"""Gold-store table contracts.

Named here so the dashboard can say "batter_condition_split does not exist
yet, Phase 7 builds it" instead of rendering an empty table that reads as a
real answer of zero.
"""

from dataclasses import dataclass

from mlb_env_bot.features.catalog_types import Phase


@dataclass(frozen=True, slots=True)
class GoldTable:
    """One expected table in the gold feature store.

    Attributes:
        name: Directory name under data/gold/.
        entity: Entity one row describes.
        grain: What one row is.
        key_columns: Columns forming the primary key.
        produced_by: Phase that first writes it.
        description: What it is for.
        is_conditional: Whether rows are condition splits.
    """

    name: str
    entity: str
    grain: str
    key_columns: tuple[str, ...]
    produced_by: Phase
    description: str
    is_conditional: bool = False


GOLD_TABLES: tuple[GoldTable, ...] = (
    GoldTable(
        "batter_game",
        "batter",
        "one batter, one game",
        ("batter_id", "game_pk"),
        Phase.P7_FEATURES,
        "Rolling batter features as they stood BEFORE each game. Every column "
        "is an expanding aggregate over earlier games only, which is what makes "
        "the row usable as a model input for that game.",
    ),
    GoldTable(
        "pitcher_game",
        "pitcher",
        "one pitcher, one game",
        ("pitcher_id", "game_pk"),
        Phase.P7_FEATURES,
        "Rolling pitcher features as they stood before each game.",
    ),
    GoldTable(
        "park_game",
        "park",
        "one park, one game",
        ("park_id", "game_pk"),
        Phase.P7_FEATURES,
        "Rolling park features as they stood before each game.",
    ),
    GoldTable(
        "league_condition_split",
        "game",
        "one condition bin, one season",
        ("condition_key", "bin_key", "season"),
        Phase.P7_FEATURES,
        "Every statistic by condition bin, pooled league-wide. The view a "
        "person reads: enough denominator to show a shape, at the cost of the "
        "confounding the entity-level baselines remove.",
        is_conditional=True,
    ),
    GoldTable(
        "batter_condition_split",
        "batter",
        "one batter, one season, one condition bin",
        ("player_id", "season", "condition_key", "bin_key"),
        Phase.P7_FEATURES,
        "Every splittable batting statistic under every condition bin, with its "
        "baseline and denominator attached.",
        is_conditional=True,
    ),
    GoldTable(
        "game_conditions",
        "game",
        "one game",
        ("game_pk",),
        Phase.P4_WEATHER,
        "Every condition value for a game: weather, park geometry, solar geometry, "
        "roof state, ABS regime. The join target for all conditional work.",
    ),
    GoldTable(
        "batted_ball",
        "batted_ball",
        "one batted ball",
        ("game_pk", "event_index"),
        Phase.P7_FEATURES,
        "Batted-ball level features with conditions attached. The training grain "
        "for the xHR model, and for field out once home runs are excluded.",
    ),
    GoldTable(
        "batter_season",
        "batter_season",
        "one batter, one season",
        ("batter_id", "season"),
        Phase.P7_FEATURES,
        "A batter's season line: the slash line and the counting stats, with a "
        "name and a club. The table a lookup should open on -- every other "
        "batter table is per game, which returns a player once for each game "
        "he played.",
    ),
    GoldTable(
        "pitch_event",
        "pitch",
        "one pitch",
        ("game_pk", "at_bat_index", "pitch_number"),
        Phase.P9_COMPONENTS,
        "Pitch-level features: location against the batter's own height-scaled "
        "zone, movement, count, ABS challenge state and conditions. The training "
        "grain for the called-strike and contact models. Carries the umpire's "
        "ORIGINAL call, not the call that stood after challenge.",
    ),
    GoldTable(
        "pitch_profile",
        "player_slice",
        "one player, season, hand split, pitch type and location bucket",
        ("player_id", "role", "season", "hand_split", "pitch_type", "loc_grain", "loc_bucket"),
        Phase.P9_COMPONENTS,
        "How a batter or pitcher fares by pitch type and location, "
        "pre-aggregated so a page load never scans the pitch grain. Carries "
        "the league pooled under role 'league', because a .410 xwOBA on "
        "sliders in the heart is unreadable without it.",
    ),
)

GOLD_BY_NAME: dict[str, GoldTable] = {t.name: t for t in GOLD_TABLES}


SILVER_TABLES: tuple[GoldTable, ...] = (
    GoldTable(
        "disengagements",
        "disengagement",
        "one interruption of the delivery",
        ("game_pk", "at_bat_index", "event_index"),
        Phase.P2_MLB_API,
        "Pickoffs, step-offs and other non-pitch interruptions, with the base "
        "parsed from the description. Already present in bronze.actions but "
        "with a null event_type, because the feed types one only when it "
        "resolves a play -- so a query on event_type finds a hundred a season "
        "and this finds nine thousand. Never merged into pitches.",
    ),
    GoldTable(
        "games",
        "game",
        "one game",
        ("game_pk",),
        Phase.P2_MLB_API,
        "Game context with weather parsed into park-relative components, roof "
        "state derived, and the stadium table joined on.",
    ),
    GoldTable(
        "plate_appearances",
        "batter",
        "one plate appearance",
        ("game_pk", "at_bat_index"),
        Phase.P2_MLB_API,
        "Every plate appearance with the base-out state, score and times "
        "through the order as they stood BEFORE it, reconstructed by walking "
        "the game in order.",
    ),
    GoldTable(
        "pitches",
        "pitch",
        "one pitch",
        ("game_pk", "at_bat_index", "pitch_number"),
        Phase.P2_MLB_API,
        "Every pitch with tracking data, its location against the ABS "
        "rectangle, the count the batter faced, challenges remaining on both "
        "sides, and the Statcast expected stats joined on the realigned pitch "
        "number.",
    ),
    GoldTable(
        "game_conditions",
        "game",
        "one game",
        ("game_pk",),
        Phase.P4_WEATHER,
        "Observed and forecast conditions at first pitch and across the game "
        "window, with air density computed from station pressure and the wind "
        "resolved onto the park's own axes. Observed columns are prefixed obs_, "
        "forecast fc_; they are never merged.",
    ),
    GoldTable(
        "challenges",
        "game",
        "one ABS challenge",
        ("game_pk", "play_id"),
        Phase.P2_MLB_API,
        "Every ABS challenge, with the call the umpire originally made "
        "recovered and the challenge state that preceded it.",
        is_conditional=False,
    ),
)

BRONZE_TABLE_NAMES: tuple[str, ...] = (
    "games",
    "plays",
    "pitches",
    "challenges",
    "players",
    "lineups",
    "officials",
    "runners",
    "actions",
    "statcast",
    "weather",
)

SILVER_BY_NAME: dict[str, GoldTable] = {t.name: t for t in SILVER_TABLES}


REFERENCE_TABLES: tuple[GoldTable, ...] = (
    GoldTable(
        "stadiums",
        "park",
        "one park",
        ("park_id",),
        Phase.P1_STADIUM,
        "Hand-curated, human-verified ground truth. Bearings, elevation, geometry, "
        "roof type, surface, humidor. Lives in reference/, not data/, because it "
        "is authored rather than ingested.",
    ),
)
