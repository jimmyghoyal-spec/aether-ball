"""The as_of contract (CLAUDE.md rule 3).

Every feature function takes ``as_of`` and uses only data timestamped strictly
before it. Two layers of enforcement:

  1. Signature -- the registry rejects a bad signature at import time. These
     tests prove the rejection actually happens, because a decorator that
     silently accepted anything would be worse than none.
  2. Behaviour -- every registered feature is run twice, once on a frame that
     contains post-as_of rows and once on the same frame with those rows
     removed. The outputs must be identical.

The behavioural check is the one that catches a real leak. A feature can have
a perfect signature and still read the future.
"""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from mlb_env_bot.features import rolling as _rolling  # noqa: F401
from mlb_env_bot.features import team_form as _team_form  # noqa: F401
from mlb_env_bot.features.registry import (
    FeatureRegistry,
    FeatureSpec,
    _validate_as_of_signature,
    registry,
)

pytestmark = pytest.mark.leakage

CUTOFF = datetime(2026, 7, 4, 18, 5, tzinfo=UTC)


def test_rejects_missing_as_of() -> None:
    """A feature with no as_of parameter is refused."""

    def bad(frame: pd.DataFrame) -> float:
        return 0.0

    with pytest.raises(TypeError, match="no 'as_of' parameter"):
        _validate_as_of_signature(bad)


def test_rejects_defaulted_as_of() -> None:
    """A defaulted as_of is refused -- a caller that forgets it reads the future."""

    def bad(frame: pd.DataFrame, as_of: datetime = CUTOFF) -> float:
        return 0.0

    with pytest.raises(TypeError, match="default"):
        _validate_as_of_signature(bad)


def test_rejects_positional_only_as_of() -> None:
    """as_of must be passable by keyword so call sites are self-documenting."""

    def bad(frame: pd.DataFrame, as_of: datetime, /) -> float:
        return 0.0

    with pytest.raises(TypeError, match="positional-only"):
        _validate_as_of_signature(bad)


def test_rejects_wrong_annotation() -> None:
    """as_of annotated as something other than datetime is refused."""

    def bad(frame: pd.DataFrame, *, as_of: str) -> float:
        return 0.0

    with pytest.raises(TypeError, match="must be datetime"):
        _validate_as_of_signature(bad)


def test_rejects_unannotated_as_of() -> None:
    """An unannotated as_of is refused."""

    def bad(frame: pd.DataFrame, *, as_of) -> float:
        return 0.0

    with pytest.raises(TypeError, match="unannotated"):
        _validate_as_of_signature(bad)


def test_accepts_correct_signature() -> None:
    """The shape every feature must have."""

    def good(frame: pd.DataFrame, *, as_of: datetime) -> float:
        return float(len(frame[frame["ts"] < as_of]))

    _validate_as_of_signature(good)


def test_duplicate_key_rejected() -> None:
    """Two features cannot own the same gold-store column."""
    local = FeatureRegistry()

    def fn_a(frame: pd.DataFrame, *, as_of: datetime) -> float:
        return 0.0

    def fn_b(frame: pd.DataFrame, *, as_of: datetime) -> float:
        return 1.0

    local.register(FeatureSpec("dup_key", fn_a, "batter", ("t",), "first"))
    with pytest.raises(ValueError, match="already registered"):
        local.register(FeatureSpec("dup_key", fn_b, "batter", ("t",), "second"))


def _frame_for(spec: FeatureSpec, cutoff: datetime) -> pd.DataFrame:
    """Rows on both sides of a cutoff, carrying what this feature reads.

    The future half is deliberately extreme and categorically different: a
    feature that reads it produces a visibly different number rather than a
    rounding difference, so the assertion fails loudly instead of by a hair.
    """
    past = [{spec.timestamp_column: cutoff - timedelta(days=d)} for d in range(1, 41)]
    future = [{spec.timestamp_column: cutoff + timedelta(days=d)} for d in range(0, 21)]

    for index, row in enumerate(past):
        for column in spec.required_columns:
            row[column] = "walk" if column == "event_type" else 1.0 + index * 0.01
    for row in future:
        for column in spec.required_columns:
            row[column] = "home_run" if column == "event_type" else 900.0

    frame = pd.DataFrame(past + future)
    return frame.sort_values(spec.timestamp_column).reset_index(drop=True)


def test_registry_is_not_empty() -> None:
    """The harness is worthless if nothing has been registered under it."""
    assert len(registry) > 0, "no features registered; the leakage suite is not covering anything"


def test_every_feature_declares_what_it_reads() -> None:
    """A feature that declares no columns cannot really be tested.

    The suite synthesises a frame from these declarations, so an empty one
    yields a frame with nothing in it and an assertion that always passes.
    """
    for spec in registry:
        assert spec.required_columns, (
            f"{spec.key} declares no required_columns, so the leakage suite "
            "cannot build a frame that exercises it"
        )


def test_registry_features_ignore_the_future() -> None:
    """Every registered feature returns the same value with the future removed.

    This is the check the whole harness exists for. Each feature is run twice,
    once on a frame containing rows at and after ``as_of`` and once with those
    rows deleted. The two answers must be identical.
    """
    failures: list[str] = []
    for spec in registry:
        frame = _frame_for(spec, CUTOFF)
        truncated = frame[frame[spec.timestamp_column] < CUTOFF].reset_index(drop=True)

        with_future = spec.fn(frame, as_of=CUTOFF)
        without_future = spec.fn(truncated, as_of=CUTOFF)
        if with_future != without_future:
            failures.append(
                f"{spec.key} ({spec.qualname}): {with_future!r} with future rows, "
                f"{without_future!r} without"
            )

    assert not failures, "features read data at or after as_of:\n" + "\n".join(failures)


def test_a_feature_that_reads_the_future_is_caught() -> None:
    """The suite has to be able to fail. This proves it does.

    A deliberately leaky feature -- one that averages the whole frame instead
    of the part before as_of -- must be detected by exactly the comparison
    above.
    """
    spec = FeatureSpec(
        key="deliberately_leaky",
        fn=lambda frame, *, as_of: float(frame["value"].mean()),  # noqa: ARG005
        entity="batter",
        sources=("silver.plate_appearances",),
        description="Reads every row regardless of as_of.",
        required_columns=("value",),
    )
    frame = _frame_for(spec, CUTOFF)
    truncated = frame[frame["ts"] < CUTOFF]

    assert spec.fn(frame, as_of=CUTOFF) != spec.fn(truncated, as_of=CUTOFF)


def test_features_return_none_rather_than_a_default() -> None:
    """With no prior history a rate is unknown, not zero.

    A zero would claim the batter had been measured and found to have no
    walks. Counting features legitimately return zero, which is why only the
    nullable ones are checked.
    """
    for spec in registry:
        if not spec.nullable:
            continue
        empty = _frame_for(spec, CUTOFF)
        empty = empty[empty[spec.timestamp_column] > CUTOFF]
        assert spec.fn(empty, as_of=CUTOFF) is None, (
            f"{spec.key} returned a value with no prior events"
        )


def test_boundary_is_strictly_before() -> None:
    """A row timestamped exactly at as_of is future, not past.

    Fence-post errors here are the most common real leak. A game starting at
    the as_of instant has not happened yet.
    """
    from mlb_env_bot.features.rolling import _before

    spec = next(iter(registry))
    frame = _frame_for(spec, CUTOFF)
    kept = _before(frame, CUTOFF, spec.timestamp_column)

    assert len(kept) == 40
    assert (kept[spec.timestamp_column] < CUTOFF).all()


def test_every_registered_feature_declares_sources() -> None:
    """A feature with no declared sources cannot be leakage-tested properly."""
    for spec in registry:
        assert spec.sources, f"{spec.key} declares no upstream sources"


def test_no_shuffled_splits_in_codebase() -> None:
    """No random or shuffled splitting anywhere (CLAUDE.md rule 2).

    This is time-series data. A shuffled split trains on the future and
    validates on the past, and every metric it produces is fiction.
    """
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src"
    banned = (
        "shuffle=True",
        "KFold(",
        "StratifiedKFold(",
        "train_test_split(",
        "ShuffleSplit(",
        "cross_val_score(",
    )

    offenders: list[str] = []
    for path in src.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            if token in text:
                offenders.append(f"{path.relative_to(src)}: {token}")

    assert not offenders, (
        "shuffled or random splitting found; this is time-series data and "
        "validation must be walk-forward (CLAUDE.md rule 2):\n" + "\n".join(offenders)
    )


def test_the_wind_transfer_uses_only_earlier_games() -> None:
    """A park's wind transfer must not be measured from games it will explain.

    The slope between MLB's in-park reading and Open-Meteo's free-stream is a
    park property, which makes it tempting to fit once on the season and apply
    it throughout. That is the same leak the carry index carried before Phase
    16: a June ball adjusted by August's readings.

    Measuring with an `as_of` cutoff must therefore give a DIFFERENT answer
    early in the season than late, and must be unaffected by anything after
    the cutoff.
    """
    from mlb_env_bot.config import get_settings
    from mlb_env_bot.features.wind_transfer import measure_transfer
    from mlb_env_bot.storage import table_path

    settings = get_settings()
    if not table_path("silver", "games", settings).exists():
        pytest.skip("silver not built")

    early = measure_transfer(settings, as_of="2026-05-15")
    late = measure_transfer(settings, as_of="2026-09-01")
    if early.empty or late.empty:
        pytest.skip("not enough open-air games to measure")

    assert int(early["games"].sum()) < int(late["games"].sum())
    again = measure_transfer(settings, as_of="2026-05-15")
    assert early["shrunk_slope"].tolist() == again["shrunk_slope"].tolist()


def test_directional_carry_reads_no_future_conditions() -> None:
    """The feature uses the ball's own air, which is contemporaneous.

    Not a leak, for the reason CLAUDE.md gives about observed weather: an xHR
    model scores a ball that has already been struck, so the air it flew
    through is not future information. The forward-looking pieces are the
    forecast source and the wind transfer, and the transfer is covered above.

    What this pins is that nothing in the computation reaches across ROWS --
    a ball's carry must depend on its own conditions and no other ball's.
    """
    import pandas as pd

    from mlb_env_bot.features.directional_carry import attach_directional_carry

    frame = pd.DataFrame(
        {
            "game_pk": [1, 2],
            "park_id": ["wrigley_field", "wrigley_field"],
            "official_date": ["2026-06-01", "2026-09-01"],
            "spray_angle_deg": [20.0, 20.0],
            "env_air_density_kg_m3": [1.15, 1.15],
            "env_wind_out_to_center_mph": [6.0, 6.0],
            "env_wind_cross_l_to_r_mph": [4.0, 4.0],
            "elevation_m": [182.0, 182.0],
        }
    )

    both = attach_directional_carry(frame, apply_transfer=False)
    first_only = attach_directional_carry(frame.head(1), apply_transfer=False)

    assert float(both["directional_carry_index"].iloc[0]) == pytest.approx(
        float(first_only["directional_carry_index"].iloc[0])
    )
