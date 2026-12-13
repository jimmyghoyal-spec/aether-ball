"""The feature registry, and the ``as_of`` contract it enforces.

CLAUDE.md rule 3: every feature function takes ``as_of`` and uses only data
timestamped strictly before it. Registering a feature here is what places it
under tests/test_leakage.py. A feature that is not registered is not tested,
so the decorator is the entry fee, not a convenience.

The decorator rejects a bad signature at import time rather than at test time,
so the failure lands on the person writing the feature.
"""

import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

AS_OF_PARAM = "as_of"


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Registration record for one feature function.

    Attributes:
        key: Stable column name in the gold store. Carries its unit, per the
            project convention (``wind_out_mph``, not ``wind``).
        fn: The feature function itself.
        entity: What the feature describes -- batter, pitcher, park, game.
        sources: Upstream tables the feature reads. Used by the leakage suite
            to build a synthetic frame with rows on both sides of ``as_of``.
        description: One line, shown in the dashboard and the catalog doc.
        conditional_on: Condition dimension keys this feature is itself a
            split of, empty for unconditional features.
        nullable: True when the feature legitimately returns None -- a park
            with no sourced bearing, a game with no reported roof state. The
            leakage suite allows None only for these.
        required_columns: Columns the function reads besides the timestamp.
            The leakage suite synthesises a frame carrying exactly these, with
            deliberately extreme values after ``as_of``, so a feature that
            reads the future produces a visibly different number rather than a
            rounding difference. A feature that declares nothing is not really
            tested, which is why this is not optional in practice.
        timestamp_column: Column the suite fills with event times.
    """

    key: str
    fn: Callable[..., object]
    entity: str
    sources: tuple[str, ...]
    description: str
    conditional_on: tuple[str, ...] = ()
    nullable: bool = False
    required_columns: tuple[str, ...] = ()
    timestamp_column: str = "ts"

    @property
    def module(self) -> str:
        """Defining module, for error messages."""
        return self.fn.__module__

    @property
    def qualname(self) -> str:
        """Fully qualified name, for error messages."""
        return f"{self.fn.__module__}.{self.fn.__qualname__}"


@dataclass(slots=True)
class FeatureRegistry:
    """Every registered feature, keyed by gold-store column name."""

    _specs: dict[str, FeatureSpec] = field(default_factory=dict)

    def register(self, spec: FeatureSpec) -> None:
        """Add a spec, rejecting duplicate keys.

        Raises:
            ValueError: If the key is already registered. Two features writing
                one column would make the gold store depend on import order.
        """
        if spec.key in self._specs:
            existing = self._specs[spec.key]
            msg = (
                f"feature key {spec.key!r} is already registered by "
                f"{existing.qualname}; cannot re-register from {spec.qualname}"
            )
            raise ValueError(msg)
        self._specs[spec.key] = spec

    def get(self, key: str) -> FeatureSpec:
        """Look up one spec by key.

        Raises:
            KeyError: If no feature owns that key.
        """
        return self._specs[key]

    def keys(self) -> tuple[str, ...]:
        """Registered keys, sorted."""
        return tuple(sorted(self._specs))

    def __iter__(self) -> Iterator[FeatureSpec]:
        """Iterate specs in key order."""
        return iter(sorted(self._specs.values(), key=lambda s: s.key))

    def __len__(self) -> int:
        """Number of registered features."""
        return len(self._specs)

    def clear(self) -> None:
        """Empty the registry. Tests only."""
        self._specs.clear()


registry = FeatureRegistry()


def _validate_as_of_signature(fn: Callable[..., object]) -> None:
    """Reject a feature whose signature cannot honour the as_of contract.

    Raises:
        TypeError: If ``as_of`` is missing, positional-only, defaulted, or not
            annotated as ``datetime``.
    """
    sig = inspect.signature(fn)
    name = f"{fn.__module__}.{fn.__qualname__}"

    if AS_OF_PARAM not in sig.parameters:
        msg = (
            f"{name} has no {AS_OF_PARAM!r} parameter. Every feature function "
            "takes as_of (CLAUDE.md rule 3)."
        )
        raise TypeError(msg)

    param = sig.parameters[AS_OF_PARAM]

    if param.kind is inspect.Parameter.POSITIONAL_ONLY:
        msg = (
            f"{name} declares {AS_OF_PARAM!r} positional-only. It must be "
            "passable by keyword so call sites are self-documenting."
        )
        raise TypeError(msg)

    if param.default is not inspect.Parameter.empty:
        msg = (
            f"{name} gives {AS_OF_PARAM!r} a default of {param.default!r}. "
            "A defaulted as_of is a leak waiting to happen -- a caller that "
            "forgets it would silently read the future."
        )
        raise TypeError(msg)

    annotation = param.annotation
    if annotation is inspect.Parameter.empty:
        msg = f"{name} leaves {AS_OF_PARAM!r} unannotated; annotate it as datetime."
        raise TypeError(msg)

    if annotation is not datetime and str(annotation).split(".")[-1] != "datetime":
        msg = f"{name} annotates {AS_OF_PARAM!r} as {annotation!r}; it must be datetime."
        raise TypeError(msg)


def feature(
    *,
    key: str,
    entity: str,
    sources: tuple[str, ...],
    description: str,
    conditional_on: tuple[str, ...] = (),
    nullable: bool = False,
    required_columns: tuple[str, ...] = (),
    timestamp_column: str = "ts",
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Register a feature function and enforce its ``as_of`` signature.

    Args:
        key: Gold-store column name, units included.
        entity: Entity the feature describes.
        sources: Upstream table names the feature reads.
        description: One-line description for the catalog and dashboard.
        conditional_on: Condition dimension keys, if this is a split.
        nullable: Whether None is a legitimate return.
        required_columns: Columns the function reads, so the leakage suite can
            build a frame that actually exercises it.
        timestamp_column: Column holding event times.

    Returns:
        A decorator that registers the function and returns it unchanged.

    Raises:
        TypeError: If the signature violates the as_of contract.
        ValueError: If the key is already taken.
    """

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        _validate_as_of_signature(fn)
        registry.register(
            FeatureSpec(
                key=key,
                fn=fn,
                entity=entity,
                sources=sources,
                description=description,
                conditional_on=conditional_on,
                nullable=nullable,
                required_columns=required_columns,
                timestamp_column=timestamp_column,
            )
        )
        return fn

    return decorate
