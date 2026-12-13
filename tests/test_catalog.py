"""Catalog integrity.

The catalog drives the doc, the dashboard and the split policies, so a broken
entry here surfaces in three places at once.
"""

import re
from itertools import pairwise

import pytest

from mlb_env_bot.features.catalog import CATALOG
from mlb_env_bot.features.catalog_types import Catalog, Stat


def test_stat_keys_are_unique() -> None:
    """Duplicate keys would make the gold schema depend on import order."""
    keys = [s.key for s in CATALOG.stats]
    assert len(keys) == len(set(keys))


def test_condition_keys_are_unique() -> None:
    """Duplicate condition keys would collide in split column suffixes."""
    keys = [c.key for c in CATALOG.conditions]
    assert len(keys) == len(set(keys))


def test_duplicate_stat_key_is_rejected() -> None:
    """The Catalog constructor refuses duplicates."""
    stat = CATALOG.stats[0]
    with pytest.raises(ValueError, match="duplicate stat key"):
        Catalog(stats=(stat, stat))


@pytest.mark.parametrize("stat", CATALOG.stats, ids=lambda s: s.key)
def test_stat_keys_are_snake_case(stat: Stat) -> None:
    """Keys become Parquet column names, so they are lowercase snake case."""
    assert re.fullmatch(r"[a-z][a-z0-9_]*", stat.key), stat.key


@pytest.mark.parametrize("stat", CATALOG.stats, ids=lambda s: s.key)
def test_every_stat_has_a_definition(stat: Stat) -> None:
    """An undefined statistic becomes a silent bug three phases later."""
    assert len(stat.definition) > 20, f"{stat.key} definition is too thin"


@pytest.mark.parametrize("cond", CATALOG.conditions, ids=lambda c: c.key)
def test_every_condition_states_a_null_policy(cond) -> None:
    """CLAUDE.md rule 1: a missing value must have a stated, non-defaulting policy.

    The banned shapes are a policy that assigns a substitute value. A policy
    that says it will NOT default is fine, and several say exactly that.
    """
    policy = cond.null_policy.lower()
    assert policy, f"{cond.key} has no null policy"

    banned = ("assume ", "default to", "defaults to", "fall back to", "impute")
    for phrase in banned:
        assert phrase not in policy, (
            f"{cond.key} null policy substitutes a value ({phrase!r}): {cond.null_policy}"
        )


@pytest.mark.parametrize("cond", CATALOG.conditions, ids=lambda c: c.key)
def test_every_condition_states_a_prior(cond) -> None:
    """A split with no stated expectation cannot be disconfirmed by its result."""
    assert cond.hypothesis, f"{cond.key} has no prior"


def test_condition_bins_do_not_overlap() -> None:
    """Numeric bins within a dimension must partition, not overlap.

    Overlapping bins would double-count plate appearances and inflate every
    denominator in the split.
    """
    problems: list[str] = []
    for cond in CATALOG.conditions:
        numeric = [b for b in cond.bins if b.lower is not None or b.upper is not None]
        if len(numeric) < 2:
            continue
        ordered = sorted(numeric, key=lambda b: b.lower if b.lower is not None else -1e18)
        for prev, nxt in pairwise(ordered):
            prev_upper = prev.upper if prev.upper is not None else 1e18
            nxt_lower = nxt.lower if nxt.lower is not None else -1e18
            if nxt_lower < prev_upper:
                problems.append(f"{cond.key}: {prev.key} overlaps {nxt.key}")
    assert not problems, "overlapping bins:\n" + "\n".join(problems)


def test_condition_bins_have_no_gaps() -> None:
    """Numeric bins must be contiguous, so no observation falls outside every bin."""
    problems: list[str] = []
    for cond in CATALOG.conditions:
        numeric = [b for b in cond.bins if b.lower is not None or b.upper is not None]
        if len(numeric) < 2:
            continue
        ordered = sorted(numeric, key=lambda b: b.lower if b.lower is not None else -1e18)
        for prev, nxt in pairwise(ordered):
            if prev.upper is not None and nxt.lower is not None and nxt.lower > prev.upper:
                problems.append(
                    f"{cond.key}: gap between {prev.key} (<{prev.upper}) "
                    f"and {nxt.key} (>={nxt.lower})"
                )
    assert not problems, "gaps between bins:\n" + "\n".join(problems)


def test_every_policy_references_real_conditions() -> None:
    """A policy naming a condition that does not exist would silently do nothing."""
    known = {c.key for c in CATALOG.conditions}
    for policy in CATALOG.policies:
        unknown = set(policy.condition_keys) - known
        assert not unknown, f"policy references unknown conditions: {sorted(unknown)}"


def test_every_policy_references_real_stat_families() -> None:
    """Same for stat families."""
    known = set(CATALOG.stat_families())
    for policy in CATALOG.policies:
        unknown = set(policy.stat_families) - known
        assert not unknown, f"policy references unknown families: {sorted(unknown)}"


def test_every_splittable_stat_is_covered_by_a_policy() -> None:
    """A splittable statistic no policy covers would never actually be split."""
    covered = {f for p in CATALOG.policies for f in p.stat_families}
    orphans = sorted({s.family for s in CATALOG.stats if s.splittable} - covered)
    assert not orphans, f"splittable families with no policy: {orphans}"


def test_split_count_is_reported() -> None:
    """The multiple-comparison budget is computable and non-trivial."""
    assert CATALOG.split_count() > 0


def test_doc_renders() -> None:
    """The generated doc renders without error and covers every entry."""
    from mlb_env_bot.features.catalog_doc import render

    text = render(CATALOG)
    for stat in CATALOG.stats:
        assert f"`{stat.key}`" in text, f"{stat.key} missing from generated doc"
    for cond in CATALOG.conditions:
        assert f"`{cond.key}`" in text, f"{cond.key} missing from generated doc"


@pytest.mark.parametrize("cond", CATALOG.conditions, ids=lambda c: c.key)
def test_confounds_is_a_tuple_not_a_string(cond) -> None:
    """A one-element tuple needs its trailing comma.

    ``confounds=("one reason")`` is a bare string, and every consumer that
    joins or iterates it then walks it character by character. The generated
    doc rendered one confound as ``s; t; r; o; n; g; l; y`` before this test
    existed.
    """
    assert not isinstance(cond.confounds, str), (
        f"{cond.key}: confounds is a string, not a tuple. "
        "A single-element tuple needs a trailing comma."
    )
    assert all(isinstance(c, str) for c in cond.confounds)


@pytest.mark.parametrize("stat", CATALOG.stats, ids=lambda s: s.key)
def test_stat_notes_is_a_string(stat: Stat) -> None:
    """Same class of mistake on the stats side."""
    assert isinstance(stat.notes, str)


def test_policy_tuples_are_tuples() -> None:
    """Policy stat_families and condition_keys are tuples, not bare strings."""
    for policy in CATALOG.policies:
        assert not isinstance(policy.stat_families, str)
        assert not isinstance(policy.condition_keys, str)
