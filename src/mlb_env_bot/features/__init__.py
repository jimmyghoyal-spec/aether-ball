"""Feature store construction and the as_of contract.

Every feature function takes ``as_of`` and reads only data timestamped
strictly before it (CLAUDE.md rule 3). The registry here is what
tests/test_leakage.py walks, so registering a feature is what puts it under
the leakage suite.
"""

from mlb_env_bot.features.registry import FeatureSpec, feature, registry

__all__ = ["FeatureSpec", "feature", "registry"]
