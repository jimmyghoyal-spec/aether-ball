"""mlb-env-bot: how physical and contextual conditions move MLB outcomes.

Layer order is strict and enforced by tests/test_architecture.py:

    L0  physics/   deterministic environment engine, no ML, pure
    L1  models/    calibrated component probabilities
    L2  sim/       Monte Carlo game simulator composing L1
    L3  anomaly/   pre-game flags + post-game residual attribution

Nothing imports downward out of order. Environment effects enter through L1
component models, never as a game-level multiplier.
"""

__version__ = "0.1.0"

LAYERS: dict[str, int] = {
    "physics": 0,
    "models": 1,
    "sim": 2,
    "anomaly": 3,
}
