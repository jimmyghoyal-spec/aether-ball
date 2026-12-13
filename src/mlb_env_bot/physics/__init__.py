"""L0 -- deterministic environment engine.

PURITY CONTRACT (CLAUDE.md rule 4), enforced by tests/test_physics_purity.py:

  * no file I/O
  * no network
  * no config reads
  * no global mutable state
  * every function takes explicit arguments and returns values
  * ``mypy --strict`` must pass

Every quantity here is SI. Conversion to display units happens at the
boundary, in units.py, and nowhere else.

Empirical coefficients that this project has not yet sourced (drag coefficient
curves, lift coefficient curves, stadium surface roughness) are REQUIRED
arguments with no default. They are never guessed. See CLAUDE.md rule 1.
"""

from mlb_env_bot.physics import (
    aero,
    atmosphere,
    constants,
    drag,
    solar,
    trajectory,
    units,
    wind,
)

__all__ = [
    "aero",
    "atmosphere",
    "constants",
    "drag",
    "solar",
    "trajectory",
    "units",
    "wind",
]
