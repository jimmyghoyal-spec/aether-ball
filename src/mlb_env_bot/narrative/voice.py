"""A vocabulary calibrated to evidence.

THE PROBLEM THIS MODULE EXISTS FOR
-----------------------------------
Every phase of this project has been careful about uncertainty. Phase 11
reports a false-flag budget next to its flags. Phase 12 prints the resolution
floor above the comparison it would otherwise flatter. Phase 8 reports a null
as a finding.

Prose is where all of that gets thrown away. "+0.64 home runs per game at
z = 3.19, park-adjusted" becomes "the ball is flying out tonight", and nobody
who reads the second sentence knows they are reading the first. The whole
system's discipline can be undone in the last hundred lines.

So the wording is not chosen by whoever writes the template. It is a function
of the evidence, defined here, applied everywhere, and tested.

TWO SCALES, KEPT SEPARATE
-------------------------
**How sure** is about the evidence: z, sample size, whether the effect is
resolvable at all. **How much** is about the size of the effect in units
someone can picture. They are independent -- a large effect can be poorly
evidenced and a tiny one can be certain -- and collapsing them is how "highly
significant" comes to mean "big".

THE BANNED REGISTER
-------------------
Certain words cannot be earned by any amount of evidence this project can
produce about a single baseball game, so they are never available. A test
asserts no generated sentence contains one.
"""

from dataclasses import dataclass
from math import isfinite

BANNED = (
    "will ",
    "guarantee",
    "guaranteed",
    "certainly",
    "definitely",
    "proves",
    "proven",
    "undoubtedly",
    "always",
    "never fails",
    "sure thing",
    "lock",
)

RESOLVED_Z = 2.5
"""Above this, an effect may be described as clear.

Matched to the Phase 11 flag threshold so the narrative and the detector agree
about what counts. Below it the vocabulary hedges, and below 1.5 it declines
to make a claim at all.
"""

SUGGESTIVE_Z = 1.5


@dataclass(frozen=True, slots=True)
class Evidence:
    """How well something is known.

    Attributes:
        estimate: The effect, in whatever unit the caller is working in.
        z: Estimate over its standard error. Not finite when undefined.
        n: Observations behind it.
    """

    estimate: float
    z: float = float("nan")
    n: int = 0

    @property
    def resolvable(self) -> bool:
        """Whether the evidence supports any claim at all."""
        return isfinite(self.z) and abs(self.z) >= SUGGESTIVE_Z


def confidence(evidence: Evidence) -> str:
    """How firmly the finding may be stated.

    An undefined z reads as the weakest case, never the strongest. That is the
    same failure the Phase 12 backtest shipped with once: a NaN sailed past
    every threshold and came out as "resolved", the most confident wording
    available, on no evidence at all.
    """
    if not isfinite(evidence.z):
        return "cannot be separated from noise"
    magnitude = abs(evidence.z)
    if magnitude < 1.0:
        return "is indistinguishable from noise"
    if magnitude < SUGGESTIVE_Z:
        return "is not separable from noise with this much data"
    if magnitude < RESOLVED_Z:
        return "is suggestive but short of resolvable"
    if magnitude < 4.0:
        return "is clear"
    return "is unambiguous"


def qualifier(evidence: Evidence) -> str:
    """A single adverb matching the evidence, or an empty string.

    Empty rather than a weak word when nothing can be claimed, because the
    sentence should then be rewritten rather than softened.
    """
    if not isfinite(evidence.z):
        return ""
    magnitude = abs(evidence.z)
    if magnitude < SUGGESTIVE_Z:
        return ""
    if magnitude < RESOLVED_Z:
        return "perhaps"
    if magnitude < 4.0:
        return "likely"
    return "clearly"


def home_runs(value: float) -> str:
    """A home run count in words someone can picture.

    Deliberately coarse. Reporting "0.37 home runs" to a reader implies a
    precision the model does not have on a single game, even though the number
    is exactly right on average across a thousand.
    """
    size = abs(value)
    if size < 0.05:
        return "essentially nothing"
    if size < 0.2:
        return "a small fraction of a home run"
    if size < 0.45:
        return "a third of a home run or so"
    if size < 0.75:
        return "about half a home run"
    if size < 1.5:
        return "roughly a home run"
    return f"about {value:.0f} home runs"


def direction(value: float, *, up: str = "helped", down: str = "suppressed") -> str:
    """Which way an effect pointed."""
    return up if value >= 0 else down


def carry_phrase(index: float | None) -> str:
    """Describe an air's carry in plain terms.

    The index is park-relative by construction -- 100 is this park's own
    seasonal normal -- so the comparison is always to the same park on an
    ordinary night, never to some league reference.
    """
    if index is None:
        return "the air is not known"
    if index >= 106:
        return "the air is carrying unusually well"
    if index >= 102:
        return "the air is carrying a little better than normal here"
    if index > 98:
        return "the air is about normal for this park"
    if index > 94:
        return "the air is holding the ball up a little"
    return "the air is holding the ball up hard"


def sentence_is_clean(text: str) -> tuple[bool, str]:
    """Whether a sentence avoids the banned register.

    Returns:
        ``(clean, offending_word)``.
    """
    lowered = text.lower()
    for word in BANNED:
        if word in lowered:
            return False, word.strip()
    return True, ""


def park_name(park_id: str) -> str:
    """A park id as a readable name.

    ``oriole_park_at_camden_yards`` becomes ``Oriole Park at Camden Yards``.
    The small joining words stay lowercase, which is what makes it read as a
    name rather than as a headline.
    """
    small = {"at", "of", "the", "in", "on"}
    words = park_id.replace("_", " ").split()
    return " ".join(
        word if index and word in small else word.capitalize() for index, word in enumerate(words)
    )


def open_sentence(text: str) -> str:
    """Capitalise a phrase that was written to sit mid-sentence.

    The vocabulary returns lowercase fragments so they can be embedded, which
    means a template starting with one produces a sentence starting in lower
    case. Rather than keep two versions of every phrase, they are capitalised
    at the point of use.
    """
    return text[:1].upper() + text[1:] if text else text
