"""Moneyline arithmetic, including the part most people skip.

A moneyline converts to an implied probability directly, and the two sides of
a market always sum to MORE than one. That excess is the vigorish -- the
bookmaker's margin -- and it is typically four to five percent of the total.

THE MISTAKE THAT MAKES EVERY EDGE LOOK REAL
--------------------------------------------
Comparing a model probability against the raw implied probability of one side
counts the entire margin as edge. At a standard -110 both ways, the two raw
implied probabilities sum to 1.0476, so a model that is exactly as good as the
market appears to have a 2.4% edge on whichever side it leans toward.

Every number here is therefore computed against the DEVIGGED probability: the
market's own view with the margin removed proportionally. A model must beat
that, not the raw price, and the difference decides whether a strategy is
profitable or slowly fatal.
"""

from dataclasses import dataclass

TYPICAL_VIG = 0.0476
"""Total market margin at a standard two-sided -110 price.

Stated so the size of the thing being removed is visible: it is roughly ten
times the edge any honest model expects to find.
"""


def american_to_probability(odds: int) -> float:
    """Implied probability of a single American moneyline price.

    Includes the bookmaker's margin. Use :func:`devig` before comparing this
    with anything.

    Args:
        odds: American odds, e.g. -110 or +145.

    Returns:
        Implied probability, between zero and one.

    Raises:
        ValueError: If the odds are zero or between -100 and 100 exclusive,
            which no market quotes.
    """
    if odds == 0 or -100 < odds < 100:
        msg = f"{odds} is not a valid American moneyline"
        raise ValueError(msg)
    if odds < 0:
        return float(-odds) / (float(-odds) + 100.0)
    return 100.0 / (float(odds) + 100.0)


def probability_to_american(probability: float) -> int:
    """The American moneyline whose implied probability this is, rounded to a whole price.

    The inverse of :func:`american_to_probability`. Never returns a price between -100
    and +100: even money is +100.

    Raises:
        ValueError: If the probability is not strictly between zero and one.
    """
    if not 0.0 < probability < 1.0:
        msg = f"{probability} is not a probability a moneyline can express"
        raise ValueError(msg)
    if probability > 0.5:
        return min(-100, round(-100.0 * probability / (1.0 - probability)))
    return max(100, round(100.0 * (1.0 - probability) / probability))


def american_to_decimal(odds: int) -> float:
    """Decimal payout per unit staked, stake included."""
    if odds < 0:
        return 1.0 + 100.0 / float(-odds)
    return 1.0 + float(odds) / 100.0


def profit_per_unit(odds: int) -> float:
    """What one unit wins, excluding the returned stake."""
    return american_to_decimal(odds) - 1.0


@dataclass(frozen=True, slots=True)
class Market:
    """A two-sided moneyline.

    Attributes:
        home_odds: American price on the home side.
        away_odds: American price on the away side.
    """

    home_odds: int
    away_odds: int

    @property
    def raw_home(self) -> float:
        """Implied home probability, margin included."""
        return american_to_probability(self.home_odds)

    @property
    def raw_away(self) -> float:
        """Implied away probability, margin included."""
        return american_to_probability(self.away_odds)

    @property
    def overround(self) -> float:
        """How much the two sides sum to above one.

        This is the margin. At a standard -110 both ways it is about 0.0476,
        and a model compared against raw prices would appear to have half of
        it as edge on either side.
        """
        return self.raw_home + self.raw_away - 1.0

    def devig(self) -> tuple[float, float]:
        """The market's own probabilities with the margin removed.

        Proportional removal -- each side scaled by the overround. Other
        methods exist and disagree at long prices; proportional is the
        standard choice and, more importantly, it is stated, so the number can
        be reproduced.

        Returns:
            ``(home, away)``, summing to one.
        """
        total = self.raw_home + self.raw_away
        return self.raw_home / total, self.raw_away / total


def break_even_rate(odds: int) -> float:
    """How often a bet at this price must win to lose nothing.

    The number that matters. At -110 it is 52.4%, which is why a coin flip
    bled at that price loses about 4.5% of everything staked.
    """
    return american_to_probability(odds)
