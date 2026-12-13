"""Fit the drag curve where a batted ball actually flies.

THE GAP THIS CLOSES
-------------------
Phase 6 measured drag from 658,252 pitches and could only measure it over
68-98 mph, because that is where pitches live. It then said so plainly: a
batted ball spends about 77% of its flight outside that window, the engine
flies a fly ball some 15 to 20 feet too far as a result, and therefore the
project reports a park-relative INDEX rather than a distance, because an index
is a ratio and cancels what is common to numerator and denominator.

That was the right call with the evidence available. Phase 6 explicitly
declined to fit the unmeasured region against a handful of aggregate cells --
"it would be curve-fitting, not physics".

The evidence available is now different. Statcast publishes a landing distance
for every batted ball, and for home runs that distance is PROJECTED to field
level, which is exactly the quantity the integrator computes. Fitting one
parameter against thousands of individually measured flights is a measurement,
not a curve fit.

WHY HOME RUNS ONLY, AND WHAT THAT COSTS
---------------------------------------
Statcast reports where a ball was fielded, not where it would have landed,
except for home runs. A caught fly ball's distance is the horizontal distance
at glove height, several feet short of the full flight, and mixing the two
would bias the fit toward too much drag.

Home runs are selected on distance, which is a real hazard: conditioning on a
long flight and then fitting the parameter that controls flight length invites
an upward bias. The defence is to check stability against progressively
stronger selection. A ball hit 430 feet clears every fence in baseball, so
within that subset selection is not operating at all -- if the fitted value is
flat across those thresholds, selection is not driving it.

WHAT IS NOT FITTED
------------------
The measured 68-98 mph quadratic is untouched. It is real data and this module
has nothing better to say about it. Only the extrapolations are fitted, and of
those only the low-speed end does any work: extending the high-speed side by
40% moves a 420-foot flight by less than half a foot, because the ball is
above 98 mph for only a moment after contact.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlb_env_bot.config import Settings, get_settings
from mlb_env_bot.logging_setup import get_logger
from mlb_env_bot.physics.aero import DragExtension
from mlb_env_bot.physics.carry import fly_reference_ball
from mlb_env_bot.storage import read_table

log = get_logger(__name__)

REQUIRED = (
    "launch_speed_mph",
    "launch_angle_deg",
    "spray_angle_deg",
    "total_distance_ft",
    "env_air_density_kg_m3",
)

MIN_DISTANCE_FT = 300.0
"""Below this a home run is a wall-scraper down a short line.

Those are genuine home runs and poor measurements of carry: the projection has
less flight to work from and the ball is often still rising steeply.
"""


@dataclass(slots=True)
class DragFit:
    """What a fit produced.

    Attributes:
        low_speed_rise: The fitted parameter.
        balls: Flights compared.
        mean_error_ft: Predicted minus observed, after fitting. Near zero by
            construction; reported so it can be seen to be.
        rmse_ft: Spread of the per-ball error, which is the honest measure of
            what the engine can do.
        median_absolute_error_ft: Less sensitive to the tail than RMSE.
        stability: Fitted value at increasing distance thresholds, which is
            the selection-bias check.
    """

    low_speed_rise: float
    balls: int
    mean_error_ft: float
    rmse_ft: float
    median_absolute_error_ft: float
    stability: dict[str, float]

    def describe(self) -> str:
        """One-line human summary."""
        return (
            f"low-speed rise {self.low_speed_rise:.3f} from {self.balls:,} home "
            f"runs; residual RMSE {self.rmse_ft:.1f} ft, median absolute error "
            f"{self.median_absolute_error_ft:.1f} ft"
        )


def load_flights(
    settings: Settings | None = None, *, min_distance_ft: float = MIN_DISTANCE_FT
) -> pd.DataFrame:
    """Home runs with everything needed to re-fly them.

    Raises:
        ValueError: If the feature store lacks the measured distance.
    """
    frame = read_table("gold", "batted_ball", settings or get_settings())
    missing = [c for c in REQUIRED if c not in frame.columns]
    if missing:
        msg = f"batted_ball lacks {missing}; rebuild the feature store"
        raise ValueError(msg)

    flights = frame[frame["is_home_run"]].dropna(subset=list(REQUIRED))
    flights = flights[flights["total_distance_ft"] >= min_distance_ft]
    log.info("drag_fit_flights", balls=len(flights))
    return flights.reset_index(drop=True)


def predicted_distances(
    flights: pd.DataFrame, low_speed_rise: float, high_speed_rise: float = 0.0
) -> np.ndarray:
    """Re-fly every ball under a candidate drag curve.

    Each ball is flown with its own exit velocity, launch angle, spray angle,
    air density and wind. Backspin is the one input Statcast does not publish
    per ball, so the calibrated reference value is used throughout -- which is
    a source of scatter rather than of bias, provided the reference is
    representative.
    """
    extension = DragExtension(low_speed_rise=low_speed_rise, high_speed_rise=high_speed_rise)

    def column(name: str, default: float = 0.0) -> np.ndarray:
        if name not in flights.columns:
            return np.full(len(flights), default)
        return pd.to_numeric(flights[name], errors="coerce").fillna(default).to_numpy(dtype=float)

    density = column("env_air_density_kg_m3")
    wind_out = column("env_wind_out_to_center_mph")
    wind_cross = column("env_wind_cross_l_to_r_mph")
    speed = column("launch_speed_mph")
    angle = column("launch_angle_deg")
    spray = column("spray_angle_deg")

    out = np.empty(len(flights), dtype=float)
    for i in range(len(flights)):
        flight = fly_reference_ball(
            density[i],
            wind_out[i],
            wind_cross[i],
            exit_velocity_mph=speed[i],
            launch_angle_deg=angle[i],
            spray_angle_deg=spray[i],
            drag_extension=extension,
        )
        out[i] = flight.distance_ft if flight.landed else np.nan

    return out


def _mean_error(flights: pd.DataFrame, low_speed_rise: float) -> float:
    """Predicted minus observed, in feet, averaged over the sample."""
    predicted = predicted_distances(flights, low_speed_rise)
    return float(np.nanmean(predicted - flights["total_distance_ft"].to_numpy()))


def solve(
    flights: pd.DataFrame,
    *,
    bracket: tuple[float, float] = (0.0, 6.0),
    tolerance: float = 0.01,
    max_steps: int = 24,
) -> float:
    """Find the low-speed rise that makes the engine unbiased.

    Bisection on the mean signed error, which is monotone in the parameter:
    more low-speed drag can only shorten a flight. Bisection rather than a
    general optimiser because monotonicity makes it exact and because every
    evaluation costs a few thousand trajectory integrations.

    Args:
        flights: Home runs to fit against.
        bracket: Range to search. The upper end is far past anything physical.
        tolerance: Stop when the mean error is inside this many feet.
        max_steps: Cap on bisection steps.

    Returns:
        The fitted parameter.
    """
    low, high = bracket
    error_low = _mean_error(flights, low)
    if error_low < 0:
        log.warning("drag_fit_underruns", mean_error_ft=error_low)
        return low

    for _ in range(max_steps):
        mid = 0.5 * (low + high)
        error = _mean_error(flights, mid)
        if abs(error) <= tolerance:
            return mid
        if error > 0:
            low = mid
        else:
            high = mid

    return 0.5 * (low + high)


def fit(
    settings: Settings | None = None,
    *,
    sample: int = 1200,
    seed: int = 17,
) -> DragFit:
    """Fit the low-speed drag rise and check it against selection.

    Args:
        settings: Settings override.
        sample: Flights per evaluation. The full set is used for the final
            residuals; the search runs on a sample because each evaluation
            integrates one trajectory per ball.
        seed: Sampling seed.

    Returns:
        The fit, including its stability across distance thresholds.
    """
    flights = load_flights(settings)
    rng = np.random.default_rng(seed)
    drawn = (
        flights.iloc[rng.choice(len(flights), sample, replace=False)]
        if len(flights) > sample
        else flights
    )

    fitted = solve(drawn)

    stability: dict[str, float] = {}
    for threshold in (340.0, 380.0, 420.0):
        subset = flights[flights["total_distance_ft"] >= threshold]
        if len(subset) < 200:
            continue
        drawn_subset = subset.iloc[rng.choice(len(subset), min(600, len(subset)), replace=False)]
        stability[f">={threshold:.0f}ft"] = round(solve(drawn_subset), 3)

    residual = predicted_distances(flights, fitted) - flights["total_distance_ft"].to_numpy()
    result = DragFit(
        low_speed_rise=round(fitted, 4),
        balls=len(flights),
        mean_error_ft=float(np.nanmean(residual)),
        rmse_ft=float(np.sqrt(np.nanmean(residual**2))),
        median_absolute_error_ft=float(np.nanmedian(np.abs(residual))),
        stability=stability,
    )
    log.info("drag_fit", **{"summary": result.describe()})
    return result


def high_speed_sensitivity(flights: pd.DataFrame, low_speed_rise: float) -> dict[str, float]:
    """How much the high-speed extension matters. Answer: almost nothing.

    Reported rather than assumed, because "we held it flat" is only defensible
    if the alternative was measured and made no difference.
    """
    sample = flights.head(300)
    base = np.nanmean(predicted_distances(sample, low_speed_rise, 0.0))
    raised = np.nanmean(predicted_distances(sample, low_speed_rise, 0.4))
    return {
        "flat_mean_ft": float(base),
        "raised_40pct_mean_ft": float(raised),
        "difference_ft": float(raised - base),
    }
