"""Backtest harness -- what the system would have said, day by day.

Not a layer. A harness that drives L1 and L2 forward through the season under
operational rules: at each date, refit on the past, predict the day's games
from the forecast, record, and only then look at what happened.

Every other evaluation in this project is walk-forward INSIDE a model. This is
walk-forward around the whole system, including the refit cadence, and it is
the only place that asks whether the thing would have been useful rather than
whether a component is well fitted.
"""
