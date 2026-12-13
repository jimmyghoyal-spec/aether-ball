"""Fair odds for games not yet played, with the market's price beside them.

The win probability comes from the walk-forward win model (`models/win.py`); the
run totals and carry come from the simulator. `live_odds.py` fetches the market,
`market.py` removes its margin, `odds.py` scores the system against archived
closing lines. Against those lines no edge has been shown, so nothing here
recommends a bet: a gap between the two prices is a difference of opinion.
"""
