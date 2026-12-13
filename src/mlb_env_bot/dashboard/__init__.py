"""Local read-only dashboard over the gold feature store.

Binds to loopback only. Serves nothing it cannot source from data/gold/ or the
statistic catalog, and renders an explicit empty state rather than a zero when
a table is absent.
"""
