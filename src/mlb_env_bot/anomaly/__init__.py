"""L3 -- anomaly detection.

Two jobs, kept separate:
  * pre-game: flag condition sets that are unusual for this park and date
  * post-game: attribute residual (actual minus expected) to component models
    using persisted SHAP values
"""
