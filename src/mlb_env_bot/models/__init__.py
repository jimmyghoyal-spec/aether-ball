"""L1 -- calibrated component probabilities.

xHR, called strike, contact, field out. Each is a separate calibrated model
with its own walk-forward CV, reliability diagram, explicit baseline, training
manifest, and persisted SHAP values.

This is the ONLY layer where environment enters. A game-level environmental
multiplier applied in sim/ or anomaly/ would be a design violation.
"""
