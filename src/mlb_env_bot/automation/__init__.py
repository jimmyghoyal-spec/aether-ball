"""Scheduled operation: one command that brings the system up to date.

Not a layer. An orchestrator that runs the existing ingest, parse, feature and
model steps in dependency order, gates the expensive half on the
reconciliations passing, and records what it did.
"""
