"""HTTP helpers shared by the API layer: pagination parameters, file listings, Idempotency-Key,
the probes and /metrics, and the mapping of domain errors to responses.

Part of the API layer (CLAUDE.md, rule 1): only ``api.py`` / ``*_api.py`` modules and ``app.py``
import from here. Services raise ``xgpu.errors`` and never import FastAPI.
"""
