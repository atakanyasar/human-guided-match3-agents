"""Frozen, reviewed detector plugins for v2 (the approved extension surface).

Modules here are promoted from ``proposals/`` only by an explicit, reviewed
``scripts/llm_v2_training.py --promote`` step, which records each one in
``approved_manifest.json`` with its source fingerprint. Evaluation loads ONLY
manifest-listed modules (see ``plugins.approved_specs``), verifying the
fingerprint and re-running the AST gate first; a raw proposal is never loaded.
"""
