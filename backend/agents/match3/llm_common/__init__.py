"""Version-neutral infrastructure shared by tool-assisted LLM strategy agents.

These modules contain genuinely version-independent machinery — the CLI runtime
model adapter, the static AST gate and source fingerprint, the detector-authoring
codegen, the process-local decision memo and the frozen detector kit (pure
functions over stable sensor output). They hold no version-specific policy,
parameters, strategy/case data, prompt text or manifest paths, and they never
import an agent version. Each agent version imports what it needs from here and
owns its own scoring, data and approved-detector surface.
"""
