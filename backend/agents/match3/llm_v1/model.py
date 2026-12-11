"""CLI model adapter for the v1 agent.

The implementation is version-neutral and now lives in
``agents.match3.llm_common.model``; this module re-exports it unchanged so the
v1 public import surface and behaviour are preserved.
"""
from ..llm_common.model import (  # noqa: F401
    ClaudeModel, CodexModel, ModelError,
    DEFAULT_MODEL, DEFAULT_EFFORT, EFFORT_LEVELS, DEFAULT_CODEX_MODEL,
)
