"""Training-only detector authoring for the v1 agent.

The prompt build and response parsing are version-neutral and now live in
``agents.match3.llm_common.detector_codegen``; this module re-exports them so
the v1 import surface and behaviour are preserved. Never imported on the
evaluation or snapshot path.
"""
from ..llm_common.detector_codegen import (  # noqa: F401
    CONTEXT_CONTRACT, TASK, build_generation_prompt, parse_generation,
)
