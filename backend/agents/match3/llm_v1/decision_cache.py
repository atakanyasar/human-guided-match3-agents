"""Process-local cache of explicit v1 LLM decisions.

The implementation is version-neutral and now lives in
``agents.match3.llm_common.decision_memo``; this module re-exports it so the v1
import surface and behaviour are preserved. ``clear()`` and the keyed get/put all
operate on the shared memo.
"""
from ..llm_common.decision_memo import (  # noqa: F401
    state_fingerprint, get, put, clear, _CACHE,
)
