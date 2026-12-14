"""LLM strategy agent (v2): case- and strategy-guided, tool-assisted decisions.

Public entry points live in ``policy.py``. This version owns its policy,
parameters, read-only evidence tools, a deduplicated *case* store, a *versioned
strategy* store, its prompt builder and its own approved-detector surface.

It reuses genuinely version-neutral infrastructure by import rather than copy:
the stable engine sensors in ``helpers.py`` and the Codex/Claude runtime adapter,
AST gate, detector-authoring codegen, decision memo and frozen detector kit in
``agents.match3.llm_common``. It has NO direct or transitive dependency on any
other agent version (v1 or otherwise) or that version's scripts, config or data,
and it changes no game rules.

What is new versus v1:

* The decision is organised around one strategy family — **preparing a
  well-positioned rocket versus creating an equally useful one immediately** —
  with explicit comparison dimensions (time to payoff, legal rocket shifting,
  distinct targets, combination needs, immediate alternatives).
* **Every legal action is reachable** by the model, which owns the decision: it
  sees the same facts for all of them in scan order. Evidence scores serve the
  fallback ranking and training only and are never in a prompt.
* Memory is a *case* store (replay provenance, state, action, rationale,
  alternatives, expectation, outcome) plus a *versioned strategy* store that
  references cases tagged supporting / counterexample / uncertain.
* The initial prompt is compact; full action evidence and case bodies are
  retrieved on demand within a bounded budget. Both rocket routes are counted
  in distinct obstacle identities. See docs/LLM_AGENT_V2.md.
* The model returns a legal action, a short reason, cited strategy IDs and an
  optional observable expectation with conditions; model vs. fallback decisions
  are labelled everywhere.
"""
