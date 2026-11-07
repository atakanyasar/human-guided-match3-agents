# Project development workflow

- Read README.md for layout; read docs/AGENT_API.md for scoring work.
- Keep policy logic in backend/agents/match3/policy.py, strategy values in parameters.json, stable sensors in helpers.py. Add helpers without rewriting existing contracts unless environment rules change.
- Do not change game rules to improve an agent score. Increment POLICY_ID for policy logic changes; parameter hashes track parameter-only changes.
- Tests belong in tests/. Developer scripts belong in scripts/. Technical guides belong in docs/. Never rewrite historical data/ records or custom explanations.
- Run `python3 scripts/check.py` once after relevant changes. It validates parameters/assets and runs all Python tests. Fix failures before handoff. Repeat only after further relevant changes.
- Start the local server with `python3 backend/server.py` (or `make run`). Parameter-only changes apply on a new episode; Python source changes require restart. Preserve the existing port and stop only the server process owned by the current task.
- Do not auto-commit or push unless requested. Report what changed, check results and any unverified browser behavior.
