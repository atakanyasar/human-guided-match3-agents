# Common experiment contract

The common session/recording layer is Python: `Session` in `backend/server.py`.

Environment interface:

- `metadata`: JSON-compatible `id`, `version`, `rules`, `actionSchema`.
- `reset(seed)`: reproducible given the same version, seed and action sequence.
- `observe()`: JSON-compatible player-visible state only.
- `legal_actions()`: empty list in terminal states.
- `step(action)`: `{ok: True, ...}` on success; `{ok: False, message: ...}` without mutation on invalid input.
- `outcome()`: `terminated`, `success` (None while playing), `status`, environment-specific `metrics`.

Snapshots and transitions are copied. Explanations are captured before stepping. Failed disk writes roll back the environment including RNG. Environments must support Python deepcopy. Skills are not assumed to transfer directly across games.
