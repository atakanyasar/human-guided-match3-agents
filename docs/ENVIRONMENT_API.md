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

## Resume saved gameplay

`POST /api/resume` accepts `episodeId` (32-character saved ID), or `episodeId:
"latest"` with `levelId`. The game UI exposes **Resume latest saved game** and
supports `/?resume=EPISODE_ID`. After restoring, the URL identifies the resumed
episode so a refresh restores the same saved progress.

Reconstruction verifies stored observations while replaying the original seed
and action prefix, preserving board, item progress, move budget and RNG. It does
not replace missing state with a fresh board. Ended, inconsistent or cyclic
records are rejected.

If the environment version changed, resume creates a new linked episode with the
exact saved board/RNG as its initial checkpoint and current rules for subsequent
moves. It does not apply gravity merely by opening the record. The original file
and its explanations remain unchanged; `continuation` records source episode,
step, version and migration mode. With unchanged rules and agent configuration, subsequent decisions
append to the same episode. `episode_state.py` reconstructs these linked roots
for both gameplay and human-decision inspection.

## Undo a confirmed move

`POST /api/undo` accepts the live `sessionId` and `expectedStep`. The UI exposes
**Undo last saved move** separately from cancelling an unconfirmed selection.
It restores the exact before-state and RNG of the last logical decision, including
across a linked resume checkpoint. No move cost is added.

Undo writes a new continuation from that decision's before-state and records
`undo` provenance identifying the abandoned branch, source decision and action.
Original states/actions/reasons are not deleted or overwritten. Subsequent play
uses the new branch; old live-session IDs are invalidated to reject stale tabs.
Snapshots expose `recordedMoves` (logical history length) and `canUndo`. The button
is disabled for a fresh history, while busy, or during an unconfirmed selection.
Repeated undo follows source prefixes, not discarded tails. Resume after a server
restart preserves the selected branch and its undo history.

Research datasets must follow the selected continuation prefixes when interpreting
an active trajectory: retained abandoned tail decisions are historical audit data,
not additional accepted demonstrations. Undo does not delete reusable vocabulary.

## Shared mechanics and layout data

Column damage and falling-item transport are common engine mechanics in
`backend/mechanics/columns.py` and `gravity.py`. They depend on obstacle kinds,
group membership and collection-item state, never a level ID. Lanterns, columns
and turtles can therefore coexist on a different layout without special-case
engine code. `gravity_blocked()` remains distinct from manual-swap locking.

`level_loader.py` reads reference JSON: dimensions, moves, goals, cell contents,
groups, fixed colors and display/historical metadata. The `runtime` section selects
reference layouts for loading and describes overlay semantics and historical
version/rule summaries; it does not implement movement or damage functions.
`kingdom64.py` and the duplicate legacy gravity implementation were removed.
Historical stationary-lantern behavior remains an explicit rules-version option
rather than a level-specific algorithm. No policy or environment version bump is
needed for this behavior-preserving reorganization.

Live `/api/resume` requests default to `agentId: "latest"`. A suggestion-policy or
parameter change creates an `agent-change` continuation, preserving the exact
board/RNG and the previous episode's agent configuration. Undo preserves the
active agent. Explicit historical inspection and evaluation continue to use their
selected/saved versions. Merely changing the suggestion agent costs no game move.
