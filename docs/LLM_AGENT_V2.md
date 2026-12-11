# LLM strategy agent · v2 (prepare vs. immediate)

A selectable Match-3 agent (`llm-v2`, policy `llm-strategy-v2.1`) in which a
model chooses one move from structured evidence produced by executable Python
tools. It is organised around one **strategy family — preparing a
well-positioned rocket versus creating an equally useful one immediately** — and
adds a *case* store, a *versioned strategy* store, bounded on-demand retrieval,
an approved *fall-enabled-rocket* detector, a two-stage training review and a
matched comparison harness. This guide states what is implemented, what has been
verified, and what is deferred.

> **Verification status.** Everything below is exercised offline by
> `tests/test_llm_v2_agent.py` with scripted/fake models. **No live model run
> has been made with this version** (the Claude CLI is a separate,
> authenticated step). Latency numbers are therefore not established; the
> ~5 s/move figure is a target, not a measurement.

`llm-v1` remains selectable as an **experimental baseline**: it has no case
store or versioned strategies, so comparing it with v2 helps isolate the
contribution of case/strategy learning. v1 is not developed further.

## Independence and shared infrastructure

v2 has **no direct or transitive dependency on v1** or any other agent version,
nor on v1 scripts, config or data. A test imports the v2 policy and all v2
scripts in a fresh interpreter and asserts that no `llm_v1`, `human_*`,
`registry`, `human_review`, `llm_training`, `play_llm` or `play_tool_llm`
module was loaded. Version-neutral code it uses:

| Module | Role |
| --- | --- |
| `llm_common/model.py` | `CodexModel` / `ClaudeModel` / `ModelError`; text-only CLI runs (no tools, no MCP). |
| `llm_common/detector_gate.py` | `ast_gate` static lint and `source_fingerprint` (a lint, not a sandbox). |
| `llm_common/detector_codegen.py` | Training-only detector-authoring prompt and parser. |
| `llm_common/decision_memo.py` | Process-local decision memo keyed by state + config. |
| `llm_common/detectors.py` | `Detector` record, frozen six detectors, plugin adapter/value helpers. |
| `helpers.py`, `pattern_sensors.py`, `goal_targets.py`, `local_setup.py`, `config.py`, `explanations.py` | Shared engine sensors and configuration. |
| `scripts/llm_v2_states.py` | Exact pre-move state restoration (engine + `episode_state` only). |

The server's v1 endpoint still uses v1's `policy`; both endpoints now take the
model adapter from `llm_common`.

V2 defaults to Claude Haiku 4.5 with low effort for live gameplay and training.
The CLI scripts accept an explicit Claude model.

## Components (`backend/agents/match3/llm_v2/`)

| File | Role |
| --- | --- |
| `policy.py` | `recommend_llm_v2` (snapshot path), `decide` + `run_decision` (bounded retrieval loop), `recommendation_for_decision`, `board_fingerprint`, `summarize_outcome`. |
| `tools.py` | Engine state → JSON evidence on a private copy; per-action `rocketPlan`; compact `all_actions_view` / `shortlist_view`; on-demand `action_details`. |
| `prompt.py` | Compact prompt, retrieval-request parsing, strict choice validation. |
| `cases.py` + `cases.json` | Append-only, deduplicated case store with provenance; bounded `list_refs` / `fetch`; `append_or_get`; `for_state`. |
| `strategies.py` + `strategies.json` | Versioned strategies referencing cases; `revise` keeps every prior version and the change log; `missing_case_refs`. |
| `memory.py` | Resolves the baseline (shipped files) or a learned memory version / learning run; read-only. |
| `detectors.py`, `plugins.py` | Frozen six + manifest-approved plugins (fingerprint + gate re-checked before import). |
| `proposals/` | Staged detectors and their validation records; never loaded by play/evaluation. |
| `approved/` + `approved_manifest.json` | Promoted detectors. The manifest enables `fall_enabled_rocket`. |

## Decision path

### Compact initial context

The first prompt contains: rules digest, goals/moves, the best immediate rocket
reach, applicable strategy summaries whose case refs carry only
`{id, tag, one-line summary}`, a one-line `SHORTLIST` (contacts, finishes,
creations, rocket reach — no scores), an `ACTIONS` index of **every** legal action
(id, coordinates, tag, `rocket.now` / `rocket.prep` distinct reach) and a
`RETRIEVAL` budget. Full per-action evidence and full case bodies are not sent.

### Bounded on-demand retrieval

The model may answer `{"request": {"actions": [ids], "cases": [ids]}}`. The
policy serves at most `retrieval_items` items per round for at most
`retrieval_rounds` rounds (`parameters.json`: 4 and 1). Only legal action ids
and case ids **offered** in this prompt are served; anything else is listed under
`unavailable`. With no budget left a request is rejected (`ValueError`). Each
round is one model call; the decision records `modelCalls`, `actionDetailsFetched`,
`caseRefsFetched`, the retrieval trace and per-call timing. The model may choose
any legal id. Nothing on this path samples transitions or runs rollouts (a test
patches the rollout sensor to fail).

### Provenance

`recommend_llm_v2` never calls a model. If the memo holds a model decision for
this exact state/config, that action becomes `preferredAction` **and the first
ranking row** (with its own score/contributions and `llmChoice: true`), and the
snapshot is labelled `decisionSource: "llm"`; otherwise it is
`evidence-fallback`. `recommendation_for_decision` binds a recommendation to a
specific decision (using that decision's model config), which the server uses
when it commits a move, so the saved `agentConfig` and decision `context`
describe the move actually played.

### Browser and server

Selecting `llm-v2` shows **Ask the LLM for a move**; the button posts to
`/api/llm-v2-decide` (v1 still uses `/api/llm-decide`). This is the only UI action
that calls a model. The endpoint requires `sessionId` and `expectedStep`, runs one
decision loop, commits it as an `agent` move via `commit_llm_v2_decision`, and
returns a recoverable 502 on `ModelError`. The suggestion line marks
`LLM decision` vs `evidence fallback (no model call)`. The browser flow is not
covered by automated tests; Python changes require a server restart.

## Rocket routes and distinct obstacle identities

`pattern_sensors.rocket_activation_options` now additionally reports
`obstacleIdentities` (`goal_targets.obstacle_identity`: `column:<group>` for a
grouped column, `cell:r,c` otherwise). Existing fields are unchanged. Both routes
in `rocketPlan` are counted in this unit:

- `immediateRocketReach` / `immediateTargets` — best activation of a rocket
  created by this move;
- `preparedRocketReach` / `preparedTargets` — best activation of a NEW next-turn
  rocket, from the fall-enabled detector when active, else from the generic
  preparation detector matched back to the structural context;
- `bestImmediateRocketReach` (board-level), `preparedNewTargets`,
  `preparedAdvantage` and `prepareVsImmediate` ∈ {`preparation-dominates`,
  `immediate-matches-or-beats`, `no-payoff-turn-left`};
- `timeToPayoffTurns`, repositionability, `needsCombination`,
  `preparationRefillDependent`, `fallEnabled`, `targetUnit: "distinct-obstacle"`.

Ties go to the immediate rocket. Preparation reach is visible gravity with
unknown refill: evidence, not a guarantee.

## The fall-enabled-rocket detector

`proposals/fall_enabled_rocket_proposal.py` (revision 2) reports NEW rocket
opportunities whose enabling match contains a tile that fell into place via this
clear, with creation coordinates, follow-up action, distinct `obstacleReach` +
`obstacleIdentities`, raw `obstacleCellReach`, one-swap repositioning and
`refillDependent: true`. It ships with semantic `FIXTURES` (positive,
near-negative without a fall, pre-existing opportunity, non-rocket, unsupported).

The detector is enabled through the approved manifest. To validate and promote a revised source, run:

```sh
python3 scripts/llm_v2_training.py --validate fall_enabled_rocket
python3 scripts/llm_v2_training.py --promote fall_enabled_rocket --weight-key fall_rocket --reviewer <name> --yes
```

`--validate` reads and AST-gates the **whole proposal file before importing it**,
requires `GENERATED_SOURCE` to be structurally identical to the executed
`detect`, runs the fixtures and structural invariants (purity, shape, bounds,
not-pre-existing, adjacent follow-up, distinct reach = identity count ≤ cell
reach) on real contexts from four levels, and writes
`proposals/<name>_validation.json` pinned to the source fingerprint. `--promote`
refuses without a passing record for the exact current fingerprint, freezes
`GENERATED_SOURCE` into `approved/`, and records validation summary and reviewer
in the manifest; the loader re-verifies fingerprint and gate before import.
Until promotion, play/evaluation do not run this detector and the comparison
reports the detector arm as unavailable. The `prepare_rocket_vs_immediate`
strategy names it as `detectorRef`, which is informational only.

## Training (`scripts/llm_v2_training.py`)

```sh
python3 scripts/llm_v2_training.py --review --episode <id> --step <n>      # human or recorded self-play step
python3 scripts/llm_v2_training.py --review --game-log output/llm-v2-games/<run> --step <n>
python3 scripts/llm_v2_training.py --review --self-play --level royal-kingdom-48 --seed s
python3 scripts/llm_v2_training.py --review ... --action proposed --yes   # apply the review's proposal
```

Targets: a human step; a **recorded self-play step** (episode decision with
`actor: agent`, e.g. committed by the browser button, whose rationale is labelled
`agent-model`); a `play_llm_v2.py` log step (replayed from level/seed with every
earlier observation verified); or a fresh state.

1. **Blind decision** — `decide(..., blind=True)` with every case recorded for
   this board fingerprint or this episode step excluded; the recorded move,
   rationale and outcome are not in the prompt.
2. **Reveal and rollouts** — the recorded move and rationale are revealed. The
   blind choice, the recorded move and `--alternatives` shortlist moves each get
   `--rollouts` training rollouts, stored **with their own action** and role.
3. **Evidence-derived analysis** — rule route (distinct reach, moves left),
   routes of both moves, applicability (goal types + firing signals), decision
   impact, exceptions, verdict and a proposal (`link` with a
   supporting/counterexample/uncertain tag, `propose-strategy` or
   `propose-detector`).
4. **Second-stage model review** — one more model call reviews the packet; its
   validated answer is used (`reviewSource: model-second-stage`), otherwise the
   evidence-derived one (`evidence-derived`). `--no-model-review` skips it.

Writes need `--yes` and are append-only: the case is stored (or its existing
duplicate id reused), the strategy is revised to a new version that keeps the
full previous version plus a change-log entry, and saving is refused if any
strategy case ref does not resolve. `propose-detector` drafts a gated template
with the review's description/applicability.

Rollouts and `--simulate` are training-only. Each rollout is one
refill-dependent outcome, not a probability.

## Gameplay (`scripts/play_llm_v2.py`)

```sh
python3 scripts/play_llm_v2.py --fake --max-decisions 5     # offline deterministic model
python3 scripts/play_llm_v2.py --max-decisions 1            # one real CLI decision (not run here)
```

Logs per decision: before/after observation, decision source, prompts (initial
and final), raw responses, retrieval trace, strategies offered/cited with
versions, case refs available/fetched, action details fetched, rationale,
expectation, rocket plan, action, the observed outcome tagged with that action,
and timing split into evidence collection, model calls and other processing.
`config.json` stores level, seed and move limit so the log can be replayed for
review.

## Selectable memory

`strategies.json` + `cases.json` next to the policy are the **baseline** memory;
they are the default everywhere and the learning orchestrator never writes them
(it re-checks their hashes before activating anything). `llm_v2/memory.py`
resolves a memory spec: `baseline`, a memory version directory
(`.../memory/vNNN/`), or a learning-run directory (its active version).
`policy.decide/build_prompt/recommend_llm_v2` take `memory=`;
`play_llm_v2.py --memory <spec>` plays with it and records the resolved path,
store fingerprints and strategy versions in `config.json`. The browser
endpoint still uses the baseline. Selecting memory is not a policy-logic change
(the `memoryFingerprint` in every decision distinguishes memories), so the
policy id stays `llm-strategy-v2.1`.

## Learning orchestration (`scripts/llm_v2_learn.py`)

```sh
python3 scripts/llm_v2_learn.py --game-log output/llm-v2-games/<run> \
  [--human-action 7='{"type":"swap","from":[3,4],"to":[3,5]}' --human-note 7="rocket now"]
python3 scripts/llm_v2_learn.py --play --level royal-kingdom-48 --seed s --play-decisions 20
python3 scripts/llm_v2_learn.py --play --parent-memory output/llm-v2-learning/<previous run>
python3 scripts/llm_v2_learn.py --resume output/llm-v2-learning/<run> [--max-review-calls N]
python3 scripts/llm_v2_learn.py --game-log <dir> --fake      # offline pipeline check
python3 scripts/play_llm_v2.py --memory output/llm-v2-learning/<run> --max-decisions 20
```

One run (`output/llm-v2-learning/<run>/`) executes six resumable stages, each
recorded in `run.json` with status, timing and errors, plus `events.jsonl`:

1. **source** — a completed V2 log (`config.json` + `summary.json` + contiguous
   steps) or a new game played into `<run>/game/` with Haiku 4.5 at low effort.
   Every log file is hashed (`source.json`); a resumed run refuses a changed
   log. The parent memory (default: the memory recorded in the log, else the
   baseline) is copied byte-for-byte to `memory/v000/`.
2. **select** — the log is replayed with every logged observation verified, the
   evidence tools re-run per step, and each step scored (`selection.json`):
   a stated numeric expectation the single observed outcome contradicts, a
   created rocket missing afterwards, a prepared rocket whose next-turn best
   rocket reach fell short, immediate-vs-prepared route confusion (choice
   against the distinct-reach rule, preparing with no payoff turn, rationale
   text describing the wrong route, citing the rocket strategy for a
   non-rocket move) and optional human disagreement (`--human-action`,
   `--human-note`, `--human-notes FILE`). Human disagreement ranks first, then
   summed severity. Flagged steps alternate between **training** (at most
   `--max-cases`) and **held-out** (`--held-out`); missing held-out slots take
   evenly spaced unflagged steps. Every step's reason is recorded.
3. **review** — each training case runs the existing two-stage review
   (`llm_v2_training.review_target`): the agent's logged decision is the blind
   decision (no extra decision call; a human-preferred action becomes the
   revealed move), training rollouts are stored with their actions, and one
   review call goes to **Claude Opus 5.5 at medium effort** with the learning
   signals and human note in the packet. The exact prompt, raw answer, model
   settings and timing are saved to `reviews/step-NNN.json`.
4. **candidates** — validated model reviews become candidate edits
   (`link`/`refine`/`propose-strategy`; refine/propose may carry a reviewed
   `revisedSummary` ≤ 600 chars) with linked evidence. Evidence-derived
   fallbacks (model error, invalid output, exhausted budget) are `unresolved`;
   detector proposals are written to `proposals/<name>.json` with the existing
   `--draft/--validate/--promote` steps. Nothing is drafted into
   `llm_v2/proposals/` and no generated code is executed.
5. **validate** — each edit is applied (`llm_v2_training.stage_edit`) to a copy
   of the staged memory and must pass: schema round-trip, resolved case refs,
   append-only cases, version + 1 with the full previous version retained (or a
   new version-1 strategy), other strategies unchanged, case provenance linked
   to its source step and revealed action, no held-out state stored as a case,
   summary 1..600 chars, and held-out initial prompts within
   `--max-prompt-growth` (×1.25) of the parent. Held-out coverage (where the
   strategy is offered) is reported as information only. Passing edits form
   `memory/v001/`. Then, unless disabled or out of budget, every held-out state
   is re-decided (blind, Haiku low) under v000 and v001 and compared on route
   confusions, human agreement, decision failures and a matched single-outcome
   goal delta (`validation.json`).
6. **activate** — passing edits are adopted (`activeMemory: v001`) unless the
   held-out comparison regressed (more confusions or failures, fewer human
   agreements); otherwise v000 stays active and v001 is kept as `rejected`.
   `measuredImprovement` is set only when a non-fake comparison ran and
   improved; otherwise `improvementNote` states why no improvement is claimed.

Budgets are per pool and persisted (`--max-play-calls`, `--max-review-calls`
[default `--max-cases`], `--max-validation-calls` [default 2 × held-out × calls
per decision]); an exhausted budget raises a recoverable `ModelError` before the
CLI is called. Each call's pool, model, effort, duration, cost and error is in
`run.json`. A per-run lock prevents concurrent writers; `--resume` skips done
stages and finished case reviews (errored cases are retried) and may raise
budgets. Browse runs at **`/learning.html`** (stage progress, per-step reasons,
reviews, candidate checks and before/after strategy diffs, validation,
activation, model calls, errors and events; auto-refreshes while running). The
page and `/api/llm-v2-learning` need a server restart after this change.

**Limits.** Held-out states come from the same game as the training cases, so
they are correlated; one model sample per state and arm is a regression guard,
not a performance estimate. Route-confusion labels follow the distinct-reach
rule, which is itself a hypothesis; text-derived signals are heuristic. The
orchestrator is offline-tested with fake models only; no live Opus/Haiku
learning run has been made.

## Comparison (`scripts/llm_v2_compare.py`)

```sh
python3 scripts/llm_v2_compare.py --fake --count 4
python3 scripts/llm_v2_compare.py --episode <id> --steps 0 1 2 --model claude-haiku-4-5-20251001
```

Arms share the decisions, model, shortlist and retrieval budget:
`tools_memory` (no strategies/cases, no fall detector), `plus_strategy`
(+ strategies and case retrieval), `plus_detector` (+ the **approved** fall
detector; omitted and listed under `unavailableArms` while unpromoted — a staged
proposal is never imported). Per arm it separates true model decisions from
evidence fallbacks; agreement with the recorded action, corrections and
regressions count only decisions where both compared arms are true model
decisions. Each non-base arm records an `inputDiff` (strategies and case refs
added, detector evidence on the shortlist, which rocket-plan fields changed for
the chosen action) and whether its choice changed. Latency is split into
collect/model/overhead/total. No rollouts are run. Offline, an arm-aware fake
model exercises the pipeline; its numbers say nothing about real models.

## Operational vs. deferred

**Operational (offline-tested):** snapshot and decision paths; compact context
with bounded retrieval; provenance binding; browser button and endpoint for v2;
distinct-identity rocket routes; case/strategy stores with versioning; gated
detector validation/promotion; two-stage review for human, recorded self-play,
self-play-log and fresh states; gameplay logging; comparison harness.

**Pending verification:** live-model runs and latency measurements, browser
verification of the v2 button and of `/learning.html`, and a live learning run.

**Deferred:** adaptive recall (re-weighting by usefulness, confidence or
staleness), exploration, RL and long-horizon credit assignment; matched-budget
self-play vs. human vs. human+rationale; advisor rationale prediction/generation.

### Rocket creation versus finishing now

The decision tools expose the best estimated first-wave finish across all legal
actions. For rocket creation, the approximate two-move comparison can point the
model to that alternative. Action details and gameplay logs retain the current
move's finishes, later rocket contacts, and whether a separate activation turn
remains. This evidence leaves the final choice to the model.

The idea came from the archived Opus tool-discovery experiment. Detector
proposals remain subject to the separate authoring and validation workflow.
