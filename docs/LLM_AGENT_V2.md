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
python3 scripts/llm_v2_learn.py --game-log <dir> --held-out-log <other v2 log> --explore-seed s1
python3 scripts/llm_v2_learn.py --play --rounds 3 --seed s --play-decisions 20 [--max-series-calls 200]
python3 scripts/llm_v2_learn.py --resume-series <series id>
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
   `--human-note`, `--human-notes FILE`). Every step also gets a **decision
   type** from its replayed evidence (`llm_v2_explore.decision_profile`), in
   priority order: `combo` (a combination is available), `finish-vs-rocket`
   (rocket chosen while a finish is better now or `considerFinishNow` fires),
   `endgame-risk` (≤ `--risk-moves`, default 3, moves left), `rocket-route`,
   `activate-special`, `setup`, `finish` and `low-signal`. Each step also gets
   an informativeness score: the finish/contact gap to the best alternative
   plus the variety of shortlisted action kinds.
   **Training** selection (`choose_training`) is bounded (`--max-cases`) and
   seeded (`--explore-seed`, default the play seed, else the log seed + path;
   recorded in `selection.json`):
   human disagreement first; then `exploit` slots take the strongest recorded
   signal divided by `1 + prior exposure` of its decision type; then
   `ceil(remaining × --explore-fraction)` (default 0.5) **exploration** slots
   draw from the least-exposed decision type, weighting steps by
   `0.5 + score + informativeness`. Steps without a signal qualify only when
   informative. **Prior exposure** follows the parent-memory provenance chain
   (`prior_exposure`: run → its `parentMemory` run → …, at most 12 runs, cycles
   stop). It counts the decision types already trained (pre-typing runs are
   classified from route/signals), strategies targeted, retained tool
   proposals and pending changes. Boards trained earlier in the chain, or
   already stored as parent cases, are skipped (`already-reviewed`).
   **Held-out** states (`choose_held_out`, `--held-out`) are drawn round-robin
   per training decision type. They must be distinct from training, and
   same-game states adjacent to a training step are used only as a last
   resort (flagged). `--held-out-log` draws them from a separate completed
   replay instead (hashed in `source.json`; must differ from the source).
   Unrelated states are never used as filler: `coverage` and `coverageGaps`
   report types with fewer than `--min-focused-held-out` (default 2) matching
   held-out states. Every step's reason, mode and exposure are recorded.
3. **review** — each training case runs the existing two-stage review
   (`llm_v2_training.review_target`): the agent's logged decision is the blind
   decision (no extra decision call; a human-preferred action becomes the
   revealed move), training rollouts are stored with their actions, and one
   review call goes to **Claude Opus 5.5 at medium effort**. The packet adds
   the learning signals, human note, `selection` (decision type, features,
   mode, exposure), `activeMemory` (current strategies with up to three
   previous summaries), `availableTools` (`tool_catalog`: what the decision
   model already sees, including every active detector) and `priorExposure`.
   The task asks for a lesson specific to the decision type and for a
   structured `proposal.novelty` = `{decision: no-change | case-only |
   new-condition | new-strategy | new-tool | restatement, closestExisting,
   newClaim, evidence}`. Tool proposals may add `toolSpec`
   (`inputs`, `output`, `whyToolsLack`). The exact prompt, raw answer, model
   settings and timing are saved to `reviews/step-NNN.json`.
4. **candidates** — validated model reviews become candidate edits
   (`link`/`refine`/`propose-strategy`; refine/propose may carry a reviewed
   `revisedSummary` ≤ 600 chars) with linked evidence and a **novelty record**
   (`assess_novelty`). The reviewer's decision is combined with deterministic
   duplicate checks. A refined summary is a duplicate when its sequence
   similarity to any earlier version (or an earlier candidate in this run) is
   ≥ 0.85, its content-stem overlap is ≥ 0.8, or it adds fewer than 3 new
   content stems. A stated `newClaim` is a duplicate when ≥ 0.7 of its stems
   already appear in one strategy version or one tool description. A new
   strategy is a duplicate at ≥ 0.75 / 0.6 similarity to an existing one. A
   tool proposal is a duplicate when its name exists or its summary is ≥ 0.7
   covered by a tool, a retained proposal or a staged proposal.
   A `restatement` (or reviewer `case-only`) refine/propose-strategy is
   **downgraded** to a case-only `link` (`downgradedFrom` keeps the original).
   `no-change` stores nothing, and duplicate tool proposals are
   `rejected-duplicate`. Without a stated novelty, only the deterministic
   checks run (`source: deterministic-only`). Evidence-derived fallbacks (model
   error, invalid output, exhausted budget) are `unresolved`. New tool
   proposals are written to `proposals/<name>.json` with their `toolSpec`,
   novelty and the existing `--draft/--validate/--promote` steps. Nothing is
   drafted into `llm_v2/proposals/` and no generated code is executed.
5. **validate** — each edit is first classified against the parent:
   **case-only** (only case refs change) or **behavioral** (summary,
   applicability, name, expected benefit, detector ref or a new strategy).
   Case-only edits are applied first, then behavioral edits on top
   (`llm_v2_training.stage_edit`). Each must pass: schema round-trip, resolved
   case refs,
   append-only cases, version + 1 with the full previous version retained (or a
   new version-1 strategy), other strategies unchanged, case provenance linked
   to its source step and revealed action, no held-out state stored as a case,
   summary 1..600 chars, and held-out initial prompts within
   `--max-prompt-growth` (×1.25) of the parent. Held-out coverage (where the
   strategy is offered) is reported as information only. Passing case-only
   edits form the next version (`v001`). Behavioral edits form the version
   after it (`v001`, or `v002` when a case-only version exists) with that
   version as parent, so a comparison isolates the behavioral change. Only
   behavioral edits are compared (`behavioral_check`): the **focused**
   held-out states, those whose decision type matches a behavioral edit's
   training case, are re-decided (blind, Haiku low) under both versions. Each
   pair of decisions is rolled out with `--paired-rollouts` (default 4) common
   refill samples, which gives paired goal deltas. The verdict is
   `regressed` (more confusions or failures, fewer human agreements, or mean
   paired delta ≤ −`--min-paired-effect` with more losses than wins),
   `improved` (mean ≥ `--min-paired-effect`, default 0.5, with more wins than
   losses, or more human agreements, and no regression) or `inconclusive`
   (fake model, no decision changed, small or mixed effect). With fewer
   focused states than `--min-focused-held-out`, the result is
   `insufficient-coverage` and no calls are spent.
6. **activate** — case-only versions are adopted. A behavioral version is
   adopted (becomes active) only when the comparison is `improved`. It is
   `rejected` on regression, and kept **`pending`** (retained, not active,
   candidates `pending-comparison`) when the comparison is inconclusive,
   insufficient, disabled or out of budget. `measuredImprovement` is set only
   when a non-fake comparison improved; otherwise `improvementNote` states
   why no improvement is claimed. Runs and `validation.json` files written
   before layering are read as one behavioral version `v001`.

**Multi-round series (opt-in).** `--play --rounds N` (1..20) writes
`output/llm-v2-learning/series/<id>.json` and runs N ordinary learning runs
(`<timestamp>-rNN`). Round k plays seed `--round-seeds[k]` (default
`<seed>-rNN`) with round k−1's run as parent memory, which means its
**active** memory; pending versions are not used. Each round's run keeps its
own `memory/v000..` versions, and the series records every round's seed, run,
parent, outcome, pending version, trained decision types, coverage gaps and
calls, plus a `memoryChain`. `--max-series-calls` (default: the sum of one
round's budgets × N) caps all model calls across rounds. Each round gets the
remaining calls as a run-level `callCap` checked by every budgeted call, and
no further round starts once the cap is reached (`status: stopped`). Human
notes cannot be combined with rounds. `--resume-series <id>` resumes the
unfinished round (finished stages and its game are reused) and continues.
`/learning.html` shows the series table for any round's run.

Budgets are per pool and persisted (`--max-play-calls`, `--max-review-calls`
[default `--max-cases`], `--max-validation-calls` [default 2 × held-out × calls
per decision]); an exhausted budget raises a recoverable `ModelError` before the
CLI is called. Each call's pool, model, effort, duration, cost and error is in
`run.json`. A per-run lock prevents concurrent writers; `--resume` skips done
stages and finished case reviews (errored cases are retried) and may raise
budgets. Browse runs at **`/learning.html`** (stage progress, per-step reasons,
decision types and selection modes, exploration draws, prior exposure chain,
held-out coverage, reviews, candidate novelty checks and downgrades,
before/after strategy diffs, paired validation per state, case-only and
behavioral versions, pending changes, series rounds, activation, model calls,
errors and events; auto-refreshes while running). `/api/llm-v2-learning` is
unchanged in shape; the run detail adds a `series` record. The page and
`backend/learning_history.py` changes need a server restart.

**Limits.** Unless `--held-out-log` is given, held-out states come from the same
game as the training cases, so they are correlated. One model decision per
focused state and arm, with a few common refill samples, is an adoption gate,
not a performance estimate. Small runs (e.g. `--held-out 2`) will often report
insufficient coverage and keep behavioral edits pending; that is intended.
Decision types and informativeness are heuristics over the existing tool
evidence; the stem-overlap duplicate checks are lexical and can miss a
paraphrase that uses new words, which is why the reviewer's explicit novelty
decision is also required. Route-confusion labels follow the distinct-reach
rule, which is itself a hypothesis; text-derived signals are heuristic.
Pending versions are not re-evaluated automatically by later rounds. Exploration,
novelty, paired validation and series are offline-tested with fake models only.
Earlier live Opus/Haiku runs (e.g. `20261211T145616148579Z-opus-round-2`)
predate them.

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
staleness), exploration during gameplay (learning-time case selection is
explored, see above), automatic re-evaluation of pending strategy versions, RL
and long-horizon credit assignment; matched-budget
self-play vs. human vs. human+rationale; advisor rationale prediction/generation.

### Rocket creation versus finishing now

The decision tools expose the best estimated first-wave finish across all legal
actions. For rocket creation, the approximate two-move comparison can point the
model to that alternative. Action details and gameplay logs retain the current
move's finishes, later rocket contacts, and whether a separate activation turn
remains. This evidence leaves the final choice to the model.

The idea came from the archived Opus tool-discovery experiment. Detector
proposals remain subject to the separate authoring and validation workflow.
