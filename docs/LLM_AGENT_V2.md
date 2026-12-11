# LLM strategy agent · v2 (prepare vs. immediate)

A selectable Match-3 agent (`llm-v2`, policy `llm-strategy-v2.1`) in which a
model chooses one move from structured evidence produced by executable Python
tools. It is organised around one **strategy family — preparing a
well-positioned rocket versus creating an equally useful one immediately** — and
adds a *case* store, a *versioned strategy* store, bounded on-demand retrieval,
an approved *fall-enabled-rocket* detector, a paired blind training review
(no-memory and memory arms, then one synthesis) and a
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
| `scripts/llm_v2_paired.py` | Paired blind review arms shared by training, learning and discovery: neutral payload, memory isolation, blinding checks, per-arm persistence/resume, reviewer section and validation. |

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
python3 scripts/llm_v2_training.py --review ... --resume-review output/llm-v2-training/review-<source>-<utc> [--retry-invalid]
python3 scripts/llm_v2_training.py --review ... --single-blind            # earlier one-call blind decision
```

Targets: a human step; a **recorded self-play step** (episode decision with
`actor: agent`, e.g. committed by the browser button, whose rationale is labelled
`agent-model`); a `play_llm_v2.py` log step (replayed from level/seed with every
earlier observation verified); or a fresh state. A human reason is optional:
self-play targets are reviewed from the evidence alone.

### Paired blind review (the normal review; `scripts/llm_v2_paired.py`)

One shared implementation serves `llm_v2_training.py --review`, every
`llm_v2_learn.py` run and series, and the read-only discovery experiment. It
imports no other review script (learn → training → paired; discover → learn,
training, paired), so there are no circular imports.

1. **Two blind arms** — two fresh, independent calls of the same decision model
   (`--model`/`--effort`; in learning runs the `--decision-model`) with the same
   neutral task text, board grid, every legal action with factual measurements,
   goals and hint-free on-demand details (`NEUTRAL_TASK`; `HINT_KEYS` such as
   `prepareVsImmediate`, `considerFinishNow`, scores and the shortlist are
   stripped). Only `STRATEGY_MEMORY` differs: `no-memory` gets none; `memory`
   gets the active memory with every case of this decision (same board, same
   episode or game-log step) and of the same episode or game log excluded, and
   strategies linked to a case of this decision excluded (`isolation` in the
   arm record). Neither arm sees the recorded move, its rationale, expectation
   or outcome, a human note, or the other arm. A prompt that would contain
   recorded-move text (≥ 12 normalised characters of the rationale,
   expectation, human note or human-authored episode texts) or the episode id
   is refused before any call (`blinding-failed`); the final prompt is
   re-checked after retrieval.
2. **Persist both** — each arm record (`arm-no-memory.json`, `arm-memory.json`:
   prompts, raw replies, choice, rationale, expectation, retrieval, isolation,
   model, timing, status) is written atomically before and after its call.
   `answered` and `blinding-failed` are final; `invalid-output` is final unless
   retried (`--retry-invalid`); `model-error`, `skipped-budget` and an
   interrupted `calling` are retried on resume. Only when **both** arms are
   `answered` does the review continue.
3. **Reveal and rollouts** — the recorded move and rationale are revealed. The
   memory arm is the blind choice (`stage1Blind.pairedArm: memory`); it, the
   no-memory arm's move, the recorded move and `--alternatives` shortlist moves
   each get `--rollouts` training rollouts, stored **with their own action**,
   role (`blind-agent`, `blind-no-memory`, `recorded`, `alternative`) and
   `pairedArms`.
4. **Evidence-derived analysis** — rule route (distinct reach, moves left),
   routes of both moves, applicability (goal types + firing signals), decision
   impact, exceptions, verdict and a proposal (`link` with a
   supporting/counterexample/uncertain tag, `propose-strategy` or
   `propose-detector`).
5. **Synthesis (second-stage review)** — one call to the review model
   (**Claude Opus 5.5 at medium effort** by default: `--review-model`,
   `--review-effort`, `--review-timeout`) sees both persisted arm answers
   (`paired.arms`, `paired.memoryOffered`, the shared `paired.board` and
   `paired.actions`), the recorded agent or human move, the optional human
   rationale and observed evidence where it exists (`observedEvidence`: the
   logged move's single observed outcome for game-log targets). Besides the
   usual verdict/applicability/decision impact/exceptions/proposal (with
   novelty and rule/tool requests, unchanged), it must assess each arm against
   the recorded move (`arms.<arm>.assessment`, `arms.memory.memoryEffect`) and
   list `missedOpportunities` (legal action ids with who missed them and why).
   Its validated answer is used (`reviewSource: model-second-stage`,
   `final.paired`), otherwise the evidence-derived one (`evidence-derived`);
   `--no-model-review` skips it.

Artifacts: `output/llm-v2-training/review-<source>-<utc>/` (`case.json` target
identity, both arm records, `report.json`). `--resume-review DIR` refuses a
different target, reuses answered arms and retries failed ones. Budget:
`--max-decision-calls` (default 2 arms × calls per decision) plus one review
call. Incomplete arms stop before the review with a resume hint and nothing is
persisted; an unvalidated synthesis is never applied, even with `--yes`.
`--single-blind` keeps the earlier flow (one `decide(..., blind=True)` call
with the agent's own prompt and its own cases excluded; review model defaults
to `--model` unless `--review-model` is given).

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
python3 scripts/llm_v2_learn.py --game-log <dir> [--max-author-calls 2 --author-effort high | --no-tool-author]
python3 scripts/llm_v2_training.py --stage-authored output/llm-v2-learning/<run>/tool-authoring/<id>/record.json --yes
python3 scripts/llm_v2_learn.py --resume-series <series id>
python3 scripts/play_llm_v2.py --memory output/llm-v2-learning/<run> --max-decisions 20
```

One run (`output/llm-v2-learning/<run>/`) executes seven resumable stages, each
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
3. **review** — each training case runs the **paired blind review** (see
   Training above; no human annotation is needed). Two fresh blind arms of the
   decision model (`arms` pool, role `blind-arm`; model spec `models.arms` =
   the decision model) answer the shared neutral view without and with the
   parent memory `v000` (cases of this decision and of this game log
   excluded). Both are persisted under `reviews/arms/step-NNN/` before anything
   is revealed. The recorded move is the agent's logged move, or a
   human-preferred action from an optional note; the logged rationale,
   expectation, outcome and any note text are blinding texts for the arms and
   revealed only to the synthesis, which also gets the logged observed outcome
   (`observedEvidence`). Training rollouts are stored with their actions, and
   one synthesis/review call goes to **Claude Opus 5.5 at medium effort**
   (`review` pool). An arm `model-error` (or an interrupted call) marks the step
   `error` and fails the stage: `--resume` reuses the answered arm and calls only
   the failed one. An `invalid-output`, `blinding-failed` or `skipped-budget`
   arm leaves the step `unresolved` (`reviewSource: paired-incomplete`) with no
   synthesis call; its candidate is `unresolved` and never adopted. Raise
   `--max-arm-calls` before a run (default 2 × `--max-cases` × calls per
   decision); it is also settable on `--resume` and counted in
   `--max-series-calls`. Runs created before paired review (no
   `settings.reviewMode`) keep the earlier logged-decision blind review on
   resume and stay readable. The packet adds
   the learning signals, human note, `selection` (decision type, features,
   mode, exposure), `activeMemory` (current strategies with up to three
   previous summaries), `availableTools` (`tool_catalog`: what the decision
   model already sees, including every active detector) and `priorExposure`.
   The task asks for a lesson specific to the decision type and for a
   structured `proposal.novelty` = `{decision: no-change | case-only |
   new-condition | new-strategy | new-tool | restatement, closestExisting,
   newClaim, evidence}`. Tool proposals may add `toolSpec`
   (`inputs`, `output`, `whyToolsLack`). The exact prompt, raw answer, model
   settings and timing are saved to `reviews/step-NNN.json`, together with
   `reviewMode` and `paired` (state, both arm summaries with choice, reason,
   memory offered/cited, isolation and record path, and the reviewer's
   `arms`/`missedOpportunities`). `/learning.html` shows both arm choices and
   reasons side by side with the revealed move and reviewer assessment; earlier
   runs show their logged blind decision.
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
5. **author** — the conditional **Tool Author** (`scripts/llm_v2_tool_author.py`).
   Each `propose-detector` candidate gets a record in
   `tool-authoring/<candidate>-<name>/record.json`. A model call is made only
   when **all** of these hold, in this order: the review is a validated model
   review; the novelty decision is `new-tool` (`duplicate-tool` →
   `skipped-duplicate`); the reviewer itself stated `new-tool` with a
   `newClaim` (case-only, restated or unstated → `skipped-not-novel`); a
   `toolSpec` exists (`skipped-missing-spec`) and its `inputs`, `output` and
   `whyToolsLack` are text of at least 8 characters (`skipped-invalid-spec`).
   The spec's `inputs` must also be supported. Inputs the detector context
   does not provide are recorded as `missingInputs` and the spec becomes
   `skipped-unsupported-input`. Those inputs are an engine trace of chained
   activations, refill colours, random/colour-dependent effects, goals or
   moves left, obstacle layers, multi-move lookahead and rollouts. When the
   inputs map to no context field at all (`removedCells`, `tileMovements`,
   `knownBoard`, `specials`, `opportunities`, `knownCascadeWaves`), the spec
   becomes `skipped-missing-input`. The spec's fingerprint (summary +
   toolSpec, name excluded) must not have been authored already in this run
   or its parent chain (`skipped-duplicate-spec`). The reviewed move's
   structural context must be supported (`skipped-unsupported-context`). The
   Tool Author must also be enabled (`--no-tool-author` → `skipped-disabled`),
   and both the `author` call pool and the series cap need a call left
   (`skipped-budget`).
   The one call goes to an independently configured model (`--author-model`,
   default **Claude Opus 5.5**, `--author-effort` default **medium**,
   `--author-timeout` 300 s). Its packet holds the exact decision evidence
   (signals, human note, revealed and logged moves, verdict, applicability,
   impact, board summary), the real structural contexts of the reviewed move,
   the logged move and up to two reviewed alternatives on the replayed board,
   the context contract and the keys the spec maps to, the documented
   not-provided inputs and the existing tools (catalog, staged and retained
   proposals). It also requests at least one positive fixture
   (`expectCount ≥ 1`) and one near-negative fixture (`expectCount 0`), by
   `contextRef` or as an inline context. The author may answer
   `{"unsupported", "missingInputs"}` instead (`declined-unsupported`). A
   reply is parsed with `detector_codegen.parse_generation` plus a fixture
   check (`invalid-response` on failure). The source is screened by the
   existing AST gate (`gate-rejected` or `authored`). A failed call is
   recorded as `author-error` and does not fail the run. The directory keeps
   `prompt.txt` (its hash and size are also in the record), `contexts.json`,
   `raw-response.txt`, `generated_source.txt`, `fixtures.json` and the record.
   The record holds the model config, timing, cost, parsed fields, gate
   reasons, source and spec fingerprints, the outcome and a handoff command.
   **Nothing is imported, executed, staged or promoted by the run.** The
   candidate and `proposals/<name>.json` link to the record. Handoff is
   explicit and reviewed: `python3 scripts/llm_v2_training.py
   --stage-authored <record> --yes` re-gates the source, checks it against
   the recorded fingerprint and writes `llm_v2/proposals/<name>_proposal.py`
   with the authored `FIXTURES` and `PROVENANCE`. Without `--yes` it is a dry
   run, and it never overwrites. The normal `--validate` and `--promote`
   follow.
6. **validate** — each edit is first classified against the parent:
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
7. **activate** — case-only versions are adopted. A behavioral version is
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
per decision], `--max-author-calls` [default 1, 0 with `--no-tool-author`]). The
author pool is part of each round's budgets, so it is summed into the default
`--max-series-calls` and every author call counts against the series cap. An
exhausted budget raises a recoverable `ModelError` before the
CLI is called (the author stage checks first and records `skipped-budget`).
Runs created before the Tool Author have no `author` pool or setting. On resume
their author stage is recorded as `not-configured` and makes no call. An
unfinished author stage reuses finished records. It redoes only interrupted
calls (`calling`), `author-error`, `skipped-budget` and `skipped-no-model`, so a
completed call is never repeated. Each call's pool, model, effort, duration, cost and error is in
`run.json`. A per-run lock prevents concurrent writers; `--resume` skips done
stages and finished case reviews (errored cases are retried) and may raise
budgets. Browse runs at **`/learning.html`** (stage progress, per-step reasons,
decision types and selection modes, exploration draws, prior exposure chain,
held-out coverage, reviews, candidate novelty checks and downgrades, Tool Author
records with eligibility checks, missing inputs, gate result, fixtures, prompt,
raw reply, gated source and handoff command, before/after strategy diffs, paired validation per state, case-only and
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
novelty, paired validation, series and the Tool Author are offline-tested with
fake models only (`tests/test_llm_v2_tool_author.py`); no live author call has
been made. Input support is decided by documented keyword patterns over
`toolSpec.inputs`. A spec that describes an unsupported input in new words can
pass that check; the Tool Author is then asked to decline instead of
approximating, and every result still needs human review, validation and
promotion.
Earlier live Opus/Haiku runs (e.g. `20261211T145616148579Z-opus-round-2`)
predate them.

## Human-reason discovery (`scripts/llm_v2_discover.py`)

A focused experiment over **recorded human decisions** (`data/episodes`): what
does the human's stated reason add beyond what the decision model already sees,
with and without strategy memory? It reuses the verified episode restoration,
the bounded decision loop (`policy.run_decision`), the review proposal contract
(`llm_v2_training._validate_review`), the novelty checks
(`llm_v2_explore.assess_novelty`), the Tool Author input mapping
(`llm_v2_tool_author.map_inputs`) and the learning run's `Run`, lock and
per-pool `BudgetedModel`. Its neutral payload, arm isolation, blinding checks
and per-arm persistence/resume are the shared `llm_v2_paired` implementation
that the normal training and learning reviews use (see Training); this
experiment keeps its own human-reason selection, synthesis contract and report,
and stays read-only.

```sh
python3 scripts/llm_v2_discover.py --list-pool                       # eligible decisions and reason types; no calls
python3 scripts/llm_v2_discover.py --max-cases 4 --seed s1           # reproducibly diverse selection
python3 scripts/llm_v2_discover.py --case <episode>:<step> --case <episode>:<step> [--memory <run or memory/vNNN>]
python3 scripts/llm_v2_discover.py --fake --max-cases 2              # offline pipeline check
python3 scripts/llm_v2_discover.py --resume <run> [--max-decision-calls N] [--max-synthesis-calls N] [--retry-invalid]
```

1. **select** — human (`human`, `human-quick`) decisions of schema-v2 episodes
   with a non-empty reason form the pool. Each gets a keyword **reason type**
   (`combination`, `endgame`, `setup`, `gravity-cascade`, `special-creation`,
   `obstacle-goal`, `other`; first match wins). Cases are explicit (`--case`)
   or drawn round-robin across reason types with a seeded shuffle within each
   type (`--max-cases`, default 4, at most 12). Each case is restored through
   `llm_v2_states.from_episode` (every saved observation verified); its
   episode file hash and board fingerprint are recorded and re-checked before
   every later step. Unrestorable or duplicate boards are skipped (explicit
   cases fail). `selection.json` stores only a hash of the reason text.
2. **cases** — per case, two independent fresh calls to the **same decision
   model** (default Haiku 4.5, low effort) on the same board, legal actions,
   goals and factual tools, both blind to the human action, reason and
   outcome:
   - `no-memory`: no strategy summaries, case refs or strategy-derived hints;
   - `memory`: the active strategy memory (`--memory`, default baseline; a
     learning run is pinned to its active version at creation). Cases from the
     same episode are excluded (they would reveal this move's outcome), and so
     is any strategy linked to a stored case of this very decision.

   The V2 prompt bakes in the prepare-vs-immediate guidance and the tools add
   rule verdicts, so both arms use one **shared neutral prompt**
   (`NEUTRAL_TASK`) and hint-free views: a compact board grid and every legal
   action with measurements only. `prepareVsImmediate`, `considerFinishNow` /
   `reviewFinishNow`, the score-ordered shortlist and scores are removed, also
   from on-demand action details. The payloads differ only in
   `STRATEGY_MEMORY`; retrieval budget and validation are unchanged. Before a
   call (and again on the final prompt), any human-authored text of ≥ 12
   characters (reason, free text, selected reasons, rejected-alternative
   notes) or the episode id in the variable part of the prompt (everything
   after the fixed `NEUTRAL_TASK` text) marks the arm `blinding-failed`
   with no call. Each answer is written to `cases/<id>/arm-<arm>.json` (prompt,
   raw replies, choice, retrieval, isolation record) immediately.
   A third **synthesis** call (default Opus 5.5, medium effort) is made only
   when both answers are on disk. It records their hashes, then reveals the
   human action, original reason, selected reasons and annotated rejected
   alternatives. The outcome is not revealed. The synthesis must classify
   what each arm captured (`yes|partial|no`, plus the memory effect), state
   what the human reason adds, list **observed facts** (with source field and
   coordinates) separately from **inferences**, and recommend one of
   `keep-example` (`keep`/`link`), `propose-rule` (`refine`/`propose-strategy`)
   or `request-tool` (`propose-detector` with `name` + `toolSpec`). It also
   gives the rule's coordinates, a legal alternative other than the human's
   with why it is not preferred, and a **boundary** (near-negative). The answer
   is validated strictly (the proposal part with the review contract);
   invalid answers are kept as `invalid-output`.
3. **report** — always rendered, also after a failure: `report.md` (and
   `cases/<id>/comparison.md`) puts both arms side by side per case (action,
   match with the human, rationale, strategies offered/cited, cases fetched,
   captured reason), followed by facts, inferences, recommendation, rule,
   alternative, boundary and verdict. `comparison.json` holds the totals.
   `candidates.json` uses the learning candidate fields plus a deterministic
   novelty check and `adopted: false`. Tool requests also get
   `proposals/<name>.json` in the learning-run format, with supported/missing
   detector-context inputs.

**Nothing is adopted or activated:** no memory is written (the memory hashes
are re-checked in the report), no detector is drafted or staged and no Tool
Author is called. A proposal enters the normal reviewed workflow only by hand.
Budgets: `decision` (default 2 arms × (retrieval rounds + 1) × cases) and
`synthesis` (one per case). An arm starts only when its worst-case calls are
left; otherwise it is `skipped-budget` with no call. `--resume` reuses
answered arms, blinding failures, synthesized cases and invalid answers.
It retries transport errors, interrupted (`calling`) and budget-skipped
calls; `--retry-invalid` also retries invalid answers. Artifacts are in
`output/llm-v2-learning/discovery/<run>/` (not listed on `/learning.html`).

**Limits.** One answer per arm per case is an observation, not a performance
estimate. Reason types and the leak check are lexical heuristics: a paraphrase
in memory is not caught, and a strategy written from this decision without a
case link is not excluded. The neutral prompt is itself a design choice, so
results describe the neutral framing, not the shipped prompt. The tool
`tag` (e.g. `create-rocket`) is kept as a factual classification. Tested
offline only (`tests/test_llm_v2_discovery.py`); no live experiment has been
run.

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
