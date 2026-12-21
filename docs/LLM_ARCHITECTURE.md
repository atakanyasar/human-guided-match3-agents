# LLM agent architecture (Match-3 V2)

A developer guide to the current `llm-v2` agent: what code runs, how data moves, and what has been verified.
Behaviour details are in [LLM_AGENT_V2.md](LLM_AGENT_V2.md). Where that guide and this one disagree, this
guide was checked against source on 11 December 2026 (see [Documentation drift](#documentation-drift)).

Status labels used below:

| Label | Meaning |
| --- | --- |
| **Live-verified** | Run with a real Claude CLI model; the archived record is cited. |
| **Offline-verified** | Covered by `tests/` or an archived `--fake` run. No real model was involved. |
| **Unverified** | Implemented, but no automated test or live run checks it. |
| **Not implemented** | Absent from the code. |

## 1. Components

```mermaid
flowchart LR
  subgraph Engine["Shared engine (no LLM)"]
    M3[match3.py] --> H[helpers.py<br/>Match3Features]
    H --> PS[pattern_sensors.py<br/>goal_targets.py]
    H --> ES[goal_effects.py<br/>color_setup.py<br/>known_gravity.py] --> VF[visible_fall.py<br/>engine replay, unknown refills]
    H --> TA[tactical.py] --> VF
    TA --> PS
    ES -- known_gravity only --> PS
  end
  subgraph Common["llm_common (version-neutral)"]
    MOD[model.py<br/>ClaudeModel / CodexModel]
    MEMO[decision_memo.py]
    DET[detectors.py<br/>6 frozen detectors]
    GATE[detector_gate.py<br/>ast_gate + fingerprint]
    CG[detector_codegen.py]
  end
  subgraph V2["llm_v2"]
    POL[policy.py] --> TOOLS[tools.py]
    POL --> PR[prompt.py]
    POL --> MEM[memory.py] --> ST[(strategies.json)] & CS[(cases.json)]
    POL --> VER[verifiers.py<br/>claims.py]
    TOOLS --> D2[detectors.py] --> PL[plugins.py] --> AP[(approved/ +<br/>approved_manifest.json)]
    PROP[(proposals/)]
  end
  subgraph V1["llm_v1 (baseline, frozen)"]
    P1[policy.py / tools / memory]
  end
  H --> TOOLS
  DET --> D2
  GATE --> PL
  MOD --> POL
  MEMO --> POL
  MOD --> P1
  SRV[backend/server.py] --> POL & P1
  REG[registry.py] --> POL & P1
  SCR["scripts/play_llm_v2.py<br/>llm_v2_training.py + llm_v2_paired.py<br/>llm_v2_learn.py + llm_v2_explore.py<br/>llm_v2_discover.py<br/>llm_v2_compare.py"] --> POL
  SCR --> LS[scripts/llm_v2_states.py]
  LH[backend/learning_history.py] -. reads .-> RUNS[(output/llm-v2-learning/)]
  SRV --> LH
```

| Item | Current value (source) |
| --- | --- |
| Policy id | `llm-strategy-v2.21` (`llm_v2/policy.py`) |
| Tool surface | `tools-v2.14` (`llm_v2/tools.py`) |
| Hard strategy prerequisites | engine facts and audited legacy table (`llm_v2/prerequisites.py`) |
| Combination vs. activation vs. chain | engine swap rule (`special_use.py`); combo statements checked in `llm_v2/claims.py` |
| Strategy mechanics checks | `visible_gravity_disco` (`llm_v2/verifiers.py`); every other strategy is `unverified` |
| Active detectors | Six frozen detectors plus the approved `fall_enabled_rocket` plugin (`approved_manifest.json`) |
| Gameplay model | `claude-haiku-4-5-20251001`, effort `low` (`llm_common/model.py`) |
| Learning review model | `claude-opus-5-5`, effort `medium` (`scripts/llm_v2_learn.py`) |
| Retrieval budget | 1 round, at most 4 items (`parameters.json` `retrieval_rounds`, `retrieval_items`) |
| Prompt bounds | `candidate_limit` 8, `strategy_limit` 6, `case_ref_limit` 4 |

**Model isolation.** `ClaudeModel` runs `claude -p --output-format json --model M --effort E
--strict-mcp-config --tools ''` in a fresh temporary directory, so no tools, MCP, or repository
context are available. A non-success result, empty text, or `permission_denials` raises `ModelError`.
The model returns text only. All game analysis is done by Python.

## 2. Haiku gameplay decision path

There are two entry points:

* `recommend_llm_v2`, the snapshot path, never calls a model. It ranks every legal action by an
  evidence score and reads the decision memo.
* `decide`, the explicit path, runs the bounded model loop.

```mermaid
sequenceDiagram
  autonumber
  participant C as Caller (browser endpoint / play_llm_v2.py / learn / compare)
  participant P as policy.decide
  participant T as tools.collect
  participant S as Strategy + case stores
  participant L as Claude CLI (Haiku, low)
  C->>P: environment, memory spec, model
  P->>T: evidence on a private copy (Match3Features deep-copies)
  T-->>P: rows for EVERY legal action, rocketPlan, internal comparison and candidate order
  P->>S: applicable(evidence), compact_summaries, case one-liners
  S-->>P: strategy summaries + offered case ids
  P->>L: prompt round 0 (TASK + compact JSON payload)
  alt model answers {"request": {...}} and budget remains
    L-->>P: request(actions, cases)
    P->>T: player_details(legal ids only, <= 4)
    P->>S: fetch(offered case ids only, <= 4)
    P->>L: same prompt + RETRIEVED block, remainingRounds 0
  end
  L-->>P: {"actionId","strategies","rationale","goalClaims","expectation"}
  P->>P: validate_choice (legal id, rationale, known strategy ids)
  P->>T: goal_effect(chosen action)
  P->>P: claims.verify (a wrong claim uses a remaining round, else engine evidence replaces the explanation)
  P->>P: decision_memo.put(stateFingerprint, decision)
  P-->>C: decision record (prompts, raw texts, retrieval trace, timings, fingerprints)
```

**Initial payload** (`prompt.payload`): `RULES`, `GOALS`, `BOARD`, `ACTIONS` (the same facts for every legal action in scan order: id, action, tag,
goal credit, contacts, creations and compact `rocket` = `now`/`prep`), `TACTICS` (at most 8 moves in
actionId order: what each opens, keeps, breaks and risks, plus the `omitted` ids; absent when no move
qualifies), `STRATEGY_CHECKS` (legend), `STRATEGIES` (human reasoning first; summary, `origin`, optional
structured `rule`, `verification`, case refs as `{id, tag, source, summary}` with a human case in the
player's own words; hand-written seed examples are not offered), and `RETRIEVAL`. The player owns the
decision: scores, the candidate order and any "best" action stay internal, also in requested details
(`tools.player_details`). Since v2.18 the task first tests each strategy (human ones first) on the actual
actions and links it in `strategyChecks`, then compares the moves against `PACE`, requests a missing
action fact, cites only what decided the choice, and says when moves are tied. A blind decision also
loses the strategies learned from its own decision (`policy.derived_strategy_ids`). See
`LLM_AGENT_V2.md` → *Human-first strategy flow*.

**Recorded with the decision:** `goalSummary` (numbers from the engine only), `strategyChecks` (each
with the engine `mechanics` status of the linked action), `strategyOrigins`, `excludedStrategies` and
an optional `missingMeasurement` linked to the board, action and strategy. The request has no effect in
the game.

**Failure semantics.** Transport or CLI failures raise `ModelError`. Unparseable output, an illegal id,
or wrong goal claims use a remaining call of the same budget for a correction. On the last round,
unusable output, an illegal id or another request raises `ValueError`. Wrong goal claims do not: the
legal action is kept and `claims.trusted_choice` replaces its explanation by engine evidence
(`explanationSource`, `discardedExplanation`; `claimVerification` stays `rejected`). Both errors carry the raw answers and the
refusal reasons for the log. Neither advances the game, and no fallback move is chosen. No
rollouts or transition sampling happen on this path. A test patches the rollout sensor so that any
call fails.

## 3. Sensors and tool evidence

```mermaid
flowchart TD
  A[legal action] --> F[rationale_features<br/>grouped targets]
  A --> R[created_rocket_activation_options]
  A --> X[focused_setup_contexts]
  F & R & X --> DS{detector set}
  DS --> D1[immediate_effect]
  DS --> D2[power_up_creation]
  DS --> D3[combination]
  DS --> D4[preparation]
  DS --> D5[... frozen six]
  DS --> D6[fall_enabled_rocket<br/>approved plugin]
  D1 & D2 & D3 & D4 & D6 --> RP[_rocket_plan<br/>immediate vs prepared reach<br/>in distinct obstacle identities]
  RP --> OC[_opportunity_cost<br/>vs board-best immediate rocket]
  OC --> FN[_finish_now_comparison<br/>vs board-best first-wave finishes]
  FN --> ROW[evidence row + tag + weighted score]
```

* Both rocket routes are measured in **distinct obstacle identities**. These come from
  `pattern_sensors.rocket_activation_options[].obstacleIdentities`, where a grouped column counts
  once.
* The prepared reach comes from `fall_enabled_rocket` when that detector reports `supported`.
  Otherwise it comes from the generic `preparation` detector, matched back to the structural context.
* Preparation is always marked `preparationRefillDependent`. `prepareVsImmediate` takes one of three
  values: `preparation-dominates`, `immediate-matches-or-beats`, or `no-payoff-turn-left`.
* Next-turn detectors (`power_up_creation`, `preparation`, `fall_enabled_rocket`) are discounted by
  the move horizon in the score. The score orders the internal candidate list and the fallback ranking only.

### New rocket-creation vs finish-now comparison (policy v2.2 / tools-v2.3)

`_finish_now_comparison` addresses a failure mode in recorded play: creating a rocket that needs a
second move to fire, when another legal action (often activating an existing special) finishes more
obstacles this turn. The comparison works as follows:

* `bestFinishNow = argmax_a immediate_effect.obstacleFinishes` over **all** legal actions.
* Each action that creates a rocket and has no combination requirement gets
  `rocketPlan.finishNowComparison` with `finishesNow`, `contactsOnLaterActivation`,
  `turnsIncludingCreationAndActivation: 2`, `canActivateNextTurn`, `bestFinishNowActionId`, and
  `reviewFinishNow`.
* `reviewFinishNow` is true when `best > own` and either `movesLeft <= 1` or
  `own + reach <= 2·best`. In other words, two-move value per move is no better than the best finish now.
* Since tools-v2.10 neither the comparison nor `bestFinishNow` is shown to the player or the blind
  arms. The compact `ACTIONS` entry shows the measured reach and estimated finishes of each action.

The comparison is **internal**: training and case selection use it, and the decision stays with the
model. Limitations:

* `obstacleFinishes` counts the first wave only, with no cascades or refill, and misses vases and magic
  orbs hit by a match. `goal_effect` measures those; the goal keys in `ACTIONS` come from it.
* `contactsOnLaterActivation` is reach, not a count of finishes.
* The two-move rule is a heuristic.
* The legacy names `immediateRocketReach` and `timeToPayoffTurns: 0` for a created rocket remain,
  even though payoff requires an activation move.

Status: **Unverified.** Tests cover only which action `bestFinishNow` names, not `finishNowComparison`. The only live
pilot ran `llm-strategy-v2.1`, before this change.

## 4. Provenance

```mermaid
flowchart LR
  D[decide] -->|put| MEMO[(process-local memo<br/>key = sha256 of level, version, seed,<br/>observation, parameters, model config,<br/>tool fp, memory fp)]
  SNAP[recommend_llm_v2] -->|get, read-only| MEMO
  SNAP -->|hit and still legal| LLM["decisionSource: llm<br/>chosen row moved to rank 1, llmChoice: true"]
  SNAP -->|miss| FB["decisionSource: evidence-fallback"]
  D --> RFD[recommendation_for_decision<br/>uses the decision's own modelConfig]
  RFD --> COMMIT[server commit_llm_v2_decision<br/>actor=agent, context: rationale, expectation,<br/>strategies+versions, retrieval, timing, boardFingerprint]
```

* Each decision record carries `policyId`, `parameterHash`, `toolFingerprint`, `detectorFingerprint`
  (which includes the approved-manifest fingerprint), `memoryFingerprint`,
  `strategyStoreFingerprint`, `caseStoreFingerprint`, `strategyVersions`, `stateFingerprint`
  (config-dependent memo key), and `boardFingerprint` (config-independent, used for case provenance
  and blind exclusion).
* Strategy citations are **self-reported** by the model. Unknown ids are kept in
  `proposedStrategies`.
* The memo is per process. A server restart clears it, and later snapshots then show
  `evidence-fallback`.

Status: binding and labelling are **offline-verified**. The pilot log records every field
(**live-verified** for v2.1).

## 5. Strategy and case memory

```mermaid
erDiagram
  STRATEGY ||--o{ CASE_REF : references
  CASE_REF }o--|| CASE : "id + tag (supporting, counterexample, uncertain)"
  STRATEGY {
    string id
    int version
    string summary
    object rule "optional: trigger, preference, alternative, benefit, boundary"
    object provenance "optional: human or self-play"
    object applicability "goalTypes + signals"
    string detectorRef "informational only"
    list changeLog
    list previousVersions "kept on revise"
  }
  CASE {
    string id
    string label "verified or hypothesis"
    object provenance "source, episode/step or log, level, seed, stateFingerprint"
    object action
    object rationale "original vs inferred"
    object expectation
    object outcome "single refill-dependent outcome"
  }
```

* **Baseline memory** is the shipped `llm_v2/strategies.json` (three strategies, each at v1) and
  `cases.json` (seed cases). It is the default everywhere and is never written by learning.
* A **memory spec** (`memory.resolve`) is one of three forms: `baseline`, a `…/memory/vNNN/`
  directory, or a learning-run directory. A run directory resolves to its `activeMemory`. Memory
  directories are read as data only; nothing in them is imported.
* `CaseStore` is append-only. It deduplicates by content fingerprint (provenance + action + original
  rationale) and refuses to overwrite an id. `StrategyStore.revise` adds version + 1, keeps the full
  previous version and a change-log entry, and refuses unresolved case refs.
* Applicability is matched on goal types and firing signals (`strategies.applicable`). Recall is not
  re-weighted by usefulness or staleness (**not implemented**).
* Where memory can be selected: `play_llm_v2.py --memory`, `llm_v2_learn.py`, and
  `policy.decide(memory=…)`. The **browser endpoint always uses the baseline**.

## 6. Opus automated learning (`scripts/llm_v2_learn.py`)

```mermaid
flowchart TD
  S0([CLI: --game-log DIR or --play]) --> SRC
  SRC["1 source<br/>hash every log file; or play a new game with Haiku (play budget)<br/>copy parent memory -> memory/v000"] --> SEL
  SEL["2 select<br/>replay log, verify each observation, re-run tools per step<br/>signals: expectation mismatch, missing rocket, prepared reach shortfall,<br/>route confusion, human disagreement (--human-*)<br/>-> training cases (≤ --max-cases) / held-out states"] --> REV
  REV["3 review (per training step)<br/>paired blind arms: no-memory + memory, same model + neutral prompt (arms budget)<br/>both persisted -> reviews/arms/step-NNN/ before any reveal<br/>reveal + training rollouts + evidence analysis<br/>ONE Opus 5.5 medium synthesis call (review budget)<br/>-> reviews/step-NNN.json"] --> CAN
  CAN["4 candidates<br/>model review -> link / refine / propose-strategy = proposed<br/>keep = no-edit; evidence fallback = unresolved<br/>propose-detector -> proposals/NAME.json (no code)"] --> AUT
  AUT["4b author (author budget, default 2)<br/>conditional: novel + valid + supported toolSpec -> ONE call<br/>episode: ONE independent call per completed episode, always<br/>(bounded step evidence + catalog + context schema + optional hints)<br/>-> no-tool / unsupported / grounded tool<br/>-> tool-authoring/ (gated source, fixtures; never executed)"] --> VAL
  VAL["5 validate<br/>apply each edit to a staged copy; structural checks<br/>passing edits -> memory/v001<br/>held-out re-decide v000 vs v001 with Haiku (validation budget)"] --> ACT
  ACT{"6 activate"}
  ACT -->|no edit passed| K0[activeMemory = v000<br/>outcome no-change]
  ACT -->|held-out regression| K1[activeMemory = v000<br/>v001 rejected]
  ACT -->|otherwise| K2[activeMemory = v001<br/>outcome adopted]
  K2 --> USE([play_llm_v2.py --memory RUN<br/>or --play --parent-memory RUN])
```

**Strategy Generator.** This role is a structured part (`strategyGenerator`) of the one synthesis call
in step 3, not a new call or stage (`scripts/llm_v2_strategy_generator.py`). The discovery synthesis
uses the same part. Its rule travels with a `propose-strategy` or a `refine` with new text through
steps 4–6. Its `missingMeasurement`, like those of the player and the blind arms, goes to the episode
Tool Author call in step 4b as a hint.

**Structural checks** (`structural_checks`):

* schema round-trip;
* case refs resolve;
* parent cases unchanged;
* `version + 1` with the full previous version retained (or a new strategy at v1);
* other strategies unchanged;
* the case is linked to its source step and revealed action in the same log;
* no held-out board stored as a case;
* summary is 1–600 characters;
* held-out initial prompt is at most `--max-prompt-growth` (1.25) × the parent's.

Held-out strategy coverage is reported for information only.

**Behavioural check** (`behavioral_check`): each held-out state is re-decided blind once per arm.
The comparison covers route confusions, human agreements, failures, and a single matched
goal-cleared delta. Regression is defined as more confusions, more failures, or fewer human
agreements.

### Run state, resume and budgets

* `run.json` holds settings, per-stage status and timings, `budgets{play,arms,review,validation,author}`, every
  model call (pool, model, effort, duration, cost, error), errors with tracebacks, `activeMemory` and
  `activation`. `events.jsonl` is append-only. JSON writes are atomic (temp file + `os.replace`).
* `run.lock` stores the owning PID, and a stale lock is replaced.
* `--resume RUN` skips stages marked `done` and reviews already `reviewed`/`unresolved`. It retries
  errored reviews and may raise budget limits. A resumed run refuses a changed source log (hashes in
  `source.json`).
* `run.json` also stores an `identity`: policy id, parameter hash, tool and detector fingerprints, and hashes
  of the engine, agent and `llm_v2_*.py` files. An unfinished run or series refuses to resume when it differs.
  `--allow-code-change` continues anyway and records `identityOverrides`. Runs without an identity still resume.
* `memory/v000` is copied aside and renamed into place. An incomplete copy is moved to `memory-abandoned-<utc>`.
* This shared state lives in `scripts/llm_v2_run.py`, used by learning, ingestion and discovery.
* `BudgetedModel` raises `ModelError` **before** the CLI is called once a pool is exhausted.
* `stage_activate` refuses to activate if the shipped baseline hashes changed during the run.

### Validation limits

* Held-out states come from **the same game** as the training cases, so they are correlated.
* Each arm gets **one sample** per state, and the goal delta is a single refill-dependent outcome.
  The check is a regression guard, not a performance estimate.
* If the behavioural check cannot run (disabled, no held-out states, or insufficient validation
  budget), passing edits are **adopted on structural checks alone**. The reason is recorded and no
  improvement is claimed.
* Adoption requires only "no regression", not an improvement. `measuredImprovement` is set only for
  a non-fake run that improved.
* Route-confusion labels follow the distinct-reach rule (`training.rule_route`). That rule is itself a
  hypothesis, and text-derived signals are regex heuristics. Selection does **not** use the new
  finish-now comparison.
* `select` re-runs the **current** tools on an older log. Evidence for a v2.1 log can therefore
  differ from what the model saw at play time.
* One run produces at most one new version (`v000 → v001`). Iteration means starting a new run with
  `--parent-memory`.

Status: the pipeline is **offline-verified** (`tests/test_llm_v2_learning.py`). The archived run
`output/llm-v2-learning/20261211T133901322044Z-offline-pilot/` used the live Haiku pilot log as
source, but every review and validation model was fake. Its activation record says
`adopted`, with `measuredImprovement: null` because "the held-out comparison used the offline fake
model". **No live Opus learning run has been made.**

**Paired blind review** (`scripts/llm_v2_paired.py`) is the normal review for learning runs, series
and `llm_v2_training.py --review` (human, recorded self-play, game-log or fresh targets; a human
reason is optional). Per case, two fresh calls of the same decision model answer one shared neutral
view; only `STRATEGY_MEMORY` differs (none vs. the parent memory with this decision's and this
source's cases excluded). Neither sees the recorded move, its reason or outcome, or the other arm.
Both arm records are written before the single synthesis call, which also assesses each arm and
names missed opportunities. An arm transport error stops the stage for resume (the answered arm is
reused); an invalid, leaking or budget-skipped arm leaves the case unresolved with no synthesis call,
so it can never be adopted. The module imports no other review script (learn → training → paired;
discover → learn, training, paired). Runs created earlier keep their logged-decision review.

**Counterfactual choices** (`scripts/llm_v2_counterfactual.py`, opt-in with `llm_v2_learn.py
--counterfactual`) add a chain of at most two fresh decisions on a few training boards, between the arms
and the synthesis call: first without the logged move, then also without the next choice. They reuse
`paired.run_arm` with `paired.restricted_context`; `policy.run_decision(blocked_ids=...)` refuses a blocked
id. Nothing is played or searched. The same synthesis call compares the moves from engine facts.

**Human-reason discovery** (`scripts/llm_v2_discover.py`) is a separate, bounded experiment on
recorded human decisions. It reuses this section's run record, lock, budgets and paired arms, and writes to
`output/llm-v2-learning/discovery/<run>/`. Per case it makes two blind decisions with the same
model, one without and one with memory. Both use a shared neutral prompt (passed to
`policy.run_decision` through its `render`/`details` hooks) and hint-free views. One synthesis
call then sees the revealed human move and reason. One independent Tool Author
call per run follows, through the learning run's episode executor. It executes and stages no code.
After a normal finished run, the command registers the new strategies through ingest (below), with
no model call; `--research-only` skips that. See `docs/LLM_AGENT_V2.md`.

**Ingest** (`scripts/llm_v2_ingest.py`) connects the two: it replaces this section's source, select,
review and author stages with readers of a finished discovery run, then uses the same candidates, validate and
activate stages. Only the held-out comparison calls a model. Pending edits are retried by later runs in the
same parent-memory chain.

**Registration and verification are separate** (since policy v2.5). A new or refined strategy is registered in the
run's active memory after structural, provenance and duplicate checks; no comparison is needed and no
improvement is claimed. A refinement is applied only if the text it replaces is still current. This
replaces the adoption rule under "Validation limits" above. What a strategy says about a board is
checked per action by the engine-backed check it names in `verifier`
(`llm_v2/verifiers.py` → `Match3Features` sensors); the game prompt, the memory arm, the decision
record and the reviewer all use the same result. Without a check the strategy is `unverified`.

## 7. Browser surfaces

```mermaid
sequenceDiagram
  participant B as Browser (app.js)
  participant S as server.py
  participant P as llm_v2.policy
  participant H as learning_history.py
  B->>S: POST /api/llm-v2-decide {sessionId, expectedStep, commit: true}
  Note over S: holds STATE_LOCK for the whole model call
  S->>P: decide(env, ClaudeModel(Haiku, timeout ≤ 120 s))  [baseline memory]
  P-->>S: decision | ModelError -> 502 recoverable | ValueError -> 400
  S->>S: commit_llm_v2_decision (actor=agent, bound recommendation)
  S-->>B: snapshot + decision summary
  B->>S: GET /api/llm-v2-learning[?run=ID]  (learning.html, polls every 5 s)
  S->>H: runs() / read_run(id)  (id regex, no symlinks, read-only)
  H-->>B: run, source, selection, reviews, candidates + diffs, validation, memory versions, proposals, last 400 events
```

* **Ask the LLM for a move** is the only UI action that calls a model. It is shown only when
  `llm-v1` or `llm-v2` is the episode agent.
* `/learning.html` (linked from `results.html`) is **read-only history**. It cannot start, resume,
  or approve a run. **Automatic browser-triggered training is not implemented**, and neither is
  promoting a learned memory into the browser agent.
* **Browser-only games versus training-triggered play.** A human or agent game in the browser makes
  no implicit model call: no paired arms, no Strategy Reviewer and no Tool Author (neither the
  conditional nor the episode call). Paid calls in the browser come only from an explicit "Ask the
  LLM" click, one decision per click. All review and authoring calls belong to training-triggered
  play: `llm_v2_learn.py` (`--play`, `--game-log`, `--rounds`) and `llm_v2_training.py`, run by a
  developer under explicit budgets. A browser-recorded game is training input only when a
  developer passes its log to one of those scripts.
* Status: `learning_history` read/run listing and path validation are **offline-verified**. The
  button, the endpoint round trip and `learning.html` rendering are **unverified in a browser**.

## 8. Baseline and V1 independence

* `llm-v1` (`CodexModel`, `/api/llm-decide`) is kept as a frozen experimental baseline. It has no
  case store and no versioned strategies, and it is not developed further. Both versions are
  registered in `registry.py`.
* V2 imports only `helpers`/sensors/`config` and `llm_common`. A subprocess test
  (`test_v2_surfaces_do_not_import_other_agent_versions_transitively`) imports the V2 policy and all
  V2 scripts and asserts that no `llm_v1`, `human_*`, `registry`, `human_review`, `llm_training`,
  `play_llm` or `play_tool_llm` module was loaded (**offline-verified**).
* `llm_v2_compare.py` arms are `tools_memory` → `plus_strategy` → `plus_detector`, with a shared
  model and budget. The script isolates the memory and detector contributions inside V2. It does not
  run V1. Only `--fake` runs are known.

## 9. Model-proposed detector lifecycle

```mermaid
stateDiagram-v2
  [*] --> Drafted: --draft NAME (template)
  [*] --> Generated: --generate NAME (one model call)
  Generated --> Rejected: authored_gate fails (sidecar kept)
  Generated --> Staged: proposals/NAME_proposal.py, FIXTURES = []
  Drafted --> Staged
  Staged --> Staged: human adds FIXTURES / edits detect
  Staged --> Validated: --validate (gate whole file, GENERATED_SOURCE == detect and helpers, fixtures, invariants on 4 levels)
  Validated --> Approved: --promote --weight-key K --reviewer R --yes
  Approved --> Loaded: plugins.approved_specs re-checks fingerprint + gate before import
  Loaded --> [*]
  note right of Staged: never imported by play or evaluation
```

* `--validate` imports the proposal module **in the server-less developer process** after the gate.
  The gate is a static lint (no imports, dunder access, or `open/exec/eval/getattr…`), **not a
  sandbox**. Model-written source must also pass `authored_gate`, an allowlist of syntax, builtins
  and methods.
* The Tool Author reads a fixed list of engine excerpts (`llm_v2_engine_source.py`) inside its prompt
  and has no tools. It may add pure helper functions to its detector.
* A generated proposal is written with `FIXTURES = []`, and validation cannot pass without fixtures.
  A human must therefore author fixtures before promotion.
* Promotion is refused without a passing record for the exact current source fingerprint and an
  existing `parameters.json` weight key. It rolls back if the loader then rejects the module.
* Learning runs emit `proposals/NAME.json` pointers (`pending-human-review`). For a validated,
  reviewer-stated new-tool `toolSpec` whose inputs the detector context supports, the `author` stage
  makes one bounded Tool Author call (Opus 5.5 medium by default, `author` budget pool). The stage
  saves the prompt, the reply, the AST-gated source, the fixtures and the fingerprints under
  `tool-authoring/` in the run. This stage never imports, executes, stages or promotes code. Duplicate,
  case-only, missing, invalid or unsupported specs (for example ones that need an engine
  chain-activation trace) are recorded without a call. `llm_v2_training.py --stage-authored RECORD
  --yes` is the explicit handoff into `Staged`. It re-gates the source, checks the fingerprint and
  writes the authored FIXTURES and PROVENANCE. See `docs/LLM_AGENT_V2.md`.
* Independently of any reviewer request, the same stage makes **one episode Tool Author call per
  completed episode**. This happens even with zero reviewer proposals or failed review cases. The
  call reserves one `author` call; the default pool is 2. Its input is bounded evidence from at most
  6 representative steps of different decision types: move references, compact tool evidence,
  observed results and real structural contexts. The input also holds the tool catalog, the
  context schema and optional reviewer hints. The answer is a structured `no-tool`, `unsupported`,
  or a grounded tool whose evidence references and positive fixture point into the episode. A tool
  answer passes through the same gate and handoff. The record is
  `tool-authoring/episode-<hash>/record.json`. Disabled, no-model, budget, no-evidence and
  duplicate-episode skips are recorded without a call. Runs that predate the episode call record
  `not-configured` and never make the call.
* **Automatic, isolated activation** is a second path beside the diagram. At the end of a learning or
  ingest run, `llm_v2_activation.py` validates the authored drafts in a separate process. Sound ones
  are stored in `<run>/active-tools/` and loaded by `llm_v2/activated.py` only for games and runs that
  select that run's memory. They add facts and have no weight, so scores and the fallback move do not
  change. The global manifest, `approved/` and `proposals/` are not written; `--promote` stays the only
  way into the baseline. Every load checks the gate and the source fingerprint again.
* Current state: `fall_enabled_rocket` revision 2 is promoted. Its manifest provenance reads
  "reviewed hand-written proposal", fixtures 5/5, 104 contexts, 2 opportunities, and the recorded
  `reviewedBy` is `Codex`, not a named human. It was not model-generated. No `--generate` output is
  archived, so **model generation has not been run live**.

## 10. Separate experimental tool discovery

`output/llm-v2-training/tool-discovery-20261211T135404Z/` contains `prompt.txt`, `result.json`,
`proposal.json` and `verification.json`. It records **one** Opus 5.5 (medium) call that inspected
recorded V2 decisions and proposed:

* a field rename (`immediateRocketReach` → `createdRocketReachOnActivation`; payoff turns 1 for
  created rockets);
* a pure check, `check_deferred_rocket_vs_finish_now`, with an input schema and two fixtures.

The verification file shows both fixtures passing and a replay over 20 moves with per-move flags.

```mermaid
flowchart LR
  LOG[(recorded V2 decisions)] --> OP[Opus 5.5 medium<br/>discovery prompt] --> PJ[(proposal.json:<br/>findings, source, schema, fixtures)]
  PJ --> VF[(verification.json:<br/>fixtures + 20-move replay)]
  PJ -. idea re-implemented by hand .-> FN[tools._finish_now_comparison<br/>advisory evidence]
  PJ -. not applied .-> RN[field rename]
```

* **No script in the repository produces or consumes this directory.** It is an archived, one-off
  experiment, outside the detector lifecycle and the learning orchestrator. The generated function
  is not imported anywhere.
* Its idea was re-implemented by hand as advisory evidence (§3), not as the proposed play-time
  veto. The rename was not applied.
* Automated tool discovery, and integration of discovered tools into play, are **not implemented**.

## 11. Verification and latency

| Area | Status | Evidence |
| --- | --- | --- |
| Decision loop, retrieval bounds, parsing, provenance, memo | Offline-verified | `tests/test_llm_v2_agent.py` (fake models) |
| Live Haiku gameplay (v2.1) | Live-verified, 1 game | `output/llm-v2-games/20261211T104110010222Z/`; [pilot report](research/llm-v2-claude-pilot-2026-12-11.md) |
| Finish-now comparison (v2.2) | Unverified | no test, no live run |
| Learning pipeline, resume, budgets, history reader | Offline-verified | `tests/test_llm_v2_learning.py`; fake-model archived run |
| Live Opus learning review / activation | Not run | — |
| Human-reason discovery (blinding, memory isolation, resume, budgets) | Offline tests written | `tests/test_llm_v2_discovery.py`; one live run (`20261212T110248264999Z-human-diverse-live`), made before the author stage |
| Discovery ingest and pending retries (`llm_v2_ingest.py`) | Offline tests written | `tests/test_llm_v2_ingest.py`; no live run |
| Paired blind review in learning / training (`llm_v2_paired.py`) | Offline tests written | `tests/test_llm_v2_paired.py`; no live run |
| Detector validate/promote | Offline-verified; `fall_enabled_rocket` promoted | manifest + `proposals/fall_enabled_rocket_validation.json` |
| Model-generated detector | Not run live | no `generate-*.json` archived |
| Training reviews in `output/llm-v2-training/review-*.json` | Fake only | every model field in the 20 files is `fake-v2` |
| Browser button, `/learning.html` | Unverified in a browser | — |

**Latency** (pilot: Kingdom 48, seed `pilot-001`, Haiku 4.5 low, v2.1):

| Metric | Value |
| --- | --- |
| Result | Won in 20 of 60 moves; all 20 decisions came from the model |
| Mean / p95 decision time | 26.1 s / 46.5 s |
| Model time vs tool time per move | 26.0 s vs 0.13 s |
| Single-call vs two-call moves | 22.4 s vs 46.9 s |
| Model calls / cost | 23 calls, USD 0.69 |

The ~5 s/move target is not met, and the CLI call dominates. Each retrieval round adds a full call.

In the browser, the model runs on a copy of the board without the global `STATE_LOCK`, so other games and
requests keep working. The answer is dropped with HTTP 409 if the board changed meanwhile, and one game allows
one model call at a time. The per-call CLI timeout is 60 s by default (limit 120 s in the
browser; 90 s in scripts; 300 s for Opus review). This is close to the observed p95, and a two-call
move can exceed it.

There is one seed and one game, with no comparison against V1 or a non-LLM agent under the same
budget.

## Documentation drift

Found while checking claims against source. These items were left unchanged here.

* `LLM_AGENT_V2.md` names policy `llm-strategy-v2.1` and says no live run was made. The code is at
  v2.2, and the pilot exists.
* The docstrings in `plugins.py`/`detectors.py` say the manifest is empty or the detector is not
  promoted. The manifest lists `fall_enabled_rocket`.
* `README.md` says the v2 button calls the Codex CLI and that both agents were tested offline only.
  V2 uses the Claude CLI, and a live pilot exists.
