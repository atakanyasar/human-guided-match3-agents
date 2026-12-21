# LLM strategy agent · v2

A selectable Match-3 agent (`llm-v2`, policy `llm-strategy-v2.21`) in which a
model chooses one move from structured evidence produced by executable Python
tools. It weighs **named conditional strategies** (trigger, preferred action over
an alternative, benefit, boundary) against that evidence to finish the level
goals. It adds a *case* store, a *versioned strategy* store, bounded on-demand retrieval,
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
| `llm_common/detector_gate.py` | `ast_gate` static lint, the stricter `authored_gate` allowlist for model-written code, and `source_fingerprint` (static checks, not a sandbox). |
| `llm_common/detector_codegen.py` | Training-only detector-authoring prompt and parser. |
| `llm_common/decision_memo.py` | Process-local decision memo keyed by state + config. |
| `llm_common/detectors.py` | `Detector` record, frozen six detectors, plugin adapter/value helpers. |
| `llm_common/atomic_io.py` | Atomic text writes for memories, manifests and run records. |
| `helpers.py`, `pattern_sensors.py`, `visible_fall.py`, `goal_effects.py`, `tactical.py`, `post_fall.py`, `color_setup.py`, `known_gravity.py`, `goal_targets.py`, `local_setup.py`, `config.py`, `explanations.py` | Shared engine sensors and configuration. |
| `scripts/llm_v2_states.py` | Exact pre-move state restoration (engine + `episode_state` only). |
| `scripts/llm_v2_tool_spec.py` | `toolSpec` input rules shared by every reviewer and the Tool Author, and the `missing-sensors.json` records. |
| `scripts/llm_v2_engine_source.py` | The fixed list of read-only engine excerpts shown to the Tool Author. |
| `llm_v2/activated.py`, `scripts/llm_v2_activation.py` | Automatically activated tools of one learning run (facts only), and the service and command that validate and activate saved drafts. |
| `scripts/llm_v2_counterfactual.py` | Opt-in counterfactual choices of a learning run: the decision model's next choices on one board when its earlier moves are unavailable. |
| `scripts/llm_v2_author_replay.py` | Replays one saved episode Tool Author run into a new directory. |
| `scripts/llm_v2_strategy_generator.py` | The Strategy Generator role: prompt section, validation and provenance, used inside the existing review and synthesis calls. |
| `scripts/llm_v2_run.py` | Run state shared by learning, ingestion and discovery: `run.json`, locks, call budgets, code identity, parent-memory copy. |
| `scripts/llm_v2_paired.py` | Paired blind review arms shared by training, learning and discovery: neutral payload, memory isolation, blinding checks, per-arm persistence/resume, reviewer section and validation. |

The server's v1 endpoint still uses v1's `policy`; both endpoints now take the
model adapter from `llm_common`.

V2 defaults to Claude Haiku 4.5 with low effort for live gameplay and training.
The CLI scripts accept an explicit Claude model.

## Components (`backend/agents/match3/llm_v2/`)

| File | Role |
| --- | --- |
| `policy.py` | `recommend_llm_v2` (snapshot path), `decide` + `run_decision` (bounded retrieval loop), `recommendation_for_decision`, `board_fingerprint`, `summarize_outcome`. |
| `tools.py` | Engine state → JSON evidence on a private copy; per-action `rocketPlan`; compact `all_actions_view`; on-demand `player_details`. Internal only: `shortlist_view`, `action_details`. |
| `tactics.py` | Which moves get a `TACTICS` entry (scan order, never a score), the omitted ids, the compact form and legend. |
| `prompt.py` | Compact prompt, retrieval-request parsing, strict choice validation. |
| `claims.py` | Checks a decision's `goalClaims` and goal statements against the engine-measured effect of the chosen move; shared goal prompt text. |
| `cases.py` + `cases.json` | Append-only, deduplicated case store with provenance; bounded `list_refs` / `fetch`; `append_or_get`; `for_state`. |
| `verifiers.py` | Read-only, per-action checks of a strategy's mechanics, bound by the strategy's `verifier` field; shared prompt text. |
| `strategies.py` + `strategies.json` | Versioned strategies referencing cases; `revise` keeps every prior version and the change log; `missing_case_refs`. |
| `memory.py` | Resolves the baseline (shipped files) or a learned memory version / learning run; read-only. |
| `detectors.py`, `plugins.py` | Frozen six + manifest-approved plugins (fingerprint + gate re-checked before import). |
| `proposals/` | Staged detectors and their validation records; never loaded by play/evaluation. |
| `approved/` + `approved_manifest.json` | Promoted detectors. The manifest enables `fall_enabled_rocket`. |

## Decision path

### Compact initial context

The first prompt contains, in this order: rules digest, goals/moves, the same facts for
**every** legal action (`ACTIONS`: id, coordinates, tag, goal credit, cleared tiles,
contacts, finishes, creations, `rocket.now` / `rocket.prep` distinct reach), what a
bounded number of moves open, keep, break and risk (`TACTICS`), the `STRATEGY_CHECKS`
legend, applicable strategy summaries, human reasoning first (with `origin`, the structured
`rule` when one is stored, and `verification`), whose case refs carry only
`{id, tag, source, one-line summary}`, and a `RETRIEVAL` budget. Full per-action evidence and full case bodies are not sent.

### The player owns the decision (since policy v2.11 / tools-v2.10)

No player or blind-arm prompt highlights, ranks or recommends a move:

* `ACTIONS` is in the engine's scan order. `BEST_GOAL_PROGRESS`, `BEST_FINISH_NOW`,
  `SHORTLIST` and the `shortlisted` flag are gone. A missing `contacts`, `finishes`,
  `creates` or `rocket` means none; the goal credit is always present.
* Requested details (`tools.player_details`) leave out the `rocketPlan` fields that
  judge a move or compare it with a "best" one (`tools.VERDICT_KEYS`).
* Since policy v2.18 human reasoning comes first (see *Human-first strategy flow*). It
  replaces the v2.12 order, which used strategies only when the facts still left a tie.
  There is no programmatic draw. A gain or a cost needs a fact that shows it. The
  strategies are already in the first prompt, so using them needs no extra call.
* A fact that nothing measures can be named in `missingMeasurement`.

### Human-first strategy flow (since policy v2.18)

**Audit.** An earlier blind evaluation of ten human decisions
(`output/state-evaluations/20261215T162353163513Z-last-ten-human-pace`) matched 1 of 10
human moves and cited no strategy. Its memory was learning run `20261215T092541538312Z`
`memory/v002`. The audit found five places where human reasoning was reduced, excluded or
gated out:

1. **Fallback step.** Task step 3 and the payload comment made strategies a fallback that
   applied only when the facts still left a tie, so the immediate-credit comparison came first.
2. **Random places.** Strategy places were drawn at random among strategies the verifier did
   not support. Strategies written from human reasons
   (`stage_special_for_gravity_combo`, `clear_blocker_in_existing_disco_line`) competed with
   generic ones such as `finish_distinct_obstacles` v116, and decision 01 did not receive them.
3. **No origin shown.** `compact_summaries` dropped provenance, so a human tactic looked the
   same as a self-play guess.
4. **Case refs reduced to early examples.** Refs were filled in store order up to
   `case_ref_limit` (4). The first strategy's oldest self-play cases took every place, so no
   human case was ever offered. Each one-liner also preferred the later `inferred` reading
   over the player's `original` words.
5. **Leak.** Blind mode excluded the same-state case, but not a strategy learned from it.
   Decision 02 was offered `stage_special_for_gravity_combo`, which had been written from
   that very human step.

**Flow** (`policy.build_prompt` → `strategy_context` → `prompt.payload`, and
`paired.arm_inputs` for the memory arm):

1. *Isolation.* A blind decision excludes the cases of this board or episode step
   (`cases.for_state`). It also excludes every strategy learned from them, through
   `policy.derived_strategy_ids`: a strategy whose case ref or provenance (its own or that
   of a revision) names the same board, episode step or game-log step. These are removed
   before places are filled. The decision record and the arm isolation list them as
   `excludedStrategies`.
2. *Origin.* `policy.strategy_origin` labels each strategy, with no source ids. The label
   is `origin: human` (with `basis` `stated`/`inferred`) when the strategy or a revision
   was written from a human reason, and otherwise its recorded origin or `unrecorded`.
   `humanCases` counts the visible supporting human cases.
3. *Places.* The order is human-written first, then supported by a human case, then the
   rest (`human_tier`). Within a tier, strategies whose mechanics hold on this board come
   first, and ties are drawn per board. When more apply than `strategy_limit`, human tiers
   keep all but one place and the remaining places are drawn, so every hypothesis is still
   offered on some boards.
4. *Case access.* Case refs are dealt one per strategy, in that order, up to
   `case_ref_limit`, with each strategy's human cases first. A human case's one-liner is the
   player's own words (`original`, up to 240 chars), labelled with its `source`. The full
   body is served on request, as before.
5. *Link before choosing.* Task step 1 (`prompt.strategy_task`, the same text in both blind
   arms) tests each strategy on these facts, human ones first. The model records the
   result in `strategyChecks`, which is the first field of the answer. Each entry has the
   strategy id, `fit` (`holds|absent|unclear`), the `actionId` its plan prefers, the
   `alternativeId` it is preferred over, and the visible evidence with each refill- or
   later-turn step named as conditional. The `STRATEGY_CHECKS` legend (identical in every
   payload) says that a case summary comes from another board, so only its reasoning
   carries over, never its coordinates or move. It also says that a check does not choose.
   Step 2 is the comparison against `PACE`. A fit is advice to weigh, not an order, and
   `TIE_TASK` is unchanged.
6. *Record.* `prompt.clean_strategy_checks` bounds the checks; an invalid entry is dropped
   and never invalidates the decision. `verifiers.for_checks` adds `mechanics`: the
   engine status of the strategy's verifier for the linked action, or `unverified`, so a
   verified link stays apart from a conditional or guessed one. `decide` and the arm
   records keep `strategyChecks` and `strategyOrigins`.

Nothing copies a historical human move into a blind prompt. No board is hardcoded, and
no probability is added. The game rules are unchanged.

### Opportunity discovery apart from certainty (since policy v2.13)

A human plan can run over several moves: an opportunity, the blocker in its way, the
preparatory move, a conditional continuation, the eventual payoff, and the opportunity
cost against the competing move. Discovering such a plan is kept apart from proving it:

* Player and both blind arms (shared `COMPARE_TASK`): unknown or unmeasured is neither a
  gain nor zero, only uncertain. Since policy v2.17 (replacing the v2.16 payoff-then-coverage
  order) moves are judged by progress against `PACE` over about 3 moves. A setup's cost and
  its likely payoff count on the same horizon, preparation and board-opening moves included.
  One or two hits below pace are not enough on their own, and a worthwhile risk beats a
  predictably insufficient return. The exceptions are finishing a goal, a time-sensitive goal,
  or few moves left. No count or fixed weight decides, and certainty is no longer a
  preference: exact, at-least and conditional goal facts and claim validation are unchanged.
  Nothing is ranked.
* `PACE` (since tools-v2.12, `llm_v2/pace.py`, the same block in both payloads, board-level
  so blocked actions do not affect it) gives, per active goal, `remaining` goal units (exact,
  from the engine counters) and the obstacle hits still needed under the crediting rules:
  layers; chain and ivy one hit; a column group one unit and one hit per cell; one opening hit
  per curtained orb group; one owl per birdhouse hit. These are `hits` when exact, or
  `hitsAtLeast` when a closed curtain, unseen units or extra visible units hide the exact
  total. When the board does not show the work, only `remaining` is given. `perMove` is the
  work divided by the moves left, and `total` is added when every goal's work is known. Its
  legend asks for absolute hits and the share of remaining work. It names 10 hits or 20% only
  as an illustration, never a threshold. Chances are used only at their stated probabilities,
  and whole-plan odds or refills are never invented. Test: `tests/test_llm_v2_pace.py`.
* Discovery synthesis: optional `humanSequence` (steps of `strategies.SEQUENCE_FIELDS`
  plus `links` marked `measured`, `contradicted` or `unmeasured` with a `need`). A
  refill-, random- or later-turn-dependent link is unmeasured, not false. Each unmeasured
  link with a `need` becomes a `synthesis-link` measurement request for the Tool Author
  (one link, not the whole plan). Malformed sequences are dropped, never invalidating.
* Strategy Generator: optional general `sequence`. It is stored on new or rewritten
  strategies (with their rule); the player sees such a strategy with `certainty:
  provisional`. A summary change without a new sequence drops the old one.
* Novelty (`explore.assess_novelty`): overlap with an existing strategy is no longer enough
  for `restatement` or `case-only` when the review names `novelty.novelElement`
  (`"<trigger|condition|preparation|payoff|...>: <text>"`) that adds at least
  `MIN_NOVEL_STEMS` stems absent from the overlapping strategy (all versions, rule and
  sequence) and is grounded in the proposal's own text (`NOVEL_GROUNDING`). The edit then
  keeps its kind and is marked `provisional` / `overlapAccepted`; the registration
  `not-a-duplicate` check re-runs the same test. An explicit reviewer `restatement` stays.
* Tool Author (`LINK_GUIDANCE` in both prompts): a tool may measure one link and leave the
  rest unmeasured; it needs neither a full multi-turn proof nor refill colours.
* Conditional measurement (`CONDITIONAL_GUIDANCE`, part of `LINK_GUIDANCE`): when a link
  waits on unknown refills or a later move, the tool reports the visible prerequisites and the
  hypothetical missing piece (`condition`, `missing` such as `{"colour", "cell"}`), plus
  `probability` and `probabilityBasis`. A number is allowed only when known mechanics or a
  documented assumption justify it. Example: 1/k for one specified refill cell whose colour is
  drawn uniformly from k colours, with cascades ignored. Otherwise the probability is `null`
  and the basis is `unknown`, meaning possible with an unknown chance, not zero. It is the chance
  of that one condition, never of the whole plan, and no tool reads a seeded future. Measured
  fields (`goalReach`, postFall facts and their `certainty`) never hold conditional values.
  Activation (validation version 2) refuses a probability that is not `null` or a number from
  0 to 1 with its `probabilityBasis`. Test: `tests/test_llm_v2_conditional_measurement.py`.
* Conditional findings in the initial prompt (since policy v2.15 / tools-v2.11): every action,
  shortlisted or not, carries `conditional` summaries on its own `actionId` in `ACTIONS`,
  with no retrieval needed. A summary holds `tool`, `type`, `position`, `condition`, `missing`,
  `probability` and `probabilityBasis` (`tools.conditional_summaries`). They are kept apart
  from the measured fields, which are unchanged. A number without a stated basis is shown as
  `null` / `unknown`. The bound is 2 per action and 40 per prompt, in scan order with no
  sorting. The rest is counted in `conditionalMore` and served by retrieving the action. A
  `CONDITIONAL` legend appears only when an action has such a finding. The neutral blind arms
  (`factual_actions`) show the same summaries. `restricted_context` drops them with blocked
  actions and spends the bound on the remaining ones only. Test:
  `tests/test_llm_v2_conditional_view.py`.

Strategy texts are learned advice and may still prefer a kind of move. The evidence
score, the candidate order and `bestFinishNow` are unchanged. They serve the fallback
ranking, training and diagnostics.

### Named conditional strategies (since policy v2.4 / tools-v2.5)

The task text is short and names no tactic. It asks the model to finish all goals
within the moves left: compare the moves of all `ACTIONS` from the facts, use the
strategies whose trigger and boundary fit when the facts do not settle the choice, and
cite only the ids that decided it. It asks for details when a missing fact could change
the choice.

* The compact views carry measured rocket reach only. Since tools-v2.10 the rule-like
  comparisons (`prepareVsImmediate`, `finishNowComparison`) are not in the on-demand
  `rocketPlan` either.
* The two hand-written rocket examples in `cases.json` (source `strategy-doc`)
  are no longer offered to the model. They and the shipped `strategies.json` are
  unchanged, because learned memories and archived runs refer to their ids and
  hashes. The baseline strategy `prepare_rocket_vs_immediate` therefore still
  appears in `STRATEGIES` when it applies.
* A strategy may hold a structured `rule` with `trigger`, `preference`,
  `alternative`, `benefit` and `boundary` (at most 240 characters each). Entries
  without one stay valid. `revise` with a new summary but no rule drops the old
  rule; the prior version keeps it.

### Registered is not verified (since policy v2.5 / tools-v2.6)

Two questions are kept apart:

1. **Is the strategy stored?** New and refined strategies are registered after structural,
   provenance and duplicate checks (see **activate** below). This says nothing
   about whether they help.
2. **Does what it describes happen on this board?** A strategy may name a
   `verifier` (`llm_v2/verifiers.py`). For every legal move the check returns
   `supported`, `contradicted`, `conditional` or `unknown`, for the trigger and
   the effect separately, with evidence. It covers the mechanics only, never
   whether the preference is right.

| Consumer | What it gets |
| --- | --- |
| Player and memory arm | `verification` on each offered strategy: action ids per status, the follow-up swap and any refill it needs |
| Decision record, game log, arm record | `strategyVerification`: the full result for the chosen action and each cited strategy |
| Strategy Reviewer and discovery synthesis | `verifierChecks`: every check for the compared moves, and which strategies name one |

A strategy without a verifier, or with an id this version does not know, is
offered as a hypothesis and shows `"unverified"` everywhere. The prompts say that
such mechanics may not be stated as fact.

One verifier exists: `visible_gravity_disco` checks that a move makes visible tiles
fall so that one legal swap next turn creates a disco ball. A line that needs one
refill is `conditional`, with the cell and colour listed. The sensor is
[`color_ball_setup`](AGENT_API.md#disco-ball-setup-by-visible-gravity-color_ball_setup).

The Strategy Generator may bind a new strategy to a listed verifier only. When
none fits, it records a `missingMeasurement`, which reaches the Tool Author through
the existing request path. A new verifier is reviewed source code in
`verifiers.py`; generated code is never run or bound automatically. New text in a
rewrite drops the old verifier unless the rewrite names one.

`strategy_limit` (6) still bounds the prompt. If more strategies apply, those whose
mechanics hold on the board go first, and the other places are drawn per board, so
each hypothesis is offered on some boards.

### Hard prerequisites (since policy v2.19 / tools-v2.13)

`applicability` is a soft hint: one listed signal on any legal action is enough.
That let `sequence_multiple_discos_to_preserve` reach the prompt on 116 of 204
logged Owl Stairs moves, 82 of them with no disco ball on the board. A strategy
may now also state **hard prerequisites**: necessary mechanical conditions on
engine facts, checked before a strategy can be offered (`llm_v2/prerequisites.py`).

```json
"prerequisites": [{"fact": "discoBalls", "min": 2}, {"fact": "movesLeft", "min": 2},
                  {"anyOf": [{"fact": "specials", "min": 1}, {"fact": "specialCreatingActions", "min": 1}]}]
```

* Every item must hold. An `anyOf` group needs one of its conditions. Each
  condition has an integer `min` and/or `max`, both inclusive.
* The facts are measured by the engine. **Board facts** come from the
  observation: `movesLeft`, `specials`, `discoBalls`, `lineRockets`, `propellers`,
  `bombs` and `adjacentSpecialPairs`. **Action facts** come from the per-action
  evidence rows `tools.collect` already builds: `specialCreatingActions`,
  `colorBallCreatingActions`, `rocketCreatingActions`, `obstacleContactActions`
  and `plainContactActions`. They are stored as `evidence['facts']`. They are not
  shown in the prompt and change no score.
* An unmet prerequisite keeps the strategy out of the offered set only. All legal
  actions stay available and scores are unchanged. A fact that is not measured
  (old evidence, unknown future fact) is `unknown` and never excludes.
* Only necessary conditions belong here. Uncertain opportunities (refills,
  propeller targets, pace judgements, plans that may fail) stay soft so they remain
  discoverable.
* **Legacy memories.** Strategies written before the field existed have none.
  `prerequisites.LEGACY` holds the audited conditions for the 12 active
  strategies, keyed by id, and applies only to entries without the field.
  Historical files are not rewritten. A stored list overrides the table, and an
  explicit `[]` disables it. New text in a revision drops stored prerequisites
  unless the revision gives new ones. The legacy entry for the id, if any, then
  applies again.
* **Training.** The Strategy Generator may add `prerequisites`
  (`PREREQUISITE_TASK` lists the facts). Conditions on unknown facts are dropped
  and named in `prerequisiteProblem`. `stage_edit` stores only known facts, and
  `StrategyStore` rejects a malformed list. The field counts as behavioural in
  the exploration diff.
* **Logs.** Each decision records `strategyGate`: the facts and the strategies
  held back with their unmet conditions. The tool fingerprint includes
  `prerequisites.fingerprint()`.

Audit of the 12 active strategies (Owl Stairs memory `v001`). These are necessary
parts of each strategy's own trigger:

| Strategy | Hard prerequisites |
| --- | --- |
| `prepare_rocket_vs_immediate` | `rocketCreatingActions ≥ 1`, `movesLeft ≥ 2` |
| `finish_distinct_obstacles` | none (broad rule) |
| `combine_two_specials` | `specials ≥ 1` |
| `create_disco_ball_before_weak_clear` | `colorBallCreatingActions ≥ 1`, `movesLeft ≥ 2` |
| `low_signal_tiebreak` | `obstacleContactActions ≤ 0` (its trigger: every action shows 0 contacts and 0 rocket reach) |
| `order_equal_goal_credit_matches` | `plainContactActions ≥ 2` (plain-match goal credit needs a contact) |
| `order_compatible_special_creations` | `specialCreatingActions ≥ 2`, `movesLeft ≥ 2` |
| `break_credit_tie_with_ready_disco_setup` | `movesLeft ≥ 2` (the line itself is checked by its verifier) |
| `stage_special_for_gravity_combo` | `specials ≥ 1`, `specialCreatingActions ≥ 1`, `movesLeft ≥ 2` |
| `clear_blocker_in_existing_disco_line` | `movesLeft ≥ 2` (no engine fact for a one-gap line yet) |
| `sequence_ready_combos_by_interference` | `adjacentSpecialPairs ≥ 2`, `movesLeft ≥ 2` |
| `sequence_multiple_discos_to_preserve` | `discoBalls ≥ 2`, `movesLeft ≥ 2` |

Offer counts before and after the gate, replayed from logged games (no model call):

```sh
python3 scripts/llm_v2_prerequisite_audit.py output/evaluations/<run>/trained/* --output <file>.json
```

### Missing-measurement requests

The player (and each blind arm) may add
`"missingMeasurement": {"need", "why", "actionId", "strategy"}` to a decision. It
is optional data: a malformed one is ignored and never invalidates the move. The
code links it to the board fingerprint and the exact action, and it is stored in
the decision, the game log or the arm record. Nothing happens in the game. How
training uses it is described under the **author** stage.

### Bounded on-demand retrieval

The model may answer `{"request": {"actions": [ids], "cases": [ids]}}`. The
policy serves at most `retrieval_items` items per round for at most
`retrieval_rounds` rounds (`parameters.json`: 4 and 1). Only legal action ids
and case ids **offered** in this prompt are served; anything else is listed under
`unavailable`. With no budget left a request is an unusable answer (see below). Each
round is one model call; the decision records `modelCalls`, `actionDetailsFetched`,
`caseRefsFetched`, the retrieval trace and per-call timing. The model may choose
any legal id. Nothing on this path samples transitions or runs rollouts (a test
patches the rollout sensor to fail).

### Unusable answers get one bounded correction (policy v2.6)

Output without valid JSON, an illegal `actionId`, a missing rationale or a malformed
request uses a remaining round of the **same** budget. The next prompt shows
`RETRIEVED.invalidAnswer`: the error, the given id and the exact `legalActionIds`.
A blind arm keeps its own prompt and memory for this call. With no round left a
`ValueError` ends the decision: no move is played and none is chosen for the model.

Each refused answer is kept as `invalidAnswers` (round, error, raw text) next to all
raw answers, also when no correction was left:

| Where | Move decided | Decision failed |
| --- | --- | --- |
| Game log | step record | `summary.json` → `stopped` |
| Arm record | `answered` record | `invalid-output` or `model-error` record |

A failed browser request still returns only the error message.

### Tactical evidence (since policy v2.10 / tools-v2.9)

`TACTICS` has at most 8 moves and a fixed legend, in actionId order. The moves are taken
in turn from four kinds, each in scan order, so no kind hides another: combining two
specials, creating a special, opening an XX.XX light-ball shape (or breaking a ready one),
and using a special. No score or goal credit affects the coverage. `omitted` names the
other moves of these kinds and the moves that cannot be measured, with a note that this
says nothing about their value.

An entry repeats the guaranteed credit (`goalNow` / `goalNowAtLeast`) and adds what applies:
`creates`, `keeps`, `combines`, `fires`, `chained`, `atRisk`, `opens`, `breaks`, `random`
and `blastOnly`. Before tools-v2.14 the spent specials were one `uses` list (see
"Combination, activation and chain" below).
The terms keep four certainties apart:

* guaranteed: the goal keys, the same numbers that claims are checked against;
* known: specials and `ready` shapes, from visible tiles;
* refill or a later tile: `refill` and `needsTile` shapes, never promised. A shape
  that cannot pay off within the moves left is not shown;
* expected: `random`, the complete distribution over a propeller's targets. A goal
  claim cannot be proven from it.

`blastOnly` covers putting off a goal such as stone: in how many outcomes it stays open
and what could visibly hit it next. The full evidence of any action is in its details
(`tactics`). Both blind review arms get the same block. See
[`tactical_evidence`](AGENT_API.md#what-a-move-opens-keeps-breaks-and-risks-tactical_evidence).

The cheap form costs one engine step per legal action; only the selected moves are run per
target. It runs when a prompt is built, so a snapshot does not pay for it. The added time
has not been measured.

### Combination, activation and chain (since policy v2.20 / tools-v2.14)

The engine combines specials only when a swap has a special at BOTH ends. A tap, or a swap
of a special with a tile, fires that one special alone where it lands; any special its blast
reaches fires afterwards on its own (a chain). Up to v2.19, TACTICS listed every spent
special under one `uses` list, and RULES said only "swapping two specials combines them".
In a V2.19 Chalice Terrace decision (`chalice-terrace-100-cellhit-llm-pilot/v2.19/005.json`),
the rocket-v at [3,5] and the propeller at [4,6] both appeared under `uses` for the swap
[3,6]-[4,6]. That swap moves the propeller onto a tile beside the rocket, where its blast
chains the rocket. The model wrote "combines the rocket and propeller" and nothing checked
it. A log audit found 10 such accepted explanations on four levels. Engine-derived facts
(`special_use`, see [AGENT_API.md](AGENT_API.md#combination-activation-or-chain-special_use))
now separate the cases:

| Where | Field |
| --- | --- |
| `ACTIONS` | `combines: [a, b]` (the only combination) or `fires: "type@r,c"` (`fires at r,c` when the swap moves it) |
| `TACTICS` | `combines`, `fires` and `chained` instead of `uses` |
| details | `specialUse`: `kind`, `specials`, `firesAt`, `chained` |
| `RULES`; `SPECIALS` legend (only when an action fires or combines) | a chain is not a combination; the engine checks the text |

`claims.verify` gets the chosen action's fact and the facts of the actions that
`strategyChecks` name. A confident present-tense statement that a move combines specials
("combines the rocket and propeller", "fires the bomb+propeller combo") about a move that
is not a `combination` is a `special-use-misstated` issue. It is checked in the rationale,
the expectation and each `strategyChecks` evidence (against that check's actionId).
Hedged, negated or future wording, comparisons and statements naming another action are
not checked. The issue uses the same correction round as goal claims (`claimCheck.specials`
states the engine fact). With no round left, the legal move stays. The rationale becomes
engine text that states how the move spends specials. A wrong `strategyChecks` evidence is
replaced by the engine fact, while a valid rationale is kept. `discardedExplanation.reason`
is `special-use-misstated`, or `goal-claims-and-special-use-not-proven` when both kinds of
issue occur. A true combination is unaffected. Limits: English wording only, and a
statement after "which" or a comparison word is not attributed to the move.

### Goal claims are verified before a move is committed (since policy v2.3)

`Match3Features.goal_effect` (see [AGENT_API.md](AGENT_API.md)) measures the goal
credit of a move with the engine. Every `ACTIONS` entry shows it compactly: `goalNow`
(exact first wave, `{}` for none), `goalNowAtLeast` (random target) and
`goalCascadeAtLeast` (guaranteed total after the known fall). The details of any legal
action include the full `goalEffect`.

`contacts` and `finishes` stay estimates: they do not see a vase or magic orb hit by
a match. The task text says that goal evidence overrides them. The credit is
measured when the prompt is built, so a snapshot does not pay for it.

A decision that says it makes goal progress must state it as data:

```json
"goalClaims": [{"goal": "ivy", "scope": "firstWave", "relation": "exactly", "count": 2}]
```

`scope` is `firstWave`, `knownCascade` (cumulative) or `later`; `relation` is
`exactly`, `atLeast` or `possible`. `claims.verify` compares each claim with the
**selected** action: `verified`, `declared-uncertain` (a `possible` claim: recorded,
not proven), `contradicted`, `unprovable`, `not-an-active-goal` or `malformed`.

A confident statement such as "clears 2 ivy" in the rationale or expectation needs
a **verified** entry for that goal with that number. Issues are `missing-claim` (no
entry), `scope-mismatch` (the entry is only `later` or `possible`, but the text
states it as fact) and `text-differs` (another number).

`goalSummary` holds the numbers to display, for example "First wave: 2 ivy. After
visible tiles fall: at least 3 ivy." It is built from the engine measurement only,
never from the model's text. The rationale next to it explains the preference.

A minimum never proves an exact number, not even zero: if the engine measures "at
least 0 ivy", `exactly 0` is `unprovable` and `atLeast 0` is `verified`.

A failed check uses a remaining round of the **same** budget: the model gets the
issues and that action's full evidence, and answers again.

#### A legal move does not depend on its explanation (since policy v2.7)

Wrong claims make the explanation unusable, not the move. With no round left, the
selected legal action is played (or recorded as the arm's answer). Only its
explanation changes:

| Field | Content when claims stay unproven |
| --- | --- |
| `rationale` | Text built from the engine measurement: `exactly`, `at least` (a minimum) or `unknown` per scope |
| `expectation` | `null` |
| `goalClaims` | Only the claims that are valid on their own |
| `explanationSource` | `engine-evidence` (otherwise `model`) |
| `discardedExplanation` | The model's own rationale, expectation and claims, with the issues |
| `claimVerification.status` | `rejected`, with every claim result, issue and earlier attempt |

The raw answers stay in the log. The same loop serves gameplay, the browser, both
blind arms and the comparison harness. Reviewers see `discardedExplanation` as refused
text. It is not copied into a stored case, because cases can be shown to the agent
later. Blind arms are checked for leaks of the model's original text.

An illegal id or an unusable answer in the last round still ends the decision, also
when an earlier answer named a legal move. Logs and arm records written before v2.7
are unchanged and have no `explanationSource`.

Both blind arms use the same rule and see the compact goal evidence for every
action, so the arms still differ only in `STRATEGY_MEMORY`.

Limits: the plain-text check only recognises active goal names with direct
progress verbs in English. Vague wording, general obstacle claims and strategic
reasons are not verified. A model that spends its only round on retrieval has none
left for a correction.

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
requires `GENERATED_SOURCE` to pass the stricter `authored_gate` and to be
structurally identical to the executed `detect`, helper functions and constants, runs the fixtures and structural invariants (purity, shape, bounds,
not-pre-existing, adjacent follow-up, distinct reach = identity count ≤ cell
reach) on real contexts from four levels, and writes
`proposals/<name>_validation.json` pinned to the source fingerprint. `--promote`
refuses without a passing record for the exact current fingerprint, freezes
`GENERATED_SOURCE` into `approved/`, and records validation summary and reviewer
in the manifest; the loader re-verifies fingerprint and gate before import.

Since policy v2.8 / tools-v2.7, validation also runs the detector on the contexts
it gets **during play** (`runtimeSamples`). These are filtered: most actions have
none. `--promote` refuses an older record without them, and a detector that never
fired there unless `--allow-inactive` is given. Every approved detector now reaches
the model. `fall_enabled_rocket` keeps its `rocketPlan` fields; any other one adds
`detectorFindings` (a count per action), a `DETECTORS` glossary and, for requested
actions, `approvedDetectors` (at most 3 opportunities of 400 characters). With the
shipped manifest the prompt is unchanged. If an approved plugin cannot be loaded,
only its own LLM agent is disabled, with an error when it is selected.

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
   `prepareVsImmediate`, `finishNowComparison`, scores and the internal candidate
   order are stripped). Only `STRATEGY_MEMORY` differs: `no-memory` gets none; `memory`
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

   **Exploration guidance (synthesis only).** Every second-stage review
   prompt (paired, `--single-blind` and learning runs) and the discovery
   synthesis add `paired.EXPLORATION_GUIDANCE`. The human reasons in
   `data/reasons.json` and the labelled episodes are mostly about disco and
   combo setup, special placement and obstacle access, not only rockets. The
   guidance therefore asks the reviewer to compare the reviewed move with the
   strongest alternatives using concrete packet evidence. It also lists search
   directions, which are neither conclusions nor a complete taxonomy:
   - preserving opportunities;
   - disco preparation through visible gravity versus refill risk;
   - forming or preserving combos by clearing or repositioning blockers;
   - special timing and placement;
   - obstacle access and multi-layer tradeoffs;
   - productive board opening;
   - goal urgency.

   A rule or tool proposal must name an actual overlooked legal alternative,
   a trigger and a near-negative; otherwise the reviewer should keep or link,
   and no change is a valid answer. Training reviews may record this as an
   optional `proposal.grounding` object (`overlookedAction`, `evidence`,
   `trigger`, `nearNegative`). It is kept only when well-formed, and older
   replies without it stay valid. Discovery reuses its existing
   `rule.alternative` / `rule.when` / `rule.boundary` fields. The blind arm
   prompts (`NEUTRAL_TASK`) never contain this guidance.

   **Strategy Generator (same call).** The second-stage review and the discovery
   synthesis also answer as the Strategy Generator
   (`llm_v2_strategy_generator.py`). It is a separate structured part of the one
   existing reply, so there is no extra call, stage or budget pool, and it never
   runs during play. From the human reason or the self-play decision it infers one
   named rule and returns `strategyGenerator`: `name`, the five rule fields,
   `observedFacts`, `hypothesis`, `otherExplanations` and an optional
   `missingMeasurement`.
   - The part is optional. Older replies, archives and runs stay valid; an
     incomplete part is kept with its `problem` and its rule is not used.
   - A complete rule is stored only with a `propose-strategy`, or with a `refine`
     that has a `revisedSummary`. It then follows the normal novelty,
     validation and activation steps. A changed rule counts as behavioral.
   - `verifier` names the engine check of its mechanics, or is null.
   - `rule-duplicate` compares the rule with existing rules (or summaries) using
     the thresholds for new strategies, so new wording does not hide a restatement.
   - `provenance` (`origin` human or self-play, `reason` stated or inferred, source
     episode/log and step) is set by code from the reviewed case, and stored on a
     new strategy or in the change-log entry of a refine.
   - An archived discovery without this part is ingested as before; no rule is
     invented for it.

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
expectation, goal claims and their verification, rocket plan, action, the observed outcome tagged with that action,
and timing split into evidence collection, model calls and other processing.
`config.json` stores level, seed and move limit so the log can be replayed for
review.

### Mechanics-only baseline

`--mechanics-only` (`scripts/llm_mechanics_only.py`, policy `llm-mechanics-only-v1`)
lets the same model play without the V2 agent. The prompt holds the engine's rules,
the rules of the items in the level, the board, the goals, the moves left and the
legal actions in board order. There are no strategies, cases, rankings or
measurements. The model, engine, seed handling, log format and calls per decision
are the same. The extra call is only used to correct an unusable answer. The reason
is logged as written and is not checked. Logs go to
`output/llm-mechanics-only-games/`; `--memory` is refused.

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

### Human opportunity trade-offs (since policy v2.21)

A human who prefers a disco, a rocket, a combo or the removal of a multi-cell
blocker over a larger certain credit states a **trade-off**: the opportunity,
the actual competing action with its measured gain, their judgement and,
optionally, what would change the choice. Learning had been dropping these.
Each refine replaced the rule, sequence and prerequisites with the latest
case's. The generator also turned the human's reason into "safe-credit"
boundaries that the human's own case crosses. Examples were "best alternative
about 1 unit" for a disco the player chose over at least 7 chalice plus a
propeller, and "finish first if a finish clears about half the reach".

- **Stored evidence.** A strategy may hold `tradeoffs`. Each one has
  `opportunity`, `competing` and `judgement`, an optional `override`, the
  `caseId` and the provenance. There are at most 12; older ones stay in
  `previousVersions`. Like case refs, they survive a new summary, and a second
  trade-off from the same case is skipped. The Player sees the newest two as
  `humanTradeoffs`, without case ids. A blind decision never sees the trade-off
  of a case excluded from it.
- **Training.** The Strategy Generator returns a `tradeoff` for a human reason
  that weighs its move against another one (`TRADEOFF_TASK`). It is told never
  to state the alternative as smaller than the one the human rejected, and
  never to add a boundary that the human's case crosses. `stage_edit` stores
  the trade-off only for human cases, on link, refine and new strategies. A
  refine's prerequisites keep only the conditions that both the earlier rule
  and the new case need (`prerequisites.refined`). For example, one
  bomb+propeller case can no longer narrow "any special" to "a bomb, a
  propeller and an adjacent pair".
- **Player.** `COMPARE_TASK` weighs every opportunity the facts show (a
  special, disco or combo made, a blocker removed) on the same horizon.
  Smaller certain credit wins only for a named stronger move or urgency. The
  `STRATEGY_CHECKS` legend says to read a rule as covering its human
  trade-offs, never as smaller. To choose smaller credit over the opportunity
  of a check that holds, the rationale must name the reason. No move is ranked
  automatically, and uncertain payoffs stay uncertain.
- **Repairing an existing memory.** `scripts/llm_v2_repair_memory.py <spec>`
  applies a reviewed spec (`scripts/llm_v2_repairs/*.json`) to a parent memory
  and makes no model call. It creates
  `output/llm-v2-learning/<ts>-<name>/`, which holds `memory/v000` (a byte
  copy of the parent), `memory/v001` (repaired, with `meta.json` diff and
  provenance) and a `run.json` that `--memory` accepts. Every edit is an
  ordinary revision checked against the version it was reviewed for. A
  trade-off must come from a human case that the strategy already references.
  The parent is never written. `20261221-opportunity-tradeoffs.json` repairs
  the latest Chalice Terrace memory
  (`20261221T031156858030Z-registered/memory/v001`) as follows:
  - the general disco rule is restored, with prerequisites
    `colorBallCreatingActions ≥ 1, movesLeft ≥ 2`;
  - the "about half" bound of `prepare_rocket_vs_immediate` is removed;
  - the `combine_two_specials` prerequisite returns to "any special";
  - the case-size gates are removed from `bank_special_for_blast_only_goal`,
    `refunding_combo_on_blast_only_goals` and `chip_near_finished_gatekeeper`;
  - each repair records its human trade-offs from the stored cases.

## Learning orchestration (`scripts/llm_v2_learn.py`)

```sh
python3 scripts/llm_v2_learn.py --game-log output/llm-v2-games/<run> \
  [--human-action 7='{"type":"swap","from":[3,4],"to":[3,5]}' --human-note 7="rocket now"]
python3 scripts/llm_v2_learn.py --play --level royal-kingdom-48 --seed s --play-decisions 20
python3 scripts/llm_v2_learn.py --play --parent-memory output/llm-v2-learning/<previous run>
python3 scripts/llm_v2_learn.py --resume output/llm-v2-learning/<run> [--max-review-calls N]
python3 scripts/llm_v2_learn.py --game-log <dir> --fake      # offline pipeline check
python3 scripts/llm_v2_learn.py --game-log <dir> --held-out-log <other v2 log> --explore-seed s1
python3 scripts/llm_v2_learn.py --game-log <dir> --all-moves [--held-out-log <other v2 log>]   # every logged step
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
   (`prior_exposure`: run → its `parentMemory` run → …, the whole chain, cycles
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

   **`--all-moves`** (with `--game-log` or `--play`) replaces the bounded choice:
   every logged step is a training case, with or without a signal, and
   `--max-cases` is ignored. `--play` still stops at `--play-decisions`.
   - *Skipped steps* get one code each: `reviewed-in-chain`, `stored-case` (the
     board is already a case of the parent memory) or `budget`. The codes, reasons
     and counts are in `selection.json` (`exploration.skipped`,
     `exploration.selectionCounts`).
   - *Budgets*: the arm and review pools start at the safe maximum (steps in the
     log, or `--play-decisions`) and are set to the selected steps once those are
     known. An explicit `--max-arm-calls`, `--max-review-calls` or series cap is
     kept and limits the steps instead, at the highest possible cost per step.
   - *Continue*: run the same `--game-log` with `--parent-memory <that run>` to
     review the `budget` steps. A selected step whose review ended `unresolved`
     counts as reviewed; a failed or interrupted run continues with `--resume`.
   - *Held-out states* come only from `--held-out-log`, never from the same game.
     Boards of the source game are excluded from it. Registration does not need
     it; only `--compare-registered` does. A whole game covers many decision
     types, so raise `--held-out` (about 2 per type) for that report.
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
   newClaim, evidence}`. Tool proposals add `toolSpec`
   (`inputs`, `output`, `whyToolsLack`; see "toolSpec inputs" below). The exact prompt, raw answer, model
   settings and timing are saved to `reviews/step-NNN.json`, together with
   `reviewMode` and `paired` (state, both arm summaries with choice, reason,
   memory offered/cited, isolation and record path, and the reviewer's
   `arms`/`missedOpportunities`). `/learning.html` shows both arm choices and
   reasons side by side with the revealed move and reviewer assessment; earlier
   runs show their logged blind decision.

   **Counterfactual choices** (opt-in: `--counterfactual`,
   `scripts/llm_v2_counterfactual.py`). On a few of the selected training boards the
   decision model is asked again what it would play if its logged move did not exist
   (alternative 1), and then if that choice did not exist either (alternative 2).

   ```sh
   python3 scripts/llm_v2_learn.py --play --counterfactual
   python3 scripts/llm_v2_learn.py --game-log <v2 log> --counterfactual \
     --counterfactual-boards 2 --counterfactual-alternatives 2 --max-counterfactual-calls 8
   ```

   - *Boards.* Up to `--counterfactual-boards` (default 2, at most 6) training boards:
     the strongest one per decision type first. Held-out boards are never used.
   - *Decisions.* Each one is a fresh decision of the arm model with the neutral prompt
     and the parent memory, on the same restored board. Blocked actions leave `ACTIONS`,
     `TACTICS` and strategy `verification`, and are named under `UNAVAILABLE` without a
     reason. All other action ids keep their numbers. A blocked id in the answer is
     refused like an illegal one, and its details are not served. Earlier reasons, arm
     answers and outcomes are never in the prompt; a prompt that contains such a reason
     is not sent (`blinding-failed`).
   - *Review.* After both arms and the chain are saved, the same single synthesis call
     gets `counterfactual`: the compared moves with their reasons and `engineFacts` (goal
     credit with its certainty, tactics, specials and goals after the known fall). No
     alternative is played or rolled out. The reviewer is asked for different mechanisms
     and opportunity costs, as hypotheses, and may propose nothing. It still proposes at
     most one edit per case. Its optional `comparisons` are kept in the review record.
   - *Later stages.* The candidate links to the lineage. Comparisons and missing
     measurements go to the Tool Author as hints, and the first alternative is used as
     the alternative context of that step.
   - *Budget.* An own pool, `counterfactual` (default boards × alternatives × calls per
     decision), also counted in a series cap. Under a cap, calls that the remaining
     reviews need are left free. Without budget or after an invalid answer the chain ends
     early and the normal review still runs.
   - *Files and resume.* `counterfactual/step-NNN/alternative-<n>.json` holds each full
     decision with its blocked ids, `lineage.json` the chain. A transport failure marks
     the step `error`; `--resume` repeats only that call. The setting is fixed when the
     run is created, so runs without it behave as before.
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
5. **author** — the **Tool Author** (`scripts/llm_v2_tool_author.py`): conditional
   per reviewer request, plus one unconditional episode call (below).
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
   moves left, obstacle layers (both are available for the board after the
   fall, as `postFall`), multi-move lookahead and rollouts. When the
   inputs map to no context field at all (`removedCells`, `tileMovements`,
   `knownBoard`, `specials`, `opportunities`, `knownCascadeWaves`, `postFall`), the spec
   becomes `skipped-missing-input`. The spec's fingerprint (summary +
   toolSpec, name excluded) must not have been authored already in this run
   or its parent chain (`skipped-duplicate-spec`). The reviewed move's
   structural context or its `postFall` facts must be supported (`skipped-unsupported-context`). The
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
   `authored_gate` (`gate-rejected` or `authored`). A failed call is
   recorded as `author-error` and does not fail the run. The directory keeps
   `prompt.txt` (its hash and size are also in the record), `contexts.json`,
   `raw-response.txt`, `generated_source.txt`, `fixtures.json` and the record.
   The record holds the model config, timing, cost, parsed fields, gate
   reasons, source and spec fingerprints, the outcome and a handoff command.
   **This stage executes nothing, and a run never stages or promotes anything
   globally.** The last stage may activate the draft for this run's memory only
   (see *Automatic activation* below). The
   candidate and `proposals/<name>.json` link to the record. The global handoff is
   explicit and reviewed: `python3 scripts/llm_v2_training.py
   --stage-authored <record> --yes` re-gates the source, checks it against
   the recorded fingerprint and writes `llm_v2/proposals/<name>_proposal.py`
   with the authored `FIXTURES` and `PROVENANCE`. Without `--yes` it is a dry
   run, and it never overwrites. The normal `--validate` and `--promote`
   follow.

   **What the author can read.** Both author prompts contain `ENGINE_SOURCE`:
   the excerpts that `scripts/llm_v2_engine_source.py` lists by id (match,
   creation, blast, damage, move and fall rules, plus a few helpers), at most
   12,000 characters each and 32,000 together. The model has no tools and no way
   to request a file; only a change to that reviewed list adds an excerpt.
   Every context also has `postFall` (`Match3Features.post_fall_facts`, see
   `docs/AGENT_API.md`): goals, moves left, obstacle layers and specials after the
   known fall, and what a created rocket/TNT hits next turn from its landing cell
   or after one legal swap.

   **What the author can write.** One `detect(context)` plus pure helper
   functions over plain data. `authored_gate` allows only listed syntax, builtins
   and methods, functions and immutable constants at the top level, and 12,000
   characters. It is a static check, not a sandbox, and it does not bound run time.
   Helper names are recorded (`helpers`) and copied to `PROVENANCE`. Helpers of
   approved detectors are shown to later authors as text (`REUSABLE_HELPERS`);
   generated code never imports anything. A detector whose source names `postFall` also
   runs during play for moves that open no focused setup, once it is promoted or activated.

   **Automatic activation** (`scripts/llm_v2_activation.py`, `llm_v2/activated.py`).
   The last action of a learning run validates its authored drafts and activates the
   sound ones for games and runs that use this run's memory. Ingest runs and the
   registration step of discovery do the same. No model is called, and the run's own
   decisions never see a new tool. A draft must pass all of these checks:

   | Check | Requirement |
   |---|---|
   | record | `authored` by a real model; source and real contexts unchanged since they were saved |
   | gate | `authored_gate`, no bare `except`, no `finally` |
   | name | not a catalog tool, verifier, fixed detector, staged proposal or other active tool; the same source is never active under two names |
   | fixtures | a positive one on a real context of the author's evidence, and a near-negative one |
   | worker | in a separate process with a timeout (300 s) and at most 100,000 executed lines per call: all fixtures pass, no violation (shape, changed input, cells outside the board, different results of two calls, score or rank fields), and at least one finding on a play-time context |

   The worker uses the fixed validation levels and the boards the draft was written
   from. It runs under two hash seeds, and the findings must be equal. A refusal is
   recorded with its stage and reason and does not fail the run.

   `<run>/active-tools/` holds `inherited.json` (the parent's set), `activated.json`
   (that set plus the new tools), `sources/` and `audit.json` (record hashes, code
   identity, full validation results). Every file is written once. A retry finishes
   the recorded decision without a second validation. The approved manifest,
   `approved/` and `proposals/` are not written. At most 12 tools are active per memory.

   An active tool only adds facts: a count per action (`detectorFindings`) and
   bounded opportunities on request (`approvedDetectors`). It has no weight, so
   scores, the ranking and the fallback move do not change. A game loads the set once,
   before its first move, and records it as `activeTools`. Its `toolFingerprint` is
   then `<surface>+tools:<hash>`. Without active tools, prompts and fingerprints are
   the same as before. A call that fails during play reports nothing and is recorded
   in the step (`activeTools.errors`).

   `--no-tool-activation` keeps drafts as files; `--tool-activation-timeout` sets the
   limit per process. Runs created before this setting activate nothing on resume.
   Saved drafts of earlier runs are processed without a model call:

   ```sh
   python3 scripts/llm_v2_activation.py --last-runs 10         # check only, writes nothing
   python3 scripts/llm_v2_activation.py --last-runs 10 --yes   # activate in a NEW run on top of the newest one
   python3 scripts/llm_v2_activation.py --record <record.json> --parent-memory <run> --yes
   python3 scripts/play_llm_v2.py --memory <new run>
   ```

   The new run (`<stamp>-tools`) has an unchanged copy of the parent memory. The same
   request returns the same run. Limits: the checks cover form, behaviour and
   reproducibility, not whether a reported number is right. The gate is not a sandbox,
   and during play one very large built-in operation is not bounded. The browser agent
   and `llm_v2_compare.py` use the baseline memory and see no activated tools.

   **Replaying one author run.** The result goes to a new directory below
   `output/llm-v2-training/author-replays/`; the saved run is only read.

   ```sh
   RECORD=output/llm-v2-learning/<run>/tool-authoring/episode-<id>/record.json
   python3 scripts/llm_v2_author_replay.py --record $RECORD                # offline: saved reply, new prompt and gate
   python3 scripts/llm_v2_author_replay.py --record $RECORD --prompt-only  # only write the new prompt
   python3 scripts/llm_v2_author_replay.py --record $RECORD --call         # ONE paid call
   ```

   **Episode Tool Author (unconditional, once per completed episode).** After
   the reviewer-requested records, the same stage makes ONE independent call
   for the run's episode, even when no reviewer proposed a detector or every
   review case failed (unresolved). Its record is
   `tool-authoring/episode-<hash>/record.json` (`kind: episode`; the hash is
   the episode fingerprint over the log's step-file hashes). The packet holds
   bounded factual evidence from at most 6 representative steps
   (`pick_episode_steps`: the strongest step of each decision type first,
   then human-note, training and strong-signal steps). Each step gives its
   move reference (step, logged action and action id), decision type and
   features, board summary, compact shortlist, observed result, recorded
   signals, any human note, and the real structural contexts of the logged
   move and the first shortlisted alternative (`s<step>-logged`, `s<step>-alt`;
   one replay of the log). The packet also holds the current tool catalog,
   existing and this-run authored tools, the context schema (contract,
   supported inputs, documented not-provided inputs) and optional reviewer
   hints (validated reviews' kind, status, summary, toolSpec and author
   outcome; empty when the reviews failed). The author decides independently
   and answers in one of three forms. `{"decision": "no-tool", "reason",
   "consideredGaps"}` records `no-tool`.
   `{"decision": "unsupported", "reason", "missingInputs"}` records
   `declined-unsupported`. `{"decision": "tool", ...}` gives a name that is not
   an existing tool, `missingMeasurement`, `inputs` from the supported context
   keys, `evidenceRefs` (each a step in the packet and a context of that step),
   source and fixtures with at least one positive `contextRef` from this
   episode. A tool answer goes through the same AST gate (`gate-rejected` or
   `authored`), fingerprints and `--stage-authored` handoff (provenance adds
   `kind`, `episodeFingerprint` and `evidenceRefs`). Anything malformed or
   ungrounded is `invalid-response`. The call uses the `author` pool and the
   series cap. While it is pending, reviewer-requested calls must leave one
   call free for it (their `skipped-budget` reason says so). Skips are
   recorded with a reason and no call: `skipped-disabled`
   (`--no-tool-author`), `skipped-no-model`, `skipped-budget`,
   `skipped-no-evidence` and `skipped-duplicate-episode` (the same episode
   was already sent in this run's parent chain). Resume reuses a finished
   episode record and retries only `calling`, `author-error`,
   `skipped-budget` and `skipped-no-model`. Runs created before the episode
   author (no `toolAuthor.episode` setting) record `not-configured` and never
   make the call.

   **Missing-measurement requests.** The stage collects the requests saved by the
   player (game log), both blind arms and the Strategy Generator (reviews) into
   `measurement-requests.json`. Equal needs are grouped into at most 6 hints of
   kind `missing-measurement` for the ONE episode call above. Steps with a request
   are picked first, and the requested action replaces the shortlisted alternative
   as the `s<step>-alt` context. The reply goes through the same parser, AST gate,
   budget, automatic activation and manual global handoff. Needs that the
   detector context cannot serve also go to `missing-sensors.json`. If the episode
   call is skipped (disabled, budget, duplicate episode), the requests are only
   recorded. Discovery does the same with its arm and synthesis records. Ingest
   runs and the manual `--review` command make no author call, so there a request
   stays in the saved record.

   **toolSpec inputs** (`scripts/llm_v2_tool_spec.py`, shared by training,
   learning, discovery and the author). Prompts ask for a JSON list of exact
   context field names. Text is still accepted. Both forms become `inputs` text,
   and a list also keeps its names in `inputFields`. An empty, non-string or
   over-long list (more than 16 items) stays invalid and records
   `inputsProblem`. An unknown code-style name, or a one-word list item that is
   not an exact field, is an `unknown-input`: the spec is recorded but is not
   sent to the author as if the field existed.

   **Missing sensors.** The stage writes `missing-sensors.json`: one record per
   input that a requested tool, an author reply or an unsupported evidence
   context needed. Each has a canonical id, why it is missing, who needed it,
   evidence references and a next step. `status` is `missing`, or
   `available-offline` when only training can provide it. The list is also on
   `/learning.html`. Nothing is implemented from it automatically.

   **Turtle and grouped-column boards (Kingdom 64).** Author evidence uses
   `Match3Features.known_gravity_context`, which replays the engine step with
   refills that can never match. Propeller moves stay unsupported
   (`propeller-random-target`): `Match3.target()` draws the remote cell with the
   game RNG, so the settled board is not known from the visible state. Light-ball
   effects (`light-ball-effect`) and closed curtains also stay unsupported.
   The player uses `focused_setup_contexts`, a filtered `structural_setup_context`
   that is unsupported on those boards. A tool that does not read `postFall` and whose
   fixtures come from the projection therefore carries a `runtimeDependency` note: it will not
   fire on those boards until the new sensor is wired into play, which is a
   separate reviewed change with a `POLICY_ID` increment.
6. **validate** — each edit is first classified against the parent:
   **case-only** (only case refs change) or **registration** (a new strategy, or
   a refinement that changes the text, rule, verifier or conditions of an
   existing one). Runs created before refinements were registered class those as
   **behavioral** instead. The classes are applied in that order, each on top of
   the previous one (`llm_v2_training.stage_edit`). A registration must also
   record its origin (human or self-play, with a case) and must not duplicate a
   strategy or an earlier version of it; the prompt-size check is information
   only for it.

   *Conflicting refinements:* a revised text replaces the whole text that the
   review read. It is applied only if that text is still current (hash check).
   Within a run the order is fixed: newly imported human rules, pending human
   rules, other pending edits, then this run's own in step order. The first one
   that passes is registered. A later one for the same text becomes `superseded`,
   with the reason, and needs a new review; texts are never merged. A
   refinement that only widens the conditions has no such conflict.

   Each edit must pass: schema round-trip, resolved case refs,
   append-only cases, version + 1 with the full previous version retained (or a
   new version-1 strategy), other strategies unchanged, case provenance linked
   to its source step and revealed action, no held-out state stored as a case,
   summary 1..600 chars, and held-out initial prompts within
   `--max-prompt-growth` (×1.25) of the parent. Held-out coverage (where the
   strategy is offered) is reported as information only. Passing case-only
   edits form the next version, registrations the one after it and behavioral
   edits the last one (`v001`..`v003`; empty layers are skipped). Each version's
   parent is the one before it, so a comparison isolates one layer.
   The comparison (`behavioral_check`) is optional for registrations
   (`--compare-registered`) and decides only for old runs: the **focused**
   held-out states, those whose decision type matches a compared edit's
   training case, are re-decided (blind, Haiku low) under both versions. Each
   pair of decisions is rolled out with `--paired-rollouts` (default 4) common
   refill samples, which gives paired goal deltas. The verdict is
   `regressed` (more confusions or failures, fewer human agreements, or mean
   paired delta ≤ −`--min-paired-effect` with more losses than wins),
   `improved` (mean ≥ `--min-paired-effect`, default 0.5, with more wins than
   losses, or more human agreements, and no regression) or `inconclusive`
   (fake model, no decision changed, small or mixed effect). With fewer
   focused states than `--min-focused-held-out`, the result is
   `insufficient-coverage` and no calls are spent. The result for
   registrations is saved as `registrationComparison` and never changes what is registered.
7. **activate** — case-only versions are adopted. New and refined strategies are
   **registered** and active at once (outcome `registered`; `refinedStrategies`
   names the refined ones), with no claim of improved play. Held-out coverage is
   not needed. A refined text loses its old `verifier` unless the review names
   one, so it shows `unverified`. The previous version stays in
   `previousVersions`, and the change-log entry holds the origin.
   Older runs keep their gate when resumed: there a behavioral version is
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
**active** memory. Pending edits are not played with, but later rounds compare
them again when new matching states exist. Each round's run keeps its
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
per decision], `--max-author-calls` [default 2: one episode call plus one
reviewer-requested call; 0 with `--no-tool-author`]). The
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
budgets. An unfinished run or series refuses to resume when the engine, agent,
tools, parameters or `llm_v2_*.py` scripts changed since it started; the error
names what changed. `--allow-code-change` (learning, ingestion and discovery)
continues anyway and records it in `identityOverrides`. Runs created before this
check resume with a note. Browse runs at **`/learning.html`** (stage progress, per-step reasons,
decision types and selection modes, exploration draws, prior exposure chain,
held-out coverage, reviews, candidate novelty checks and downgrades, Tool Author
records (the episode call's status in the panel header; the episode record's
evidence steps, reviewer-hint count, answer, evidence references and
considered gaps) with eligibility checks, missing inputs, gate result, fixtures, prompt,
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
A pending edit is compared again at most three times (see
[Pending edits are retried](#pending-edits-are-retried)). Exploration,
novelty, paired validation, series and the Tool Author are offline-tested with
fake models only (`tests/test_llm_v2_tool_author.py`); no live author call has
been made, so it is unknown how often a live episode call answers no-tool. The
episode evidence is a bounded sample of at most 6 steps, so a gap seen only on
other steps can be missed.

**Browser-only games versus training-triggered play.** Training-triggered play
means `llm_v2_learn.py` (`--play`, `--game-log`, `--rounds`) and
`llm_v2_training.py`. These developer scripts are the only place where the
paired arms, the Strategy Reviewer and the Tool Author (conditional and
episode calls) run. They run under explicit budgets. An ordinary browser
session is different. A human playing, the agent buttons and `/learning.html`
never start a learning run or a Tool Author call. The local server makes no
implicit model call. Its only model calls are the explicit per-move "Ask the
LLM" buttons (`/api/llm-decide`, `/api/llm-v2-decide`), one decision per click.
A human game recorded in the browser becomes training input only when a
developer later passes its log to a training script. Input support is decided by documented keyword patterns over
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
and never changes memory or detectors.

```sh
python3 scripts/llm_v2_discover.py --list-pool                       # eligible decisions and reason types; no calls
python3 scripts/llm_v2_discover.py --max-cases 4 --seed s1           # reproducibly diverse selection
python3 scripts/llm_v2_discover.py --case <episode>:<step> --case <episode>:<step> [--memory <run or memory/vNNN>]
python3 scripts/llm_v2_discover.py --all-cases --list-pool           # exact counts, rejections and call budgets; no run, no calls
python3 scripts/llm_v2_discover.py --all-cases --run-name all-human  # every unique replayable decision (paid calls)
python3 scripts/llm_v2_discover.py --fake --max-cases 2              # offline pipeline check
python3 scripts/llm_v2_discover.py --resume <run> [--max-decision-calls N] [--max-synthesis-calls N] [--max-author-calls N] [--retry-invalid]
```

**Candy 46 is excluded by default** (`llm_v2_states.DEFAULT_EXCLUDED_LEVELS`): it is
too easy to teach or measure much. Discovery counts its decisions but does not
select them; ingest does not train on them or use them as held-out states; and
`llm_v2_learn.py` refuses its logs and `--play --level`. `--include-level
candy-46-royal` overrides this in all three scripts. Recorded episodes, replay,
earlier runs (also on `--resume`) and an explicit
`llm_v2_training.py --review --episode … --step …` are unaffected.

By default a run also makes one Tool Author call (`--no-tool-author` turns it
off; `--author-model`, `--author-effort` and `--author-timeout` configure it).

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

   `--all-cases` (opt-in; not combinable with `--case` or `--max-cases`)
   removes the limit. Only the same board, action **and** reason counts as a
   duplicate, so different moves or reasons on one board are all reviewed. A
   board with a single legal action is rejected (nothing to compare).
   `selection.json` → `counts` is exact: eligible = selected + rejected +
   duplicates + notAttempted, with a count per reason, plus what never entered
   the pool (moves without a reason, agent moves, other schemas, unreadable
   files). The report repeats it. Call budgets are set from the selected count
   unless `--max-*-calls` is given. After 3 consecutive cases with a failed
   model call the run stops; `--resume` continues with the same selection.
   Failed calls count against the budget, so a resume after an outage may need
   a higher `--max-*-calls`. Cases of other runs are not reused.
2. **cases** — per case, two independent fresh calls to the **same decision
   model** (default Haiku 4.5, low effort) on the same board, legal actions,
   goals and factual tools, both blind to the human action, reason and
   outcome:
   - `no-memory`: no strategy summaries, case refs or strategy-derived hints;
   - `memory`: the active strategy memory (`--memory`, default baseline; a
     learning run is pinned to its active version at creation). Cases from the
     same episode are excluded (they would reveal this move's outcome), and so
     is any strategy learned from this very decision (a linked case or its
     provenance, `policy.derived_strategy_ids`).

   The V2 prompt explains how to use strategies and the internal tools hold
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
3. **author** — one independent Tool Author call per run, made once every case
   is finished, also when syntheses were invalid or asked for no tool. It uses
   the same prompt, reply validation, AST gate, artifacts
   (`tool-authoring/episode-<hash>/`) and `--stage-authored` handoff as the
   learning run's episode author (`run_episode_author`). The evidence is at most
   6 restored human boards of different reason types: the human move and reason,
   both saved blind answers, and the structural contexts of the human move and
   the differing arm moves. The outcome is not given. Each decision has a stable
   ref (`<first 12 hex digits of the episode>-s<step>`), because step numbers
   repeat across episodes; a reference that matches more than one decision is
   rejected. Valid syntheses are passed as optional hints (at most 8, those
   about the shown decisions first). The same set of
   decisions is not sent twice (`skipped-duplicate-episode`). Runs created
   before this stage report `not-configured` and never make the call.
4. **report** — always rendered, also after a failure: `report.md` (and
   `cases/<id>/comparison.md`) puts both arms side by side per case (action,
   match with the human, rationale, strategies offered/cited, cases fetched,
   captured reason), followed by facts, inferences, recommendation, rule,
   alternative, boundary and verdict. With more than 12 cases `report.md` has
   one table row per case, linked to its `comparison.md`, instead of every full
   section. `comparison.json` holds the totals.
   `candidates.json` uses the learning candidate fields plus a deterministic
   novelty check and `adopted: false`. Tool requests also get
   `proposals/<name>.json` in the learning-run format, with supported/missing
   detector-context inputs. `missing-sensors.json` and the last sections of
   `report.md` give the Tool Author outcome and the missing sensors.

**Registration after the run.** The stages above change no memory (the memory
hashes are re-checked in the report). When a normal run has finished, the same
command feeds its saved syntheses through the ingest path below and registers the
new and refined strategies in a new learning run, on top of the memory that discovery
read. It makes no model call. `registration.json` names the run, the active memory and
the result for each candidate. A failed registration is
recorded there and leaves the discovery run intact. `--research-only` (also with
`--resume`) skips registration, e.g. for historical comparisons. Fake runs are
never registered, and neither are runs created before this step existed: for
those the command prints the ingest command. Registration also validates the
saved Tool Author draft and, when it is sound, activates it for the registered
memory, even when no strategy was proposed (*Automatic activation* above;
`--no-tool-activation` and `--research-only` turn it off).
Authored code enters `llm_v2/proposals/` only through the explicit
`--stage-authored` handoff.
Budgets: `decision` (default 2 arms × (retrieval rounds + 1) × cases),
`synthesis` (one per case) and `author` (one per run). An arm starts only when its worst-case calls are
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
`tag` (e.g. `create-rocket`) is kept as a factual classification. One live run
exists (`discovery/20261212T110248264999Z-human-diverse-live`, six cases). Two
of its syntheses were rejected only because `toolSpec.inputs` was a list; that
form is now accepted. The run predates the author stage, which is covered by
offline tests only (`tests/test_llm_v2_discovery.py`).

## From human discovery to learned memory (`scripts/llm_v2_ingest.py`)

A normal discovery run calls this path by itself to register new and refined
strategies. Use the command for an older or `--research-only` run, or to report a
comparison. It turns
a **finished** discovery run into an ordinary learning run, so its proposals pass
the same checks as any other:

```sh
# Register the new and refined strategies. No model call.
python3 scripts/llm_v2_ingest.py --discovery <discovery run>
# Register edits that an older learning run left pending. No model call.
python3 scripts/llm_v2_ingest.py --retry-pending <older run>

# Or also report a comparison on held-out states. It never decides registration.
# 1. Map the archive and choose held-out states. No model call.
python3 scripts/llm_v2_ingest.py --discovery <discovery run> --case h02 --case h05 --compare-registered \
  --held-out-episode <episode>:<step> --held-out-episode <episode> --plan
# 2. Compare with and without the registered strategies on those states (paid calls), then register them.
python3 scripts/llm_v2_ingest.py --resume <ingest run>

# Play and keep learning with the registered memory (paid calls).
python3 scripts/llm_v2_learn.py --play --rounds 3 --parent-memory output/llm-v2-learning/<ingest run>
```

* **source** hashes the archive and copies the parent memory (default: the one
  discovery used). Running, failed and fake discovery runs are refused, and the
  discovery directory is never written to.
* **select** checks each case again: episode hash, replayed board, human move and
  arm-record hashes. A case that fails is `not-ingested` with the reason. A case is
  `already-reviewed` when this memory chain already ingested the same recorded
  decision (`episode:step`), or the same move and reason on the same board. A board
  that was reviewed only in self-play does not block a human reason. Self-play
  selection and held-out states still exclude every reviewed board.
* **review** rebuilds the normal review report. The saved synthesis answers the
  review contract, so no model is called. The case keeps the human's reason, the
  episode and step, and `discoveryRun`/`discoveryCase`.
* **candidates, validate, activate** are the learning run's own stages. Links, new
  strategies and refinements need only the structural, provenance and duplicate
  checks. A refinement whose base text is no longer current (or cannot be matched)
  is `unresolved` and not applied. Requests for a missing
  check are copied to `measurement-requests.json`. Tool proposals are retained for review, and archived Tool Author
  records are referenced (`archived-tools.json`). Authored drafts then go through the
  same automatic activation as in a learning run; nothing is staged.

**Held-out states are only those you supply.** `--held-out-episode` takes one
recorded human decision, or all of an episode's; `--held-out-log` takes a
finished V2 game. Up to `--held-out` (default 3) are used per decision type that
has a rule to compare. Training boards and their neighbours, boards already
learned from or compared, and states that cannot be replayed are rejected with a
reason. With a full `--all-cases` archive, use `--case` to leave some human
decisions out of training.

### Pending edits are retried

New runs leave no refinement pending. Older runs, which needed an improved
comparison, may contain `pending-comparison` edits. Every new run whose
parent-memory chain contains one picks it up as `pNN` (a game round or
`--retry-pending`) and registers it after the normal checks, without a comparison.
It is `superseded` if its strategy's text changed since the review, because the full
replacement would undo the newer wording. Edits that were rejected or retired
earlier stay so. The older run's files are only read.

**Limits.** The comparison is a small report, not proof of stronger play.
On human states, agreeing with the human more often counts as an improvement.
Strategies compared in one run are judged together. Registered strategies accumulate,
and a poor one is not removed automatically. Browser play uses the shipped
memory, not a learned one. Tests: `tests/test_llm_v2_ingest.py`, which use a
scripted model and therefore prove the path, not the value of any rule.

## Prompt improvement after human training (`scripts/llm_v2_prompt_improve.py`)

Asks where a human's rationale is lost between the roles that should carry it, and
changes prompts only through **versioned overlays** (`llm_v2/overlays.py`), never
by editing source.

**Overlays.** At most 3 notes per role, each at most 280 characters, for `reviewer`,
`strategy-generator`, `tool-author` and `player`. Each role's own prompt builder appends
its notes under a fixed heading: `prompt.render` and `policy.decide`/`build_prompt` (Player,
explicit), `paired.make_render` (both blind arms), `training.second_stage` and
`discover.synthesis_prompt` (Reviewer and Strategy Generator), and both Tool Author prompts.
An overlay belongs to a run, like activated tools: `<run>/prompt-overlays/inherited.json`
(copied from the parent memory by `copy_parent_memory`) and `promoted.json`, both
write-once and fingerprinted. Learning stages and discovery select the overlay of
the memory they use. A non-empty overlay is part of the decision memo key and of the
decision record (`promptOverlay`). The baseline and runs without one are unchanged.

**Loop** (at most 3 iterations). One rubric call per case reads only the human's
words and extracts the elements the human stated: opportunity, blocker, conditional
continuation, tradeoff. Each element must quote the human exactly or it is dropped.
A judge call scores one role output at a time without knowing its arm. Each element
is yes / partial / no, and needs an exact quote of the output. Scores measure
recognition, not move agreement. One diagnosis call per iteration sees development cases only. It
proposes ONE change (add, replace or remove one note), a measurement request (saved whole,
up to 2000 characters, to `measurement-requests.json`; ends the loop and is handed to the Tool
Author, below) or stop. A note that repeats human text (whole
text, or 6 consecutive words) is rejected without evaluation. Control (current overlay) and
candidate are run afresh on the same development cases with identical inputs:

* Player: the shared neutral blind view of the no-memory arm, with the existing blinding
  check on every prompt, overlay notes included.
* Reviewer and Strategy Generator: one synthesis call per case over the discovery run's
  saved blind arm answers and the memory that run read.
* Tool Author: the discovery run's saved episode packet, reduced to the evaluated cases,
  without reviewer hints. It is unavailable when that run made no author call.

A change is accepted when the mean rises by at least `--min-gain` (0.05) and the candidate
is worse on no more cases than better.

**Holdout.** Cases are split by board fingerprint (seeded), so development and holdout
boards are disjoint. No holdout rubric, probe or text exists before the final check, and every
diagnosis prompt is checked against holdout texts and ids (a violation stops the run).
The final check runs once, only after an accepted change. It compares the starting and
final overlays on the holdout boards for the changed roles. The overlay is promoted only when
no changed role regresses and the holdout mean rises; otherwise the run keeps the prior
overlay. A model or parse failure stops the run with nothing promoted. There is no fallback
move and no gameplay.

**Measurement handoff (`tools` stage).** After the holdout check, so a new tool cannot affect
it, a measurement request goes to the existing episode Tool Author in ONE call (`handoff`
pool, the discovery run's author model). The full request is the first reviewer hint. The
evidence is restored from the development decisions only, through the code the discovery
author stage uses (`llm_v2_discover.author_inputs`). The author also gets this run's tool
catalog and existing tools. The exact prompt must pass the holdout seal check, and evidence
from a non-development case is refused before any call. A draft goes through the existing
validation and activation (`llm_v2_activation.activate_run`) into this run's own memory, so
the inherited tools stay active and the next run with `--memory <run>` uses the new tool.
An identical request (same normalised text, development decisions and active tools) answered
in another run is not sent again. If that answer was a draft, the draft is validated here
without a new call. The discovery author's same-episode skip is not consulted, so an older
decline never blocks a new request. `tool-handoff.json` records the request, provenance
(development cases, boards, step refs, context ids), the author record and the outcome:
`no-request`, `skipped-no-model` (retryable), `skipped-budget`, `skipped-duplicate-request`,
`seal-violation`, `no-evidence`, `declined`, `author-failed`, `activated`, `already-active`,
`draft-refused` or `activation-failed`. Validation checks form and behaviour; it does not prove
that a reported number is right.

```sh
python3 scripts/llm_v2_prompt_improve.py --discovery <discovery run> --plan   # split and budgets, no calls
python3 scripts/llm_v2_prompt_improve.py --discovery <discovery run> [--iterations 3] [--memory <spec>]
python3 scripts/llm_v2_prompt_improve.py --handoff <finished improvement run>  # its request, one author call
python3 scripts/llm_v2_discover.py ... --improve-prompts [--improve-iterations N]  # opt-in, after registration
python3 scripts/play_llm_v2.py --memory output/llm-v2-learning/prompt-improve/<run>
python3 scripts/llm_v2_learn.py --play --rounds N --parent-memory output/llm-v2-learning/prompt-improve/<run>
```

The default starting memory is the one registered from the discovery run, else the memory
the discovery run read. Artifacts in `output/llm-v2-learning/prompt-improve/<run>/` are:
`split.json`, `rubric/`, `probes/`, `judge/` and `diagnosis/` (every prompt and raw answer),
`baseline.json`, `overlay-versions/`, `decisions.json`, `holdout.json`, `promotion.json`,
`measurement-requests.json`, `tool-handoff.json`, `tool-authoring/` and `active-tools/`.

**Limits.** A failed run cannot be resumed; start a new one. Recognition is judged by a
model, and small case counts make gains noisy. The Player is probed without strategy
memory, so it measures the prompt alone. Browser play keeps the baseline (no overlay).
Tests: `tests/test_llm_v2_prompt_improve.py` (scripted models and probes; no live run yet) and
`tests/test_llm_v2_measurement_handoff.py` (handoff, seal, deduplication, activation next to
inherited tools; the subprocess validation is stubbed there).

## Comparison (`scripts/llm_v2_compare.py`)

```sh
python3 scripts/llm_v2_compare.py --fake --count 4
python3 scripts/llm_v2_compare.py --episode <id> --steps 0 1 2 --model claude-haiku-4-5-20251001
```

Arms share the decisions, model, scan-ordered action facts and retrieval budget:
`tools_memory` (no strategies/cases, no fall detector), `plus_strategy`
(+ strategies and case retrieval), `plus_detector` (+ the **approved** fall
detector; omitted and listed under `unavailableArms` while unpromoted — a staged
proposal is never imported). Per arm it separates true model decisions from
evidence fallbacks; agreement with the recorded action, corrections and
regressions count only decisions where both compared arms are true model
decisions. Each non-base arm records an `inputDiff` (strategies and case refs
added, detector evidence on the internal candidate order, which rocket-plan fields changed for
the chosen action) and whether its choice changed. Latency is split into
collect/model/overhead/total. No rollouts are run. Offline, an arm-aware fake
model exercises the pipeline; its numbers say nothing about real models.

## Experimental advisor flow (`llm-strategy-v2.22`, opt-in)

An experiment that ran after the second High evaluation. The default player stays `llm-strategy-v2.21`
(`policy.POLICY_ID`): its prompts, the decision memo, browser play and every training script are
unchanged. Version 2.22 lives in `backend/agents/match3/llm_v2/advisors.py`. It reuses the shared
pieces and adds no fact of its own: `tools.collect` evidence from the visible board, the v2 payload,
strategy memory and blind exclusions, and `policy.run_decision` for retrieval, legality and
goal-claim / special-use checks. It never simulates a move and never reads refill colours. It runs
only when you ask for it: from `scripts/llm_v2_advisor_eval.py` or by calling `advisors.decide`.
A v2.22 decision is never memoised, so it cannot appear in a v2.21 snapshot.

One decision makes three model calls, each with its own prompt:

1. **Short-term advisor** (`SHORT_TERM_ROLE`). It sees the factual payload with every legal action and
   no strategy memory. Its angle is direct goal progress against PACE, opening the board, urgency, and
   specials or combinations available right now.
2. **Long-term advisor** (`LONG_TERM_ROLE`). It sees the same payload plus `STRATEGIES` (human ones
   first). Its angle is future combination, disco and rocket potential, preparation, opportunity loss
   and risk.
3. **Player** (`PLAYER_TASK`). It sees the full v2.21 payload and memory, its overlay, and `ADVICE`.
   `ADVICE` holds both candidate sets in actionId order (never ranked or merged). Next to each
   candidate are its engine goal evidence (`measured`) and any `factCheck` flags. The Player may
   choose **any** legal action and must list `consideredActions`.

The two advisors answer independently and never see each other. Each returns 1–5 candidates, each
with `reasoning` and `uncertainty`. Not-legal, duplicate or surplus ids are dropped and recorded
(`dropped`), never repaired. An answer with no usable candidate gets one correction call. If that
also fails, the advisor is `invalid-output` and the Player sees it as unavailable. A transport error
raises `ModelError`, and the finished advisor answers stay attached so a run can resume.
`fact_check` flags only text: a goal number stated as fact that neither the exact first wave nor a
guaranteed minimum supports, or a "combination" that combines no specials. A hedged or conditional
plan is not flagged. The legend says a flag says nothing about the value of the move. The prompts
say that a guaranteed result is not better for being guaranteed, and that an unknown result is
uncertain, not zero.

### Evaluation (`scripts/llm_v2_advisor_eval.py`)

```sh
python3 scripts/llm_v2_advisor_eval.py --dry-run          # restore, build and blind-check every advisor prompt; no call
python3 scripts/llm_v2_advisor_eval.py                    # the 77 cases, Claude Opus 5.5 at high effort for all roles (paid)
python3 scripts/llm_v2_advisor_eval.py --case h001 --case h002   # a subset (same run directory)
python3 scripts/llm_v2_advisor_eval.py --report           # rebuild summary.json / report.md from saved files
```

Defaults:

- manifest: `output/human-opportunity-all-cases-20261221.json` (77 cases, 19 strong);
- memory: the `best.memory` of `output/llm-v2-learning/all-human-opportunity-high-20261221/progress.json`;
- output: `output/llm-v2-learning/advisor-v222-high-20261221/`;
- models: `--model claude-opus-5-5 --effort high --timeout 300` for all three roles.

Each case is restored with `llm_v2_states.from_episode`, and its board fingerprint must match the
manifest (otherwise `restore-failed`). Blinding uses the paired memory-arm safeguards
(`llm_v2_paired.arm_inputs`). These exclude cases of the same decision and the same episode, and
strategies learned from this decision. On top of these, `blind_inputs` excludes, for that decision
only, any memory case of another decision whose shown or served text contains one of this decision's
human texts. It also excludes any strategy whose own rendered text contains one. These exclusions are
recorded in `isolation.excludedSameTextCaseIds` / `excludedSameTextStrategies`. Both advisor prompts
and the Player's initial and final prompts are still searched for the human texts and the episode id
before the calls (`blinding-failed`, no call) and after them. The human action id is computed only
after the decision, for scoring.

The h046 case shows why: its human reason, "Activate disco combo item", is word for word the reason
of a different royal-kingdom-64 decision in the memory (`human-episode-de98f70c…-s2-…`, another board,
another move). That case reached the prompt as a case-ref summary. It reveals neither h046's board
nor its move, but it does show h046's exact reason, so it is left out for h046. The earlier v2.21
rounds (`round-00`, `round-01`) had this summary in h046's prompt and chose the human move there.
Read their h046 result with that in mind.

The metrics:

- `considered` (comparable with the v2.21 rounds): the human action is the chosen one, among the
  Player's explicit `consideredActions`, or the `actionId` / `alternativeId` of one of its
  `strategyChecks`, as the earlier runner counted it;
- `consideredStrict`: only the chosen action and the explicit `consideredActions`. For the earlier
  rounds it is recomputed from their saved `candidateIds` and choice;
- `selected`;
- `strongSelected`.

Extras:

- `consideredAny`: the human action was also proposed by an advisor;
- `shortTermProposed` / `longTermProposed`;
- `chosenFrom`: `shortTerm`, `longTerm`, `both` or `neither`.

`summary.json` and `report.md` compare the run, case by case, with every saved `round-NN` next to
`--progress`, listing cases gained and lost for `selected`, `considered` and `consideredStrict`. Agreement with the human move is a proxy, not proof of
stronger play.

Run files are `config.json`, `cases/<id>.json` (advisor records with prompts and raw texts, `ADVICE`,
the Player record, scores), `run.log` (one line per case), `summary.json` and `report.md`.

The run can be resumed: run the same command again. Finished cases are reused. A failed or
interrupted case is retried, and its finished advisor answers are reused when the prompt and model
config match. `--retry-invalid` also retries invalid answers. The run stops after 3 consecutive
model errors. A directory created with another manifest, memory, model config or parameter hash is
refused. Tests: `tests/test_llm_v2_advisors.py` (scripted models, patched restore, temporary
directories).

## Experimental advisor flow (`llm-strategy-v2.23`, opt-in)

`backend/agents/match3/llm_v2/advisors_v223.py` keeps the v2.22 roles and models, the advisor
parsing and fact check, and the Player's decision loop (`policy.run_decision`, retrieval, legality
and claim checks). It changes only what the roles see. Everything new is read from evidence the
tools already compute on the visible board: the goal measurement, `rocketPlan`, `specialUse`,
`immediate_effect` and the cheap `tactical_evidence` (one engine step, no target enumeration). There
is no new mechanic, no simulation, no refill read and no case-specific rule. v2.22 (`advisors.py`)
and the default v2.21 are unchanged.

- `MOVE_FACTS` (both advisors and the Player). There is an entry per move, but only when it adds
  something to ACTIONS. Its parts:
  - `credit`: `exact`, `atLeast` (a guaranteed minimum, with `afterFallAtLeast`) or `unknown` (a
    random effect; neither zero nor a gain).
  - `reach`: cleared cells and obstacle contacts. Its `basis` says whether it is the fixed first
    wave or one random realization. It is never goal credit.
  - `rocket` (`now` / `prep`): reach and up to 8 distinct target identities (`cell:r,c` or a
    grouped obstacle), the timing (made now, or one more move first, with follow-up moves),
    `shiftable` (a legal one-swap shift exists), `refillDependent` and `visibleFall`. No verdict
    field (`tools.VERDICT_KEYS`) is shown.
  - `opportunities`, against the board's `readyPairs`:
    - `cashes`: the ready pairs the move combines;
    - `breaks`: pairs it spends, or moves apart after the known fall;
    - `atRisk`: specials or pairs kept only in some random outcomes;
    - `chained`: specials its blast sets off;
    - `creates`: specials made, at their post-fall cell;
    - `formsPair`: new adjacent specials;
    - `discoOpens` / `discoBreaks`: XX.XX gaps opened or broken;
    - `unknown`: not measurable, such as after a random target or a random conversion.
- `HUMAN_TRADEOFFS` (both advisors and the Player): the `humanTradeoffs` of the offered strategies.
  These have already been blind-filtered, so the short-term advisor also sees what players gave up.
- `SUGGESTIONS` (Player; replaces v2.22's `ADVICE`). Each proposed move appears once, in actionId
  order. Every move gets the same full facts (credit, reach, the measured goal text, plus the
  random-target distribution and blast-only means when measured). Advisor notes are keyed by
  horizon. The view has no ranking, agreement flag or count. The Player task tells it to review
  every suggestion on its own facts in `suggestionReview` before comparing. It also says that the
  number of advisors or notes naming a move is not evidence, and that any legal action may be
  chosen. The record keeps `suggestionReview` and `reviewCoverage` (`reviewed`, `suggested`,
  `missing`).

A v2.22 advisor answer is never reused for v2.23, because the prompt hash differs.

```sh
python3 scripts/llm_v2_advisor_eval_v223.py --dry-run   # restore, build and blind-check every prompt; no call
python3 scripts/llm_v2_advisor_eval_v223.py             # the 77 cases (paid), or resume
python3 scripts/llm_v2_advisor_eval_v223.py --report    # rebuild summary.json / report.md
```

This is the v2.22 runner switched to the v2.23 flow (`llm_v2_advisor_eval.use_flow`), with the
same defaults, blinding, metrics, resume and comparison. The output goes to
`output/llm-v2-learning/advisor-v223-high-20261221/`. The `policyId` in `config.json` stops either
script from resuming the other's directory. The summary also counts `reviewComplete`, the cases
where every suggestion was reviewed. Tests: `tests/test_llm_v2_advisors_v223.py`.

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
explored, see above), RL and long-horizon credit assignment; matched-budget
self-play vs. human vs. human+rationale; advisor rationale prediction/generation.

### Rocket creation versus finishing now

The decision tools expose the best estimated first-wave finish across all legal
actions. For rocket creation, the approximate two-move comparison is part of the
on-demand action details (since tools-v2.5 it is no longer in the compact index).
Action details and gameplay logs retain the current
move's finishes, later rocket contacts, and whether a separate activation turn
remains. This evidence leaves the final choice to the model.

The idea came from the archived Opus tool-discovery experiment. Detector
proposals remain subject to the separate authoring and validation workflow.
