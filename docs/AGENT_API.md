# Agent development contract

## File boundaries

- `match3.py`: game rules; do not edit to improve strategy.
- `helpers.py`: stable engine-facing sensors, API version 1. Preserve existing signatures and meanings while game rules remain unchanged. LLM changes may add helpers/features but must not rewrite existing behavior.
- `<agent_version>/policy.py`: editable scoring policy owned by that version. Strategy changes belong in `score_move`; add public helper calls to `recommend` when needed. Increment `POLICY_ID` whenever scoring or ordering changes.
- `server.py`: inject the policy with `Session(environment, seed, agent=recommend)`. Use `agent=None` to disable recommendations. A different environment needs its own compatible helper/policy.

This is a development contract, not an enforced filesystem restriction or an automated LLM integration.

## Public helper API

Create a new `Match3Features(environment)` for each decision. It copies the environment privately and returns copies of collections. Analysis never mutates the real game or its RNG.

| Call | Result |
| --- | --- |
| `observation()` | JSON-compatible player-visible state |
| `legal_actions()` | Legal swap/activate actions |
| `neighbors([r,c])` | In-bounds orthogonal neighbors |
| `adjacent_obstacles([r,c])` | Neighboring crate coordinates and remaining layers |
| `count_adjacent_obstacles([r,c])` | Number of crates, not total layers |
| `analyze_action(action)` | Feature dictionary described below |
| `created_specials(action)` | Power-ups created by the immediate match |
| `will_create_special(action, kind=None)` | Whether the immediate match creates any/the specified power-up |
| `tie_break_seed()` | Reproducible policy tie-breaking key |

Coordinates are zero-based `[row,column]`. Invalid coordinates or actions raise `ValueError`. Types: `rocket-h`, `rocket-v`, `bomb`, `propeller`, `color`.

`analyze_action` fields:

- `immediateClearCount`: baseline-v1 count of existing tiles in the first effect; excludes new power-up anchors and includes consumed combination pair tiles.
- `affectedCells`: first match/power-up footprint; may include crate cells.
- `createdSpecials`: `{position, type}` list for the first normal match, excluding light-ball transformations and cascade products.
- `combinesSpecials`: whether the action combines two power-ups.
- `adjacentObstacleCount`: distinct crates adjacent to source/destination cells, not the number reached by a blast.

Analysis excludes gravity/refill and chained explosions. Random special targets use a private copy of the engine RNG: one realization, not an expected value or a full future rollout.

## Suggested LLM instruction

> Improve `score_move(features)` in the selected version’s `policy.py`. Do not call the engine directly or access helper private fields. If a sensor is missing, add it to `helpers.py` without breaking the public API, document its scope, expose the new feature through `analyze_action`, and test it. Preserve existing helper behavior, game rules and recording schemas. Increment `POLICY_ID`. Verify deterministic rankings and that analysis never mutates the real game.

Example experiment (not currently applied):

```python
def score_move(features, parameters):
    weights = parameters['weights']
    return (weights['immediate_clear'] * features['immediateClearCount']
            + weights['create_special'] * len(features['createdSpecials'])
            + weights['adjacent_crates'] * features['adjacentObstacleCount'])
```

Weights do not belong in helpers. The greedy baseline scores immediate tile count with seeded random ties. The prior policy combines strategy contributions; live gameplay defaults to the latest registered human policy. Runtime snapshots expose features; compact disk records retain scores/contributions and episode-level configuration.

## Additional obstacle sensor (environment 0.5+)

`adjacent_game_elements([r,c])` returns neighboring crate, stone, grass and chain layers as `{position,type,layers}`. Existing `adjacent_obstacles` / `count_adjacent_obstacles` preserve their crate-only meaning; `adjacentObstacleCount` also remains crate-only. Use the new method for a policy that needs all obstacle types. `observation()['goals']` contains obstacle progress; color targets are zero. The baseline scoring policy remains unchanged.

## Configuration boundary

Files are under `backend/agents/match3/`. Numeric strategy parameters belong in the selected version’s `parameters.json` (`weights` and `thresholds`), not as magic numbers in the selected version’s `policy.py` or helpers. Add new parameter keys as needed and consume them in `score_move(features, parameters)`. The four legacy weights configure the greedy baseline; named strategy weights and thresholds configure the prior and planning policies. Geometric constants inside helpers are game rules, not strategy parameters.

`config.py` provides `load_parameters`, `validate_parameters`, `parameter_hash`. `create_policy()` freezes one validated config for an episode. New episodes load the file again; existing episodes retain their original parameters. Snapshots store parameters and their hash for reproducibility. Change POLICY_ID for logic changes; parameter-only changes are distinguished by hash.

After an edit run `python3 scripts/check.py` from the repository root. Tests are in `tests/`. Keep checks passing and do not modify runtime data or historical demonstrations. See root AGENTS.md for the repeatable development workflow.

## Human strategy extension contract

An empty strategy registry yields zero scores with seeded random ties. The current
registry contains prior-knowledge strategies, not learned human strategies.
`recommend_greedy` preserves the previous configurable greedy baseline; its four
original weights remain reserved for that baseline, not the active strategy sum.

Add a pure named function in the selected version’s `policy.py`, then register `(strategy_id, function)`
in `STRATEGIES`. It receives `(features, parameters)` and returns a finite value
in `[-1, 1]` (zero when inapplicable). Add its weight under that same strategy ID
in the selected version’s `parameters.json`. Keep thresholds there as well. Increment POLICY_ID for
strategy additions or logic changes. Do not register strategies until requested
from human examples. Record source decision IDs, applicability and exceptions
in the function documentation; preserve original demonstrations.

Each ranked action records `contributions`: strategy ID, raw value, weight and
weighted score. Their sum is the action score. The UI exposes the breakdown in
candidate tooltips. Empty strategies are explicitly identified in the UI.
Strategy addition, code refinement and parameter tuning are separate experimental
steps; keep evaluation seeds held out and retain each policy version in Git.

## Prior-knowledge baseline (current default)

`prior-knowledge-v1` is authored without demonstrations. It rewards estimated
objective hits, blocker hits, special creation (discounted near the last move),
and immediate clearing; spending specials without hitting blockers is penalized.
Weights are initial hypotheses, not optimized values. `strategic_features`
provides first-effect proxies using independent policy randomness rather than
the game's future RNG. No cascades/refill/search are evaluated. Goal hits and
blocker hits intentionally overlap: the goal weight is an additional priority.
`recommend_greedy` remains available; the human strategy experiment has not begun.

## Multiple selectable agents

`registry.py` lists available agents and constructs a fresh policy with frozen
parameters per episode. Current selection IDs: `prior`, `greedy`, `random`, `planning`.
Add new entries and factory dispatch there; keep scoring implementations in
`policy.py`. `/api/start` accepts `agentId` (default latest agent) and returns the
available agents. Each snapshot stores `selectionId`, policy version and parameter
hash. The UI applies agent selection on Load/Restart, starting a new episode.

## Planning agent

Select `planning` to use `planning-v1`: two independent first-step samples per
legal action, then at most two heuristic-ranked continuation actions per sample.
Scores measure goal completion, remaining target layers, crate access, special
inventory, mobility, move cost, terminal outcomes and sample disagreement.
Positions/directions and combinations enter through engine transitions, including
refill/cascades. This is shallow sampled planning, not an exhaustive search or a
calibrated win probability. It cannot reliably find longer setup sequences.
Simulation call counts are recorded; beam/sample settings and weights are in JSON.
Samples use independent RNG; covered boards fall back to the visible prior policy.

## Recording schema v2

New disk episodes use schemaVersion 2. Environment, seed and agentConfig are
stored once; states contain one observation grid and each decision references
beforeStateId/afterStateId. Grid cells contain tile (color name), special,
obstacle/layers, grass and chain only when present. Hidden cells contain only
covered=true. Dimensions follow grid shape. Goals, moves, collected counters and
curtain progress remain available. Status replaces duplicated outcome metrics.
Legal actions and ranking scores/contributions are retained once per state;
per-action feature dumps, random tie scores and duplicate preferred actions are
omitted. Rejected alternatives reference actions in that state's ranking.
Browser API snapshots remain unchanged. Exports may contain both v1 and v2
historical episodes: inspect each episode's schemaVersion. Legacy files are not
rewritten. JSON on disk is compact; use a JSON formatter for human inspection.

## Human-rationale pilot

Selection `human-v1` / policy `human-rationale-v1` adds rationale-derived
contributions to Prior; it does not change Prior's logic. Public helper
`human_strategy_features(action)` extends `strategic_features` with
`createdGoalReach` (distinct currently visible goal positions inside newly
created specials' engine footprints) and `createsColorBall`. No rollout or
future RNG is used. Existing helper contracts are unchanged. See
[provenance and limitations](HUMAN_AGENT_V1.md). Numeric values live in JSON.

## Kingdom 69 compatibility

The `royal-kingdom-69` adaptation exposes a rectangular 9×11 observation and
an `absent` mask. Index stride remains the board width. Sensors account for
lantern adjacency, ivy removal and birdhouse owl collection on this environment;
existing level semantics and policy formulas are preserved. See
[KINGDOM_69.md](KINGDOM_69.md) for the explicit rule assumptions.

## Rationale-only v2

Selection `human-v2`, policy `human-rationale-v2`, does not call the Prior policy.
Additive sensors `rationale_features(action)` expose obstacle contacts/finishes,
owl release estimates, combo types and pre-gravity special proximity.
`rationale_transition(action, sample_id)` samples an independent full transition,
allows board holes and rejects closed curtains. Policy code shortlists four
root actions and evaluates two samples each for next-turn special creation.
Existing helper contracts and game rules remain unchanged. Full rationale-to-score
mapping: `agent-reviews/human-rationale-v2.md` at the repository root.

### Unordered swaps (environment 0.10.0)

A swap is an unordered pair of adjacent cells: A–B and B–A are one action.
`legal_actions()` emits it once, with endpoints ordered lexicographically by
(row, column). `normalize_action()` accepts either direction and returns this
representation. Execution, special creation anchors, combo centers and feature
sampling all use the canonical action. Activation actions are unchanged.
Historical 0.8.0/0.9.0 trajectories replay with their original directional semantics
to reconstruct saved states; inspection then ranks current unordered actions.
Earlier benchmark results therefore describe the earlier environment and must
be rerun for comparisons with 0.10.0. Historical records are not rewritten.

### Adding human-agent versions

Human policies now own separate directories:
`backend/agents/match3/human_v1/` and `human_v2/`, each containing
`policy.py` and `parameters.json`. Edit the selected version only. Shared stable
sensors remain in `helpers.py`; baseline policies likewise own `prior_v1/`, `greedy_v1/`, `random_v1/` and
`planning_v1/`. There is no root policy or shared parameter file. This version-specific
layout supersedes the earlier instruction to put all scoring in one file.

To add V3, create `human_v3/` with its own policy and parameter snapshot, assign a
new policy ID, and register its label and (recommendation, parameter loader) in
`registry.py`. Evaluation replay uses the same registry. Episode parameters are
frozen at creation, and saved runs still replay with their saved parameters.
The initial per-version parameter snapshots retain the full existing schema and
hash for compatibility; future edits affect only that version's file.
`python3 scripts/check.py` validates every version's parameter file.

V1's inherited prior scoring is frozen in `human_v1/prior_snapshot.py`. It never
calls the live prior agent. This intentional copy preserves the original policy
behavior while allowing future prior changes independently. V2 has no prior
scoring dependency. Policy IDs remain unchanged for a behavior-preserving move.

Planning V1 also owns its prior snapshot, so changes to the live prior do not
alter its beam ordering or fallback scoring. Each registry entry selects its
version-specific policy and parameter loader. Shared root files contain sensors,
configuration parsing and dispatch only. Default `config.load_parameters()`
loads `prior_v1/parameters.json` for callers that omit an explicit path.

### Structural preparation sensors (V2.2)

`Match3Features.structural_setup_context(action)` is an additive read-only API.
It returns `supported`, existing/future special-creation opportunities, known-tile
movements, source provenance and uncertainty metadata. Engine-facing extraction
is in `pattern_sensors.py`. It projects known removals/gravity/cascades with
unknown refill slots and never calls `step()` or samples replacement colors.
Unsupported initial special actions and hidden curtains are explicit.

`Match3Features.known_gravity_context(action)` (`known_gravity.py`) is a separate,
opt-in sensor. It returns the same context wherever that is supported. On
turtle/grouped-column boards, where `structural_setup_context` stays unsupported,
it replays the real `step()` on a private copy (`visible_fall.replay`): visible items
carry their origin and every refill is a distinct unknown that cannot match. The result has the same
keys plus `projection`. Nothing is sampled: a propeller or light-ball effect
returns `supported: false` with a `missingInput`. No policy calls this sensor;
only the training-time Tool Author does.

Six projections answer different questions and stay separate:

| Module | Runs | Stops at | Used by |
| --- | --- | --- | --- |
| `pattern_sensors.context` | its own removal/gravity code, no `step()` | settled board; unsupported on turtle/column boards | `structural_setup_context`, so also frozen policies and both LLM players |
| `first_wave.geometry` | the engine `step()`; propellers hit only their neighbours | the first fall | `first_wave_geometry` |
| `visible_fall.replay` | the engine `step()` | settled board; unsupported on any propeller or light ball | `known_gravity.py`, `color_setup.py` |
| `goal_effects.measure` | the engine `step()` | the first wave if a target is random or a curtain is closed, else the settled board | `goal_effect` |
| `tactical.measure` | the engine `step()`, once per possible target of a single propeller draw | settled board; unsupported on a closed curtain and random rocket conversions | `tactical_evidence` |
| `post_fall.measure` | the engine `step()`, then once per way to fire a created rocket/TNT | settled board, then the first wave of each way to fire; unsupported on any random target or conversion and on a closed curtain | `post_fall_facts` |

The last four share `visible_fall.unknown_future_copy`: refills never match, and a random
draw raises `UnknownDraw` instead of being sampled. Build a new engine-backed sensor on it
and expose it through `Match3Features`.

### Disco-ball setup by visible gravity (`color_ball_setup`)

`Match3Features.color_ball_setup(action)` (`color_setup.py`) answers one question:
does this legal move make visible tiles fall so that a legal swap next turn creates
a disco ball (five in a row)? It replays the engine step as above
(`visible_fall.replay`) and then runs each follow-up swap with the engine's own
match and creation rules. It works on every board, changes nothing and samples
nothing.

| `status` | Meaning |
| --- | --- |
| `supported` | All five tiles are visible, at least one fell into place and the follow-up swap is legal. |
| `conditional` | Exactly one needed cell is an unknown refill. `evidence.dependsOn` lists the cell and the colour it needs; the colour is never assumed. |
| `contradicted` | No such swap results, it existed before the move, no tile fell into it, or no turn is left. |
| `unknown` | A random effect or hidden cells decide the board (`evidence.missingInput`). |

`trigger` and `effect` carry their own status; the overall one is the weaker of the
two. `evidence` has the follow-up action, the line, the gap and where each tile
started. Real refills can still make extra matches before the follow-up, so
`supported` is about the visible tiles, not a promise.

### Goal credit of one move (`goal_effect`)

`Match3Features.goal_effect(action)` (`goal_effects.py`, contract `goal-effect-v1`)
reads the engine's own goal counters on a private copy. It costs one `step()` per
action (cached) and samples nothing. Never derive goal credit from obstacle
counts: a column scores only when its last cell is gone, a birdhouse scores
without being removed, and a removed blocker may not be a goal.

| Field | Certainty | Meaning |
| --- | --- | --- |
| `firstWave.goalDelta` | `exact`, `at-least` or `unknown` | Credit per active goal from the move's own match or blast, before gravity. `at-least`: a propeller draws among several targets, so only its fixed cells count. `unknown` (`null`): random rocket conversions decide the blast. |
| `firstWave.effects` | as above | Per type: `damagedCells`, `removedCells`, `goalCredit`, `activeGoal`. |
| `knownCascade.goalDelta` | `at-least` or `unknown` | Cumulative guaranteed minimum after the first fall and the matches visible tiles then form. Refills can add to it, not take away. |
| `furtherProjection` | `uncertain` or `null` | Later waves of the same projection. A refill can disrupt them; never use them as proof. |
| `uncertainty` | — | `unknown-refill` always; also `random-target`, `random-conversion` or `hidden-curtain-cells`. |

An illegal action raises `ValueError`. The live game and its RNG are not changed.

### What a move opens, keeps, breaks and risks (`tactical_evidence`)

`Match3Features.tactical_evidence(action, full=True)` (`tactical.py`, contract
`tactical-v1`) runs this one move and compares the board before and after the
known fall. It plays no follow-up turn and never reads the game's RNG.

| Field | Certainty | Meaning |
| --- | --- | --- |
| `specials` | every outcome | `creates` (`source`: the `move` itself or a known `cascade`), `keeps` (`at` is null when the landing cell depends on the target), `uses`. `atRisk` survives only some targets. |
| `shapes.opens` / `breaks` | every outcome | XX.XX lines of one colour. `status`: `ready` (a visible tile beside the gap), `refill` (only if an unknown refill at `needsAt` has the colour), `needsTile` (a tile must still be brought to `needsAt`). `movesNeeded`: fewest later moves until the light ball has been fired. |
| `randomTargets` | complete distribution | With ONE propeller draw the engine runs once per possible target (at most 40). `creditIn` counts the targets that earn a goal, `expected` is the mean, `units` the range, `outcomes` at most 12 targets. `expectedIs: minimum`: a chained second propeller adds an unmeasured hit in some outcomes. More draws or targets: `not-enumerated`. |
| `blastOnlyGoals` | per outcome | Goals that matches cannot damage (stone, chain) and that stay open, with the best visible `means` next: `ready`, `creation`, `chance` or `none`. Combinations of two specials are not examined, so `none` means "not found". |

`full=False` runs one step and leaves out the target runs and `blastOnlyGoals`. Real
refills can add matches, so `keeps` and `ready` describe visible tiles only.

`uses` lists every special the move spends, whether the move set it off itself or a blast
reached it. A supported result therefore also has `moveUse` (the `special_use` fact below)
and `chained`: the `uses` the move did not set off itself, each fired alone by a blast of
the move.

### Combination, activation or chain (`special_use`)

`Match3Features.special_use(action)` (`special_use.py`, contract `special-use-v1`) applies
the engine's swap rule (`Match3.step`) without an engine step:

| `kind` | When | Effect |
| --- | --- | --- |
| `combination` | a swap of two specials | both are consumed and fire ONE combined effect (`Match3.combination`) at the destination cell |
| `activation` | a tap, or a swap of one special with a tile | that special fires alone where it lands (`firesAt`) |
| `none` | neither cell holds a special | — |

`specials` lists what the move sets off itself, at its cell before the move. A special
that a blast reaches fires afterwards on its own, as a separate blast event: a chain, never
a combination, even when it ended up next to the first. Only visible specials count.

### The board after the fall, and what a created special hits (`post_fall_facts`)

`Match3Features.post_fall_facts(action)` (`post_fall.py`, contract `post-fall-v1`)
gives the goals, obstacles and specials on the board after this move's known fall.
LLM v2 offers it to authored detectors as `context["postFall"]`. It is computed
during play only for an approved detector whose source names `postFall`; none does now.

| Field | Meaning |
| --- | --- |
| `movesAfter`, `goals` | Moves left after this move, and each open goal with `remaining`. |
| `obstacles` | Per type: whether it counts for an open `goal`, and `cells` as `[row, column, layers]`. |
| `specials` | `type`, `at`, `from`, and `source`: `kept`, `move` or `cascade`. |
| `specials[].activations` | Only for a rocket/TNT that this move made, if a move and a goal remain: each way to fire it next turn (tap, or one legal swap) with `firesAt`, `certainty`, `goalUnits` and the typed `hits`. At most 3 specials; `unmeasuredSpecials` counts the rest. |

A random target, a random conversion or a closed curtain gives `supported: false` with
a `missingInput`. Combinations of two specials are not fired. Refills are unknown and can
change the board first. An illegal action raises `ValueError`. The live game and its RNG
are not changed.

V2.2 owns `human_v2_2/policy.py`, `parameters.json` and `patterns/`. Register new
pure detectors through `patterns.PATTERNS`, then add their version-owned weights.
Keep recognition separate from engine mechanics and score calculation. See
`agent-reviews/human-rationale-v2.2.md` for the interface, examples and limitations.

V2.2 weight fitting uses `python3 scripts/tune_weights.py --agent human-v2.2`.
The extractor and runtime recheck both dispatch to the selected version with the
same parameter snapshot. Cached datasets include the agent/policy identity and
all engine/sensor/policy Python source hashes. V2 defaults remain unchanged.

`focused_setup_contexts()` adds target/color-first route selection for V2.2.3.
It returns local targets, contexts only for currently relevant candidate actions,
and `targets/legalActions/candidateActions/validatedActions` counters. It does not
replace or change the older exhaustive `structural_setup_context(action)` API.

### Cabinets and floor overlays (environment 0.15.0, additive)

Levels may declare a stationary 2x2 `cabinet` group and a named floor overlay (`runtime.floor`, e.g. `ice`).
Only those levels add the observation keys `cabinets` (group ID to cells) and `overlayType` (the goal name of the
`grass` layer). The engine exposes `item_goal(kind)` (`birdhouse` gives `owl`, `cabinet` gives `chalice`) and
`overlay_goal` (`ivy`, `grass` or the floor name). Since environment 0.16.0 an event hits each distinct cabinet
cell it reaches once (capped at the items left), while the cabinet stays one obstacle for contacts and reach;
`env.cabinet_hits` is `'cell'`, or `'group'` on boards replaying a 0.15.0 record (`Match3(...,
rules_version='0.15.0')`). Sensors follow it, and leave out a floor while an item covers it. `adjacent_game_elements` reports the floor by its own name. On
other levels every existing field keeps its value. See [CHALICE_TERRACE.md](CHALICE_TERRACE.md) for the rules.

### Distinct obstacle identities (additive)

`pattern_sensors.rocket_activation_options` adds `obstacleIdentities` to each
option: one stable string per obstacle hit (`column:<group>` for a grouped
column, `cell:r,c` otherwise; `goal_targets.obstacle_identity`). Existing fields
(`obstacleTargets`, `obstacleReach`, `goalTargets`, `goalReach`) keep their
meaning in both `grouped_targets` modes. LLM v2 uses the identities so immediate
and prepared rockets are compared in the same unit; see `docs/LLM_AGENT_V2.md`.

### LLM agents

`llm-v1` (experimental baseline) and `llm-v2` are selectable. Their snapshot
paths never call a model; a model is called only by the explicit decision
endpoints/scripts. See `docs/LLM_AGENT_V1.md` and `docs/LLM_AGENT_V2.md`.

`llm-v2` strategy/case memory is selectable per call (`memory=` on
`decide`/`build_prompt`/`recommend_llm_v2`; `play_llm_v2.py --memory`). The
default is the immutable shipped baseline; learned versions live in
`output/llm-v2-learning/<run>/memory/vNNN/` and are produced only by
`scripts/llm_v2_learn.py`. The browser endpoint still uses the baseline.

### Agent rationale labels (no LLM)

`explanations.py` maps stable contribution IDs to human-readable rationale labels.
The registry annotates each runtime ranking row with `agentReasons`: the top
three positive weighted contributions, combining terms with the same reason ID.
This is descriptive metadata only; actions, scores, ordering and policy IDs do
not change. Labels explain positive scoring support, not a causal proof that a
move is superior to every alternative. Unknown strategy IDs receive a neutral
unmapped label rather than an invented rationale.

The game suggestion cards, rejected-alternative previews and evaluation decision
explorer display these labels. They are explicitly agent reasons, not user
annotations; they are not auto-selected, copied to the custom vocabulary or
written into human `rationaleInput`. Random/greedy/zero-positive cases are labeled
as baselines or lack of positive contribution. A new scoring term should add its
rationale mapping alongside its implementation. Showing these suggestions can
influence human demonstrations; they are shown at the user's request.
