# Human rationales V2.2: extensible structural preparations

## Change in representation

V2 treated “prepare a well-positioned rocket” as a sampled next-move special opportunity. V2.2 instead inspects the existing tiles. New refill colors remain unknown. It recognizes an immediate match that removes intervening tiles, the resulting fall of known tiles, and a subsequent visible swap that creates a special.

This is symbolic board analysis, not a Monte Carlo rollout: it never calls `step()` or the sampled transition helper. It still applies deterministic removal and gravity rules to a private projection; it is not merely a string search on the original grid. Known-tile cascades are resolved. Unknown-dependent cascades are not predicted, so a structural opportunity is conditional, not guaranteed.

V2 remains unchanged. V2.2 has policy ID `human-rationale-v2.2`, its own policy, parameters and pattern modules under `backend/agents/match3/human_v2_2/`. It starts from the original V2 weights, not the imitation-fitted candidate.

## Layers and extension contract

1. `helpers.py` exposes the additive `structural_setup_context(action)` sensor. Existing helper contracts stay unchanged.
2. `pattern_sensors.py` handles engine-facing observation: matching, special creation, obstacle damage, known gravity, provenance and deterministic footprints. It reuses engine functions and does not change game rules.
3. `human_v2_2/patterns/` contains pure recognizers. They receive the context and return evidence lists; they never access the engine or choose moves.
4. `human_v2_2/policy.py` turns recognized evidence into contributions and orders moves. Numeric weights and normalization scales belong in that version's `parameters.json`.

A plugin is registered as `Pattern(id, detector, value_mode)` in `patterns/__init__.py`. Its detector returns zero or more evidence objects. Value modes currently support goal reach and opportunity availability. Add the corresponding weight in the version's parameter file. The policy iterates the registry; adding a detector does not require a new dispatch branch in the policy. A genuinely different scoring formula can be added as a new value mode in the version-owned scoring layer.

If a detector needs information absent from the context, add a sensor field without changing existing meanings. Do not duplicate engine mechanics in the detector. Future changes to existing recognition or scoring should receive a new version or policy ID; do not silently alter a historical agent.

## Initial families

- Rocket preparation: horizontal or vertical matches that yield the perpendicular rocket, with engine-selected anchor and deterministic line footprint.
- Bomb preparation: connected T/L matches, using engine creation priority and bomb footprint.
- Propeller preparation: square matches; availability is recognized, but random landing targets are not guessed.
- Color-ball preparation: five-or-more lines; availability is recognized without inventing a future color-clear result.

These families are not hardcoded to purple, yellow, one row, or one removal direction. They enumerate visible legal follow-up swaps and reuse the engine's connected-match creation logic. They cover different colors, board sizes, drop distances and known cascade chains. A new pattern must represent an opportunity that was not already available with the same follow-up action, type and anchor before the preparation move.

This novelty rule is deliberately limited: it does not yet credit improving the value of an already available opportunity with the same identity. That can be a separate detector later.

## Evidence format

A recognized setup records:

```text
pattern ID
follow-up action
special type and creation anchor
match cells
source positions of surviving tiles, including the follow-up swap
visible goal targets and their count
certainty = conditional-known-tiles
```

The context also exposes removed cells, known-tile movements, the projected board, special layer, known cascade count and uncertainty explanation. Unknown refill slots stay `None`. This makes it possible to explain the chain “clear this → this known tile falls → swap here → create this special”.

Unsupported initial activations, initial special swaps and closed curtains are reported explicitly. They are not interpreted as proof that no setup exists. Existing V2 terms still score those actions; structural preparation contributions are unavailable for them.

## Scoring

V2.2 retains its own copy of the V2 rationale scoring functions. Sampled setup lookahead is removed; `nextCreationValue` is zero. New preparation terms are:

```text
rocket/bomb preparation value = min(1, best_visible_goal_reach / pattern_hit_scale)
propeller/color preparation value = 1 if a new opportunity exists, else 0
contribution = value * remaining_moves_factor * family_weight
remaining_moves_factor = min(1, max(0, moves_left - 1) / v2_horizon)
```

Initial family weights are rocket 8, bomb 5, propeller 2, color ball 8, with hit scale 3. These are explicit starting hypotheses, not fitted or validated values. We take the best opportunity per family rather than summing many duplicate alternatives. A recognized preparation also counts as an opportunity for the existing fallback-hit condition.

Goal reach counts visible target positions, not remaining hit layers, expected owl releases over repeated activations, or final game value. The footprint is evaluated at the creation anchor before subsequent follow-up gravity and possible cascades; it is a geometric proxy, not a promise of the final activation location. These distinctions are exposed here rather than hidden in a confidence multiplier.

## Recorded decision 10

On Kingdom 69 episode `39b3cc66…`, decision 10, the detector now finds the recorded action's rocket preparation without sampling refill colors. One recognized follow-up is the swap `(9,4) ↔ (10,4)` using one-based coordinates, creating a vertical rocket at `(10,4)`.

With the initial V2.2 weights, the human action ranks 5th rather than 9th under original V2. It is not first. This demonstrates that the preparation is represented; it does not establish that its strategic value is already calibrated. In particular, hitting one birdhouse can matter more than counting it as one ordinary target captures.

## Checks and current limits

Tests exercise the known-tile preparation for all five color permutations, verify the future rocket anchor and goal footprint, verify tile provenance, and confirm that the real environment and RNG stay unchanged. Additional tests forbid rollout calls and demonstrate adding a new pattern through the plugin registry without editing policy dispatch.

Unknown refill colors may create extra matches that invalidate the projected plan. The system does not call such a plan guaranteed. Initial special activations/combos and hidden curtains need future sensors. Enemy-like strategic sequencing, several deliberate preparation moves, opportunity reliability, preservation of valuable existing specials and final post-cascade special placement can be added as separate evidence/detector/scoring extensions.

The next evaluation should distinguish exact action identity from equivalent outcomes. Finding a structural pattern is not itself proof that selecting that move improves completion moves.

## Rocket activation placement correction (policy ID v2.2.1)

Both immediate rocket creation (`v2_aimed_create`) and rocket preparation now
use a shared sensor that evaluates tapping at the anchor or swapping the rocket
with an adjacent unlocked ordinary tile before firing. The score uses the best
single activation, not the sum of alternatives. Locked cells, holes and
special-to-special combinations are excluded from the ordinary-rocket options.
This is one swap that activates the rocket, not unrestricted repositioning.

Evidence keeps the anchor-only `goalReach` field intact and adds
`activationOptions`, `bestActivation` and `bestObstacleReach`. Direct creations
expose equivalent evidence through `created_rocket_activation_options(action)`.
The older V1/V2 agents and `createdGoalReach` contract remain unchanged.

Rocket reach now counts distinct obstacle positions (including intermediate
blockers), not only active goal positions. Active-goal reach is retained as a
separate diagnostic. Rocket-specific value is `bestObstacleReach / rocket_hit_scale`
with initial scale 3 and no saturation at 1, so six reachable obstacles are worth
twice three for this term. Other non-rocket terms retain their existing scales.
The normal remaining-moves factor and version-owned weights still apply.

For recorded decision 10, the preparation at one-based `(10,4)` can be activated
by swapping to `(10,3)`, reaching five lanterns and one birdhouse. The human action
now ranks third with initial weights, rather than fifth. This does not establish
that it is the best move: other moves can also preserve valuable preparations.

The footprint remains a structural, pre-gravity estimate. An unknown cascade or
falling creation anchor may change which activations are available. Propeller
preparation currently receives a separate availability bonus; it is not yet on a
fully unified expected-obstacle-value scale with rocket preparation. A propeller
has one remote target, while its local takeoff blast may hit additional obstacles.

## Gap-removal generalization (policy ID v2.2.2)

The same structural projection now accepts ordinary matches, rocket/TNT taps,
ordinary swaps activating those specials, their deterministic combinations, and
chained rocket/TNT activations. Removal, overlay/obstacle damage and known-tile
gravity are processed together before the existing creation-pattern plugins run.
No replacement colors are sampled and `step()` is never called.

For a row with `y y s y y`, a known `y` above `s` may become a usable swap partner
when intervening cells are removed. The system follows the tile's source through
the removals and drops, then uses the engine's creation rules to recognize the
five-match. It does not require exactly one intervening cell, a fixed color, a
fixed row, or a rocket as the removal mechanism. Existing rocket, TNT and square
preparation detectors receive the same expanded context without mechanism-specific
branches in each pattern.

A hit is not assumed to remove a cell: a chain hit preserves the released item,
and a multi-layer obstacle can remain a barrier. Known chained blasts and
cascades are handled; encountering a propeller or color-dependent activation
returns explicit unsupported evidence rather than inventing its result. Hidden
curtains remain unsupported. Unknown refill matches may still disrupt a plan.

On recorded Kingdom 69 decision 21, the rocket activation now enables a recognized
color-ball preparation. The follow-up swap is `(9,3) ↔ (10,3)` in one-based
coordinates. The five-match is on row 10, with the inserted tile traced back to
`(8,3)` before the removal. With the original V2.2 parameter snapshot the recorded
activation ranks first. This is a recognition/regression result, not evidence of
general game-performance improvement. Previously tuned V2.2 weights predate these
features and have not been reapplied or refitted.

Tests cover five color permutations, both tap and swap activation, a normal-match
removal, chained rockets, multiple intervening gaps, TNT/rocket combos, and cases
where chain release or partial obstacle damage must not count as clearing a gap.

## Target-first local selection (policy ID v2.2.3)

Preparation recognition now starts with visible one-gap special formations,
fixes their required color, and looks for existing local routes for that color.
Line, square and connected T/L/cross templates are candidate goals; the engine
still validates the actual follow-up and special creation priority.

An already available ordinary swap completing the formation is left to immediate
creation scoring. Otherwise the selector examines a known same-color donor above
a potential final-swap neighbor of the gap. It can also use a donor from an
adjacent column, but only if the required transfer is itself a currently legal
swap. It does not hypothesize a future transfer becoming legal.

The route lists the intervening cells that must be cleared. Only existing legal
matches or deterministic rocket/TNT actions whose current footprints cover those
cells become candidates. Routes that immediately destroy their donor or the
formation's support tiles are discarded. If no target or no existing relevant
clearer exists, no removal/gravity projection is performed for that opportunity.

The retained structural resolver is now only a validator for these candidates.
It checks the actual known-tile drops/cascades and requires the resulting special
formation to contain the target cells and the correct original donor at the gap.
A local `focus` evidence object records the required color, target, source, column
entry, landing position and required clearances. This prevents an unrelated
future special from being credited as the justification for the local plan.

There is no future-action tree search or refill sampling. Scope remains one
currently available preparation plus at most one final creation swap. The first
version does not search routes through currently locked gravity segments, nor
preparations destroying/rebuilding the visible formation's support. Direct
fall-only automatic creation is not a preparation credit in this selector; the
current opportunity contract concerns a remaining creation swap. These are
explicit coverage limits, not claims that such opportunities cannot exist.

On the recorded Kingdom 69 states, decision 10 validates 1 of 17 legal actions;
decision 21 validates 4 of 17. Both recorded choices rank first under the initial
weights at this checkpoint. Fewer projections are an observed pruning result,
not a demonstrated wall-clock speedup or a game-performance improvement. The
policy exposes `setupAnalysis` counters for future profiling.

Implementation: `local_setup.py` owns target/route selection, the additive helper
`focused_setup_contexts()` owns caching, pattern plugins still recognize the
validated special families, and V2.2 still owns scoring and numeric parameters.
Old helper APIs and earlier agents are unchanged. Previously fitted parameter
candidates predate this selection logic and have not been reapplied.
