# Human-rationale v2: rationale → algorithm → score

Date: 2026-11-22. Selection `human-v2`; policy `human-rationale-v2`.
This is a new rationale-only policy. It never calls Prior or inherits its score.
V1 remains available separately. This document describes an initial synthesis,
not an optimized policy or a faithful reproduction of every human choice.

## Evidence and experimental status

Primary new episode: `39b3cc6602af48328e4ad7609261bb12`, Kingdom 69 adaptation,
environment 0.9.0, seed `pilot-001`. At synthesis time it contains 23 decisions,
is still playing with 6 moves remaining, and has cleared lantern 15/25,
crate 16/16, ivy 28/28, owl 16/40. It is not a completed winning demonstration.
Prior recommendations were visible (`agentConfig.selectionId=prior`), so the
record is potentially influenced by that agent. Optional rejected alternatives
occur at decisions 0, 8 and 11. All source indices below are zero-based.

Earlier episode `3e0c866a4b9642e28113d4b04e88f3c8` supplies 11 decisions about
special creation/use and deferral. The later conversation clarifies obstacle
hits as a fallback when no better opportunity is recognized. No historical
records have been edited. Code was synthesized manually with LLM assistance;
there is no fitted loss, automated text parser or parameter optimization.

## Common scoring definitions

For each legal action, compute named terms and add their weighted values:

    score(a) = Σ weight[k] × value[k](state, action)

Ties use seeded random priorities. Weights/thresholds are in the parameter file.
All weights below are initial implementation choices, not numbers supplied by
the player or estimated from data. Score magnitudes are relative preferences,
not probabilities. No coordinate or seed from a demonstration is hard-coded.

- `t = min(1, max(0, moves_left − 1)/4)` discounts preparation near the last move.
- `N(x) = min(1,x/3)` normalizes hit, finish and reach counts.
- `clear = min(1, immediate_clear_count/20)`.
- An obstacle contact is a distinct obstacle type/coordinate hit in the first
  effect, including adjacent eligible items for normal matches.
- A finish is a contacted one-layer obstacle, excluding persistent birdhouses.
  This is a first-wave proxy, not a full-cascade count.
- Owl releases count contacted birdhouses while their global goal is active.
- Goal reach counts current goal coordinates in created-special footprints,
  before gravity. Existing helper semantics are preserved.

## R1. Damage obstacles when no better opportunity is available

**Your intent:** The earlier “Clear neighbor obstacles” means “I do not see a
better opportunity, so I want to hit obstacles.” This is a fallback.

**Translation:** Give generic obstacle-contact points only if the board has no
recognized creation/setup/combo opportunity. This is different from V1's
always-on generic blocker reward.

**Algorithm:** First analyze all candidates. Set `opportunity=true` if, with more
than one move remaining, any candidate creates a special, combines two existing
specials, creates near an existing special, or receives a positive sampled
next-creation estimate. Otherwise set it false.

**Score:** `v2_fallback_hits = 2 N(contacts)` only when `opportunity=false`.

**Example:** A hits two non-goal obstacles, B hits one. With no opportunity,
the terms are +1.333 and +0.667. If another candidate creates a special, both
fallback terms become zero.

**Assumptions/gap:** “Better” currently means this explicit list, not an oracle.
A low-value creation can disable fallback. More specific finish, special-use
and owl rewards remain active: this gates generic damage, not every reward
related to obstacles. The list and this interpretation require human review.

## R2. Generate a special item

**Evidence:** New decisions 0, 7; old decision 9.

**Algorithm:** Ask the engine which specials the first match creates.

**Score:** `v2_special_create = 3 t` if at least one is created, otherwise zero.
No inherited bomb > rocket > propeller ordering. Count is boolean: two created
specials do not double the generic term.

**Decision effect:** With other terms equal and ≥5 moves left, creating a
special leads a non-creating action by 3 points. The term vanishes on the last move.

**Assumption:** Equal base value across types is a new explicit default;
color creation and useful geometry have separate rationale-based terms.

## R3. Create a rocket that can clear many obstacles

**Evidence:** New 1, 10, 15; old 1, 3.

**Algorithm:** Compute each created special's current-board footprint, then
count distinct active-goal coordinates in their union. No live RNG is consumed.

**Score:** `v2_aimed_create = 5 N(goal_reach) t`, in addition to generic creation.

**Example:** A created rocket reaches three goal cells, B one: aimed bonuses
are +5 and +1.667, with +3 generic creation for each.

**Remaining gap:** This reuses the existing goal-reach sensor: it still narrows
“obstacles” to goal cells, generalizes rockets to other specials, saturates at
three cells and ignores the created special's gravity displacement. This was
not separately confirmed by the user. It is documented rather than silently
presented as an exact translation. A sensor improvement would be a separate revision.

## R4. Clear obstacles with a special / prefer finishing to shaving layers

**Evidence:** New 4, 6, 8, 11, 16; rejected note at 8 explicitly prioritizes
clearing an obstacle over merely removing a layer. Old 2, 7, 8, 10 also mention
special damage.

**Algorithm:** Find first-effect obstacle contacts. Count one-layer contacts as
finishes; count birdhouse hits separately as owl releases.

**Scores:**

    v2_finish       = 6 N(finishes)
    v2_special_hits = 4 N(contacts), only when using an existing special
    v2_owl          = 4 N(owl_releases)

**Example:** A normal match finishes one box: +2 finish points. A normal match
only hits a two-layer lantern: zero finish points. Their generic fallback damage
is equal if enabled. For special-use actions the contact term also applies.
Finishing is preferred ceteris paribus; it is not an absolute lexicographic rule.

**Assumptions:** Finish weight 6 versus damage weight 4 is my initial choice.
The owl reward is an explicit engineering interpretation of making progress
on the new objective; there is no separate recorded “collect owls” rationale.
Birdhouses cannot be “finished” by damage, so they need a separate progress term.
Hits, finishes and owl rewards can overlap by design, and those overlaps should
be reviewed rather than mistaken for independently learned values.

## R5. Clear many tiles to create better opportunities

**Evidence:** New 2, 5, 12; note at 0. The note at 11 and reason at 13 prefer
clearing that also creates a power-up.

**Algorithm:** Count tiles in the first effect. Enable a small clearing term
when a color ball is present or the board has a recognized opportunity. Generic
special creation remains separately rewarded.

**Score:** `v2_clear_opportunity = 1 × clear` when enabled, otherwise zero.

**Example:** An eligible action clearing ten tiles earns +0.5; one clearing
three earns +0.15. A ten-tile action that also creates a special additionally
earns +3t. This makes clearing a tie-influencing preference, not the dominant goal.

**Gap:** Tile count is a diversification proxy. It does not estimate the expected
value of random future opportunities. Gating it to opportunity/color contexts
is my interpretation of how to avoid turning this into unconditional greedy play.

## R6. Clearing/creating near another power-up may produce a combo

**Evidence:** New 2, 3, 13.

**Algorithm:** Identify created specials at their creation coordinates and
existing specials in the current board. Test orthogonal adjacency.

**Score:** `v2_near_create = 4t` if any created special is adjacent to an existing
one. `v2_combo = 8` for actually swapping two non-color specials together.

**Example:** Two otherwise equal special-creating moves differ by +4 if one
creates next to an existing special. An immediately playable non-color combo
receives +8 regardless of whether a new special is created.

**Gap:** Near-creation geometry is before gravity and can become invalid after
resolution. The general +8 non-color-combo preference is inferred from the combo
reasons; the source does not specify a complete ranking of combo types.

## R7. Prepare a useful rocket next turn / close to creating a disco ball

**Evidence:** New 9 and 14; these explicitly refer to a future opportunity.

**Algorithm:** Select up to four root candidates by (creates any special,
immediate clear count, seeded tie priority). For each, execute its transition
on two independent, deterministically seeded copies of the current state.
For each resulting board, enumerate legal actions and ask which first matches
would create specials. The sample's value is the maximum of:

    1 if a color ball can be created next
    N(created_goal_reach) for another created special
    0 if neither is possible

Average the two sample values into `nextCreationValue`.

**Score:** `v2_setup = 4 × nextCreationValue × t`.

**Example:** Candidate A offers color creation in one sample and no useful
creation in the other: mean 0.5, bonus +2t. B offers none in either: bonus zero.

**Scope:** This is bounded sampled lookahead, not deterministic prediction. The
samples use independent RNG, never the engine's actual future random stream.
Holes are supported; closed curtains disable this analysis. Samples include
full transition/cascade effects. The continuation action's actual execution is
not simulated; only its immediate creation geometry is inspected.

**Gaps:** Candidates outside the four-action shortlist get no setup estimate.
The shortlist is an initial budget choice and can exclude the human preparation.
The score is an absolute next-state opportunity, not an improvement over current
opportunities, so it can reward preserving an opportunity that already existed.
Two favorable samples are not a guarantee. This adds computation relative to V1;
reporting both runtime and simulation counts is required for comparisons.

## R8. With a disco ball on board, focus on building its combo

**Evidence:** New 17–21, with increasingly explicit preparation statements.

**Algorithm:** Compute minimum Manhattan distance from any existing color ball
to any non-color special. Recompute on a preview that swaps existing specials
and inserts created specials, but does not resolve clearing or gravity.

**Score:** `v2_approach_color = 3t` if the preview strictly reduces this distance.
`v2_defer_color = −4` if a color ball exists and the action uses a special,
does not perform a color combo, and hits no obstacle.

**Example:** Moving a rocket from distance two to one earns +3t. An empty
special activation while saving a color ball gets −4. A productive blast receives
no such penalty; a combo is not penalized.

**Gaps:** Distance ignores blockers, paths and gravity. It does not maintain a
persistent multi-turn plan. Creating the first partner when none existed does
not satisfy strict distance improvement (the before-distance is undefined);
near-creation and sampled setup can cover parts of that situation. The deferral
penalty is an initial interpretation, not a verbatim instruction to never spend
an unrelated special. This does not implement the whole strategy described in
“we detected a certain strategy that will make it happen.”

## R9. Generate disco ball / activate disco combo

**Evidence:** Old 5; new 22.

**Algorithm and score:** First-match color-ball creation earns
`v2_color_create=8t` plus generic creation; swapping a color ball with another
special earns `v2_color_combo=18`. These are separate from simple activation
of a color ball with a normal tile.

**Example:** Color creation yields +11t before reach/setup bonuses. A color+rocket
swap receives +18 plus its actual obstacle contact/finish/clear terms.

**Assumptions:** Values 8 and 18 express my initial ranking of these opportunities.
They were not fitted from a demonstrated pairwise margin. Color+color also
qualifies. The rule does not evaluate exact combo utility before granting its bonus.

## What remains unimplemented

- No proof of human-action agreement; demonstration preference is not a fitted loss.
- No persistent plan or arbitrary-depth causal preparation.
- No automated evolutionary population or weight search.
- No clean action-only synthesis control yet.
- No guarantee that the geometric reach and distance proxies preserve human intent.

This revision intentionally changes both the policy source (no Prior) and its
lookahead budget. A score improvement cannot be attributed solely to having more
rationale data. For a controlled experiment, match inputs and search budgets.

## Files and audit trail

Stable additive sensors: `rationale_features`, `rationale_transition` in the helper
module. Scoring: `rationale_v2_contributions`, `recommend_human_v2` in the main
policy module. All numeric weights and budget choices are in the parameter file.
The registry exposes a new agent without replacing V1. No game rules were changed
for this agent revision. Tests cover Prior independence, live-state/RNG immutability,
fallback gating, finish preference and combo preference. Evaluation artifacts
are written under `output/evaluations/`; they do not alter human records.

## Initial 29-move diagnostic (superseded for benchmarking)

This run mistakenly used the original level budget rather than the agreed 100-move test budget. It is retained only as a diagnostic, not the benchmark comparison.

Run: `output/evaluations/20261122T190721418755Z`, Kingdom 69 adaptation,
seed `smoke-001`, 29 moves. Both agents lost; no errors/timeouts.

| Agent | Lanterns | Boxes | Ivy | Owls | Episode seconds | Full sampled transitions |
| --- | --- | --- | --- | --- | --- | --- |
| human-v1 | 0/25 | 16/16 | 22/28 | 1/40 | 8.76 | 0 |
| human-v2 | 3/25 | 16/16 | 28/28 | 4/40 | 72.24 | 224 |

V2 made more progress in this trial, at substantially greater runtime cost.
This is one smoke seed, not a held-out performance claim. Formulas were not tuned
after inspecting this result. The original demonstration seed was not used here.

Validation: `python3 scripts/check.py` passed all 52 tests after implementation.

## Corrected benchmark: 100-move budget

Run: `output/evaluations/20261122T191205764958Z`, seed `smoke-001`, same Kingdom 69 adaptation.
The evaluator starts each episode at 100 moves; the playable level remains 29.

| Agent | Result | Moves to win | Episode seconds | Full sampled transitions |
| --- | --- | --- | --- | --- |
| human-v1 | won | 69 | 98.64 | 0 |
| human-v2 | won | 29 | 217.57 | 232 |

Both agents completed this seed. This is one paired smoke trial, not evidence of general superiority. No parameter tuning was performed between the 29-move diagnostic and this corrected run.

### Decision latency in the corrected benchmark

| Agent | Agent decision seconds per move | Total episode seconds per move |
| --- | --- | --- |
| human-v1 | 1.399 | 1.430 |
| human-v2 | 7.469 | 7.503 |

Decision latency is `decisionSeconds / movesUsed`, excluding engine step time. Across multiple completed episodes the dashboard uses total decision seconds / total moves, not an unweighted mean of episode averages. Missing latency is shown as unavailable; timeouts are excluded. V2 is approximately 5.34 times slower per decision on this seed.

## Performance optimization, 2026-11-22

The strategic-feature helper previously constructed a full sensor for every action,
which recomputed the same legal action list. It now creates a private reseeded
analysis copy while reusing the immutable observation/action snapshot. RNG seeds,
engine operations, scoring formulas, sample budget and tie order are unchanged.
Empty fallback matrices are no longer eagerly allocated in hot loops. A footprint
copy is skipped when the action creates no specials.

Equivalence check: complete recommendation dictionaries (all ranked actions,
features, contributions, scores and simulation counts) matched the pre-optimization
helper on eight checkpoints across Kingdom 69, Classic 46 and pilot trajectories.
For the first three Kingdom smoke-001 decisions, full-ranking hashes matched;
mean latency decreased from approximately 0.621 to 0.186 seconds (~3.34×).
These early-state timings are not a whole-episode benchmark or a matched-load
performance guarantee. Policy ID is unchanged because policy behavior is unchanged;
benchmark manifests distinguish helper source revisions by hash.

The in-progress 20-seed run `20261122T201303553913Z` was interrupted and preserved
because worker processes launched at different times could otherwise use different
helper versions. Its timing measurements must not be merged with the new run.
