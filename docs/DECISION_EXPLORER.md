# Decision explorer

On `/results.html`, expand a completed episode and click **Inspect decisions**.
The explorer reconstructs the pre-move board from the saved seed, original move
budget and action prefix. Previous/Next and the 1-based decision field navigate
the recorded trajectory, including its terminal state.

Choose a candidate to preview its source (A) and destination (B), inspect each
strategy's raw value, weight and weighted contribution, and expand sensor values.
The recorded action has a dashed outline. Reverse swaps remain separate candidates
because their creation anchors can differ.

**Simulate this move** starts or extends a temporary counterfactual branch.
**Simulate agent choice** advances that branch with the top-ranked action.
Previous removes the last branch action; Reset branch returns to the original
recorded state at the selected decision. Next returns to the recorded trajectory.
Branches never write demonstration records, reusable reasons or evaluation data.

Scores are regenerated with the current implementation and the episode's saved
parameters. Environment/policy versions and parameter hash are checked. This is
not archival execution of historical source code. Branch outcomes use the seeded
environment RNG and must not be treated as predictions available to the policy.
The endpoint rejects unfinished/failed worker episodes and illegal actions.

Validation: backend reconstruction/branch isolation tests plus browser checks of
V2 train-001, branch advance (100→99 moves) and reset (99→100). All 54 tests passed.

## Human choice vs V2

The top-level human episode selector lists schema-v2 demonstration episodes,
including unfinished ones. Compare decisions reconstructs each human pre-action
state from its seed and action prefix, then verifies the compact observation
against the saved state. A mismatch blocks scoring rather than comparing different
boards. Environment versions must match.

The comparison uses current V2 code and current weights, not the agent shown to
the player when collecting the episode. It shows the explanation, human rank,
human/agent scores and per-strategy raw values, weight and score difference.
Negative differences favor V2; rows are ordered by this difference. Equal scores
are explicitly identified as a seeded tie. The UI also states whether each move
received sampled setup evaluation, avoiding confusion between a zero estimate
and a move outside the lookahead shortlist. Both actions can be previewed on the
same board, and recorded rejection notes are available separately.

Human-review navigation stays on the recorded human trajectory; simulation
branches remain available in evaluation replay mode. No weights or recordings
are changed by this diagnostic. Validation: first Level 69 human move matches
saved state, rank 12, scores 4.783 vs 10.250. All 55 tests passed, including
state-mismatch rejection and score-gap decomposition.
