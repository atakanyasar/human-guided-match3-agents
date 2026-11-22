# Human-rationale pilot v1

Policy `human-rationale-v1`, selection `human-v1`, extends the frozen prior
logic with three initial, manually chosen contributions. No weight tuning or
population search was performed. No coordinates, seed IDs or human action IDs
appear in executable policy logic.

## Evidence

Source: local episode `3e0c866a4b9642e28113d4b04e88f3c8`, environment 0.8.0,
11 decisions ending in a win. Earlier episodes repeat prefixes of this same
trajectory; they are not independent evidence. Environment 0.7.1 demonstrations
were excluded because rocket orientation changed. All source records are intact.

- Decisions 1,3 (zero-based): create a rocket to reach many obstacles. Add value
  for current-board goal reach from a created special's actual orientation/location.
- Decisions 4,6: do not miss a productive opportunity before activating a special.
  Penalize activations without direct goal progress only if a goal-reaching
  special creation or color-ball opportunity is currently available.
- Decision 5: generate a disco ball. Explicit color-ball creation contribution.
- Neighbor-obstacle clearing, direct special hits and generic special generation
  already exist in Prior and are retained rather than duplicated as new rules.

These are interpretations/hypotheses, not proof that the human actions are optimal.
The prior already contains related knowledge; this is a small extension.

## Limits and evaluation

Created-special reach is measured on the current board, not after gravity; it is
not a promise of future damage. Color-ball reach uses the helper's engine effect
estimate. Preparation is discounted with remaining moves; last-move setups get no
new bonus. Conditional conservation is shallow, not multi-move planning.

Evaluate Prior and human-v1 together under environment 0.8.0, with the same
training seeds and 100-move budget. Old 0.7.1 scores are not directly comparable.
No test/validation seeds or human episodes are rewritten. This pilot alone cannot
isolate the value of rationales; an equally budgeted action-only synthesis arm is
still needed before making that research claim.
