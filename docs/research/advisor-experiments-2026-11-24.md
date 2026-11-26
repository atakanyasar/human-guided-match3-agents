# Advisor suggestions and next-version decision — 24 November 2026

Status: recorded for later work. The experiments below have not been run. V3 is
being considered; its implementation has not yet been requested.

## Advisor suggestions

### A. Critique recorded state–action pairs

For recorded decisions, investigate whether a better action exists. Use an LLM
to explain why an alternative is better. Keep the original demonstration intact;
store critique, proposed alternative and human review separately.

Request board-grounded evidence: action coordinates, affected targets, special
creation/activation position, preparation dependencies and move cost. A plausible
LLM explanation alone is not a verified improvement. Review claims against the
environment and human judgment, distinguishing deterministic effects from uncertain
refill/cascade outcomes.

### B. Explain ten recorded decisions

Select ten recorded state–action pairs. Give the LLM the state and selected action,
but hide the recorded explanation and annotations that disclose it. Ask it to
infer a rationale. Compare its answer with the saved rationale by strategic
meaning and factual grounding, not wording. Keep the saved explanation private
from the prompt until scoring.

### C. Generate rationales for ten examples outside the recorded set

Use ten examples outside the recorded rationale set to assess whether the LLM can
generate grounded, useful rationales on new cases. No results yet.

Protocol still to finalize: whether the action is supplied (explain a new action)
or the LLM chooses both action and explanation. These test different capabilities
and must not be silently mixed. The earlier chat proposed action selection plus
explanation; this remains a proposal, not a confirmed detail of the advisor's
request.

## Shared protocol and artifacts to prepare later

- Freeze example IDs, source episodes/seeds and train/evaluation roles before
  using answers to revise agents. Avoid future holdout rationales leaking into V3.
- Save exact state representation, legal actions, prompt, model/version and raw
  response. Keep task A criticism separate from task B hidden reference labels.
- Use a review form covering factual correctness, strategic meaning, whether the
  stated mechanism is executable, uncertainty and action quality.
- Separate post-hoc explanation plausibility from evidence of actual reasoning.
- Preserve historical data and custom explanations. Store new annotations as
  linked records, never overwrite demonstration rationales.
- LLM calls remain manual for now. No automated LLM service is authorized by this
  note.

## Lessons already established before V3

Human action identity is not an infallible optimality label. On Kingdom 69 decision
10, the user accepted an alternative that created the valuable rocket immediately
instead of preparing it first. Outcome-equivalent actions also appeared as false
mismatches (for example, decision 6's rocket tap versus a same-row activating
swap). These observations were accepted in conversation; a general label-review
or outcome-equivalence pipeline has not yet been implemented.

Exact-action weight fitting therefore must not force all historical human actions
to outrank better or equivalent alternatives. It improved training agreement only
slightly and worsened completion moves in the latest ten-seed comparison.

Current untuned baselines on the same ten Kingdom 69 train seeds, 100-move budget
and environment 0.10.0:

| Agent | Wins | Mean moves to win |
|---|---:|---:|
| Prior knowledge | 10/10 | 57.9 |
| Human V1 | 10/10 | 58.2 |
| Human V2 | 10/10 | 60.6 |
| Human V2.2, untuned | 10/10 | 51.4 |

The current V2.2 policy ID is `human-rationale-v2.2.3`. Its fitted candidate
averaged 58.2 moves on these ten seeds. Retain untuned V2.2 as a baseline. Source
comparison: `output/evaluations/20261123T000327271199Z` (local artifacts).

## Proposed order, awaiting the user's decision

1. Define a narrow V3 scope and freeze V2.2. Do not turn the planned advisor
   examples into development data before their evaluation roles are decided.
2. If approved, build V3 around rationale-consistent strategy evaluation and the
   known better/equivalent-action lessons, rather than mandatory action imitation.
   Any new labels or fitting objective need an explicit, auditable definition.
3. Compare V3 with unchanged V2.2 on paired seeds. Do not tune on final test seeds.
4. Run the three advisor tasks with frozen prompts and examples; retain raw
   outputs and reviewed results. These are complementary explanation experiments,
   not substitutes for gameplay evaluation.

V3 is not assumed to improve performance. Neither a new objective nor a new agent
has been implemented by writing this planning note.
