# Fitting V2 weights to human choices

## What we are fitting

Think of V2 as a function that maps every legal move to a 14-element vector, then takes a dot product with 14 weights:

```python
values = extract_existing_v2_strategy_values(state, action)
score = sum(value * weight for value, weight in zip(values, weights))
chosen = max(actions, key=lambda action: (score[action], seeded_tie_key[action]))
```

The values are the `value` fields in V2's contribution breakdown, not the weighted `score` fields. For example, finishing obstacles contributes `min(1, finishes / hit_scale)`. Deferring an unproductive color-ball activation contributes a negative value. We fit nonnegative weights, so a penalty remains a penalty; the optimizer cannot reverse the meaning of a strategy.

Only the 14 `v2_*` weights change. Thresholds, game rules, feature functions, lookahead sample count and shortlist size stay fixed. Other keys in the parameter snapshot are preserved. No neural network or LLM runs during fitting. The explanations already influenced the design of the V2 features; this numerical step uses the selected actions as labels and does not reinterpret the explanation text.

## Training data and replay

The default curated set contains two demonstrations used to develop the human policies:

- `3e0c866a4b9642e28113d4b04e88f3c8`: 11 Classic 46 decisions.
- `39b3cc6602af48328e4ad7609261bb12`: 23 Kingdom 69 decisions.

These give 34 decision states and 489 human-versus-alternative comparisons. Other local test recordings are not silently included. To change this set, pass explicit repeated `--episode` arguments.

For each decision, reconstruct the original trajectory from its seed using its historical environment version. Compare the reconstructed observation with the stored before-state. An absent-cell mask was added after the old rectangular-board recordings; omission is accepted only if the reconstructed mask contains no absent cells. All other observation fields still have to match.

Once the state is verified, enumerate current unordered swaps and activations. Reversed swaps map to the same candidate. Run V2 once to capture every candidate's raw contribution values and seeded tie key. Store those vectors with the human candidate index, explanation, episode identity and source hash. Historical records are never rewritten.

This distinction matters: an old human swap direction may have had a different special-placement effect in the old engine. We preserve the old state but fit the canonical action under current semantics. A disagreement can therefore reflect a rule-version difference, not simply a bad weight.

## Objective

For state `i`, let `h_i` be the human action and `a` an alternative. Define:

```python
delta[i, a] = feature[i, h_i] - feature[i, a]
```

We want `dot(weights, delta[i, a]) >= 1`: the human action should win by a unit margin.

The implemented objective is:

```text
loss(w) = mean_over_states(
              mean_over_alternatives(max(0, 1 - dot(w, delta)) ** 2)
          )
          + lambda * sum((w - original_weights) ** 2) / 14

subject to w[k] >= 0
```

This uses a **squared hinge**, a small change from the initially proposed hinge. Both penalize alternatives that violate the desired margin; squaring makes the derivative continuous and puts more pressure on large violations. Dividing by the number of alternatives prevents states with many legal actions from dominating the training set.

The regularizer anchors the result to the original V2 weights. We try `lambda = 0, 0.0001, 0.001, 0.01`. Lambda zero is also a diagnostic: it removes the anchor and lets the existing feature representation fit as freely as possible under nonnegative weights.

A unit margin fixes a target score scale. A smaller score gap after fitting is not, on its own, evidence of a better policy: scores are being rescaled. Exact agreement and human-action rank are the primary imitation metrics.

## How the iterative update works

The implementation uses deterministic cyclic coordinate descent, requiring only the Python standard library:

```python
weights = original_weights.copy()
for sweep in range(budget):
    record_metrics_and_checkpoint(weights)
    for k in range(14):
        # All other weights stay fixed.
        # Find the nonnegative minimum of loss along coordinate k.
        weights[k] = minimize_one_coordinate_by_derivative_bisection(k)
    if largest_coordinate_change < tolerance:
        break
```

For a fixed coordinate, the objective is convex and its derivative is monotone. We find an upper bracket by doubling, then bisect the derivative 55 times. Cached pairwise dot products are updated after each coordinate. The regularizer uses the original weights, not the previous iteration's weights, as its reference.

An already stationary coordinate is left unchanged. In particular, a weight that the demonstrations do not constrain is not arbitrarily zeroed out. Keeping it does not mean the data validated it.

The default budget is 300 sweeps per lambda and the stopping threshold is a maximum coordinate change below `1e-9`. Iteration is on the frozen feature matrix; we do not simulate the game again for every numerical update. Feature extraction is the expensive step and can be reused from `dataset.json` when its parameter and extraction-code hashes still match.

## Which checkpoint becomes the candidate

Minimizing the smooth loss does not directly maximize the number of matching decisions. We retain every sweep and select a checkpoint in this order:

1. More exact human-action matches, including the real seeded tie-break.
2. Lower mean rank of the human action.
3. Lower mean positive score deficit of the human action.
4. Lower objective within a lambda run; across the four selected runs, smaller distance from the original weights.

This is the best candidate among visited checkpoints. It is not a global maximum-agreement solver. Choosing lambda and a checkpoint on these same records is training-set selection, not validation.

Before saving the final result, replay all 34 states through the real V2 recommendation function using the candidate parameters. Verify every candidate feature vector is unchanged and every human-action rank matches the offline calculation. This guards against an invalid assumption that feature extraction is independent of weights.

## What an unsuccessful fit tells us

There are several distinct cases:

- **Wrong relative weights:** existing vectors distinguish the actions; a different weight vector can improve their ordering.
- **Missing information:** two actions have exactly the same 14 values. No linear weights can separate them. This may hide placement, future setup, or a difference outside the bounded lookahead shortlist.
- **Conflicting preferences:** different states require incompatible linear inequalities. Conditional features or a new rule may be necessary.
- **Limited data:** some strategies never vary in this set, so their weights cannot be identified.

Ten recorded decisions have at least one alternative with an identical feature vector. Six of those have an identical alternative with a higher fixed tie key. Those six can never match the human action using weights alone. Thus exact agreement is bounded above by 28/34 for this fixed representation and tie-break. Even that upper bound may be unattainable because other preferences can conflict.

The feasibility field concerns **strict margin separation**. Identical vectors prove that strict separation is impossible for those pairs. Where no such certificate exists, an optimizer failing to find zero loss is not a proof of infeasibility. We do not claim that coordinate descent solves linear feasibility or finds the globally optimal discrete agreement rate.

## First experiment

The original V2 matches 14/34 decisions (41.2%). The fitted candidate matches 17/34 (50.0%). Mean human-action rank improves from 3.50 to 3.18. Classic 46 remains 6/11; Kingdom 69 improves from 8/23 to 11/23. The selected checkpoint uses lambda zero, sweep 8.

The detailed companion report contains all weight changes, all 34 ranks and the per-term scoring evidence for each unmatched decision. These are training results on two episodes. We have not evaluated candidate game completion, held-out seeds or held-out human decisions. The live V2 parameter file is unchanged.

The next useful step is to inspect the remaining feature collisions and the unmatched explanations before generating another feature version. Increasing the optimization budget cannot distinguish identical vectors.

## Running and reviewing

From the repository root:

```sh
python3 scripts/tune_weights.py
python3 scripts/tune_weights.py --episode EPISODE_ID --episode OTHER_EPISODE_ID
python3 scripts/tune_weights.py --dataset output/weight-tuning/RUN_ID/dataset.json
python3 scripts/check.py
```

Each run creates a new `output/weight-tuning/<UTC timestamp>/` directory:

- `dataset.json`: frozen features, labels, source identities, baseline parameters and extraction-code hashes.
- `results.json`: full iteration histories, per-decision metrics and optimizer settings.
- `candidate.parameters.json`: proposed configuration, never automatically installed.
- `report.md`: generated developer-facing report with per-term disagreement tables.

Implementation lives in `backend/optimization/ranking.py`; the offline command and extraction pipeline live in `scripts/tune_weights.py`. Report generation is in `backend/optimization/report.py`. The command only writes new experiment artifacts; it does not overwrite agent versions, explanations or episodes.

For the next collection, fit on accumulated training episodes and evaluate on separate episodes or seeds. Do not randomly split neighboring decisions from one trajectory and treat that as strong generalization evidence. Candidate acceptance should consider both imitation and game performance; neither metric substitutes for the other.
