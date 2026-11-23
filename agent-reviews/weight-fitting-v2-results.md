# V2 weight-fitting experiment

This is an offline imitation experiment on recorded human states. The candidate is not installed in the live agent.

Policy: `human-rationale-v2`. Baseline hash: `3e7bbce3b49fa3f9e336dea1bec8f69944d843bb79883aa163b869a29347812f`.
Candidate hash: `a9e05a8e623962878edda299facf772450d671afb33321801cf74ed58165c0af`.

| Metric | Original V2 | Fitted candidate |
|---|---:|---:|
| Exact action agreement | 14/34 (41.2%) | 17/34 (50.0%) |
| Mean human-action rank | 3.5000 | 3.1765 |
| Mean positive score deficit | 2.119118 | 0.217515 |
| Decisions with margin >= 1 | 10 | 4 |

Score deficits use each model’s own score scale; they are optimization diagnostics, not an independent performance measure.
Selected lambda: 0.0; sweep: 8.
All 34 decisions were checked through the actual recommendation path with candidate weights.
Strict-margin feasibility: impossible: identical feature vectors.
Feature collisions plus fixed tie-breaks bound achievable exact matches to at most 28/34. This is an upper bound, not an achieved optimum.
Identical feature vectors prove that strict separation is impossible for those pairs. They do not prove that every exact-action match is impossible: the seeded tie-break can still favor the human action.

## Weight changes

| Strategy | Original | Candidate |
|---|---:|---:|
| `v2_color_combo` | 18.000000 | 18.000000 |
| `v2_combo` | 8.000000 | 8.000000 |
| `v2_color_create` | 8.000000 | 8.000000 |
| `v2_aimed_create` | 5.000000 | 0.435267 |
| `v2_special_create` | 3.000000 | 0.532828 |
| `v2_finish` | 6.000000 | 0.613868 |
| `v2_special_hits` | 4.000000 | 0.255141 |
| `v2_owl` | 4.000000 | 2.066478 |
| `v2_near_create` | 4.000000 | 0.652748 |
| `v2_approach_color` | 3.000000 | 0.108217 |
| `v2_setup` | 4.000000 | 0.288860 |
| `v2_defer_color` | 4.000000 | 4.000000 |
| `v2_clear_opportunity` | 1.000000 | 0.610494 |
| `v2_fallback_hits` | 2.000000 | 2.000000 |

## Decisions

Steps below are one-based. Rank uses the actual seeded tie-break. A positive gap means an alternative has a higher score; zero gap can still lose on a tie.

| Episode | Step | Original rank | Candidate rank | Candidate gap | Identical alternatives |
|---|---:|---:|---:|---:|---:|
| `3e0c866a` | 1 | 1 | 1 | -0.288860 | 0 |
| `3e0c866a` | 2 | 2 | 2 | 0.058216 | 0 |
| `3e0c866a` | 3 | 1 | 1 | 0.000000 | 1 |
| `3e0c866a` | 4 | 1 | 1 | -0.077812 | 0 |
| `3e0c866a` | 5 | 5 | 5 | 0.473527 | 0 |
| `3e0c866a` | 6 | 1 | 1 | -7.686149 | 0 |
| `3e0c866a` | 7 | 1 | 1 | -0.054678 | 0 |
| `3e0c866a` | 8 | 6 | 6 | 0.199791 | 1 |
| `3e0c866a` | 9 | 2 | 2 | 0.108217 | 1 |
| `3e0c866a` | 10 | 3 | 3 | 0.319187 | 0 |
| `3e0c866a` | 11 | 1 | 1 | -0.718081 | 0 |
| `39b3cc66` | 1 | 7 | 4 | 0.361311 | 0 |
| `39b3cc66` | 2 | 1 | 1 | -0.037412 | 0 |
| `39b3cc66` | 3 | 6 | 6 | 0.473672 | 0 |
| `39b3cc66` | 4 | 1 | 1 | -0.899116 | 0 |
| `39b3cc66` | 5 | 5 | 1 | 0.000000 | 4 |
| `39b3cc66` | 6 | 4 | 4 | 0.000000 | 3 |
| `39b3cc66` | 7 | 1 | 1 | -1.974904 | 0 |
| `39b3cc66` | 8 | 1 | 1 | -0.122789 | 0 |
| `39b3cc66` | 9 | 1 | 1 | -0.257696 | 0 |
| `39b3cc66` | 10 | 9 | 9 | 0.713154 | 0 |
| `39b3cc66` | 11 | 5 | 5 | 0.894108 | 0 |
| `39b3cc66` | 12 | 7 | 5 | 0.401530 | 1 |
| `39b3cc66` | 13 | 14 | 14 | 0.995588 | 2 |
| `39b3cc66` | 14 | 3 | 3 | 0.300909 | 0 |
| `39b3cc66` | 15 | 11 | 11 | 0.677916 | 5 |
| `39b3cc66` | 16 | 2 | 1 | -0.001318 | 0 |
| `39b3cc66` | 17 | 5 | 5 | 0.917576 | 3 |
| `39b3cc66` | 18 | 2 | 1 | -0.451155 | 0 |
| `39b3cc66` | 19 | 2 | 2 | 0.237671 | 0 |
| `39b3cc66` | 20 | 1 | 1 | -0.677916 | 0 |
| `39b3cc66` | 21 | 5 | 5 | 0.263149 | 4 |
| `39b3cc66` | 22 | 1 | 1 | -7.627740 | 0 |
| `39b3cc66` | 23 | 1 | 1 | -19.962334 | 0 |

## Unmatched decisions: scoring evidence

### 3e0c866a, step 2

Recorded explanation: Create a rocket that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [0, 5], 'to': [1, 5]}`. Agent: `{'type': 'swap', 'from': [2, 0], 'to': [2, 1]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_setup` | 0.000000 | 1.000000 | -0.288860 |
| `v2_finish` | 0.333333 | 0.666667 | -0.204623 |
| `v2_aimed_create` | 1.000000 | 0.000000 | 0.435267 |

### 3e0c866a, step 5

Recorded explanation: Before activating a special item, don't miss a good opportunity

Human: `{'type': 'swap', 'from': [4, 5], 'to': [5, 5]}`. Agent: `{'type': 'swap', 'from': [4, 1], 'to': [5, 1]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_hits` | 0.000000 | 1.000000 | -0.255141 |
| `v2_clear_opportunity` | 0.150000 | 0.350000 | -0.122099 |
| `v2_setup` | 0.000000 | 0.333333 | -0.096287 |

### 3e0c866a, step 8

Recorded explanation: Clear obstacles with a special item

Human: `{'type': 'activate', 'at': [4, 1]}`. Agent: `{'type': 'swap', 'from': [1, 3], 'to': [1, 4]}`. Human rank: 6.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_approach_color` | 0.000000 | 1.000000 | -0.108217 |
| `v2_clear_opportunity` | 0.300000 | 0.450000 | -0.091574 |

### 3e0c866a, step 9

Recorded explanation: Clear obstacles with a special item

Human: `{'type': 'activate', 'at': [1, 3]}`. Agent: `{'type': 'swap', 'from': [1, 3], 'to': [2, 3]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_approach_color` | 0.000000 | 1.000000 | -0.108217 |

### 3e0c866a, step 10

Recorded explanation: Generate a special item

Human: `{'type': 'swap', 'from': [1, 1], 'to': [2, 1]}`. Agent: `{'type': 'swap', 'from': [2, 2], 'to': [3, 2]}`. Human rank: 3.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.000000 | 0.333333 | -0.204623 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.145089 |
| `v2_clear_opportunity` | 0.200000 | 0.150000 | 0.030525 |

### 39b3cc66, step 1

Recorded explanation: Generate a special item

Human: `{'type': 'swap', 'from': [7, 1], 'to': [8, 1]}`. Agent: `{'type': 'swap', 'from': [8, 1], 'to': [8, 2]}`. Human rank: 4.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_aimed_create` | 0.000000 | 1.000000 | -0.435267 |
| `v2_setup` | 0.333333 | 0.500000 | -0.048143 |
| `v2_clear_opportunity` | 0.450000 | 0.250000 | 0.122099 |

### 39b3cc66, step 3

Recorded explanation: Clearing a lot of tiles may create a better opportunity / Clearing a lot of tiles may create a combo item with a near power-up

Human: `{'type': 'swap', 'from': [7, 4], 'to': [8, 4]}`. Agent: `{'type': 'swap', 'from': [8, 3], 'to': [9, 3]}`. Human rank: 6.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_owl` | 0.000000 | 0.333333 | -0.688826 |
| `v2_special_hits` | 0.000000 | 1.000000 | -0.255141 |
| `v2_clear_opportunity` | 0.300000 | 0.200000 | 0.061049 |
| `v2_finish` | 0.666667 | 0.000000 | 0.409246 |

### 39b3cc66, step 6

Recorded explanation: Clearing a lot of tiles may create a better opportunity

Human: `{'type': 'activate', 'at': [10, 4]}`. Agent: `{'type': 'swap', 'from': [10, 3], 'to': [10, 4]}`. Human rank: 4.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| Equal weighted scores; seeded tie-break decides | | | 0 |

### 39b3cc66, step 10

Recorded explanation: Prepare for creating a rocket in the next move that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [7, 2], 'to': [8, 2]}`. Agent: `{'type': 'swap', 'from': [8, 1], 'to': [9, 1]}`. Human rank: 9.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -0.532828 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.145089 |
| `v2_setup` | 0.333333 | 0.666667 | -0.096287 |
| `v2_clear_opportunity` | 0.300000 | 0.200000 | 0.061049 |

### 39b3cc66, step 11

Recorded explanation: Create a rocket that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [8, 3], 'to': [9, 3]}`. Agent: `{'type': 'swap', 'from': [6, 5], 'to': [6, 6]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_owl` | 0.000000 | 0.333333 | -0.688826 |
| `v2_finish` | 0.000000 | 0.333333 | -0.204623 |
| `v2_aimed_create` | 0.333333 | 0.666667 | -0.145089 |
| `v2_setup` | 0.833333 | 0.333333 | 0.144430 |

### 39b3cc66, step 12

Recorded explanation: Activate rocket or tnt to clear obstacles

Human: `{'type': 'swap', 'from': [9, 3], 'to': [9, 4]}`. Agent: `{'type': 'swap', 'from': [8, 5], 'to': [8, 6]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -0.532828 |
| `v2_finish` | 0.000000 | 0.666667 | -0.409246 |
| `v2_setup` | 0.000000 | 1.000000 | -0.288860 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.145089 |
| `v2_clear_opportunity` | 0.200000 | 0.150000 | 0.030525 |
| `v2_special_hits` | 1.000000 | 0.000000 | 0.255141 |
| `v2_owl` | 0.333333 | 0.000000 | 0.688826 |

### 39b3cc66, step 13

Recorded explanation: Clearing a lot of tiles may create a better opportunity

Human: `{'type': 'activate', 'at': [10, 3]}`. Agent: `{'type': 'swap', 'from': [7, 5], 'to': [8, 5]}`. Human rank: 14.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -0.532828 |
| `v2_finish` | 0.000000 | 0.666667 | -0.409246 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.145089 |
| `v2_clear_opportunity` | 0.450000 | 0.300000 | 0.091574 |

### 39b3cc66, step 14

Recorded explanation: If we need to clear the board for better opportunities, this move help more as it creates a power-up

Human: `{'type': 'swap', 'from': [8, 5], 'to': [8, 6]}`. Agent: `{'type': 'swap', 'from': [9, 5], 'to': [9, 6]}`. Human rank: 3.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.000000 | 0.333333 | -0.204623 |
| `v2_setup` | 0.166667 | 0.500000 | -0.096287 |

### 39b3cc66, step 15

Recorded explanation: We may achieve creating a disco ball as we will be so close

Human: `{'type': 'swap', 'from': [9, 1], 'to': [10, 1]}`. Agent: `{'type': 'swap', 'from': [8, 4], 'to': [8, 5]}`. Human rank: 11.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -0.532828 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.145089 |

### 39b3cc66, step 17

Recorded explanation: Activate rocket or tnt to clear obstacles

Human: `{'type': 'activate', 'at': [9, 2]}`. Agent: `{'type': 'swap', 'from': [7, 5], 'to': [8, 5]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -0.532828 |
| `v2_aimed_create` | 0.000000 | 1.000000 | -0.435267 |
| `v2_finish` | 0.000000 | 0.333333 | -0.204623 |
| `v2_special_hits` | 1.000000 | 0.000000 | 0.255141 |

### 39b3cc66, step 19

Recorded explanation: We have a disco ball in the board, so we will focus on making a combo with the disco ball

Human: `{'type': 'swap', 'from': [6, 6], 'to': [7, 6]}`. Agent: `{'type': 'swap', 'from': [9, 5], 'to': [10, 5]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_clear_opportunity` | 0.150000 | 0.400000 | -0.152624 |
| `v2_special_hits` | 0.000000 | 0.333333 | -0.085047 |

### 39b3cc66, step 21

Recorded explanation: We have a disco ball in the board, so we will focus on making a combo with the disco ball. We detected a certain strategy that will make it happen

Human: `{'type': 'activate', 'at': [8, 5]}`. Agent: `{'type': 'swap', 'from': [6, 6], 'to': [6, 7]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.333333 | 1.000000 | -0.409246 |
| `v2_clear_opportunity` | 0.400000 | 0.300000 | 0.061049 |
| `v2_special_hits` | 0.333333 | 0.000000 | 0.085047 |

## Interpretation

All reported decisions are training data. No held-out generalization or game win-rate claim follows from these numbers. The fit adjusts only existing V2 weights; it does not learn new features, change thresholds, parse explanations again, or change the environment.
The squared pairwise hinge objective is convex with nonnegative weights. Iterative coordinate descent minimizes that surrogate, not the discontinuous exact-agreement metric. Candidate selection prioritizes exact agreement, then mean rank, then mean positive gap, then distance from original weights across lambda settings. This is best among visited checkpoints, not a proof of maximum possible agreement.
Unregularized flat coordinates keep their original values. Such values are retained defaults, not estimates supported by the demonstrations.
Historical directional trajectories reconstruct the original recorded states. Actions are then canonicalized and evaluated with current unordered-swap semantics. This fits current behavior on old states; it does not recreate the human’s original directional outcome intent.

## Artifacts

- `dataset.json`: verified state-derived candidate feature matrix, source hashes and extraction code hashes.
- `results.json`: all optimization histories, chosen checkpoint and per-decision metrics.
- `candidate.parameters.json`: proposed weights, with all other parameters unchanged.
- `report.md`: this automatically generated audit.

## Subsequent game benchmark

Run `20261122T222700613742Z`: 20 paired train seeds on Kingdom 69, current
unordered-swap environment 0.10.0, 100 moves, 900-second timeout per episode.
Both original and fitted V2 won 20/20 games. Original V2 averaged 56.20 moves;
the fitted candidate averaged 57.25. Thus the increased training action agreement
did not improve mean completion moves in this run. The candidate remains an
offline artifact and was not installed into V2 or used as the starting weights
for V2.2.
