# human-v2.2 weight-fitting experiment

This is an offline imitation experiment on recorded human states. The candidate is not installed in the live agent.

Policy: `human-rationale-v2.2.1`. Baseline hash: `17569b0992257f23e872121d80d8e3ac8eb1b7ab54a40dd365a6b0b1b659fa84`.
Candidate hash: `db80399342339889b23ae50a3841c9c7fd76f3c33e931e3e3eacac06e24a0117`.

| Metric | Original V2 | Fitted candidate |
|---|---:|---:|
| Exact action agreement | 16/34 (47.1%) | 17/34 (50.0%) |
| Mean human-action rank | 2.9706 | 2.5882 |
| Mean positive score deficit | 2.964216 | 0.507329 |
| Decisions with margin >= 1 | 15 | 9 |

Score deficits use each model’s own score scale; they are optimization diagnostics, not an independent performance measure.
Selected lambda: 0.001; sweep: 3.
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
| `v2_aimed_create` | 5.000000 | 0.565427 |
| `v2_special_create` | 3.000000 | 1.871230 |
| `v2_finish` | 6.000000 | 2.119918 |
| `v2_special_hits` | 4.000000 | 0.000000 |
| `v2_owl` | 4.000000 | 6.577572 |
| `v2_near_create` | 4.000000 | 1.909249 |
| `v2_approach_color` | 3.000000 | 0.238910 |
| `v2_setup` | 4.000000 | 4.000000 |
| `v2_defer_color` | 4.000000 | 4.549135 |
| `v2_clear_opportunity` | 1.000000 | 4.520181 |
| `v2_fallback_hits` | 2.000000 | 0.000000 |
| `rocket_preparation` | 8.000000 | 0.824516 |
| `bomb_preparation` | 5.000000 | 0.000000 |
| `propeller_preparation` | 2.000000 | 1.346260 |
| `color_preparation` | 8.000000 | 0.151265 |

## Decisions

Steps below are one-based. Rank uses the actual seeded tie-break. A positive gap means an alternative has a higher score; zero gap can still lose on a tie.

| Episode | Step | Original rank | Candidate rank | Candidate gap | Identical alternatives |
|---|---:|---:|---:|---:|---:|
| `3e0c866a` | 1 | 1 | 1 | -1.346260 | 0 |
| `3e0c866a` | 2 | 2 | 2 | 0.518164 | 0 |
| `3e0c866a` | 3 | 2 | 2 | 0.976924 | 1 |
| `3e0c866a` | 4 | 1 | 2 | 0.111726 | 0 |
| `3e0c866a` | 5 | 6 | 6 | 1.130045 | 0 |
| `3e0c866a` | 6 | 1 | 1 | -7.946629 | 0 |
| `3e0c866a` | 7 | 1 | 3 | 0.385921 | 0 |
| `3e0c866a` | 8 | 6 | 6 | 0.916937 | 1 |
| `3e0c866a` | 9 | 2 | 2 | 0.238910 | 1 |
| `3e0c866a` | 10 | 7 | 2 | 0.669106 | 0 |
| `3e0c866a` | 11 | 1 | 1 | -1.878198 | 0 |
| `39b3cc66` | 1 | 5 | 1 | -0.225200 | 0 |
| `39b3cc66` | 2 | 1 | 1 | -0.235739 | 0 |
| `39b3cc66` | 3 | 7 | 7 | 0.779245 | 1 |
| `39b3cc66` | 4 | 1 | 1 | -2.302904 | 0 |
| `39b3cc66` | 5 | 5 | 1 | 0.000000 | 4 |
| `39b3cc66` | 6 | 4 | 4 | 0.000000 | 3 |
| `39b3cc66` | 7 | 2 | 1 | -5.899545 | 0 |
| `39b3cc66` | 8 | 1 | 1 | -0.102921 | 0 |
| `39b3cc66` | 9 | 2 | 1 | -0.569497 | 0 |
| `39b3cc66` | 10 | 3 | 2 | 1.607687 | 0 |
| `39b3cc66` | 11 | 1 | 2 | 1.191702 | 0 |
| `39b3cc66` | 12 | 6 | 9 | 1.242927 | 1 |
| `39b3cc66` | 13 | 14 | 10 | 2.794957 | 2 |
| `39b3cc66` | 14 | 2 | 1 | -0.599150 | 0 |
| `39b3cc66` | 15 | 1 | 1 | -0.935586 | 0 |
| `39b3cc66` | 16 | 1 | 1 | -0.716370 | 0 |
| `39b3cc66` | 17 | 5 | 5 | 3.143296 | 3 |
| `39b3cc66` | 18 | 1 | 1 | -1.062479 | 0 |
| `39b3cc66` | 19 | 1 | 2 | 0.580368 | 0 |
| `39b3cc66` | 20 | 1 | 1 | -2.248181 | 0 |
| `39b3cc66` | 21 | 5 | 5 | 0.961261 | 4 |
| `39b3cc66` | 22 | 1 | 1 | -7.468036 | 0 |
| `39b3cc66` | 23 | 1 | 1 | -26.001192 | 0 |

## Unmatched decisions: scoring evidence

### 3e0c866a, step 2

Recorded explanation: Create a rocket that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [0, 5], 'to': [1, 5]}`. Agent: `{'type': 'swap', 'from': [2, 0], 'to': [2, 1]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.333333 | 0.666667 | -0.706639 |
| `v2_aimed_create` | 2.000000 | 1.666667 | 0.188476 |

### 3e0c866a, step 3

Recorded explanation: Clear obstacles with a special item

Human: `{'type': 'activate', 'at': [2, 5]}`. Agent: `{'type': 'swap', 'from': [2, 0], 'to': [2, 1]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -1.871230 |
| `v2_aimed_create` | 0.000000 | 1.666667 | -0.942379 |
| `v2_finish` | 1.000000 | 0.666667 | 0.706639 |
| `v2_clear_opportunity` | 0.400000 | 0.150000 | 1.130045 |

### 3e0c866a, step 4

Recorded explanation: Create a rocket that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [2, 0], 'to': [2, 1]}`. Agent: `{'type': 'swap', 'from': [2, 5], 'to': [3, 5]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `propeller_preparation` | 0.000000 | 1.000000 | -1.346260 |
| `v2_clear_opportunity` | 0.150000 | 0.200000 | -0.226009 |
| `v2_finish` | 0.666667 | 0.333333 | 0.706639 |
| `v2_aimed_create` | 1.333333 | 0.000000 | 0.753903 |

### 3e0c866a, step 5

Recorded explanation: Before activating a special item, don't miss a good opportunity

Human: `{'type': 'swap', 'from': [4, 5], 'to': [5, 5]}`. Agent: `{'type': 'swap', 'from': [3, 1], 'to': [4, 1]}`. Human rank: 6.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_clear_opportunity` | 0.150000 | 0.400000 | -1.130045 |

### 3e0c866a, step 7

Recorded explanation: Before activating a special item, don't miss a good opportunity

Human: `{'type': 'swap', 'from': [1, 3], 'to': [2, 3]}`. Agent: `{'type': 'swap', 'from': [4, 1], 'to': [5, 1]}`. Human rank: 3.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.000000 | 1.000000 | -2.119918 |
| `v2_clear_opportunity` | 0.150000 | 0.400000 | -1.130045 |
| `v2_approach_color` | 1.000000 | 0.000000 | 0.238910 |
| `v2_aimed_create` | 1.333333 | 0.000000 | 0.753903 |
| `v2_special_create` | 1.000000 | 0.000000 | 1.871230 |

### 3e0c866a, step 8

Recorded explanation: Clear obstacles with a special item

Human: `{'type': 'activate', 'at': [4, 1]}`. Agent: `{'type': 'swap', 'from': [1, 3], 'to': [1, 4]}`. Human rank: 6.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_clear_opportunity` | 0.300000 | 0.450000 | -0.678027 |
| `v2_approach_color` | 0.000000 | 1.000000 | -0.238910 |

### 3e0c866a, step 9

Recorded explanation: Clear obstacles with a special item

Human: `{'type': 'activate', 'at': [1, 3]}`. Agent: `{'type': 'swap', 'from': [1, 3], 'to': [2, 3]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_approach_color` | 0.000000 | 1.000000 | -0.238910 |

### 3e0c866a, step 10

Recorded explanation: Generate a special item

Human: `{'type': 'swap', 'from': [1, 1], 'to': [2, 1]}`. Agent: `{'type': 'swap', 'from': [2, 2], 'to': [3, 2]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.000000 | 0.333333 | -0.706639 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.188476 |
| `v2_clear_opportunity` | 0.200000 | 0.150000 | 0.226009 |

### 39b3cc66, step 3

Recorded explanation: Clearing a lot of tiles may create a better opportunity / Clearing a lot of tiles may create a combo item with a near power-up

Human: `{'type': 'swap', 'from': [7, 4], 'to': [8, 4]}`. Agent: `{'type': 'swap', 'from': [8, 3], 'to': [9, 3]}`. Human rank: 7.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_owl` | 0.000000 | 0.333333 | -2.192524 |
| `v2_finish` | 0.666667 | 0.000000 | 1.413279 |

### 39b3cc66, step 6

Recorded explanation: Clearing a lot of tiles may create a better opportunity

Human: `{'type': 'activate', 'at': [10, 4]}`. Agent: `{'type': 'swap', 'from': [10, 3], 'to': [10, 4]}`. Human rank: 4.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| Equal weighted scores; seeded tie-break decides | | | 0 |

### 39b3cc66, step 10

Recorded explanation: Prepare for creating a rocket in the next move that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [7, 2], 'to': [8, 2]}`. Agent: `{'type': 'swap', 'from': [8, 1], 'to': [9, 1]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -1.871230 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.188476 |
| `v2_clear_opportunity` | 0.300000 | 0.200000 | 0.452018 |

### 39b3cc66, step 11

Recorded explanation: Create a rocket that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [8, 3], 'to': [9, 3]}`. Agent: `{'type': 'swap', 'from': [6, 5], 'to': [6, 6]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_owl` | 0.000000 | 0.333333 | -2.192524 |
| `v2_finish` | 0.000000 | 0.333333 | -0.706639 |
| `v2_aimed_create` | 2.000000 | 2.333333 | -0.188476 |
| `rocket_preparation` | 0.666667 | 0.000000 | 0.549677 |
| `propeller_preparation` | 1.000000 | 0.000000 | 1.346260 |

### 39b3cc66, step 12

Recorded explanation: Activate rocket or tnt to clear obstacles

Human: `{'type': 'swap', 'from': [9, 3], 'to': [9, 4]}`. Agent: `{'type': 'swap', 'from': [8, 5], 'to': [8, 6]}`. Human rank: 9.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -1.871230 |
| `v2_finish` | 0.000000 | 0.666667 | -1.413279 |
| `v2_aimed_create` | 0.000000 | 0.666667 | -0.376951 |
| `v2_clear_opportunity` | 0.200000 | 0.150000 | 0.226009 |
| `v2_owl` | 0.333333 | 0.000000 | 2.192524 |

### 39b3cc66, step 13

Recorded explanation: Clearing a lot of tiles may create a better opportunity

Human: `{'type': 'activate', 'at': [10, 3]}`. Agent: `{'type': 'swap', 'from': [7, 5], 'to': [8, 5]}`. Human rank: 10.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -1.871230 |
| `v2_finish` | 0.000000 | 0.666667 | -1.413279 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.188476 |
| `v2_clear_opportunity` | 0.450000 | 0.300000 | 0.678027 |

### 39b3cc66, step 17

Recorded explanation: Activate rocket or tnt to clear obstacles

Human: `{'type': 'activate', 'at': [9, 2]}`. Agent: `{'type': 'swap', 'from': [7, 5], 'to': [8, 5]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -1.871230 |
| `v2_finish` | 0.000000 | 0.333333 | -0.706639 |
| `v2_aimed_create` | 0.000000 | 1.000000 | -0.565427 |

### 39b3cc66, step 19

Recorded explanation: We have a disco ball in the board, so we will focus on making a combo with the disco ball

Human: `{'type': 'swap', 'from': [6, 6], 'to': [7, 6]}`. Agent: `{'type': 'swap', 'from': [9, 5], 'to': [10, 5]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_clear_opportunity` | 0.150000 | 0.400000 | -1.130045 |
| `rocket_preparation` | 0.666667 | 0.000000 | 0.549677 |

### 39b3cc66, step 21

Recorded explanation: We have a disco ball in the board, so we will focus on making a combo with the disco ball. We detected a certain strategy that will make it happen

Human: `{'type': 'activate', 'at': [8, 5]}`. Agent: `{'type': 'swap', 'from': [6, 6], 'to': [6, 7]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.333333 | 1.000000 | -1.413279 |
| `v2_clear_opportunity` | 0.400000 | 0.300000 | 0.452018 |

## Interpretation

All reported decisions are training data. No held-out generalization or game win-rate claim follows from these numbers. The fit adjusts only existing weights of the selected version; it does not learn new features, change thresholds, parse explanations again, or change the environment.
The squared pairwise hinge objective is convex with nonnegative weights. Iterative coordinate descent minimizes that surrogate, not the discontinuous exact-agreement metric. Candidate selection prioritizes exact agreement, then mean rank, then mean positive gap, then distance from original weights across lambda settings. This is best among visited checkpoints, not a proof of maximum possible agreement.
Unregularized flat coordinates keep their original values. Such values are retained defaults, not estimates supported by the demonstrations.
Historical directional trajectories reconstruct the original recorded states. Actions are then canonicalized and evaluated with current unordered-swap semantics. This fits current behavior on old states; it does not recreate the human’s original directional outcome intent.

## Artifacts

- `dataset.json`: verified state-derived candidate feature matrix, source hashes and extraction code hashes.
- `results.json`: all optimization histories, chosen checkpoint and per-decision metrics.
- `candidate.parameters.json`: proposed weights, with all other parameters unchanged.
- `report.md`: this automatically generated audit.
