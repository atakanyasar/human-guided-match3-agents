# human-v2.2 weight-fitting experiment

This is an offline imitation experiment on recorded human states. The candidate is not installed in the live agent.

Policy: `human-rationale-v2.2.3`. Baseline hash: `17569b0992257f23e872121d80d8e3ac8eb1b7ab54a40dd365a6b0b1b659fa84`.
Candidate hash: `f4f37f99f060c59660b311eeee0938b1fa976703c3bf7200d16114cd27dd5d0f`.

| Metric | Original V2 | Fitted candidate |
|---|---:|---:|
| Exact action agreement | 17/34 (50.0%) | 18/34 (52.9%) |
| Mean human-action rank | 3.0882 | 2.9706 |
| Mean positive score deficit | 2.092157 | 0.199396 |
| Decisions with margin >= 1 | 13 | 4 |

Score deficits use each model’s own score scale; they are optimization diagnostics, not an independent performance measure.
Selected lambda: 0.0; sweep: 6.
All 34 decisions were checked through the actual recommendation path with candidate weights.
Strict-margin feasibility: impossible: identical feature vectors.
Feature collisions plus fixed tie-breaks bound achievable exact matches to at most 28/34. This is an upper bound, not an achieved optimum.
Identical feature vectors prove that strict separation is impossible for those pairs. They do not prove that every exact-action match is impossible: the seeded tie-break can still favor the human action.

## Weight changes

| Strategy | Original | Candidate |
|---|---:|---:|
| `v2_color_combo` | 18.000000 | 18.000000 |
| `v2_combo` | 8.000000 | 8.000000 |
| `v2_color_create` | 8.000000 | 8.200000 |
| `v2_aimed_create` | 5.000000 | 0.355480 |
| `v2_special_create` | 3.000000 | 0.442897 |
| `v2_finish` | 6.000000 | 0.680158 |
| `v2_special_hits` | 4.000000 | 0.073776 |
| `v2_owl` | 4.000000 | 2.438132 |
| `v2_near_create` | 4.000000 | 0.699661 |
| `v2_approach_color` | 3.000000 | 0.125768 |
| `v2_setup` | 4.000000 | 4.000000 |
| `v2_defer_color` | 4.000000 | 4.000000 |
| `v2_clear_opportunity` | 1.000000 | 0.962952 |
| `v2_fallback_hits` | 2.000000 | 0.541877 |
| `rocket_preparation` | 8.000000 | 0.907423 |
| `bomb_preparation` | 5.000000 | 5.000000 |
| `propeller_preparation` | 2.000000 | 0.000000 |
| `color_preparation` | 8.000000 | 8.000000 |

## Decisions

Steps below are one-based. Rank uses the actual seeded tie-break. A positive gap means an alternative has a higher score; zero gap can still lose on a tie.

| Episode | Step | Original rank | Candidate rank | Candidate gap | Identical alternatives |
|---|---:|---:|---:|---:|---:|
| `3e0c866a` | 1 | 1 | 1 | 0.000000 | 1 |
| `3e0c866a` | 2 | 2 | 2 | 0.108226 | 0 |
| `3e0c866a` | 3 | 2 | 2 | 0.494130 | 1 |
| `3e0c866a` | 4 | 1 | 1 | -0.571932 | 0 |
| `3e0c866a` | 5 | 6 | 6 | 0.314514 | 0 |
| `3e0c866a` | 6 | 1 | 1 | -7.696373 | 0 |
| `3e0c866a` | 7 | 1 | 1 | -0.047966 | 0 |
| `3e0c866a` | 8 | 6 | 6 | 0.270210 | 1 |
| `3e0c866a` | 9 | 2 | 2 | 0.125768 | 1 |
| `3e0c866a` | 10 | 5 | 5 | 0.297065 | 0 |
| `3e0c866a` | 11 | 1 | 1 | -0.676538 | 0 |
| `39b3cc66` | 1 | 6 | 4 | 0.422075 | 0 |
| `39b3cc66` | 2 | 1 | 1 | -0.365748 | 0 |
| `39b3cc66` | 3 | 7 | 7 | 0.613674 | 1 |
| `39b3cc66` | 4 | 1 | 1 | -0.908616 | 0 |
| `39b3cc66` | 5 | 6 | 1 | 0.000000 | 3 |
| `39b3cc66` | 6 | 4 | 4 | 0.000000 | 3 |
| `39b3cc66` | 7 | 1 | 1 | -2.293690 | 0 |
| `39b3cc66` | 8 | 1 | 1 | -0.114427 | 0 |
| `39b3cc66` | 9 | 1 | 1 | -0.353741 | 0 |
| `39b3cc66` | 10 | 1 | 1 | -0.919859 | 0 |
| `39b3cc66` | 11 | 2 | 2 | 1.157923 | 0 |
| `39b3cc66` | 12 | 6 | 8 | 0.219223 | 1 |
| `39b3cc66` | 13 | 14 | 14 | 0.870386 | 2 |
| `39b3cc66` | 14 | 3 | 3 | 0.108226 | 0 |
| `39b3cc66` | 15 | 11 | 11 | 0.561390 | 4 |
| `39b3cc66` | 16 | 1 | 1 | -0.544319 | 0 |
| `39b3cc66` | 17 | 4 | 5 | 0.951320 | 3 |
| `39b3cc66` | 18 | 1 | 1 | -0.728006 | 0 |
| `39b3cc66` | 19 | 2 | 2 | 0.265330 | 0 |
| `39b3cc66` | 20 | 1 | 1 | -0.679884 | 0 |
| `39b3cc66` | 21 | 1 | 1 | 0.000000 | 2 |
| `39b3cc66` | 22 | 1 | 1 | -7.775913 | 0 |
| `39b3cc66` | 23 | 1 | 1 | -20.395783 | 0 |

## Unmatched decisions: scoring evidence

### 3e0c866a, step 2

Recorded explanation: Create a rocket that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [0, 5], 'to': [1, 5]}`. Agent: `{'type': 'swap', 'from': [2, 0], 'to': [2, 1]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.333333 | 0.666667 | -0.226719 |
| `v2_aimed_create` | 2.000000 | 1.666667 | 0.118493 |

### 3e0c866a, step 3

Recorded explanation: Clear obstacles with a special item

Human: `{'type': 'activate', 'at': [2, 5]}`. Agent: `{'type': 'swap', 'from': [2, 0], 'to': [2, 1]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_aimed_create` | 0.000000 | 1.666667 | -0.592467 |
| `v2_special_create` | 0.000000 | 1.000000 | -0.442897 |
| `v2_special_hits` | 1.000000 | 0.000000 | 0.073776 |
| `v2_finish` | 1.000000 | 0.666667 | 0.226719 |
| `v2_clear_opportunity` | 0.400000 | 0.150000 | 0.240738 |

### 3e0c866a, step 5

Recorded explanation: Before activating a special item, don't miss a good opportunity

Human: `{'type': 'swap', 'from': [4, 5], 'to': [5, 5]}`. Agent: `{'type': 'swap', 'from': [3, 1], 'to': [4, 1]}`. Human rank: 6.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_clear_opportunity` | 0.150000 | 0.400000 | -0.240738 |
| `v2_special_hits` | 0.000000 | 1.000000 | -0.073776 |

### 3e0c866a, step 8

Recorded explanation: Clear obstacles with a special item

Human: `{'type': 'activate', 'at': [4, 1]}`. Agent: `{'type': 'swap', 'from': [1, 3], 'to': [1, 4]}`. Human rank: 6.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_clear_opportunity` | 0.300000 | 0.450000 | -0.144443 |
| `v2_approach_color` | 0.000000 | 1.000000 | -0.125768 |

### 3e0c866a, step 9

Recorded explanation: Clear obstacles with a special item

Human: `{'type': 'activate', 'at': [1, 3]}`. Agent: `{'type': 'swap', 'from': [1, 3], 'to': [2, 3]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_approach_color` | 0.000000 | 1.000000 | -0.125768 |

### 3e0c866a, step 10

Recorded explanation: Generate a special item

Human: `{'type': 'swap', 'from': [1, 1], 'to': [2, 1]}`. Agent: `{'type': 'swap', 'from': [2, 2], 'to': [3, 2]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.000000 | 0.333333 | -0.226719 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.118493 |
| `v2_clear_opportunity` | 0.200000 | 0.150000 | 0.048148 |

### 39b3cc66, step 1

Recorded explanation: Generate a special item

Human: `{'type': 'swap', 'from': [7, 1], 'to': [8, 1]}`. Agent: `{'type': 'swap', 'from': [8, 2], 'to': [9, 2]}`. Human rank: 4.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_aimed_create` | 0.000000 | 2.000000 | -0.710960 |
| `v2_clear_opportunity` | 0.450000 | 0.150000 | 0.288886 |

### 39b3cc66, step 3

Recorded explanation: Clearing a lot of tiles may create a better opportunity / Clearing a lot of tiles may create a combo item with a near power-up

Human: `{'type': 'swap', 'from': [7, 4], 'to': [8, 4]}`. Agent: `{'type': 'swap', 'from': [8, 3], 'to': [9, 3]}`. Human rank: 7.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_owl` | 0.000000 | 0.333333 | -0.812711 |
| `v2_fallback_hits` | 0.666667 | 1.000000 | -0.180626 |
| `v2_special_hits` | 0.000000 | 1.000000 | -0.073776 |
| `v2_finish` | 0.666667 | 0.000000 | 0.453438 |

### 39b3cc66, step 6

Recorded explanation: Clearing a lot of tiles may create a better opportunity

Human: `{'type': 'activate', 'at': [10, 4]}`. Agent: `{'type': 'swap', 'from': [10, 3], 'to': [10, 4]}`. Human rank: 4.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| Equal weighted scores; seeded tie-break decides | | | 0 |

### 39b3cc66, step 11

Recorded explanation: Create a rocket that will clear a lot of obstacles

Human: `{'type': 'swap', 'from': [8, 3], 'to': [9, 3]}`. Agent: `{'type': 'swap', 'from': [6, 5], 'to': [6, 6]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_owl` | 0.000000 | 0.333333 | -0.812711 |
| `v2_finish` | 0.000000 | 0.333333 | -0.226719 |
| `v2_aimed_create` | 2.000000 | 2.333333 | -0.118493 |

### 39b3cc66, step 12

Recorded explanation: Activate rocket or tnt to clear obstacles

Human: `{'type': 'swap', 'from': [9, 3], 'to': [9, 4]}`. Agent: `{'type': 'swap', 'from': [8, 1], 'to': [9, 1]}`. Human rank: 8.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_aimed_create` | 0.000000 | 2.000000 | -0.710960 |
| `v2_special_create` | 0.000000 | 1.000000 | -0.442897 |
| `v2_clear_opportunity` | 0.200000 | 0.150000 | 0.048148 |
| `v2_special_hits` | 1.000000 | 0.000000 | 0.073776 |
| `v2_owl` | 0.333333 | 0.000000 | 0.812711 |

### 39b3cc66, step 13

Recorded explanation: Clearing a lot of tiles may create a better opportunity

Human: `{'type': 'activate', 'at': [10, 3]}`. Agent: `{'type': 'swap', 'from': [7, 5], 'to': [8, 5]}`. Human rank: 14.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.000000 | 0.666667 | -0.453438 |
| `v2_special_create` | 0.000000 | 1.000000 | -0.442897 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.118493 |
| `v2_clear_opportunity` | 0.450000 | 0.300000 | 0.144443 |

### 39b3cc66, step 14

Recorded explanation: If we need to clear the board for better opportunities, this move help more as it creates a power-up

Human: `{'type': 'swap', 'from': [8, 5], 'to': [8, 6]}`. Agent: `{'type': 'swap', 'from': [9, 5], 'to': [9, 6]}`. Human rank: 3.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_finish` | 0.000000 | 0.333333 | -0.226719 |
| `v2_aimed_create` | 0.666667 | 0.333333 | 0.118493 |

### 39b3cc66, step 15

Recorded explanation: We may achieve creating a disco ball as we will be so close

Human: `{'type': 'swap', 'from': [9, 1], 'to': [10, 1]}`. Agent: `{'type': 'swap', 'from': [8, 4], 'to': [8, 5]}`. Human rank: 11.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -0.442897 |
| `v2_aimed_create` | 0.000000 | 0.333333 | -0.118493 |

### 39b3cc66, step 17

Recorded explanation: Activate rocket or tnt to clear obstacles

Human: `{'type': 'activate', 'at': [9, 2]}`. Agent: `{'type': 'swap', 'from': [7, 5], 'to': [8, 5]}`. Human rank: 5.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_special_create` | 0.000000 | 1.000000 | -0.442897 |
| `v2_aimed_create` | 0.000000 | 1.000000 | -0.355480 |
| `v2_finish` | 0.000000 | 0.333333 | -0.226719 |
| `v2_special_hits` | 1.000000 | 0.000000 | 0.073776 |

### 39b3cc66, step 19

Recorded explanation: We have a disco ball in the board, so we will focus on making a combo with the disco ball

Human: `{'type': 'swap', 'from': [6, 6], 'to': [7, 6]}`. Agent: `{'type': 'swap', 'from': [9, 5], 'to': [10, 5]}`. Human rank: 2.

| Term | Human value | Agent value | Contribution difference (human − agent) |
|---|---:|---:|---:|
| `v2_clear_opportunity` | 0.150000 | 0.400000 | -0.240738 |
| `v2_special_hits` | 0.000000 | 0.333333 | -0.024592 |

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

## Ten-seed game evaluation

Run `20261122T235228852561Z`, Kingdom 69, `train-001` through `train-010`,
100-move limit, environment 0.10.0, policy `human-rationale-v2.2.3`.
Both configurations won all 10 games, with no errors or timeouts.

| Metric | Initial V2.2.3 weights | Fitted weights |
|---|---:|---:|
| Mean moves to win | 51.40 | 58.20 |
| Decision seconds per move | 0.1051 | 0.0900 |

The fitted candidate used fewer moves on 2 seeds, the same moves on 0, and more moves on 8. Its mean cost increased by 6.8 moves (13.2%).

| Seed | Initial moves | Fitted moves | Fitted minus initial |
|---|---:|---:|---:|
| train-001 | 53 | 69 | +16 |
| train-002 | 47 | 66 | +19 |
| train-003 | 52 | 53 | +1 |
| train-004 | 68 | 61 | -7 |
| train-005 | 52 | 71 | +19 |
| train-006 | 48 | 53 | +5 |
| train-007 | 58 | 70 | +12 |
| train-008 | 47 | 42 | -5 |
| train-009 | 42 | 43 | +1 |
| train-010 | 47 | 54 | +7 |

Conclusion: this exact-action imitation fit did not improve game completion efficiency. Human actions are imperfect labels and equivalent outcomes remain separate action identities in the fit. Keep the initial weights; do not install this candidate. These ten train seeds are a development comparison, not a held-out final test.
