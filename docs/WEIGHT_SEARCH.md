# V3 weight search

Search every active V3 score weight from the previously selected candidate.

```sh
python3 scripts/search_weights.py --output output/weight-tuning/v3-all-weights --initial-parameters output/weight-tuning/v3-coordinate-search/current-parameters.json --weights all --starts current --levels royal-kingdom-64 royal-kingdom-69 --seed-count 2 --workers 4 --rounds 2 --status-file match3/tuning-status.json
```

All 23 active weights are varied, including inherited V2 terms and preparation terms. The permanently zero v2_setup feature and unused inherited configuration keys are excluded. Thresholds remain fixed. An initially zero weight can increase because step size uses the larger of its initial value, original V3 default, and one, then halves each round.

Each candidate runs the same two seeds on each level, with a 100-move limit. Four independent episodes run concurrently. Coordinate updates remain sequential. Failures rank before mean moves, with failures charged 100 moves. Only strict improvements are accepted. The unchanged incumbent value is skipped.

Episode records are saved after each completion. Repeating the same command resumes interrupted stages when configuration/code hashes match. There is no feature cache or parameter-combination cache. Only one process should write a run directory or status file.

The run exports search.json, current-parameters.json and heatmap.html. The live tuning page refreshes every five seconds. Timing includes resumed elapsed time. Remaining time is an upper estimate based on the current session completion rate.

Heatmap rows show conditional coordinate trials with surrounding weights fixed to that stage's incumbent. Independent validation on more seeds is required before selecting live parameters.

## Random search with fresh paired seeds

```sh
python3 scripts/search_random_weights.py --output output/weight-tuning/v3-random-paired --initial-parameters output/weight-tuning/v3-coordinate-search/current-parameters.json --seed-count 4 --workers 4 --minutes 30
```

Every comparison generates four new seeds per level. Incumbent and challenger share those seeds. Both are reevaluated, so stale scores from another batch never decide acceptance. Seed prefixes include a unique run ID and comparison index. All seeds and episode actions are retained.

Pick one active coordinate and a positive or negative direction at random. Initial step is 20% of the larger of the current magnitude, original default magnitude and one. Weights remain nonnegative. An accepted change continues along the same coordinate and direction with a 1.5x step on the next fresh batch. A rejection returns to random coordinate/direction selection.

Compare each level separately by failure count first, then mean moves with failures charged 100. Accept only when neither level regresses and at least one improves. This is a sample-based acceptance rule. Different batches have different difficulty, so compare columns within a row.

The wall-clock budget includes episode evaluation. Four episodes run concurrently. Remaining time caps each worker timeout. Queued episodes skip execution after the deadline. A partial comparison at the deadline is saved and never accepted. Export current-parameters.json holds the last accepted candidate. The live page shows time remaining and separate per-level before/after scores. Re-running the command after completion does not grant an additional budget.

There is no feature cache. Search episodes are available through the tuning decision explorer. Validate the final candidate on additional seeds before adopting it.

### Independent confirmation before acceptance

Each challenger must pass screening on four fresh seeds per level, then a second paired comparison on six additional fresh seeds per level. The incumbent is reevaluated on those same six seeds. Each phase must independently meet the per-level non-regression and strict-improvement rule. Only then are current weights and momentum updated. Confirmation seeds use a separate namespace. The UI labels which phase rejected a challenger and shows the phase's seed count.

The --confirmation-seeds option defaults to six. A wall-clock cutoff during confirmation retains the incumbent. Earlier accepted checkpoints remain recorded as historical results from their original protocol.

## Decision screening

The random search accepts --agent human-v3.4 and --decision-screen.
The optional screen compares incumbent and candidate on two fresh initial boards
per level before full games. It scores each board once and reweights the additive
contributions in memory, including seeded tie breaking. No persistent feature
cache is used. Unchanged candidates are recorded in skippedCandidates and consume
no full-game evaluations. Screening can miss improvements that only affect later
states. Keep it disabled for an exhaustive candidate comparison. Full evaluation
retains paired fresh seeds, separate level objectives and six-seed confirmation.

Random proposals now start at 20% of max(abs(current weight), abs(default weight), 1). This gives zero weights a nonzero exploratory step. Confirmed improvements retain the same coordinate and direction with a 1.5x step multiplier.

Acceptance now uses equal-weight mean relative move improvement across levels. A 5% reduction and a 1% increase yield a positive 2% average improvement. A candidate cannot increase failures on either level. Screening and fresh confirmation each apply this rule independently.

Move tradeoffs require total percentage improvement at least three times total percentage regression. Each percentage uses its incumbent level mean. Any increased failure count rejects the candidate; fewer failures take priority. Both screening and confirmation use this rule.

When both level means and failure counts are unchanged, random search retains the coordinate and direction and multiplies its distance from the incumbent by 1.5. It continues until results differ or the time budget ends. A negative proposal that reaches zero stops expanding. Each comparison still uses fresh paired seeds.

## Continuations from human states

Run scripts/evaluate_saved_states.py --episode EPISODE_ID --variant LABEL=PARAMETERS_JSON.
It selects up to ten human-annotated before-states, verifies their recorded trajectory
including linked continuations, and starts each variant from an independent copy
of the exact same board and RNG. The default remaining budget is 100 moves.
Results are incrementally written under output/state-evaluations, with full
parameters, hashes, actions, reasons and per-feature spread across legal actions.
Zero spread means that weight cannot change the ordering on that starting board.
States from one episode are correlated. Use this as a development evaluation and
verify selected parameters on independent full games. The random full-game search
is a separate process; this command does not change its acceptance data.
