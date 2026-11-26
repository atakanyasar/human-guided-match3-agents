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
