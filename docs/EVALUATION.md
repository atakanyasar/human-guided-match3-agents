# Headless agent evaluation

Run from the repository root (no server/browser required):

```sh
python3 scripts/evaluate.py
python3 scripts/evaluate.py --split train --levels candy-46-royal pilot --agents random greedy prior
```

The default is a one-seed smoke check for all four agents on Classic 46.
Use `--timeout 180` to bound each episode. Timeout/error episodes are reported,
not silently dropped; any such episode makes the command exit nonzero. Each
worker is isolated and terminated after its episode. This runner never creates
human rationale records or changes existing data.

`evaluation/seeds.json` defines disjoint smoke, training, validation and test
seeds. This is an initial small seed set, not a statistically sufficient benchmark.
Tune on training, select on validation, and reserve test for final evaluation.
All agents receive the same level/seed pairs. Different actions consume random
numbers differently, so this does not guarantee identical subsequent refill tiles.
All layouts are currently known: a held-out seed is not a held-out level.

Results go to a fresh `output/evaluations/<timestamp>/` directory, or a new
`--output` directory. Existing directories are never overwritten:

- `manifest.json`: split, seeds, options, code revision/dirty status, source hashes,
  Python/platform and timeout. Preserve the source revision/patch as hashes alone
  cannot recover modified source.
- `episodes.jsonl`: incrementally flushed results with action sequence, goals,
  policy identity/configuration, elapsed/decision seconds and simulation calls.
- `summary.json` / `summary.csv`: per-agent/level means, attempted/completed counts,
  errors, timeouts and win rates with both denominators.

Goal progress is cleared goal objects / total goal objects. Partial damage to an
uncleared multi-layer object is not counted. Remaining moves are averaged only
on wins. Simulation counts refer to full sampled transitions reported by agents;
first-effect feature calculations are not included. Timing also measures that
feature-analysis cost. Planner and non-planners have different natural budgets:
these results are not an equal-compute comparison. Confidence intervals and
paired significance analysis remain future additions; do not draw strength
conclusions from the smoke run.

## Browser results panel

Open http://127.0.0.1:8000/results.html with the local server running, or follow
Evaluation results from the game. Select a run and level, refresh artifacts,
inspect per-agent charts/tables and expand episodes for action/error details.
Download JSON includes the selected run's manifest and episodes. The panel is
read-only; it does not launch benchmark processes. In-progress runs show flushed
episodes; aggregate charts appear after the runner writes its summary.

Moves to win is the primary presentation metric: `meanMovesToWin` and
`bestMovesToWin` include wins only. Mean moves used across all completed episodes
remains available separately. The dashboard derives win-only values directly
from episode records, so older runs work without rewriting their artifacts.
Always interpret win-only speed alongside success rate; a rare easy win does not
establish that an agent is better. No wins is displayed explicitly, never as zero
moves. Lost episodes show moves consumed and are labeled not finished.

Evaluation episodes now default to 100 moves, independent of the interactive
level's budget. Change with `--move-limit 100` (positive integer). The manifest
records moveLimit; completed episodes record both moveLimit and originalMoveLimit.
Timeout rows also record the requested moveLimit. Previous results retain their
original budgets and should not be compared as identical configurations. This
is an experimental budget override, not a change to the engine or level files.
The wall-clock timeout still applies independently.
