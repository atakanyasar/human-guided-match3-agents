# Headless agent evaluation

Run from the repository root (no server/browser required):

```sh
python3 scripts/evaluate.py
python3 scripts/evaluate.py --split train --levels royal-kingdom-64 royal-kingdom-69 --agents random greedy prior
```

The default is a one-seed smoke check for all four agents on Kingdom 64. Candy 46
is too easy to separate agents, so it runs only when named with `--levels`;
earlier Candy 46 results and replays stay available.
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

## LLM agents run as their fallback here

This runner never calls a model and never loads a learned memory. `--agents llm-v1`
and `--agents llm-v2` therefore measure the deterministic evidence ranking, not the
live agents. Their rows are labelled `llm-v1-fallback` and `llm-v2-fallback`; the
registry id stays in `policyAgent`, so replay works as before. Each episode records
`decisionSources`, each summary row `decisionSource` (`policy` or
`evidence-fallback`), and the manifest adds an `evidenceFallback` note. Runs made
before this change keep the plain `llm-v2` label, but are also fallback results.

To compare the live agent or two learned memories, play the same level and seed with
each arm and compare the `summary.json` files (paid model calls):

```sh
python3 scripts/play_llm_v2.py --level royal-kingdom-48 --seed pair-001 --memory baseline
python3 scripts/play_llm_v2.py --level royal-kingdom-48 --seed pair-001 --memory <learning run>
```

There is no batch runner for live games. One pair of games is an example, not a result.

`--levels` accepts every level the engine can play: the built-in ones and each
`levels/reference/*.json` file with a `runtime` section, so a new reference level
needs no edit in the runner.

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

## Compare a fitted parameter candidate

Add a named parameter variant without editing the live agent:

```sh
python3 scripts/evaluate.py --agents human-v2 \
  --variant human-v2-fitted=human-v2=output/weight-tuning/RUN_ID/candidate.parameters.json \
  --levels royal-kingdom-69 --split train --move-limit 100 --timeout 900
```

Both entries run the same seeds and environment in one run. The manifest freezes
variant parameters and their hash. Episode rows distinguish the display identity
(`agent`) from the registered implementation (`policyAgent`); decision replay uses
the implementation with the saved parameters. Results appear as separate rows in
the existing results UI. Historical environment runs are not substitutes for a
fresh baseline in the same comparison.

## Show existing paired runs in one comparison

`python3 scripts/compare_evaluations.py --source RUN_A:AGENT_A --source RUN_B:AGENT_B --seed-count 10 --title "Comparison"`

This creates a new derived run; original artifacts are unchanged. It selects
completed shared seeds, verifies matching engine hashes, environment metadata and
move budgets, retains original episode provenance, and recomputes the summary.
The results page lists the comparison by title. Times from separate runs remain
approximate. Decision inspection still uses saved policy IDs and parameters.
