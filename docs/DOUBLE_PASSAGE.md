# Double Passage

Original project level, not a copy of a published one. Selection: `double-passage`;
environment version 0.14.0. Definition: `levels/reference/double-passage.json`, read by
the normal level loader. It adds no mechanics.

```text
VVI...IVV    V vase (1 hit, falls)
VVI.R.IVV    C crate (2 layers, does not fall)
VIIYBGIIV    I ivy over a playable tile
IIRGBYRII    . absent
CGBRYBGRC    R Y G B  red, yellow, green, blue
CYRBGYRBC
..GRYBG..
..YBGRY..
...GYB...
```

9x9, 32 moves, four tile colors. Goals: 10 vases, 12 ivy, 4 crates.

The visible opening is the same for every seed. The colors under the ivy and all refills
depend on the seed. The opening has no ready match. Zero-based opening swaps include
`[4,2]-[4,3]` (touches the left ivy), `[4,6]-[4,7]` (touches the right ivy),
`[4,4]-[4,5]`, `[5,2]-[5,3]` and `[5,4]-[5,5]`.

## Compare older agents with the live LLM agent

Run from the repository root. Both commands use seed `double-passage-001` and 32 moves.
The evaluator's default is 100 moves, so keep `--move-limit 32`.

```sh
# Older agents: no model calls
python3 scripts/evaluate.py --levels double-passage --seed-prefix double-passage --seed-count 1 \
  --move-limit 32 --timeout 900 \
  --agents random greedy prior planning human-v1 human-v2 human-v2.2 human-v3 human-v3.4

# Live llm-v2: paid, normally 1-2 model calls per move
python3 scripts/play_llm_v2.py --level double-passage --seed double-passage-001 \
  --move-limit 32 --max-decisions 32 --memory <learning run directory>
```

`--agents llm-v2` in the evaluator is not the live agent: that path never calls a model, and its
rows are labelled `llm-v2-fallback`.

Compare `status`, moves used and cleared goals: `episodes.jsonl` of the evaluation against
`summary.json` of the LLM game (`status`, `decisionsMade`, `observation.goals`). If `stopped`
is not null, the LLM game ended early and is not a loss. The same seed gives the same opening
and hidden tiles; refills differ as soon as the moves differ, so one seed is only an example.
