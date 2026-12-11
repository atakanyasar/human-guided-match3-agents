# Claude V2 pilot, 11 December 2026

V2 (`llm-strategy-v2.1`) cleared Kingdom 48 in 20 of 60 moves on seed
`pilot-001` with Claude Haiku 4.5 at low effort. It cleared 42 vases,
16 magic orbs, and 56 ivy tiles. All 20 decisions came from the model.

| Metric | Result |
| --- | ---: |
| Total decision time | 522.18 s |
| Mean / p95 decision time | 26.11 s / 46.45 s |
| Mean model / tool time per move | 25.97 s / 0.13 s |
| Model calls | 23 |
| Moves requesting additional evidence | 3 |
| Case references / action details retrieved | 6 / 5 |
| CLI-reported cost | USD 0.689394 |

Single-call moves averaged 22.44 s and two-call moves averaged 46.89 s.
The model call accounts for most of the gap to the 5 s per move target.
V2 cited the rocket preparation versus immediate creation strategy on
10 moves. Citations record strategy use as reported by the model.

The archived direct Sol run on the same level, seed and move limit won
in 15 moves at about 27.65 s per move. The model and decision pipeline
both changed between runs. This single-seed result provides a reference
for future tests with the same configuration.

```sh
python3 scripts/play_llm_v2.py --level royal-kingdom-48 --seed pilot-001 \
  --move-limit 60 --max-decisions 60
```

The [run archive](../../output/llm-v2-games/20261211T104110010222Z/) contains
each before/after board, model prompt and response, chosen action, reason,
strategy references, retrieval results, outcome and timing. It includes
`config.json`, `summary.json`, `metrics.json`, and `reproducibility.json`
with the base commit and hashes of the working-tree runtime sources.
The earlier Sol run is in
[the direct-play archive](../../output/llm-games/20261201T181945554485Z/).
