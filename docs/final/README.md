# CMPE 492 final report and poster

- [Final report (PDF)](report.pdf)
- [Project poster (PDF)](poster.pdf)

Build the poster with XeLaTeX or Tectonic from this directory, or upload `poster.tex` and its figures to Overleaf.

Continuation of `docs/midterm/report.tex`, which is left unchanged as the
historical midterm deliverable. Chapter order follows the course
`report-template.tex`.

Build from the repository root with either:

```sh
tectonic docs/final/report.tex
```

or from this directory with a standard TeX installation (run twice for the
table of contents):

```sh
pdflatex report.tex
pdflatex report.tex
```

The bibliography is inline (no BibTeX). All diagrams are TikZ in the same
source. On Overleaf, upload `report.tex` as `main.tex` plus `figures/`.

## What changed from the midterm

- Methodology split into Track A (rationale-guided scoring code + paired weight
  search) and Track B (LLM player with versioned strategy memory and post-game
  learning).
- Added: risk table, use case / ER / sequence / module /
  deployment diagrams, learning-loop figure, Deployment section (build, user and
  system manual), expanded Related Work (ReEvo, Reflexion, ExpeL, Voyager,
  Match-3 playtesting), Results tables and Lessons.

## Sources of the numbers (local artifacts)

| Table | Source |
| --- | --- |
| K69 training, 10 seeds | `docs/research/advisor-experiments-2026-11-24.md` |
| Held-out K64/K69, 20 seeds | `output/evaluations/20261130T232852630636Z/summary.json` |
| Kingdom 48 pilot | `docs/research/llm-v2-claude-pilot-2026-12-11.md` |
| Locked Aqueduct V2.12 vs mechanics-only | `output/llm-v2-games/202612{13,14}*` and `output/llm-mechanics-only-games/`, seeds 006, 007, 010–019 |
| Owl Stairs, 10 seeds | `output/evaluations/20261220T164957006064Z-owl-stairs-gated-retry/paired-results.csv` |
| Rationale ablation | `output/evaluations/20261217T153443211684Z-rationale-ablation/results.md` |
| Human-decision diagnostics | `output/llm-v2-learning/all-human-opportunity-iteration-20261221/final.json`, `all-human-opportunity-high-20261221/progress.json`, `advisor-v222-high-20261221/summary.json` (under the same learning directory) |
| Chalice Terrace, same seed | `output/evaluations/chalice-terrace-100-cellhit-llm-pilot/`, `chalice-terrace-advisors-low-100-20261221/`, `chalice-terrace-v224-sol-low-20261221/`, `chalice-terrace-v34-current-100-20261221/` (under the same evaluations directory) |
| Final fresh-seed Chalice evaluation and second rationale ablation | `output/evaluations/final-paired-experiments-20261222/` |
| Final fresh-seed Owl Stairs and Stone Vault evaluation | `output/evaluations/final-hard-levels-20261222/` |
| V2.24 Opus pilot | `output/evaluations/chalice-terrace-v224-opus-low-20261222/v2.24/summary.json` |
| Replay verification | `backend/llm_game_replay.py` and `match3/game-replay.html` |
| Rationale counts | `data/episodes/*.json` (151 explained human decisions; 56 quick-play human moves; 4 separate strategic observations under `data/strategy_observations/`) |

Moves-to-win means are over won episodes only. Held-out heuristic decision latency is computed as the mean of per-episode decisionSeconds/movesUsed from episodes.jsonl. Citations added after the
midterm (ReEvo, Reflexion, ExpeL, Voyager, Gudmundsson et al.) should be
checked against the publishers' pages before submission.
