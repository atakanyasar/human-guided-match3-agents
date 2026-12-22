# Learning Game Strategies from Human Reasoning

CMPE 492 research project by Atakan Yaşar, Boğaziçi University.

Advisor: Birkan Yılmaz

This project explores how AI agents can learn reusable game strategies from human explanations and improve them through self-play, using Match-3 as a research environment.

## Project deliverables

- [**Final Report (PDF)**](docs/final/report.pdf)
- [**Project Poster (PDF)**](docs/final/poster.pdf)
- [**Poster Presentation (Video)**](docs/final/poster-presentation.mp4)

[LaTeX sources](docs/final/)

## Approach

- **Human-guided learning** collects player moves, explanations and rejected alternatives.
- **Rule-based agent** translates strategic knowledge into weighted scoring rules and tunes the weights through paired evaluations.
- **LLM-based agent** uses a versioned strategy memory and tools that verify opportunities on the board. Post-game review can refine strategies and develop new tools.

## Results

All three agents won every game in the final evaluation on six shared seeds across three levels.

| Agent | Mean moves to win |
|---|---:|
| Mechanics-only LLM | 21.17 |
| Rule-based (V3.4) | 15.83 |
| LLM-based (V2.24) | **12.17** |

The LLM-based agent used 42.5% fewer moves than the mechanics-only baseline and 23.2% fewer than the rule-based agent.

## Run locally

Requires Python 3.9 or later.

```sh
python3 backend/server.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) to play, record explanations, view human data and inspect game replays. Rule-based gameplay uses the Python standard library. LLM agents require an installed and signed-in Claude or Codex CLI.

Run tests with:

```sh
python3 scripts/check.py
```

## Documentation

- [Game rules](RULES.md)
- [Agent API](docs/AGENT_API.md)
- [LLM architecture and training](docs/LLM_AGENT_V2.md)
- [Evaluation](docs/EVALUATION.md)
