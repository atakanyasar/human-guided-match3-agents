# Learning Game Strategies from Human Reasoning

CMPE 492 research project by Atakan Yaşar, Boğaziçi University.

A Match-3 research environment that learns game strategies from human explanations and self-play. It includes weighted rule-based agents, an LLM-based player with versioned strategy memory and verification tools, and seeded gameplay evaluation.

## Project deliverables

- **[Final Report (PDF)](docs/final/report.pdf)** — methodology, implementation and experimental results.
- **[Project Poster (PDF)](docs/final/poster.pdf)** — A0 landscape poster.

The LaTeX sources are available in [docs/final](docs/final/).

## Run and check

Python 3.9+; gameplay requires no third-party dependencies.

```sh
python3 backend/server.py
python3 scripts/check.py
```

Open http://127.0.0.1:8000/. Use `--port 8001` for another port. `make run`
and `make check` provide equivalent commands. CI runs the same checks.
Python source changes require a server restart. Checks cover Python behavior,
parameters and assets, but do not replace browser UX testing.

## Play and record

Choose a level, seed and agent, then Load level. Select a legal swap or activate
a power-up, explain the choice before seeing the result, then confirm. Cancel
selection or Escape dismisses an unconfirmed move without consuming a turn.
Reasons support multiple selections, free text and reusable custom options.
Up to three agent alternatives can receive explicit rejection explanations.
Viewing recommendations may influence demonstrations and should be controlled
in experiments.

The default Classic 46 adaptation has a 9×9 board, five colors and 15 moves.
Break nine central chains; sixteen single-hit crates are intermediate blockers.
The source double jelly is omitted, so this level contains no grass. The original
obstacle pilot and two-stage curtain garden remain selectable. These are research
adaptations, not exact commercial-game simulations or calibrated difficulties.
See [rules](RULES.md) and [level provenance](docs/CANDY_CLASSIC_46.md).

## Agents

- **Prior knowledge**: weighted first-effect estimates, authored without demonstrations.
- **Greedy**: immediate affected tile count.
- **Random**: seeded random ranking of legal actions.
- **Planning**: independently sampled two-ply search with beam-limited continuations;
  falls back to prior scoring while cells are hidden.

Agent changes apply on Load/Restart. Numeric parameters are frozen per episode;
new episodes reload them. Policy logic changes require a new policy ID, while
parameter-only changes are distinguished by SHA-256 hash. Initial weights are
unoptimized; comparative win rates have not been established.

## Storage

New episodes use **schema v2** in `data/episodes/<episodeId>.json`: episode-level
metadata and agent configuration, one grid per state, and decisions referencing
before/after state IDs. Reasons are separate from observations. Rankings retain
scores and contributions without duplicate sensor dumps. Atomic writes roll back
moves on failure; step indices reject duplicate submissions.

Export returns all records on disk. Consumers inspect each episode's schemaVersion;
legacy v1 files are supported without migration. Refresh/restart creates a new
episode; unfinished sessions cannot be resumed. Custom options live separately
in `data/reasons.json`. Local records and exports are ignored by Git.

Pin Python/environment versions, seed, action sequence, policy revision and
parameter hash for reproducibility. Cross-version trajectories are not guaranteed.

## Layout and guides

```text
backend/
  match3.py            Environment rules and resolution
  mechanics/           Shared column damage and item gravity/collection
  level_loader.py      Reference layout data and historical metadata
  server.py            Browser API, sessions and persistence
  recording.py         Compact disk serialization
  reasons.py           Explanation vocabulary
  agents/match3/
    prior_v1/          Prior policy and parameters
    greedy_v1/         Greedy policy and parameters
    random_v1/         Random policy and parameters
    planning_v1/       Planning policy, frozen prior and parameters
    human_v1/          Human V1 policy, frozen prior and parameters
    human_v2/          Human V2 policy and parameters
    helpers.py         Stable engine-facing sensors
    registry.py        Selectable agents
    config.py          Parameter validation and hashing
match3/                Browser UI and SVG artwork
levels/                Playable layouts and source reference
scripts/               Repeatable developer tools
tests/                 Automated tests
docs/                  Technical guides, research notes and LaTeX report
output/pdf/report.pdf  Compiled midterm report
data/                  Local research records (ignored)
```

- [Agent development contract](docs/AGENT_API.md)
- [Environment interface](docs/ENVIRONMENT_API.md)
- [Initial research proposal](docs/research/initial-proposal.md)
- [Advisor update, 9 November](docs/research/advisor-update-2026-11-09.md)
- [Midterm source and build instructions](docs/midterm/README.md)

Research notes and the midterm report describe dated checkpoints. The current
implementation and API guides are authoritative for runtime behavior.

## Evaluate agents

```sh
python3 scripts/evaluate.py
```

Runs a one-seed headless smoke comparison of all four agents; JSON/CSV results
are written to a new `output/evaluations/` directory. No human records are written.
See [evaluation protocol and commands](docs/EVALUATION.md) for seed splits,
metrics, timeout handling and interpretation limits.

Reason menus contain only user-saved explanations, without built-in suggestions.
After a move is successfully persisted, the server automatically saves nonempty
free-text reasons and alternative notes to the reusable vocabulary and returns
the refreshed options. A vocabulary write failure is reported without replaying
the move. Duplicate text is reused
case-insensitively. The separate save button can save a reason without playing.

Export all records writes a timestamped JSON snapshot into `output/exports/`
on the server computer and shows its absolute path. It does not start a browser
download. Export is manual; per-move episode/reason persistence is automatic.

**Human rationales · v1** is the first demonstration-guided experimental agent,
kept separate from Prior. See [its source evidence and hypotheses](docs/HUMAN_AGENT_V1.md).

**Human rationales · v2 (no Prior)** is a separate rationale-only agent built
from the Level 69 demonstrations and earlier explanations. It uses bounded sampled
setup analysis. See [the detailed strategy mapping](agent-reviews/human-rationale-v2.md).

Completed evaluation episodes support **Inspect decisions**: board replay,
per-strategy score breakdown and temporary alternative-action simulations.
See [Decision explorer](docs/DECISION_EXPLORER.md).

Human agent versions own their scoring and parameter files in
`backend/agents/match3/human_v1/` and `human_v2/`. Register future versions in
`registry.py`; shared sensors stay in `helpers.py`. See [agent API](docs/AGENT_API.md).

## Fit weights to human choices

Run `python3 scripts/tune_weights.py` for an offline V2 fitting experiment.
Candidates, cached features, iteration histories and generated reports are saved
under `output/weight-tuning/`; live agent parameters are never overwritten.
See the [developer method report](agent-reviews/weight-fitting-v2-method.md) and
[first results with decision breakdowns](agent-reviews/weight-fitting-v2-results.md).

**Human rationales · v2.2** adds extensible preparation detectors over known-tile
removal and gravity, without sampled setup rollouts. It has independent parameters
and is selectable as `human-v2.2`. See [the pattern architecture and evidence](agent-reviews/human-rationale-v2.2.md).

## LLM strategy agents

**LLM strategy · v2** (`llm-v2`) lets a model choose from read-only tool
evidence framed as preparing a rocket versus creating one now, with a compact
initial prompt, bounded on-demand case/action retrieval, versioned strategies
and a two-stage training review. When selected, **Ask the LLM for a move** is
the only UI action that calls the model (Codex CLI). **LLM strategy · v1** is
kept as an experimental baseline without case/strategy learning. Both have been
tested offline with fake models only. See [v2](docs/LLM_AGENT_V2.md) and
[v1](docs/LLM_AGENT_V1.md).

`python3 scripts/llm_v2_learn.py --game-log <v2 log>` (or `--play`) runs a
bounded, resumable V2 learning iteration: seeded exploratory case selection
across decision types, Opus review with an explicit novelty decision,
validated versioned strategy edits, and adoption into the run's own memory
(`play_llm_v2.py --memory <run>`). Case-only edits are adopted. New named
strategies and refinements of existing ones are registered after structural, provenance and duplicate checks; they
are hypotheses, with no claim of improved play. On every board an engine check
labels what a strategy says as supported, conditional, contradicted or unknown
for each move, or `unverified` when no check exists. A refinement is refused when the
text it replaces has changed since the review. A held-out comparison is optional
(`--compare-registered`) and only reported. `--play --rounds N` chains N seeded games, each
using the previous round's active memory. The shipped memory stays the default
baseline. Every reviewed move (self-play or human, a human reason is optional)
first gets two blind decisions from the same model on a shared neutral view, one
without and one with strategy memory; both are saved before the Opus review
compares them with the played move (`scripts/llm_v2_paired.py`, also used by
`llm_v2_training.py --review`). With `--counterfactual`, a few boards also get up to two further
choices with the earlier moves unavailable, which the same review compares. A novel, supported tool proposal may get one bounded Tool Author
call. Independently, every learning run also makes one Tool Author call for its episode. That call
gets bounded step evidence, the tool catalog, the context schema and optional reviewer hints. It
answers no-tool, unsupported or a grounded tool. At the end of the run, gated drafts are validated
in a separate process, and the sound ones become active as extra facts for games that use this
run's memory (`--no-tool-activation` turns it off). `python3 scripts/llm_v2_activation.py --last-runs 10`
checks drafts that earlier runs saved; `--yes` activates them in a new run. The model calls happen only in the training scripts. Browser games make no implicit
model calls; the only browser calls are explicit "Ask the LLM" clicks. Runs are
browsable at `/learning.html`; see
[learning orchestration](docs/LLM_AGENT_V2.md#learning-orchestration-scriptsllm_v2_learnpy).
`python3 scripts/llm_v2_advisor_eval.py` (opt-in, paid; `--dry-run` makes no call) evaluates the
experimental **advisor flow `llm-strategy-v2.22`** on the 77 human-opportunity cases. In it, a
short-term and a long-term advisor each propose candidate moves, and the Player chooses any legal
action. The default player stays v2.21. See
[the advisor flow](docs/LLM_AGENT_V2.md#experimental-advisor-flow-llm-strategy-v222-opt-in).
`python3 scripts/llm_v2_advisor_eval_v223.py` runs the follow-up **`llm-strategy-v2.23`** the same way,
in its own output directory. It adds engine move facts and human trade-offs for every role, and the
Player reviews each suggested move once, on its own facts. See
[v2.23](docs/LLM_AGENT_V2.md#experimental-advisor-flow-llm-strategy-v223-opt-in).
`/human-data.html` browses every saved human decision state and strategic observation, read-only.
It draws the saved board directly and shows the human reasons. It marks dataset tags (case,
duplicate, unmeasured, excluded) and shows the saved model answers of the
`all-human-opportunity-iteration-20261221` rounds. It uses `GET /api/human-data` and
`GET /api/human-data?id=…&round=N` (`backend/human_data.py`), makes no model call and writes
nothing.

`python3 scripts/llm_v2_discover.py --case <episode>:<step>` (or `--max-cases N`
for a seeded selection across reason types, or `--all-cases` for every unique
replayable decision; add `--list-pool` to preview its size) runs a bounded, resumable
**human-reason discovery** experiment on recorded human decisions. For each
case, two blind decisions with the same model and a shared neutral prompt are
made, one without and one with strategy memory. Both are saved before a third
call reveals the human move and reason. That call recommends keeping the
example, proposing a rule or requesting a tool. Each run then makes one independent
Tool Author call over the selected decisions (`--no-tool-author` turns it off).
When the run finishes, its new and refined strategies are registered in a new memory version
without any further model call (`registration.json` names it). Use
`--research-only` to skip that, for example for historical comparisons. A sound tool draft is
activated for that memory in the same way as after a learning run. Inputs the tools cannot provide yet are
listed in `missing-sensors.json`. See
[human-reason discovery](docs/LLM_AGENT_V2.md#human-reason-discovery-scriptsllm_v2_discoverpy).

`python3 scripts/llm_v2_ingest.py --discovery <run>` does the same registration for
an older or research-only discovery run, without a model call. Add
`--compare-registered --held-out-episode <episode>[:<step>]` to also report a
comparison (paid calls; `--plan` stops before them). `--retry-pending <older run>`
registers refinements that an older run left pending. Continue playing with that memory using
`llm_v2_learn.py --play --rounds N --parent-memory <ingest run>`. See
[from human discovery to learned memory](docs/LLM_AGENT_V2.md#from-human-discovery-to-learned-memory-scriptsllm_v2_ingestpy).

`python3 scripts/llm_v2_prompt_improve.py --discovery <run>` (or `llm_v2_discover.py ...
--improve-prompts`, opt-in) asks where a human rationale is lost between the Reviewer,
Strategy Generator, Tool Author and Player. It makes at most three small changes, one per
iteration, to bounded, versioned prompt overlays, never to source. Scores count the human-stated
opportunity, blocker, continuation and tradeoff that a role recognises, not move agreement.
Development and holdout boards are disjoint; the holdout is checked once, and the overlay is
promoted only without regression. A measurement request goes to the episode Tool Author (one
call, development boards only); a sound draft is validated and activated in the run's memory.
Use the result with `--memory` / `--parent-memory <run>`. See
[prompt improvement](docs/LLM_AGENT_V2.md#prompt-improvement-after-human-training-scriptsllm_v2_prompt_improvepy).

## Pending research experiments

[Advisor suggestions and V3 planning — 24 November 2026](docs/research/advisor-experiments-2026-11-24.md)
records the proposed critique of demonstrations, ten hidden-reference rationale
inferences and ten new-case rationale generations. These experiments remain
pending; manual LLM prompting is retained.

**Kingdom 64** is available as a separate research adaptation: three shrinking
columns, 34 lanterns, four falling turtles and 30 playable moves. See
[layout, verified rules and adaptation limits](docs/KINGDOM_64.md).

**Double Passage** (`double-passage`) is an original 32-move level with vases, ivy and
crates. See [layout and agent comparison commands](docs/DOUBLE_PASSAGE.md).

**Locked Aqueduct** (`locked-aqueduct`) is an original 25-move level meant to be harder: crate
gates, ivy-sealed vases and a stone. See [layout, routes and tuning](docs/LOCKED_AQUEDUCT.md).

**Stone Vault** (`stone-vault`) is an original 14-move level: a crate ring, ivy-sealed vases and
a cross of five stones that only blasts reach. Its fixed opening offers 13 swaps that trade
immediate progress against aligned power-ups. In a 10-seed pilot Greedy won 5/10 and Prior 8/10
games; this is not a calibrated difficulty. See [stages, opening and pilot](docs/STONE_VAULT.md).

**Owl Corridor** (`owl-corridor`) is an original 15-move level: play starts in a three-column
corridor walled by crates, and side chambers hold vases and persistent birdhouses that release
owls. In a 10-seed pilot Greedy won 2/10 and Prior 8/10 games; this is not a calibrated
difficulty. See [structure, opening and pilot](docs/OWL_CORRIDOR.md).

**Birdhouse Ridge** (`birdhouse-ridge`) is an original 20-move level: play opens from a band
along the bottom edge, with a falling vase hopper on the left and a diagonal crate ridge leading
to a birdhouse corner on the right. In a 10-seed pilot at 20 moves Greedy won 4/10 and Prior
8/10 games; this is not a calibrated difficulty. See [structure, opening and pilot](docs/BIRDHOUSE_RIDGE.md).

**Owl Stairs · user layout** (`owl-stairs`) is transcribed from a user-supplied screenshot:
9x11, 26 moves, 22 metal boxes (hit only by power-ups), 22 vases and 35 owls from seven birdhouses, with play starting in
three columns. The budget is not checked with agents yet. See [layout and limits](docs/OWL_STAIRS.md).

Live gameplay defaults to `latest` (currently Human V3.4). The alias is
resolved centrally by `LATEST_AGENT` in the registry. Saved games retain their
board/RNG when their suggestion agent is upgraded; the configuration change is
recorded in a linked continuation. Explicit older agents remain selectable for
comparisons and historical evaluations.
