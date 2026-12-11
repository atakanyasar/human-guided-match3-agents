> Status, 11 December 2026: v1 is retained as an **experimental baseline**
> without case/strategy learning, for isolating that contribution against
> [v2](LLM_AGENT_V2.md). It is not developed further; v2 does not import it.
>
> Runtime update, 10 December 2026: evaluation and training now default to
> Codex CLI with gpt-6.1-sol and low reasoning. ClaudeModel remains available
> for compatibility. Codex uses an isolated temporary directory, ignores user
> configuration, disables shell/unified execution and web search, and rejects
> tool-execution events. A one-decision smoke test took 6.286 seconds including
> tool processing. This is not a multi-state latency benchmark.
>
# LLM strategy agent · v1 (tool-assisted)

A selectable Match-3 agent (`llm-v1`, policy `llm-strategy-v1`) in which a Claude
model chooses one move **primarily from structured evidence produced by
executable Python tools**, rather than from raw board pixels or deep search. This
guide is written for an engineer extending or operating the agent. It states
explicitly what is implemented and operational versus what is deferred.

The agent is self-contained under `backend/agents/match3/llm_v1/` and reuses the
stable sensors in `helpers.py`. It never imports or edits other agent versions,
and it changes no game rules.

## Why this design

Two paths exist so that the frontend and evaluation stay cheap while real model
decisions remain available on demand:

- **Evaluation / snapshot path** (`policy.recommend_llm_v1`) — deterministic,
  read-only, and **never calls the model or simulates**. It runs the tools,
  ranks candidates with a transparent evidence score, and consults a decision
  cache read-only. Server snapshots hit this path, so rendering a board frame is
  free and cannot trigger a CLI call.
- **Explicit decision path** (`policy.decide`) — builds the prompt, calls the
  Claude CLI exactly once, validates the choice, and records it. Used only by
  the CLI runner and the explicit `/api/llm-decide` endpoint.

## Components

| File | Role | Status |
| --- | --- | --- |
| `policy.py` | Two entry points (`recommend_llm_v1`, `decide`) plus `build_prompt`; ranking, fingerprints, cache wiring. | Operational |
| `tools.py` | Turns engine state into explicit JSON evidence on a private copy; bounded candidate list; no score leakage to the model. | Operational |
| `detectors.py` | Frozen, validated strategy detectors (immediate effect, obstacle finish, power-up creation/reach, color ball, combination, preparation). Pure functions over sensor output. | Operational |
| `memory.py` + `strategy_memory.json` | Deduplicated strategy memory with provenance and `verified`/`hypothesis` labels. Read-only at runtime; append-only growth in training. | Operational |
| `prompt.py` | Compact prompt builder and strict response parser/validator. | Operational |
| `model.py` | Claude CLI adapter (`ClaudeModel`), read-only by construction. | Operational |
| `decision_cache.py` | Process-local memo of explicit decisions keyed by immutable state/config. | Operational |
| `proposals/` | Staging area for drafted / model-generated detector tools (never loaded at evaluation). | Operational |
| `codegen.py` | Training-only authoring prompt builder and strict generation parser. | Operational |
| `plugins.py` | AST gate (static lint, not a sandbox), source fingerprints, and loading of frozen, manifest-approved plugins at evaluation. | Operational |
| `approved/` + `approved_manifest.json` | Reviewed, frozen detector plugins pinned by source fingerprint; the only extension loaded at evaluation. | Operational (empty until promotion) |

### Tools and evidence (`tools.py`, `detectors.py`)

`tools.collect(environment, parameters)` constructs one `Match3Features`
(which deep-copies the environment and never advances the real game or its RNG)
and, for every legal action, runs each detector. Each detector returns an
explicit, inspectable result with concrete zero-based coordinates and an
`uncertainty` note. Evidence covers:

- **immediate effect** — tiles cleared and obstacles contacted/finished in the
  first wave (pre-gravity), plus owl releases;
- **power-up creation and reach** — specials created by the immediate match, the
  goals/obstacles they reach, and newly created rockets' best activation reach;
- **combination** — combining two power-ups, including disco-ball combinations;
- **preparation** — known-tile setups that would make a power-up creatable next
  turn, drawn from the version-independent `structural_setup_context` projection.

Guarantees relevant to evaluation integrity:

- **No sampled/random future leakage.** Reach uses the established single
  realization proxy in `helpers`; no refill colors are invented and `step()` is
  never called on the evaluation path.
- **Bounded candidate list.** Only `thresholds.candidate_limit` candidates, ranked
  by a transparent deterministic evidence score, are shown to the model. Scores
  themselves are not leaked into the model-facing view (`candidate_view`).
- **Engine-faithful.** Every signal derives from the engine's own sensors, so
  current palettes, grouped obstacles and rules are respected automatically.

The evidence score (weights/thresholds in `parameters.json`) is **only** used to
order and bound candidates and to provide the deterministic fallback. The model
makes the final selection and names the strategy and rationale.

### Strategy memory (`memory.py`)

Seeded from verified strategy docs and demonstrations (`agent-reviews/`,
`docs/HUMAN_AGENT_V1.md`, `docs/KINGDOM_69.md`, `explanations.py`). Each entry
carries `provenance` and a label: `verified` (traceable to a committed record)
or `hypothesis` (a proposal pending confirmation — e.g. `conserve_disco`).
`applicable(evidence)` returns the subset whose goal/signal conditions the
current board meets; those are injected into the prompt. `append` adds new
entries only and **refuses to rewrite** existing ones, so old data is never
altered. Evaluation freezes the file; training may grow it (append-only `save`).

### Model adapter (`model.py`)

`ClaudeModel` runs the authenticated Claude CLI non-interactively:
`claude -p --output-format json --model <m> --effort <e> --strict-mcp-config
--tools ''`. It is **read-only by construction**:

- the subprocess runs in an isolated temporary working directory (no CLAUDE.md,
  no repository access);
- MCP is disabled (`--strict-mcp-config` with no config);
- the **entire built-in tool surface is disabled with an empty allowlist**
  (`--tools ''`) rather than a denylist of names, so no file/shell/web/agent
  tool can run even if the CLI gains new tools; a `permission_denials` result is
  still treated as a hard error.

The runtime player therefore cannot edit the filesystem or use any tool outside
this agent's approved Python tool API. Transport/model failures raise a
recoverable `ModelError`; the game is never advanced on a failure.

Reasoning effort for evaluation is set to **low through the CLI's own `--effort
low` flag**, not merely requested in the prompt text, so the evaluation decision
actually runs at low effort. Effort is configurable (`low|medium|high|xhigh|
max`); training generation defaults to `high`. The reported model is the
**configured** model, resolved against `modelUsage`, not whatever ancillary
helper model happens to appear first in that map. The default model is **Haiku**
for fast evaluation; Opus is selectable for development but should not be used
for large silent batches.

### Prompt and validation (`prompt.py`)

The prompt is compact: a one-paragraph rules digest, the goals, a small board
summary, the applicable strategies, and the bounded candidate list with evidence.
It instructs low reasoning, bounded output, and forbids tools/files/simulation.
The model must return a single JSON object `{actionIndex, strategy, rationale}`.
`parse` rejects any malformed output, requires `actionIndex` to be an **offered
candidate** (hence legal), requires a non-empty bounded rationale, and normalises
an unknown `strategy` to `other` (never inventing a memory entry).

## Server integration

`/api/llm-decide` is the **only** server path that invokes the CLI. It requires a
session and an `expectedStep` guard, makes exactly one decision, and reports a
recoverable `ModelError` as HTTP 502 with `recoverable: true`. With `commit:true`
it applies the validated action through the normal session commit. Snapshots and
`/api/game-preview` use `recommend_llm_v1` and never call the model, so selecting
`llm-v1` in the UI does not spend CLI calls on every frame. This is a narrow,
explicitly keyed decision memo — not a broad feature cache for tuning.

In the web UI, selecting the **LLM strategy · v1** agent reveals an explicit
**“Ask the LLM for a move”** button (hidden for every other agent). Only that
button calls `/api/llm-decide` (with `commit:true`); it is the single UI action
that spends a CLI call, and it reports the chosen move, named strategy, model and
latency, or a recoverable model error with no move applied.

## Usage

```sh
# One real CLI decision (smoke), logs model + timings, no full game:
python3 scripts/play_tool_llm.py --max-decisions 1

# Play several decisions on a level (Haiku by default):
python3 scripts/play_tool_llm.py --level royal-kingdom-48 --seed llm-v1-001 --max-decisions 5

# Inspect the exact evidence/prompt without any model call:
python3 -c "import sys;sys.path.insert(0,'backend');from match3 import Match3; \
from agents.match3.llm_v1 import policy as p; e=Match3('royal-kingdom-48');e.reset('x'); \
print(p.build_prompt(e)['prompt'])"
```

Logs are written under `output/llm-v1-games/<timestamp>/`: one JSON per decision
(state, `decisionSource`, tool evidence, prompt, raw response, strategy,
rationale, action, timings, model config/version, tool/detector/memory
fingerprints) plus a `summary.json`. Two latencies are reported separately:
`modelLatencyMs` (the CLI call alone) and `totalLatencyMs` (the whole decision
**including tool processing** — tools, prompt build and the one CLI call), each
with average, p95 and max. These are agent logs; human demonstration records are
kept separate and are never written here.

### Training workflow (`scripts/llm_training.py`)

Training is where offline investigation is allowed and is kept strictly separate
from evaluation:

```sh
python3 scripts/llm_training.py --simulate --level royal-kingdom-48 --decisions 4 --samples 3
python3 scripts/llm_training.py --draft my_detector      # stage an empty template
# Author a detector from a VERIFIED human example (reconstructed state/action/rationale):
python3 scripts/llm_training.py --generate my_detector --episode <id> --step 3
# or from the top-evidence candidate of a fresh state:
python3 scripts/llm_training.py --generate my_detector --level royal-kingdom-48 --seed s
python3 scripts/llm_training.py --validate my_detector   # AST gate + purity/shape
python3 scripts/llm_training.py --promote my_detector --weight-key preparation --yes
```

- `--simulate` samples full transitions (`rationale_transition`) for the bounded
  candidates of one state so a human can investigate an important move. This is
  **deep simulation and is training-only**; evaluation never calls it.
- `--draft` stages an empty detector template under `proposals/`.
- `--generate NAME` selects a state/action/rationale, assembles training-only
  simulation evidence, and sends it to Claude to author a pure `detect(context)`
  source plus an applicability note. The state is chosen by **verified
  reconstruction** (`--episode/--step`, via `episode_state.restore` over a
  recorded human demonstration) or from a fresh `--level/--seed` state. The
  returned source is screened by the **AST gate before anything else**, then
  **saved as a proposal** with its source fingerprint and provenance. It is
  **never executed, validated or promoted** by this step. Authoring defaults to
  `--effort high` and is training-only.
- `--validate` runs the AST gate and then imports the proposal and runs its
  `detect(context)` against real `structural_setup_context` samples, checking it
  is pure-shaped, never raises, does not mutate its input and needs only the
  context dict.
- `--promote NAME --weight-key <key> --yes` is the **explicit, reviewed
  promotion**. It re-runs the AST gate and validation, requires an existing
  `parameters.json` weight, freezes the exact detector source into `approved/`
  and records it in `approved_manifest.json` with its **source fingerprint**.

### AST gate and the approved manifest

`plugins.ast_gate(source)` is a **static lint** that rejects imports, external
access (`open`, `__import__`, `getattr`, …), dunder access and dangerous calls
so a detector stays a pure, local function of its `context`. It is explicitly
**not a security sandbox** and makes no such claim; it narrows what a reviewer
must scrutinise and runs both before promotion and again before load.

Evaluation loads **only** the modules listed in `approved_manifest.json`, each
pinned by a source fingerprint that is re-verified (and re-gated) before import;
any byte change to a frozen module, or a gate failure, is rejected. Raw
proposals are never loaded automatically. The manifest starts empty, so the
frozen six detectors are the whole surface until a human promotes a plugin.
`detectors.fingerprint()` incorporates the approved manifest fingerprint.

## Operational vs deferred

**Operational now:** the evaluation and explicit-decision paths (evaluation at
low effort via the real `--effort` flag); the read-only tool/evidence surface and
six detectors; strategy memory with provenance and append-only growth; the Claude
CLI adapter with read-only enforcement; the CLI runner with timing/p95 and
fingerprints; the server endpoint; the training simulate/draft/**generate**/
validate/**promote** steps including the AST gate, source fingerprints and the
frozen approved-plugin manifest; the test suite.

**No longer deferred:** the model authoring new detector bodies during training
(`--generate`) and the reviewed promotion of an approved, frozen, fingerprinted
plugin surface that evaluation loads (`--promote` + `approved_manifest.json`).
Authoring and promotion remain training-only and human-gated; a generated
proposal is never executed or promoted automatically, and only manifest-listed,
fingerprint-verified modules ever load at evaluation.

## Limitations

- Evidence is first-wave and pre-gravity; cascades, refills and random special
  targets beyond the single-realization proxy are uncertain by design. Treat
  large reach as evidence, not a guarantee.
- The evidence weights are initial hypotheses, not fitted values. No comparative
  win rates are claimed; recent mechanics changes mean older evaluation claims do
  not transfer.
- The ~5 second end-to-end target (tools + one CLI call, compact prompt, bounded
  output, low reasoning) is a **measurement target**, not a guarantee. The runner
  records actual per-decision timings and p95; consult the logs.
- The decision cache is process-local; it is a convenience memo, not durable
  storage, and resets when the server restarts.

## Pending (separate change)

Making **other** Kingdom levels four-color is an outstanding, separate user
request and is intentionally **not** part of this agent. Kingdom 48 remains
three-color. This agent reads the palette from the engine, so it adapts
automatically when that level change is made; no agent change is required.
