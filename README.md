# CMPE 492 — Match-3 research prototype

Requires Python 3.9+; no external packages.

From the project directory:

```sh
python3 backend/server.py
```

Open http://127.0.0.1:8000 in a browser. Opening the HTML file directly is not supported. Stop with Ctrl+C; use `--port 8001` for another port.

## Gameplay and recording

Select two adjacent tiles, explain your choice before seeing the outcome, then confirm. Valid moves run in the Python engine. Each episode is atomically saved to `data/episodes/<episodeId>.json`. A failed disk write rolls the move back. Step numbers reject duplicate submissions. JSON export combines all Python episode records.

Refreshing the page or restarting the server starts a new episode; saved decisions remain on disk. Resuming unfinished episodes is not implemented. Replaying a seed creates a new episode ID.

Legacy localStorage records remain untouched and are not imported automatically. From the original file URL and browser, read `localStorage.getItem('cmpe492.decisions.v1')` in the developer console to recover them. Versions 0.1.0/0.2.0 should not be mixed with current experiments. Existing user explanations are preserved in their original language.

## Architecture

- `backend/agents/match3/policy.py`: editable move-scoring policy.
- `backend/agents/match3/helpers.py`: stable engine/sensor API; see the [LLM development contract](docs/AGENT_API.md).
- `backend/match3.py`: headless game with `reset(seed)`, `observe()`, `legal_actions()`, `step(action)`, `outcome()` and `metadata`.
- `backend/server.py`: game-independent Session, explanation recording, local HTTP API and file storage.
- `match3/`: browser UI, CSS and SVG artwork; no game rules.

To replace the environment, implement the Python contract, inject a suitable agent into Session, and replace the game-specific UI. The common recording schema remains usable. There is no LLM integration; manual prompt export is not implemented yet.

## Reproducibility and checks

Engine version **0.5.0** uses Python RNG. Seeds differ from the legacy JavaScript engine; within this version, the same seed and action sequence reproduce the same result. Pin environment and Python versions for experiments.

```sh
python3 scripts/check.py
```

See [Rules](RULES.md) for Royal Match references and explicit prototype assumptions.

## Reusable explanations

Choose multiple reasons, enter free text, or both; at least one is required. Nothing is preselected. Save custom explanations to `data/reasons.json` with the separate button. Saving an option neither applies a move nor selects the option automatically.

`rationale` contains the combined explanation. `rationaleInput` preserves selected option IDs/text/source, free text and input mode (`selection`, `free-text`, `mixed`). Presets may influence players, so distinguish these modes during analysis. Custom options are shared across environments; choose only those relevant to the current game.

## Baseline agent and rejected alternatives

Snapshots include `agent` with scores for every legal action and seeded random tie-breaking. The baseline maximizes immediate affected tile count; it does not optimize objectives, refill cascades, chained power-ups or future reward. Special effects use a simple immediate estimate.

After selecting a move, a player can annotate up to three alternatives. Empty annotations are not treated as rejection labels. The reversed swap of the selected pair is omitted from the UI. `rejectedAlternatives` stores actions, scores and explanations. Seeing recommendations can influence demonstrations and must be considered in experiment design.

The current level has obstacle-only objectives: four crates, two stones, twelve grass patches and four chains in 32 moves. See RULES.md for damage and locking rules. The `goals` observation field is authoritative; legacy color `targets` is zeroed.

## Policy parameters and development commands

All scoring weights and thresholds live in `backend/agents/match3/parameters.json`, outside the editable policy. Default weights preserve greedy behavior. `config.py` validates required fields, finite numeric values and duplicate keys. New named weights/thresholds may be added; use them in `policy.py`. Existing helper contracts remain stable.

Parameters are validated and frozen when a new episode starts. Load/restart a level to apply parameter edits; no server restart is needed for JSON changes. Each recorded agent snapshot includes the complete parameters and a SHA-256 hash. Policy code changes still require a server restart and a new `POLICY_ID`.

```text
backend/
  agents/match3/
    policy.py          # Editable scoring logic
    parameters.json    # Editable weights and thresholds
    config.py          # Configuration loading and validation
    helpers.py         # Stable engine-facing sensors
  match3.py            # Environment rules
  server.py            # Local API and recording
  reasons.py           # Explanation vocabulary
tests/                 # Automated tests
scripts/check.py       # Repeatable validation entry point
docs/AGENT_API.md       # LLM and developer contract
match3/                # Browser UI and assets
data/                  # Local records (ignored by Git)
```

Run `make check` (or `python3 scripts/check.py`) for parameter validation, SVG/UI asset checks and all Python tests. Run `make run` for the local server. Checks use only the Python standard library. CI runs the same command on pushes and pull requests. The check command does not perform browser UX testing.
