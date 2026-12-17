# v2 detector proposals (staging)

Proposed detectors live here. They are **not** imported by `detectors.py` and
have **no effect on play or evaluation**. Lifecycle (`scripts/llm_v2_training.py`):

1. **Draft** — `--draft <name>` writes a gated template `<name>_proposal.py`
   (literal `GENERATED_SOURCE`, matching `detect`, empty `FIXTURES`).
2. **Generate** — `--generate <name> --episode <id> --step <n>` (or
   `--game-log`, or `--level/--seed`) authors a `detect(context)` via the model,
   AST-gates it and stages it. Not executed.
3. **Validate** — `--validate <name>` AST-gates the **whole file before
   importing it**, requires `GENERATED_SOURCE` to pass the stricter
   `authored_gate` and the executed `detect`, helpers and constants to equal it, runs `FIXTURES` (at least one required) and structural invariants on real
   contexts, and writes `<name>_validation.json` pinned to the source fingerprint.
   `samples` uses the full structural contexts; `runtimeSamples` uses the filtered
   contexts that detectors get during play (`tools.runtime_context`).
4. **Promote (reviewed)** — `--promote <name> --weight-key <key> --reviewer
   <name> --yes` requires a passing validation record for the exact current
   fingerprint, freezes `GENERATED_SOURCE` into `../approved/<name>.py` and
   records it in `../approved_manifest.json`. A record without `runtimeSamples`
   (older format) must be validated again, and a detector that never fired on a
   play-time context is refused unless `--allow-inactive` is given.

A promoted detector reaches the model without further code: a count per action
(`detectorFindings`) and its bounded opportunities on request (`approvedDetectors`).

Automatically activated Tool Author drafts do not pass through this directory. They
belong to one learning run (`<run>/active-tools/`), add facts without a weight and are
used only with that run's memory (`../activated.py`, `scripts/llm_v2_activation.py`).

`fall_enabled_rocket_proposal.py` (revision 2, distinct obstacle identities) is
promoted; `../approved_manifest.json` lists it.
