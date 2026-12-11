# v2 detector proposals (staging)

Proposed detectors live here. They are **not** imported by `detectors.py` and
have **no effect on play or evaluation**. Lifecycle (`scripts/llm_v2_training.py`):

1. **Draft** — `--draft <name>` writes a gated template `<name>_proposal.py`
   (literal `GENERATED_SOURCE`, matching `detect`, empty `FIXTURES`).
2. **Generate** — `--generate <name> --episode <id> --step <n>` (or
   `--game-log`, or `--level/--seed`) authors a `detect(context)` via the model,
   AST-gates it and stages it. Not executed.
3. **Validate** — `--validate <name>` AST-gates the **whole file before
   importing it**, requires the executed `detect` to equal `GENERATED_SOURCE`,
   runs `FIXTURES` (at least one required) and structural invariants on real
   contexts, and writes `<name>_validation.json` pinned to the source fingerprint.
4. **Promote (reviewed)** — `--promote <name> --weight-key <key> --reviewer
   <name> --yes` requires a passing validation record for the exact current
   fingerprint, freezes `GENERATED_SOURCE` into `../approved/<name>.py` and
   records it in `../approved_manifest.json`.

`fall_enabled_rocket_proposal.py` (revision 2, distinct obstacle identities) is
staged and **not promoted**; the approved manifest is empty.
