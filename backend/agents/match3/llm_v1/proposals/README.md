# Detector proposals (staging)

Proposed detector tools live here as drafts. They are **not** imported by
`detectors.py` and have **no effect on evaluation**. This keeps the evaluation
tool surface frozen and auditable.

## Lifecycle

1. **Draft** — `python3 scripts/llm_training.py --draft <name>` writes an empty
   template module `<name>_proposal.py` here with a pure `detect(context)`.
2. **Generate** — `python3 scripts/llm_training.py --generate <name> --episode
   <id> --step <n>` (or `--level/--seed`) sends a selected state/action/rationale
   plus training-only simulation evidence to Claude, which authors a pure
   `detect(context)` and an applicability note. The source is screened by the
   **AST gate** (static lint, not a sandbox) *before* anything else and saved
   here with its source fingerprint and provenance. It is **not** executed,
   validated or promoted by this step.
3. **Validate** — `python3 scripts/llm_training.py --validate <name>` runs the
   AST gate, then imports the proposal and runs it against sample
   `structural_setup_context` outputs: pure-shaped (a list of opportunity dicts
   with coordinates), never raises, no input mutation, no engine/filesystem.
4. **Promote (reviewed)** — `python3 scripts/llm_training.py --promote <name>
   --weight-key <key> --yes` re-runs the gate and validation, requires an
   existing `parameters.json` weight, freezes the exact source into
   `../approved/<name>.py` and records it in `../approved_manifest.json` with its
   source fingerprint. Only manifest-listed, fingerprint-verified modules load at
   evaluation.

Promotion is intentionally a reviewed human step (`--yes`): evaluation always
runs the frozen six detectors plus the approved, fingerprinted manifest set, and
never a raw proposal.
