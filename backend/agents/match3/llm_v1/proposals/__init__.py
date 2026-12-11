"""Staging area for PROPOSED detector tools.

Modules here are drafts produced during training. They are deliberately NOT
imported by ``detectors.py`` and are never used at evaluation. A proposal must be
validated (``scripts/llm_training.py --validate``) and then promoted by hand into
``detectors.DETECTORS`` before it affects any decision. This separation keeps the
evaluation tool surface frozen and auditable.

Autonomous authoring of these proposals by the model is a deferred capability;
the implemented workflow drafts a template and validates hand/model-written
detect functions.
"""

PROPOSAL_API = 'detect(context) -> list[{"type","position","followupAction",...}]'
