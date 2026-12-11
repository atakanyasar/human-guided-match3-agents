"""Staging area for PROPOSED v2 detector tools.

Modules here are drafts produced during training. They are deliberately NOT
imported by ``detectors.py`` and are never used at evaluation. A proposal must
be validated (``scripts/llm_v2_training.py --validate``) and then promoted by a
reviewed ``--promote`` step before it affects any decision. This separation
keeps the evaluation detector surface frozen and auditable.
"""

PROPOSAL_API = 'detect(context) -> list[{"type","position","followupAction",...}]'
