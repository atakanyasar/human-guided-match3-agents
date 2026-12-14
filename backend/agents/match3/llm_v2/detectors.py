"""Active detector surface for the LLM strategy agent (v2).

The six frozen, hand-reviewed detectors, the ``Detector`` record and the
approved-plugin adapter/value helpers are version-neutral and live in
``agents.match3.llm_common.detectors``. v2 adds its OWN approved-plugin surface,
loaded from the v2 manifest, so the shipped ``fall_enabled_rocket`` detector
reaches a real model decision while the reviewed-promotion guarantees still hold.

Evaluation runs the frozen set plus any reviewed, v2-manifest-approved plugins.
Raw proposals are never included here. This module imports no agent version.
"""
import hashlib

from ..llm_common.detectors import Detector, _FROZEN, _plugin_detect, _value_plugin
from . import plugins


FROZEN_IDS = frozenset(d.id for d in _FROZEN)
APPLICABILITY = {}  # approved detector id -> when it is relevant (shown with its evidence)


def runs_on(context):
    """Whether a detector is called for this context: a focused setup, or known ``postFall`` facts."""
    return bool(context.get('supported') or (context.get(plugins.POST_FALL) or {}).get('supported'))


def _post_fall_detect(detect):
    """Adapter for a detector that reads ``postFall``: it also runs for moves that open no focused setup.

    ``detect`` gets the real context, so ``supported`` still describes the structural setup part.
    """
    silent = _plugin_detect(detect)

    def run(features, context, rockets):
        if not runs_on(context):
            return silent(features, context, rockets)
        return _plugin_detect(lambda _: detect(context))(features, {**context, 'supported': True}, rockets)
    run.reads_post_fall = True  # ``tools`` computes the facts only for such a detector
    return run


def _approved_detectors():
    """Frozen approved plugins from the v2 manifest (empty until a human promotes)."""
    specs = plugins.approved_specs()
    APPLICABILITY.update({spec['name']: str(spec['applicability']) for spec in specs})
    return tuple(Detector(spec['name'],
                          (_post_fall_detect if spec['reads_post_fall'] else _plugin_detect)(spec['detect']),
                          _value_plugin, spec['weight_key'])
                 for spec in specs)


# A broken approved plugin must not stop the other agents from importing: the
# error is kept and raised when THIS agent is used (``require_ready``).
LOAD_ERROR = None
try:
    DETECTORS = _FROZEN + _approved_detectors()
except Exception as _exc:  # noqa: BLE001 — any failure here only disables this agent
    DETECTORS, LOAD_ERROR = _FROZEN, _exc


def require_ready():
    """Fail closed: never run this agent without an approved detector that its manifest lists."""
    if LOAD_ERROR is not None:
        raise ValueError('llm-v2 is disabled: its approved detectors could not be loaded '
                         f'({type(LOAD_ERROR).__name__}: {LOAD_ERROR})') from LOAD_ERROR


def fingerprint():
    """Stable identity of the active detector surface for provenance records."""
    require_ready()
    body = ';'.join(f"{d.id}:{d.weight_key}" for d in DETECTORS)
    body += '|approved:' + plugins.manifest_fingerprint()
    return hashlib.sha256(body.encode()).hexdigest()[:16]
