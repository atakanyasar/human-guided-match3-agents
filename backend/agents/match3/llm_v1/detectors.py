"""Active detector surface for the LLM strategy agent (v1, frozen).

The pure detector functions, the ``Detector`` record and the approved-plugin
adapter/value helpers are version-neutral and live in
``agents.match3.llm_common.detectors``. This module composes v1's active set —
the frozen six plus any reviewed, v1-manifest-approved plugins — and its
fingerprint. Raw proposals are never included here.
"""
import hashlib

from ..llm_common.detectors import (  # noqa: F401
    Detector, _clamp, _FROZEN, _plugin_detect, _value_plugin,
    immediate_effect, power_up_creation, combination, preparation,
)
from . import plugins


def _approved_detectors():
    """Frozen approved plugins from the manifest (empty until a human promotes)."""
    return tuple(Detector(spec['name'], _plugin_detect(spec['detect']), _value_plugin,
                          spec['weight_key'])
                 for spec in plugins.approved_specs())


# Evaluation runs the frozen set plus any reviewed, manifest-approved plugins.
# Raw proposals are never included here.
DETECTORS = _FROZEN + _approved_detectors()


def fingerprint():
    """Stable identity of the active detector surface for provenance records."""
    body = ';'.join(f"{d.id}:{d.weight_key}" for d in DETECTORS)
    body += '|approved:' + plugins.manifest_fingerprint()
    return hashlib.sha256(body.encode()).hexdigest()[:16]
