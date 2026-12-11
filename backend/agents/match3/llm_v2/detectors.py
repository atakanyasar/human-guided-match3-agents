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


def _approved_detectors():
    """Frozen approved plugins from the v2 manifest (empty until a human promotes)."""
    return tuple(Detector(spec['name'], _plugin_detect(spec['detect']), _value_plugin,
                          spec['weight_key'])
                 for spec in plugins.approved_specs())


DETECTORS = _FROZEN + _approved_detectors()


def fingerprint():
    """Stable identity of the active detector surface for provenance records."""
    body = ';'.join(f"{d.id}:{d.weight_key}" for d in DETECTORS)
    body += '|approved:' + plugins.manifest_fingerprint()
    return hashlib.sha256(body.encode()).hexdigest()[:16]
