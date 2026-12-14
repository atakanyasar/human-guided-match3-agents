"""Approved detector plugins for v2: the frozen, reviewed extension surface.

v2 keeps its own approved directory and manifest so its detector surface is
versioned independently. The static lint (``ast_gate``) and the source
fingerprint are version-neutral tooling reused from
``agents.match3.llm_common.detector_gate`` — they are not scoring logic, so reuse
keeps one audited implementation of the gate. This module imports no agent
version.

A proposal under ``proposals/`` never runs at evaluation. It participates only
after an explicit, reviewed promotion records it here with its source
fingerprint. Each manifest entry is re-verified (fingerprint + gate) before its
module is imported, so evaluation runs the frozen approved set and never a raw
proposal. The manifest starts empty.
"""
import ast
import hashlib
import importlib
import json
from pathlib import Path

# Version-neutral tooling (atomic writes, static lint + fingerprint), not scoring logic.
from ..llm_common import atomic_io
from ..llm_common.detector_gate import ast_gate, authored_gate, source_fingerprint, FORBIDDEN_CALLS  # noqa: F401

POST_FALL = 'postFall'  # optional context key: ``Match3Features.post_fall_facts`` of the action

MANIFEST_PATH = Path(__file__).with_name('approved_manifest.json')
APPROVED_DIR = Path(__file__).with_name('approved')
APPROVED_PACKAGE = 'agents.match3.llm_v2.approved'


def reads_post_fall(source):
    """Whether detector source names the ``postFall`` key. Only then are those facts computed for it."""
    return any(isinstance(node, ast.Constant) and node.value == POST_FALL for node in ast.walk(ast.parse(source)))


def load_manifest():
    if not MANIFEST_PATH.exists():
        return {'schemaVersion': 1, 'plugins': []}
    data = json.loads(MANIFEST_PATH.read_text(encoding='utf8'))
    if not isinstance(data, dict) or data.get('schemaVersion') != 1:
        raise ValueError('Unsupported approved-plugin manifest schema.')
    if not isinstance(data.get('plugins'), list):
        raise ValueError('Approved-plugin manifest must list "plugins".')
    return data


def save_manifest(manifest):
    atomic_io.write_text(MANIFEST_PATH, json.dumps(manifest, indent=2) + '\n')


def _load_one(entry):
    """Verify fingerprint + gate, then import a single approved module."""
    required = {'name', 'module', 'weightKey', 'sourceFingerprint'}
    if not required <= entry.keys():
        raise ValueError(f'Manifest entry missing required fields: {entry}')
    module_name = entry['module']
    path = APPROVED_DIR / f'{module_name}.py'
    if not path.exists():
        raise ValueError(f'Approved module not found on disk: {path}')
    source = path.read_text(encoding='utf8')
    actual = source_fingerprint(source)
    if actual != entry['sourceFingerprint']:
        raise ValueError(f'Approved module {module_name} fingerprint drift: '
                         f'{actual} != manifest {entry["sourceFingerprint"]}.')
    gate_reasons = ast_gate(source)
    if gate_reasons:
        raise ValueError(f'Approved module {module_name} fails the AST gate: {gate_reasons}')
    module = importlib.import_module(f'{APPROVED_PACKAGE}.{module_name}')
    detect = getattr(module, 'detect', None)
    if not callable(detect):
        raise ValueError(f'Approved module {module_name} exposes no callable detect(context).')
    return {
        'name': entry['name'],
        'weight_key': entry['weightKey'],
        'detect': detect,
        'reads_post_fall': reads_post_fall(source),
        'applicability': entry.get('applicability', ''),
        'source_fingerprint': entry['sourceFingerprint'],
        'provenance': entry.get('provenance', {}),
    }


def approved_specs():
    """Verified specs for every manifest-listed plugin (never raw proposals)."""
    return [_load_one(entry) for entry in load_manifest()['plugins']]


def manifest_fingerprint():
    """Identity of the approved surface: names + source fingerprints, ordered."""
    entries = sorted(load_manifest()['plugins'], key=lambda e: e.get('name', ''))
    body = ';'.join(f"{e.get('name')}:{e.get('sourceFingerprint')}" for e in entries)
    return hashlib.sha256(body.encode('utf8')).hexdigest()[:16]
