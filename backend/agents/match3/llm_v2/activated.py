"""Automatically activated Tool Author tools: isolated per learning run, facts only.

The approved manifest (``plugins.py``) stays the reviewed, global surface. This module
is the second, isolated one: a learning run may own a small set of tools that passed the
automatic validation of ``scripts/llm_v2_activation.py``. The set belongs to the run and
is selected together with its memory (``memory=<run>``), so it reaches a later game only
when that game is started with that run's memory. With the baseline, or with a run that
has no set, nothing changes: same evidence, same prompts, same fingerprints.

Files (``<run>/active-tools/``), all written once and never replaced:

* ``inherited.json``  the set of the parent memory, copied when the run starts;
* ``activated.json``  that set plus the tools activated at the END of the run;
* ``sources/*.txt``   the exact source texts, pinned by fingerprint;
* ``audit.json``      what was validated, with which result (written by the service).

An activated tool only adds facts (``detectorFindings``, ``DETECTORS`` and
``approvedDetectors``). It has no weight, so the evidence score, the ranking and the
fallback move are the same with and without it.

The source is re-gated and compared with its fingerprint on every load. It runs on a
private copy of the facts, without builtins that the gate does not list, and with a
limit on executed lines. The gate is a lint, not a sandbox: one very large built-in
operation (``10 ** 10 ** 9``) is not bounded here.
"""
import ast
import builtins
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from ..llm_common.detector_gate import SAFE_BUILTINS
from ..llm_common.detectors import Detector, _plugin_detect
from . import detectors as detector_surface
from . import memory as memory_module
from . import plugins

SCHEMA_VERSION = 1
DIRECTORY = 'active-tools'
INHERITED, ACTIVATED = 'inherited.json', 'activated.json'
MAX_LINES = 100_000  # executed source lines per call; the same limit in validation and during play
UNCERTAINTY = 'Automatically validated tool over known facts; refills are unknown.'
ENTRY_FIELDS = ('name', 'sourceFingerprint', 'sourceFile', 'description', 'applicability', 'readsPostFall')


class ToolError(ValueError):
    """A tool call failed, ran too long or returned something that is not a plain list of findings."""


class _LineLimit(BaseException):
    """Raised inside the tool; not an ``Exception``, so the tool's own handlers cannot swallow it."""


# --- running one tool ------------------------------------------------------------------

def gate(source):
    """``authored_gate`` plus what the line limit needs: no handler that could swallow it."""
    reasons = plugins.authored_gate(source)
    if reasons:
        return reasons
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            reasons.append('a bare except is not allowed in an activated tool')
        if isinstance(node, ast.Try) and node.finalbody:
            reasons.append('finally is not allowed in an activated tool')
    return sorted(set(reasons))


def compile_source(name, source):
    """``detect`` of gated source. Only function and constant definitions run here."""
    reasons = gate(source)
    if reasons:
        raise ToolError(f'Tool {name} fails the source gate: ' + '; '.join(reasons))
    namespace = {'__name__': f'activated_tool_{name}',
                 '__builtins__': {key: getattr(builtins, key) for key in SAFE_BUILTINS}}
    exec(compile(source, f'<activated tool {name}>', 'exec'), namespace)
    return namespace['detect']


def run_bounded(function, argument, max_lines=None):
    """``function(argument)``, stopped with ``ToolError`` after ``max_lines`` (``MAX_LINES``) executed lines."""
    max_lines = MAX_LINES if max_lines is None else max_lines
    left = [max_lines]

    def trace(frame, event, arg):
        left[0] -= 1
        if left[0] < 0:
            raise _LineLimit()
        return trace

    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        return function(argument)
    except _LineLimit:
        raise ToolError(f'stopped after {max_lines} executed lines') from None
    finally:
        sys.settrace(previous)


def call_tool(detect, context):
    """Findings of one call during play: on a private copy, bounded, plain JSON data only."""
    found = run_bounded(detect, deepcopy(context))
    if not isinstance(found, list):
        raise ToolError('detect() must return a list')
    json.dumps(found, allow_nan=False)
    return found


def _detector(entry, detect):
    """The ``Detector`` record: no value function and no weight, so it cannot change a score."""
    def call(context):
        return call_tool(detect, context)

    adapter = (detector_surface._post_fall_detect if entry['readsPostFall'] else _plugin_detect)(call)

    def run(features, context, rockets):
        try:
            result = adapter(features, context, rockets)
        except Exception as exc:  # noqa: BLE001 — the game goes on without this fact; the error is recorded
            return {'signals': {'supported': False}, 'coordinates': [], 'opportunities': [],
                    'uncertainty': 'This tool failed on this move; it reports nothing.',
                    'error': f'{type(exc).__name__}: {exc}'[:200]}
        result['appliesWhen'] = entry['applicability']
        if result['signals'].get('supported'):
            result['uncertainty'] = UNCERTAINTY
        return result

    run.reads_post_fall = entry['readsPostFall']
    return Detector(entry['name'], run, None, None)


# --- the set of one run ----------------------------------------------------------------

@dataclass(frozen=True)
class ActiveTools:
    """The verified tools of one memory, fixed when it is loaded. False when there are none."""
    entries: tuple = ()     # every tool of the set, as stored
    detectors: tuple = ()   # the ones that run (a globally approved tool of the same name replaces one)
    fingerprint: str = ''
    sources: dict = field(default_factory=dict)
    path: str = ''

    def __bool__(self):
        return bool(self.detectors)

    def describe(self):
        """Provenance for game logs and decision records."""
        running = {d.id for d in self.detectors}
        return {'fingerprint': self.fingerprint, 'file': self.path,
                'tools': [{'name': e['name'], 'sourceFingerprint': e['sourceFingerprint']}
                          for e in self.entries if e['name'] in running]}


EMPTY = ActiveTools()


def fingerprint(entries):
    """Identity of a set: what runs (exact sources, limit) and what the player reads about it."""
    body = json.dumps([SCHEMA_VERSION, MAX_LINES,
                       [[e['name'], e['sourceFingerprint'], e['applicability']] for e in entries]])
    return 'tools:' + hashlib.sha256(body.encode('utf8')).hexdigest()[:16]


def build(entries, sources, path=''):
    """Verify and compile a set; any problem raises, so a changed tool never runs."""
    names, running = set(), []
    approved = {d.id for d in detector_surface.DETECTORS}
    for entry in entries:
        missing = [key for key in ENTRY_FIELDS if key not in entry]
        if missing:
            raise ToolError(f'Activated tool entry lacks {missing}.')
        name, source = entry['name'], sources[entry['name']]
        if name in names:
            raise ToolError(f'Activated tool {name} is listed twice.')
        names.add(name)
        if plugins.source_fingerprint(source) != entry['sourceFingerprint']:
            raise ToolError(f'The source of activated tool {name} does not match its fingerprint.')
        detect = compile_source(name, source)
        if plugins.reads_post_fall(source) != entry['readsPostFall']:
            raise ToolError(f'Activated tool {name} has a wrong readsPostFall value.')
        if name not in approved:
            running.append((entry, _detector(entry, detect)))
    if not entries:
        return EMPTY
    return ActiveTools(tuple(entries), tuple(d for _, d in running), fingerprint([e for e, _ in running]),
                       dict(sources), str(path))


def directory_for(spec=None):
    """``active-tools`` of the run that a memory spec belongs to, or None (baseline, loose directory)."""
    if spec is None or spec == memory_module.BASELINE:
        return None
    root = Path(spec)
    if not (root / 'run.json').is_file():  # a memory version directory: <run>/memory/vNNN
        root = root.parent.parent if root.parent.name == 'memory' else None
    return root / DIRECTORY if root is not None and (root / 'run.json').is_file() else None


def load_set(path):
    """The verified set of one ``inherited.json`` / ``activated.json``; raises when anything differs."""
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding='utf8'))
        if document['schemaVersion'] != SCHEMA_VERSION:
            raise ToolError('unsupported schema version')
        entries = document['tools']
        if fingerprint(entries) != document['fingerprint']:
            raise ToolError('the list does not match its fingerprint')
        sources = {}
        for entry in entries:
            relative = Path(entry['sourceFile'])
            if relative.parent != Path('sources') or relative.name != source_name(entry):
                raise ToolError(f'unexpected source file {relative}')
            sources[entry['name']] = (path.parent / relative).read_text(encoding='utf8')
        return build(entries, sources, path)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ToolError(f'The activated tools of {path} cannot be used: {exc}') from exc


def load(spec=None):
    """The active set of a memory spec (``EMPTY`` when it has none).

    A caller that makes several decisions loads the set once and passes it on, so a
    game always ends with the tools it started with.
    """
    directory = directory_for(spec)
    for name in (ACTIVATED, INHERITED) if directory is not None else ():
        if (directory / name).is_file():
            return load_set(directory / name)
    return EMPTY


# --- write-once storage ----------------------------------------------------------------

def source_name(entry):
    return f'{entry["name"]}-{entry["sourceFingerprint"].split(":", 1)[1][:16]}.txt'


def write_once(path, text):
    """Create ``path`` in one step. The same text again is a no-op; other text is refused."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temp.open('x', encoding='utf8', newline='') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)  # unlike a rename, this fails when the target exists
        except FileExistsError:
            if path.read_bytes() != text.encode('utf8'):
                raise ToolError(f'{path} already exists with other content; it is never overwritten.') from None
    finally:
        temp.unlink(missing_ok=True)
    return path


def save_set(directory, filename, entries, sources):
    """Store a set (sources first, list last) and return it as loaded from disk."""
    directory, entries = Path(directory), [dict(e) for e in entries]
    for entry in entries:
        write_once(directory / entry['sourceFile'], sources[entry['name']])
    document = {'schemaVersion': SCHEMA_VERSION, 'fingerprint': fingerprint(entries), 'tools': entries,
                'note': 'Isolated to games that use this run\'s memory. Facts only: no weight, no ranking.'}
    write_once(directory / filename, json.dumps(document, indent=2) + '\n')
    return load_set(directory / filename)


def inherit(parent_spec, run_root):
    """Copy the parent's active set into a new run, so that the run stays self-contained."""
    parent = load(parent_spec)
    if not parent.entries:
        return EMPTY
    return save_set(Path(run_root) / DIRECTORY, INHERITED, parent.entries, parent.sources)
