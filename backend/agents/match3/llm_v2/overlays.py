"""Versioned prompt overlays: bounded, data-only notes appended to one role's prompt.

A role prompt is source code and is never edited automatically. An overlay is a
small JSON set of notes per role (``ROLES``) that the role's own prompt builder
appends after its task text, under a fixed heading. It belongs to a run, like the
activated tools (``activated.py``): ``<run>/prompt-overlays/`` holds

* ``inherited.json`` the parent memory's overlay, copied when a run starts;
* ``promoted.json``  a new version that passed the prompt-improvement checks
  (``scripts/llm_v2_prompt_improve.py``); written once, never replaced.

It is selected together with the run's memory (``memory=<run>``), so a promoted
overlay reaches the next game or training run through ``--memory`` /
``--parent-memory`` without a code edit. The baseline and runs without a file have
no overlay: same prompts, same fingerprints.

Player prompts (``prompt.render``, the shared neutral arm renderer) take the overlay
explicitly; script roles (Reviewer, Strategy Generator, Tool Author) read the one an
entry point selected with ``use(...)``. Nothing in an overlay is executed.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

from . import memory as memory_module
from .activated import ToolError, write_once

SCHEMA_VERSION = 1
ROLES = ('reviewer', 'strategy-generator', 'tool-author', 'player')
MAX_NOTES = 3          # notes per role
MAX_NOTE_CHARS = 280   # characters per note
OPS = ('add', 'replace', 'remove')
DIRECTORY = 'prompt-overlays'
INHERITED, PROMOTED = 'inherited.json', 'promoted.json'
HEADINGS = {'reviewer': 'REVIEWER NOTES', 'strategy-generator': 'STRATEGY GENERATOR NOTES',
            'tool-author': 'TOOL AUTHOR NOTES', 'player': 'PLAYER NOTES'}


class OverlayError(ValueError):
    """An overlay or a proposed change is malformed or out of bounds."""


@dataclass(frozen=True)
class Overlay:
    notes: dict = field(default_factory=dict)   # role -> tuple of notes (only roles with notes)
    version: int = 0
    fingerprint: str = ''
    path: str = ''

    def __bool__(self):
        return bool(self.notes)

    def describe(self):
        return {'version': self.version, 'fingerprint': self.fingerprint, 'file': self.path,
                'notes': {role: list(notes) for role, notes in self.notes.items()}}


EMPTY = Overlay()


def _clean_note(text):
    if not isinstance(text, str) or not text.strip():
        raise OverlayError('An overlay note must be a non-empty string.')
    text = ' '.join(text.split())
    if len(text) > MAX_NOTE_CHARS:
        raise OverlayError(f'An overlay note has at most {MAX_NOTE_CHARS} characters.')
    return text


def clean_notes(raw):
    """``{role: [note, ...]}`` validated and normalised; roles without notes are left out."""
    if not isinstance(raw, dict) or set(raw) - set(ROLES):
        raise OverlayError(f'Overlay roles must be among {ROLES}.')
    out = {}
    for role in ROLES:
        notes = raw.get(role) or []
        if not isinstance(notes, (list, tuple)) or len(notes) > MAX_NOTES:
            raise OverlayError(f'Role {role} has at most {MAX_NOTES} notes.')
        if notes:
            out[role] = tuple(_clean_note(n) for n in notes)
    return out


def fingerprint(notes):
    if not notes:
        return ''
    body = json.dumps([SCHEMA_VERSION, {r: list(n) for r, n in sorted(notes.items())}], separators=(',', ':'))
    return 'overlay:' + hashlib.sha256(body.encode('utf8')).hexdigest()[:16]


def make(raw, version=0, path=''):
    notes = clean_notes(raw)
    return Overlay(notes, int(version), fingerprint(notes), str(path)) if notes or version else EMPTY


def clean_change(raw):
    """One small role-specific change: ``{"role", "op": add|replace|remove, "index", "text"}``."""
    if not isinstance(raw, dict) or raw.get('role') not in ROLES or raw.get('op') not in OPS:
        raise OverlayError(f'A change needs role in {ROLES} and op in {OPS}.')
    change = {'role': raw['role'], 'op': raw['op']}
    if raw['op'] in ('replace', 'remove'):
        if type(raw.get('index')) is not int or raw['index'] < 0:
            raise OverlayError('replace/remove need a note index.')
        change['index'] = raw['index']
    if raw['op'] in ('add', 'replace'):
        change['text'] = _clean_note(raw.get('text'))
    return change


def apply_change(overlay, change):
    """The next overlay version with exactly one change applied (raises when it does not fit)."""
    change = clean_change(change)
    notes = {r: list(n) for r, n in overlay.notes.items()}
    role_notes = notes.setdefault(change['role'], [])
    if change['op'] == 'add':
        if len(role_notes) >= MAX_NOTES:
            raise OverlayError(f'Role {change["role"]} already has {MAX_NOTES} notes; replace or remove one.')
        role_notes.append(change['text'])
    elif change['index'] >= len(role_notes):
        raise OverlayError(f'Role {change["role"]} has no note {change["index"]}.')
    elif change['op'] == 'replace':
        role_notes[change['index']] = change['text']
    else:
        role_notes.pop(change['index'])
    notes = {r: n for r, n in notes.items() if n}
    return make(notes, overlay.version + 1)


def text(role, overlay):
    """The block a role's prompt builder appends ('' without notes for the role)."""
    if role not in ROLES:
        raise OverlayError(f'Unknown role {role!r}.')
    notes = (overlay or EMPTY).notes.get(role)
    if not notes:
        return ''
    return (f'\n{HEADINGS[role]} (prompt overlay v{overlay.version}; follow them where they apply, the task above '
            'still holds):\n' + '\n'.join(f'- {n}' for n in notes))


# --- the overlay selected by a script entry point ---------------------------------------

_CURRENT = ContextVar('llm_v2_prompt_overlay', default=EMPTY)


def current():
    return _CURRENT.get()


@contextmanager
def use(overlay):
    """Select the overlay that script roles append, for the duration of the block."""
    token = _CURRENT.set(overlay or EMPTY)
    try:
        yield overlay or EMPTY
    finally:
        _CURRENT.reset(token)


def block(role, overlay=None):
    """``text`` for the explicit overlay, else for the one selected with ``use``."""
    return text(role, current() if overlay is None else overlay)


# --- storage ---------------------------------------------------------------------------

def directory_for(spec=None):
    """``prompt-overlays`` of the run that a memory spec belongs to, or None (baseline, loose directory)."""
    if spec is None or spec == memory_module.BASELINE:
        return None
    root = Path(spec)
    if not (root / 'run.json').is_file():  # a memory version directory: <run>/memory/vNNN
        root = root.parent.parent if root.parent.name == 'memory' else None
    return root / DIRECTORY if root is not None and (root / 'run.json').is_file() else None


def load_file(path):
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding='utf8'))
        if document['schemaVersion'] != SCHEMA_VERSION:
            raise OverlayError('unsupported schema version')
        overlay = make(document['notes'], document['version'], path)
        if overlay.fingerprint != document['fingerprint']:
            raise OverlayError('the notes do not match their fingerprint')
        return overlay
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise OverlayError(f'The prompt overlay {path} cannot be used: {exc}') from exc


def load(spec=None):
    """The overlay of a memory spec: promoted, else inherited, else ``EMPTY``."""
    directory = directory_for(spec)
    for name in (PROMOTED, INHERITED) if directory is not None else ():
        if (directory / name).is_file():
            return load_file(directory / name)
    return EMPTY


def save(directory, filename, overlay, **meta):
    """Write an overlay version once (same content again is a no-op) and return it as loaded."""
    document = {'schemaVersion': SCHEMA_VERSION, 'version': overlay.version, 'fingerprint': overlay.fingerprint,
                'notes': {r: list(n) for r, n in overlay.notes.items()}, **meta}
    try:
        path = write_once(Path(directory) / filename, json.dumps(document, indent=2) + '\n')
    except ToolError as exc:  # another version already sits there: it is never replaced
        raise OverlayError(str(exc)) from exc
    return load_file(path)


def inherit(parent_spec, run_root):
    """Copy the parent's overlay into a new run, so that the run stays self-contained."""
    parent = load(parent_spec)
    if not parent:
        return EMPTY
    return save(Path(run_root) / DIRECTORY, INHERITED, parent, inheritedFrom=parent.path)
