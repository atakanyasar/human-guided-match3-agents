#!/usr/bin/env python3
"""Run state shared by the V2 orchestrators (learning, ingestion, discovery).

One place for what every run directory needs: ``run.json`` with its stages and
events, process locks, per-pool call budgets, the code identity that a resume is
checked against, and the crash-safe copy of the parent memory. It implements no
stage and imports no orchestrator. ``llm_v2_learn`` re-exports these names under their
earlier private names.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from match3 import canonical_action  # noqa: E402
from agents.match3.llm_v2 import activated, detectors, overlays, policy, tools  # noqa: E402
from agents.match3.llm_common.model import ModelError  # noqa: E402
import llm_v2_paired as paired  # noqa: E402

SCHEMA_VERSION = 1
STAGES = ('source', 'select', 'review', 'candidates', 'author', 'validate', 'activate')  # learning and ingest runs
# Settings added after the first runs: an older run without the key uses the value here.
DEFAULTS = {'exploreFraction': 0.5, 'exploreSeed': None, 'riskMoves': 3, 'heldOutLog': None,
            'minFocusedHeldOut': 2, 'pairedRollouts': 4, 'minPairedEffect': 0.5, 'pendingHeldOut': 2}

utc = paired.utc
elapsed_ms = paired.ms
sha = paired.sha_file
write_json = paired.write_json  # atomic (temp file + replace): a crash never leaves half a record
read_json = paired.read_json


def action_key(action):
    return json.dumps(canonical_action(action), sort_keys=True)


def rel(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def abs_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


class RunError(RuntimeError):
    """A stage failed; the run is marked failed and can be resumed."""


# --- code identity -----------------------------------------------------------------

def source_hashes():
    """Hashes of the code that decides a run's results: engine, sensors, agent and learning scripts."""
    agents = ROOT / 'backend' / 'agents' / 'match3'
    files = [ROOT / 'backend' / 'match3.py', ROOT / 'backend' / 'level_loader.py']
    files += [p for p in agents.glob('*.py') if p.name != 'registry.py']  # registering another agent changes nothing
    files += [*(agents / 'llm_common').glob('*.py'), *(agents / 'llm_v2').glob('*.py'),
              *(agents / 'llm_v2' / 'approved').glob('*.py'), *(ROOT / 'scripts').glob('llm_v2_*.py')]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


_LOADED_SOURCES = source_hashes()  # at import: the code this process runs, even if a file is edited later


def code_identity():
    """What a resume must match. Files alone are not enough: parameters and the detector manifest are data."""
    return {'policyId': policy.POLICY_ID, 'parameterHash': policy.parameter_hash(policy.load_parameters()),
            'toolFingerprint': tools.fingerprint(), 'detectorFingerprint': detectors.fingerprint(),
            'sources': dict(_LOADED_SOURCES)}


def identity_changes(recorded, current):
    """Names of the identity fields and source files that differ."""
    changed = [k for k in sorted((set(recorded) | set(current)) - {'sources'}) if recorded.get(k) != current.get(k)]
    before, after = recorded.get('sources') or {}, current.get('sources') or {}
    return changed + [name for name in sorted(set(before) | set(after)) if before.get(name) != after.get(name)]


def check_identity(data, event, *, allow=False):
    """Refuse to continue finished work on changed code, unless ``allow`` (logged in ``identityOverrides``).

    ``data`` is a run or series record. Records made before identities were
    stored cannot be checked; they stay resumable and only get a note.
    """
    recorded = data.get('identity')
    if recorded is None:
        event('identity', 'This record predates code identities; changes to code, tools or parameters since it '
                          'started cannot be detected.')
        return
    current = code_identity()
    changed = identity_changes(recorded, current)
    if not changed:
        return
    if not allow:
        raise RunError(f'Code, tools or parameters changed since this run started ({", ".join(changed)}). Finished '
                       'stages would be mixed with results of the new code. Start a new run, restore the earlier '
                       'code, or resume with --allow-code-change.')
    data.setdefault('identityOverrides', []).append({'utc': utc(), 'changed': changed, 'previous': recorded})
    data['identity'] = current
    event('identity', f'Continuing on changed code (--allow-code-change): {", ".join(changed)}.')


# --- run state ---------------------------------------------------------------------

class Run:
    """``run.json`` (status, settings, stages, budgets, calls, errors) + events."""

    def __init__(self, root):
        self.root = Path(root)
        self.data = read_json(self.root / 'run.json')
        if self.data is None:
            raise RunError(f'No learning run at {self.root}.')

    @classmethod
    def create(cls, root, settings, stages=STAGES):
        root = Path(root)
        identity = code_identity()
        root.mkdir(parents=True, exist_ok=False)
        data = {'schemaVersion': SCHEMA_VERSION, 'runId': root.name, 'status': 'created',
                'createdUtc': utc(), 'updatedUtc': utc(), 'policyId': policy.POLICY_ID, 'identity': identity,
                'settings': settings, 'activeMemory': None,
                'stages': {name: {'status': 'pending'} for name in stages},
                'budgets': {pool: {'limit': limit, 'used': 0} for pool, limit in settings['budgets'].items()},
                'calls': [], 'errors': [], 'summary': {}}
        write_json(root / 'run.json', data)
        return cls(root)

    def save(self):
        self.data['updatedUtc'] = utc()
        write_json(self.root / 'run.json', self.data)

    def event(self, kind, message, **fields):
        record = {'utc': utc(), 'kind': kind, 'message': message, **fields}
        with (self.root / 'events.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(record, default=str) + '\n')
        print(f'[{kind}] {message}', flush=True)

    def done(self, stage):
        return self.data['stages'][stage]['status'] == 'done'

    def check_identity(self, *, allow=False):
        """Compare the code with the run's own, unless every stage is done (nothing would run on it)."""
        if all(stage['status'] == 'done' for stage in self.data['stages'].values()):
            return
        check_identity(self.data, self.event, allow=allow)
        self.save()

    @contextmanager
    def stage(self, name):
        entry = self.data['stages'][name]
        entry.update(status='running', startedUtc=utc(), attempts=entry.get('attempts', 0) + 1)
        entry.pop('error', None)
        self.data['status'] = 'running'
        self.data['currentStage'] = name
        self.save()
        self.event('stage-start', f'{name} started', stage=name)
        started = time.monotonic()
        try:
            yield entry
        except BaseException as exc:
            message = f'{type(exc).__name__}: {exc}'
            entry.update(status='failed', finishedUtc=utc(), durationMs=elapsed_ms(started), error=message)
            self.data['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            self.data['errors'].append({'utc': utc(), 'stage': name, 'error': message,
                                        'traceback': traceback.format_exc()[-4000:]})
            self.save()
            self.event('stage-failed', f'{name} failed: {message}', stage=name)
            raise
        entry.update(status='done', finishedUtc=utc(), durationMs=elapsed_ms(started))
        self.save()
        self.event('stage-done', f'{name} done in {entry["durationMs"]} ms', stage=name,
                   summary=entry.get('summary'))

    def path(self, *parts):
        return self.root.joinpath(*parts)


def setting(run, key):
    """A run setting, defaulting for runs created before the setting existed."""
    value = run.data['settings'].get(key)
    return DEFAULTS[key] if value is None else value


# --- locks -------------------------------------------------------------------------

@contextmanager
def file_lock(lock, label, on_stale=None):
    """One process per lock file; a stale lock (dead pid) is replaced."""
    lock = Path(lock)
    try:
        handle = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(lock.read_text().strip() or 0)
            os.kill(pid, 0)
            alive = pid > 0
        except (ValueError, ProcessLookupError, PermissionError, OSError):
            alive = False
        if alive:
            raise RunError(f'{label} is locked by running process {pid}.')
        lock.unlink(missing_ok=True)
        if on_stale:
            on_stale()
        handle = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(handle, 'w') as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def run_lock(run):
    """One process per run directory; a stale lock (dead pid) is replaced."""
    return file_lock(run.path('run.lock'), f'Run {run.root.name}',
                     lambda: run.event('lock', 'Replaced a stale run lock.'))


# --- model budgets -----------------------------------------------------------------

class BudgetedModel:
    """Counts and bounds model calls per pool; every call is timed and recorded.

    ``reserve``: calls of the series-wide cap that ``remaining`` leaves for other work.
    """

    def __init__(self, inner, run, pool, role, reserve=0):
        self.inner, self.run, self.pool, self.role, self.reserve = inner, run, pool, role, reserve

    def config(self):
        return self.inner.config()

    def remaining(self):
        """Calls left in this pool, bounded by the series-wide cap when the run is part of a series."""
        budget = self.run.data['budgets'][self.pool]
        left = budget['limit'] - budget['used']
        cap = self.run.data.get('callCap')
        return left if cap is None else min(left, cap['limit'] - cap['used'] - self.reserve)

    def decide(self, prompt_text):
        budget = self.run.data['budgets'][self.pool]
        cap = self.run.data.get('callCap')  # series-wide remaining calls, if part of a series
        if budget['used'] >= budget['limit']:
            raise ModelError(f'{self.pool} model-call budget exhausted ({budget["limit"]} calls).')
        if cap is not None and cap['used'] >= cap['limit']:
            raise ModelError(f'Series model-call cap exhausted ({cap["limit"]} calls for this round).')
        budget['used'] += 1
        if cap is not None:
            cap['used'] += 1
        call = {'utc': utc(), 'pool': self.pool, 'role': self.role, 'model': self.config().get('model'),
                'effort': self.config().get('effort'), 'promptChars': len(prompt_text)}
        started = time.monotonic()
        try:
            completion = self.inner.decide(prompt_text)
            call.update(ok=True, durationMs=completion.get('durationMs'), costUsd=completion.get('costUsd'))
            return completion
        except ModelError as exc:
            call.update(ok=False, error=str(exc)[:400])
            raise
        except Exception as exc:  # noqa: BLE001 — recorded, then re-raised
            call.update(ok=False, error=f'{type(exc).__name__}: {exc}'[:400])
            raise
        finally:
            call.setdefault('durationMs', elapsed_ms(started))
            call['wallMs'] = elapsed_ms(started)
            self.run.data['calls'].append(call)
            self.run.save()


def model_spec(model, effort, timeout):
    return {'model': model, 'effort': effort, 'timeoutSeconds': timeout}


# --- parent memory -----------------------------------------------------------------

def _is_parent_copy(directory, parent_info):
    """A finished copy of exactly this parent memory: both files match its hashes and ``meta.json`` exists."""
    files = (('strategies.json', 'strategiesSha256'), ('cases.json', 'casesSha256'))
    return (directory / 'meta.json').is_file() and all(
        (directory / name).is_file() and sha(directory / name) == parent_info[key] for name, key in files)


def copy_parent_memory(run, parent_info):
    """``memory/v000``: an exact copy of the parent memory, active until a version is adopted.

    Only the source stage calls this, before anything reads the copy. The copy is
    built aside and renamed into place, so ``v000`` is complete or absent. An
    incomplete copy of an interrupted earlier attempt is moved out of ``memory/``
    (never deleted) and made again. The parent's automatically activated tools
    (``llm_v2/activated.py``) are copied with it, so the run stays self-contained.
    """
    v0 = run.path('memory', 'v000')
    if v0.exists() and not _is_parent_copy(v0, parent_info):
        aside = run.path(f'memory-abandoned-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}')
        v0.rename(aside)
        run.event('memory', f'memory/v000 was not a complete copy of the parent memory; moved to {aside.name} and '
                            'copied again.')
    if not v0.exists():
        staged = run.path('memory', f'.v000-{uuid4().hex}')
        staged.mkdir(parents=True)
        try:
            shutil.copyfile(parent_info['strategiesPath'], staged / 'strategies.json')
            shutil.copyfile(parent_info['casesPath'], staged / 'cases.json')
            write_json(staged / 'meta.json', {'version': 'v000', 'status': 'parent-copy', 'createdUtc': utc(),
                                              'parent': parent_info, 'note': 'Exact copy of the parent memory.'})
            if not _is_parent_copy(staged, parent_info):
                raise RunError('The parent memory changed while it was copied; resume to copy it again.')
            staged.rename(v0)
        finally:
            shutil.rmtree(staged, ignore_errors=True)  # already gone after the rename
    inherited = activated.inherit(Path(parent_info['strategiesPath']).parent, run.root)
    if inherited.entries:
        run.event('tools', f'Inherited activated tools: {", ".join(e["name"] for e in inherited.entries)} '
                           f'({inherited.fingerprint}).')
    overlay = overlays.inherit(Path(parent_info['strategiesPath']).parent, run.root)
    if overlay:
        run.event('overlay', f'Inherited prompt overlay v{overlay.version} ({overlay.fingerprint}).')
    run.data['activeMemory'] = run.data['activeMemory'] or 'v000'
