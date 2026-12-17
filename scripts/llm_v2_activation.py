#!/usr/bin/env python3
"""Verify saved Tool Author drafts and activate the sound ones for one run (no model call).

The learning pipeline calls ``activate_run`` at its very end; ingest runs do the same
with the archived draft of a discovery run. The command line processes drafts that
earlier runs already saved::

  python3 scripts/llm_v2_activation.py --last-runs 10          # check only, writes nothing
  python3 scripts/llm_v2_activation.py --last-runs 10 --yes    # activate in a NEW derived run

A draft becomes active only when every step holds; otherwise the reason is recorded:

  record    outcome ``authored`` by a real model, source and contexts as recorded
  gate      ``authored_gate`` and no handler that could swallow the run-time limit
  name      not an existing tool, verifier, staged proposal or other active tool; the
            same source is never active twice (same name and source = already active)
  fixtures  at least one positive and one near-negative; one positive uses a real
            context of the author's own evidence
  worker    the code runs only in a separate process with a timeout: all fixtures pass,
            no shape, purity, bounds or determinism violation, no score or rank field,
            a probability only as null or 0..1 with its ``probabilityBasis``,
            and at least one finding on a context that tools get during play

The worker samples the fixed validation levels plus the decisions the draft was
written from, under two hash seeds, so an order that depends on hashing is found.
It checks form and behaviour. It does not prove that a reported number is right.

Activation is isolated (``llm_v2/activated.py``): the tools belong to the run and are
used only by games that select its memory. The approved manifest, ``proposals/``,
earlier runs and the engine are never written. An active tool has no weight.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import activated, detectors, memory as memory_module, plugins, policy, tools  # noqa: E402
from agents.match3.llm_v2 import verifiers  # noqa: E402
import llm_v2_explore as explore  # noqa: E402
import llm_v2_run as runs  # noqa: E402
import llm_v2_states as states  # noqa: E402
import llm_v2_training as training  # noqa: E402

RUNS_ROOT = ROOT / 'output' / 'llm-v2-learning'
AUDIT = 'audit.json'
KIND = 'tool-activation'
VALIDATION_VERSION = 2  # raise it when a check changes: the command then validates again (2: probability basis)
TIMEOUT = 300           # seconds per worker process
HASH_SEEDS = ('1', '2')
MAX_ACTIVE = 12         # every active tool costs prompt space on every move
MAX_SOURCE_BOARDS = 8
NAME = re.compile(r'[a-z][a-z0-9_]{2,63}')
# Field names that would judge a move instead of measuring it. The player decides.
VERDICT_WORDS = frozenset('score rank ranking weight best recommend recommended recommendation prefer preferred '
                          'priority advice verdict'.split())
ACCEPTED = ('activated', 'already-active')
# Keys that state a chance; a number there needs ``probabilityBasis`` (null means unknown).
PROBABILITY_WORDS = frozenset(('probability', 'chance', 'odds'))


class Refused(Exception):
    """A draft that does not become active; ``stage`` names the check that stopped it."""

    def __init__(self, stage, reason):
        super().__init__(reason)
        self.stage = stage


# --- reading a draft -------------------------------------------------------------------

def _source_decisions(record, directory):
    """The recorded decisions the author saw, as restorable references."""
    run = runs.read_json(directory.parent.parent / 'run.json') or {}
    settings = run.get('settings') or {}
    log = (record.get('episode') or {}).get('gameLog') or settings.get('gameLog')
    steps = (record.get('evidence') or {}).get('steps') or []
    if not steps and type(record.get('step')) is int:  # a reviewer-requested draft was written from one decision
        steps = [{'step': record['step']}]
    out = []
    for step in steps[:MAX_SOURCE_BOARDS]:
        if step.get('episode'):
            out.append({'episode': step['episode'], 'step': step['step'],
                        'episodesDir': str(runs.abs_path(settings.get('episodesDir') or states.EPISODES))})
        elif log:
            out.append({'log': str(runs.abs_path(log)), 'step': step['step']})
    return out


def read_draft(record_path):
    """The verified contents of one saved ``authored`` record. Nothing is executed."""
    path = Path(record_path)
    record = runs.read_json(path)
    if record is None or path.name != 'record.json':
        raise Refused('record', f'No Tool Author record at {path}.')
    if record.get('outcome') != 'authored':
        raise Refused('record', f'The record outcome is {record.get("outcome")!r}, not "authored".')
    if (record.get('model') or {}).get('adapter') == 'fake':
        raise Refused('record', 'The draft was written by an offline fake model.')
    directory = path.parent
    try:
        source = (directory / record['source']['file']).read_text(encoding='utf8')
        fixtures = json.loads((directory / 'fixtures.json').read_text(encoding='utf8'))
        contexts = {c['id']: c['context'] for c in json.loads((directory / 'contexts.json').read_text(encoding='utf8'))}
        parsed = {key: str(record['parsed'][key]) for key in ('description', 'applicability')}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise Refused('record', f'The saved draft is incomplete: {type(exc).__name__}: {exc}') from exc
    reasons = activated.gate(source)
    if reasons:
        raise Refused('gate', 'The source fails the gate: ' + '; '.join(reasons))
    fingerprint = plugins.source_fingerprint(source)
    if fingerprint != record.get('sourceFingerprint'):
        raise Refused('record', f'The source changed since it was authored ({fingerprint}).')
    name = record.get('name')
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise Refused('name', f'{name!r} is not a lower-case tool name.')
    _check_fixture_set(fixtures, contexts)
    entry = {'name': name, 'sourceFingerprint': fingerprint, 'description': parsed['description'],
             'applicability': parsed['applicability'], 'readsPostFall': plugins.reads_post_fall(source),
             'author': {'record': runs.rel(path), 'run': record.get('run'),
                        'model': (record.get('model') or {}).get('model')}}
    entry['sourceFile'] = f'sources/{activated.source_name(entry)}'
    return {'entry': entry, 'source': source, 'fixtures': fixtures, 'decisions': _source_decisions(record, directory)}


def _check_fixture_set(fixtures, contexts):
    """The fixtures must be able to fail: both roles, honest counts, and one positive on real evidence."""
    if not isinstance(fixtures, list):
        raise Refused('fixtures', 'The fixtures are not a list.')
    grounded, roles = False, set()
    for fixture in fixtures:
        if not isinstance(fixture, dict) or not isinstance(fixture.get('context'), dict) \
                or type(fixture.get('expectCount')) is not int or not isinstance(fixture.get('name'), str):
            raise Refused('fixtures', 'A fixture is malformed.')
        role, count = fixture.get('role'), fixture['expectCount']
        if (role, count > 0) not in (('positive', True), ('near-negative', False)):
            raise Refused('fixtures', f'Fixture {fixture["name"]}: role {role!r} does not fit expectCount {count}.')
        roles.add(role)
        reference = fixture.get('contextRef')
        if reference is not None:
            if contexts.get(reference) != fixture['context']:
                raise Refused('fixtures', f'Fixture {fixture["name"]} differs from the saved context {reference}.')
            grounded = grounded or role == 'positive'
    if roles != {'positive', 'near-negative'}:
        raise Refused('fixtures', 'At least one positive and one near-negative fixture are required.')
    if not grounded:
        raise Refused('fixtures', 'No positive fixture uses a real context of the recorded evidence.')


# --- names -----------------------------------------------------------------------------

def _staged_fingerprint(path):
    try:
        source = training._generated_source(training.ast.parse(path.read_text(encoding='utf8')))
    except (OSError, SyntaxError, ValueError):
        return None
    return plugins.source_fingerprint(source) if source else None


def known_tools():
    """``{name: (fingerprint or None, where)}`` of every name a new tool must not take."""
    known = {t['name'].split(':', 1)[-1]: (None, 'the tool catalog') for t in explore.tool_catalog()['tools']}
    known.update({v['id']: (None, 'the strategy verifiers') for v in verifiers.catalog()})
    known.update({name: (None, 'the fixed detectors') for name in (*detectors.FROZEN_IDS, *tools.DEDICATED_DETECTORS)})
    for path in sorted(training.PROPOSALS_DIR.glob('*_proposal.py')):
        known.setdefault(path.stem[:-len('_proposal')], (_staged_fingerprint(path), 'the staged proposals'))
    known.update({p['name']: (p['sourceFingerprint'], 'the approved manifest')
                  for p in plugins.load_manifest()['plugins']})
    return known


def check_name(entry, known, entries):
    """True when exactly this tool is active already; raises ``Refused`` on any conflict."""
    name, fingerprint = entry['name'], entry['sourceFingerprint']
    active = {e['name']: e['sourceFingerprint'] for e in entries}
    approved = {n: f for n, (f, where) in known.items() if where == 'the approved manifest'}
    for where, names in (('this memory', active), ('the approved manifest', approved)):
        if names.get(name) == fingerprint:
            return True
        twin = next((n for n, f in names.items() if f == fingerprint), None)
        if twin:
            raise Refused('name', f'The same source is already active as {twin} in {where}.')
    if name in active:
        raise Refused('name', f'{name} is already active with another source; an active tool is never replaced.')
    if name in known and known[name][0] != fingerprint:
        raise Refused('name', f'The name {name} is taken by {known[name][1]}.')
    return False


# --- worker ----------------------------------------------------------------------------

def _key_words(key):
    """The lower-case words of a camelCase, snake_case or kebab-case key."""
    return set(re.sub(r'([A-Z])', r' \1', str(key)).lower().replace('_', ' ').replace('-', ' ').split())


def _verdict_fields(value):
    """Keys anywhere in a finding that rate a move."""
    if isinstance(value, dict):
        own = [k for k in value if VERDICT_WORDS & _key_words(k)]
        return own + [k for item in value.values() for k in _verdict_fields(item)]
    return [k for item in value for k in _verdict_fields(item)] if isinstance(value, (list, tuple)) else []


def _probability_problems(value):
    """Probability fields that are neither null nor a number from 0 to 1 with a stated basis beside them.

    A conditional finding (``tool_author.CONDITIONAL_GUIDANCE``) may give a number only with
    the mechanic or assumption that justifies it; an unknown chance is null, not a guess.
    """
    problems = []
    if isinstance(value, dict):
        basis = str(value.get('probabilityBasis') or '').strip()
        for key, item in value.items():
            words = _key_words(key)
            if PROBABILITY_WORDS & words and 'basis' not in words and item is not None:
                if type(item) not in (int, float) or not 0 <= item <= 1:
                    problems.append(f'{key}={item!r} is not null or a number from 0 to 1')
                elif not basis or basis.lower() == 'unknown':
                    problems.append(f'{key}={item!r} has no probabilityBasis')
            problems += _probability_problems(item)
    elif isinstance(value, (list, tuple)):
        problems += [p for item in value for p in _probability_problems(item)]
    return problems


def _outside(found, size):
    """Cells of the findings (position, follow-up action) that are not on the ``(height, width)`` board."""
    cells = []
    for item in found if isinstance(found, list) else ():
        if isinstance(item, dict):
            follow = item.get('followupAction')
            cells += [item.get('position'), *((follow.get(k) for k in ('from', 'to', 'at'))
                                              if isinstance(follow, dict) else ())]
    return [c for c in cells if isinstance(c, (list, tuple)) and len(c) == 2
            and not all(type(v) is int and 0 <= v < limit for v, limit in zip(c, size))]


def _digest(parts):
    return hashlib.sha256('\n'.join(parts).encode('utf8')).hexdigest()


def run_checks(request, before_run=None):
    """Everything that executes the draft. Called in the worker process only (tests may call it directly).

    ``before_run`` runs after the boards are built and before the first line of the draft.
    """
    source = request['source']
    reads = plugins.reads_post_fall(source)
    contexts, problems, restored = training._sample_contexts(post_fall=reads), [], 0
    levels = {level: training.Match3(level) for level in sorted({c[0] for c in contexts})}
    # Not every play-time context holds the board, so the size comes from the engine (context object -> size).
    sizes = {id(part): (levels[c[0]].height, levels[c[0]].size) for c in contexts for part in c[1:]}
    for decision in request['decisions']:
        try:
            target = (states.from_episode(decision['episode'], decision['step'], root=Path(decision['episodesDir']))
                      if decision.get('episode') else states.from_game_log(decision['log'], decision['step']))
            found = list(training._action_contexts(target.env, f'source:{target.meta.get("level")}', post_fall=reads))
            sizes.update({id(part): (target.env.height, target.env.size) for c in found for part in c[1:]})
            contexts += found
            restored += 1
        except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
            problems.append(f'step {decision.get("step")}: {type(exc).__name__}: {exc}'[:300])
    if before_run:
        before_run()
    detect = activated.compile_source(request['name'], source)
    outputs = []

    def checked(context):
        found = activated.run_bounded(detect, context)
        text = json.dumps(found, sort_keys=True, allow_nan=False)
        if json.dumps(activated.run_bounded(detect, context), sort_keys=True, allow_nan=False) != text:
            raise ValueError('two calls on the same context gave different findings')
        verdicts = _verdict_fields(found)
        if verdicts:
            raise ValueError(f'a finding rates the move instead of measuring it: {sorted(set(map(str, verdicts)))}')
        unjustified = _probability_problems(found)
        if unjustified:
            raise ValueError(f'an unjustified probability: {unjustified[:3]}')
        outside = _outside(found, sizes[id(context)]) if id(context) in sizes else []
        if outside:
            raise ValueError(f'cells outside the board: {outside[:3]}')
        outputs.append(text)
        return found

    fixtures = training._check_fixtures(checked, request['fixtures'])
    samples, runtime = training._check_all_contexts(checked, contexts)
    for part in (samples, runtime):
        part.update(violationCount=len(part['violations']), violations=part['violations'][:20])
    return {'fixtures': fixtures, 'samples': samples, 'runtimeSamples': runtime,
            'sourceBoards': {'requested': len(request['decisions']), 'restored': restored, 'problems': problems},
            'contextsSha256': _digest([json.dumps(c, default=str) for c in contexts]),
            'findingsSha256': _digest(outputs)}


def _limit_process():
    """Defence in depth for the worker: no file growth. Not a sandbox."""
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    except (ImportError, ValueError, OSError):
        pass  # not available on this platform; the gate already refuses file access


def worker_main():
    request = json.loads(sys.stdin.read())
    json.dump(run_checks(request, before_run=_limit_process), sys.stdout)


def _run_worker(request, hash_seed, timeout):
    """One worker process with a minimal environment; a timeout or crash is a result, not an exception."""
    command = [sys.executable, '-s', str(Path(__file__).resolve()), '--worker']
    environment = {'PYTHONHASHSEED': hash_seed, 'PYTHONDONTWRITEBYTECODE': '1', 'PATH': os.defpath,
                   'PYTHONIOENCODING': 'utf-8'}
    try:
        done = subprocess.run(command, input=json.dumps(request), capture_output=True, encoding='utf8',
                              timeout=timeout, env=environment, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        return {'error': f'the validation did not finish within {timeout} seconds'}
    except OSError as exc:
        return {'error': f'the validation process could not start: {exc}'}
    if done.returncode != 0:
        return {'error': f'the validation process failed ({done.returncode}): {done.stderr.strip()[-600:]}'}
    try:
        return json.loads(done.stdout)
    except ValueError:
        return {'error': 'the validation process returned no readable result'}


def validate_draft(draft, *, timeout=TIMEOUT):
    """The validation record of one draft; raises ``Refused`` (with ``validation``) when it is not sound."""
    request = {'name': draft['entry']['name'], 'source': draft['source'], 'fixtures': draft['fixtures'],
               'decisions': draft['decisions']}
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(HASH_SEEDS)) as pool:
        results = list(pool.map(lambda seed: _run_worker(request, seed, timeout), HASH_SEEDS))
    error = next((r['error'] for r in results if 'error' in r), None)
    validation = {'validatedUtc': runs.utc(), 'durationMs': runs.elapsed_ms(started), 'timeoutSeconds': timeout,
                  'hashSeeds': list(HASH_SEEDS), **({'error': error} if error else results[0])}
    problem = error
    if not problem:
        failed = [f['name'] for f in validation['fixtures'] if not f['passed']]
        violations = sum(r[part]['violationCount'] for r in results for part in ('samples', 'runtimeSamples'))
        # Comparable only when the engine facts themselves were the same in both processes.
        validation['sameContexts'] = results[0]['contextsSha256'] == results[1]['contextsSha256']
        if failed or not validation['fixtures']:
            problem = f'fixtures failed: {failed}'
        elif violations:
            shown = [v for part in ('samples', 'runtimeSamples') for v in validation[part]['violations']][:1]
            problem = f'{violations} violations, e.g. {shown}'
        elif validation['sameContexts'] and results[0]['findingsSha256'] != results[1]['findingsSha256']:
            problem = 'the findings depend on the hash seed of the process, so a game could not be reproduced'
        elif not all(r['runtimeSamples']['opportunities'] for r in results):
            problem = (f'no finding on any of the {validation["runtimeSamples"]["supported"]} supported play-time '
                       'contexts; the tool would add nothing')
    validation['passed'] = problem is None
    if problem:
        refusal = Refused('worker', problem[:800])
        refusal.validation = validation
        raise refusal
    return validation


# --- deciding and storing --------------------------------------------------------------

def review_drafts(records, active, *, timeout=TIMEOUT, event=None):
    """Decide about every record, in order. Nothing is written."""
    entries, sources, decisions = [dict(e) for e in active.entries], dict(active.sources), []
    known = known_tools()
    for path in records:
        decision = {'record': runs.rel(path), 'name': None, 'sourceFingerprint': None}
        try:
            draft = read_draft(path)
            entry = draft['entry']
            decision.update(name=entry['name'], sourceFingerprint=entry['sourceFingerprint'])
            if check_name(entry, known, entries):
                decision.update(outcome='already-active', reason='Exactly this tool is active already.')
            elif len(entries) >= MAX_ACTIVE:
                raise Refused('limit', f'This memory already has {MAX_ACTIVE} active tools.')
            else:
                if event:
                    event('tools', f'{entry["name"]}: validating in a separate process (at most {timeout} s).')
                decision['validation'] = validate_draft(draft, timeout=timeout)
                entries.append(entry)
                sources[entry['name']] = draft['source']
                decision.update(outcome='activated', reason='Gate, names, fixtures and play-time checks passed.')
        except Refused as exc:
            decision.update(outcome='refused', stage=exc.stage, reason=str(exc))
            if getattr(exc, 'validation', None):
                decision['validation'] = exc.validation
        decisions.append(decision)
        if event:
            event('tools', f'{decision["name"] or decision["record"]}: {decision["outcome"]} - {decision["reason"]}')
    return {'decisions': decisions, 'entries': entries, 'sources': sources}


def _record_hashes(records):
    return [{'record': runs.rel(p), 'sha256': runs.sha(p) if Path(p).is_file() else None} for p in records]


def activate_run(root, records, *, timeout=TIMEOUT, event=None, reviewed=None):
    """Validate the drafts and store the resulting set in ``<root>/active-tools``; returns the audit.

    Every file is written once. The audit is written before the list that makes the tools
    active, so a retry after an interruption finishes the recorded decision and validates
    nothing twice. ``reviewed`` is a result of ``review_drafts`` for the same inherited set.
    """
    directory = Path(root) / activated.DIRECTORY
    inherited = directory / activated.INHERITED
    hashes = _record_hashes(records)
    audit = runs.read_json(directory / AUDIT)
    if audit is None:
        active = activated.load_set(inherited) if inherited.is_file() else activated.EMPTY
        reviewed = reviewed or review_drafts(records, active, timeout=timeout, event=event)
        for entry in reviewed['entries']:
            activated.write_once(directory / entry['sourceFile'], reviewed['sources'][entry['name']])
        audit = {'schemaVersion': 1, 'validationVersion': VALIDATION_VERSION, 'createdUtc': runs.utc(),
                 'records': hashes, 'inherited': active.fingerprint or None,
                 'environment': {'policyId': policy.POLICY_ID, 'toolFingerprint': tools.fingerprint(),
                                 'detectorFingerprint': detectors.fingerprint(),
                                 'python': platform.python_version(), 'maxLinesPerCall': activated.MAX_LINES,
                                 'sources': runs.code_identity()['sources']},
                 'decisions': reviewed['decisions'], 'tools': reviewed['entries'],
                 'fingerprint': activated.fingerprint(reviewed['entries']),
                 'note': 'Automatic validation: form, behaviour and reproducibility. It does not prove that a '
                         'reported number is right. Nothing was added to the approved manifest.'}
        activated.write_once(directory / AUDIT, json.dumps(audit, indent=2) + '\n')
    elif audit['records'] != hashes:
        raise runs.RunError(f'{runs.rel(directory / AUDIT)} was made from other Tool Author records; refusing to mix them.')
    elif event:
        event('tools', 'Reusing the recorded activation audit; nothing is validated again.')
    if any(d['outcome'] == 'activated' for d in audit['decisions']):
        sources = {e['name']: (directory / e['sourceFile']).read_text(encoding='utf8') for e in audit['tools']}
        activated.save_set(directory, activated.ACTIVATED, audit['tools'], sources)
    return audit


def summary(root, audit):
    """The short form kept in ``run.json``."""
    return {'status': 'ran', 'audit': runs.rel(Path(root) / activated.DIRECTORY / AUDIT),
            'activated': [d['name'] for d in audit['decisions'] if d['outcome'] == 'activated'],
            'activeTools': [e['name'] for e in audit['tools']], 'fingerprint': audit['fingerprint'],
            'decisions': [{k: d.get(k) for k in ('name', 'outcome', 'stage', 'reason', 'record', 'sourceFingerprint')}
                          for d in audit['decisions']]}


# --- saved records -> a derived run ----------------------------------------------------

def _request_fingerprint(parent_info, active, records):
    return _digest([json.dumps([VALIDATION_VERSION, activated.MAX_LINES, parent_info['strategiesSha256'],
                                parent_info['casesSha256'], activated.fingerprint(active.entries),
                                _record_hashes(records)])])


def _existing_run(runs_root, request):
    """An earlier derived run of exactly this request: finished, or unfinished by the same code."""
    for path in sorted(runs_root.glob('*/run.json')):
        data = runs.read_json(path) or {}
        settings = data.get('settings') or {}
        if settings.get('kind') != KIND or settings.get('requestFingerprint') != request:
            continue
        if data.get('status') == 'completed' or not runs.identity_changes(data.get('identity') or {},
                                                                          runs.code_identity()):
            return runs.Run(path.parent)
    return None


def derive_run(records, parent, *, confirm=True, timeout=TIMEOUT, runs_root=None, event=None):
    """Validate saved records on top of ``parent`` and store the sound tools in a NEW run.

    The new run is a child of the parent memory with an unchanged copy of it, so the
    parent and the runs of the records stay as they are. The same request returns the
    same run. Without ``confirm``, or when no draft is sound, nothing is written.
    """
    runs_root = Path(runs_root or RUNS_ROOT)
    records = [Path(p).resolve() for p in records]
    parent_spec = None if parent in (None, memory_module.BASELINE) else runs.abs_path(parent)
    parent_info = memory_module.describe(parent_spec)
    active = activated.load(parent_spec)
    request = _request_fingerprint(parent_info, active, records)
    if confirm:
        runs_root.mkdir(parents=True, exist_ok=True)
    with runs.file_lock(runs_root / 'tool-activation.lock', 'Tool activation') if confirm else nullcontext():
        run = _existing_run(runs_root, request)
        if run is not None and run.data['status'] == 'completed':
            return {'run': run, 'reused': True, 'decisions': run.data['toolActivation']['decisions']}
        reviewed = None
        if run is None or not run.path(activated.DIRECTORY, AUDIT).is_file():
            reviewed = review_drafts(records, active, timeout=timeout, event=event)
            if not confirm or not any(d['outcome'] == 'activated' for d in reviewed['decisions']):
                return {'run': None, 'reused': False, 'decisions': reviewed['decisions']}
        elif not confirm:
            audit = runs.read_json(run.path(activated.DIRECTORY, AUDIT))
            return {'run': None, 'reused': False, 'decisions': audit['decisions']}
        if run is None:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            run = runs.Run.create(runs_root / f'{stamp}-tools', {
                'kind': KIND, 'gameLog': None, 'fake': False, 'budgets': {}, 'requestFingerprint': request,
                'parentMemory': memory_module.BASELINE if parent_spec is None else runs.rel(parent_spec),
                'records': [runs.rel(p) for p in records]}, stages=('source', 'activate'))
            run.event('create', f'Derived from {run.data["settings"]["parentMemory"]} to activate saved tools.')
        with runs.run_lock(run):
            with run.stage('source'):
                runs.copy_parent_memory(run, parent_info)
            with run.stage('activate'):
                run.data['toolActivation'] = summary(run.root, activate_run(
                    run.root, records, timeout=timeout, event=run.event, reviewed=reviewed))
            run.data['summary'] = {'memoryPath': runs.rel(run.path('memory', run.data['activeMemory'])),
                                   'activeTools': run.data['toolActivation']['activeTools']}
            run.data['status'] = 'completed'
            run.data.pop('currentStage', None)
            run.data['completedUtc'] = runs.utc()
            run.save()
    return {'run': run, 'reused': False, 'decisions': run.data['toolActivation']['decisions']}


def authored_records(run_dir):
    """Saved ``authored`` records of one run, in a fixed order."""
    return [path for path in sorted((Path(run_dir) / 'tool-authoring').glob('*/record.json'))
            if (runs.read_json(path) or {}).get('outcome') == 'authored']


def latest_runs(count, runs_root=None):
    """The newest ``count`` completed learning runs, oldest first (derived tool runs are not counted)."""
    found = []
    for path in sorted(Path(runs_root or RUNS_ROOT).glob('*/run.json'), reverse=True):
        data = runs.read_json(path) or {}
        if data.get('status') == 'completed' and (data.get('settings') or {}).get('kind') != KIND:
            found.append(path.parent)
            if len(found) == count:
                break
    return found[::-1]


# --- command line ----------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--last-runs', type=int, metavar='N',
                        help='The authored records of the newest N completed learning runs.')
    source.add_argument('--record', action='append', metavar='RECORD', help='One saved record.json (repeatable).')
    source.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--parent-memory', help='Memory to extend: a learning run, a memory version or "baseline" '
                                                '(default with --last-runs: the newest of those runs).')
    parser.add_argument('--yes', action='store_true', help='Activate in a new derived run. Without it nothing is written.')
    parser.add_argument('--timeout', type=int, default=TIMEOUT, help=f'Seconds per validation process ({TIMEOUT}).')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        return worker_main()
    if args.timeout < 1 or (args.last_runs is not None and args.last_runs < 1):
        parser.error('--timeout and --last-runs must be positive.')
    parent = args.parent_memory
    if args.last_runs is not None:
        chosen = latest_runs(args.last_runs)
        records = [path for run_dir in chosen for path in authored_records(run_dir)]
        if not records:
            parser.error(f'The newest {len(chosen)} completed runs have no authored record.')
        parent = parent or str(chosen[-1])
    else:
        records = args.record
        if not parent:
            parser.error('--record needs --parent-memory (the memory that the tools are added to).')
    try:
        result = derive_run(records, parent, confirm=args.yes, timeout=args.timeout,
                            event=lambda kind, message: print(f'[{kind}] {message}', file=sys.stderr, flush=True))
    except (runs.RunError, ValueError, OSError) as exc:
        print(f'Stopped: {exc}', file=sys.stderr)
        sys.exit(1)
    run = result['run']
    print(json.dumps({
        'parentMemory': parent, 'written': bool(run) and not result['reused'], 'reused': result['reused'],
        'run': runs.rel(run.root) if run else None,
        'decisions': [{**{k: d.get(k) for k in ('name', 'outcome', 'stage', 'reason', 'record', 'sourceFingerprint')},
                       **({'playTimeFindings': d['validation']['runtimeSamples']['opportunitiesByLevel']}
                          if 'runtimeSamples' in (d.get('validation') or {}) else {})}
                      for d in result['decisions']]}, indent=2))
    if run:
        print(f'Play with them: python3 scripts/play_llm_v2.py --memory {runs.rel(run.root)}\n'
              f'Learn on:       python3 scripts/llm_v2_learn.py --play --parent-memory {runs.rel(run.root)}')
    elif not args.yes and any(d['outcome'] == 'activated' for d in result['decisions']):
        print('Check only: nothing was written. Add --yes to activate the tools in a new run.')
    return result


if __name__ == '__main__':
    main()
