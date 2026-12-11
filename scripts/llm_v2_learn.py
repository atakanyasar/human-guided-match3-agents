#!/usr/bin/env python3
"""Observable, resumable learning orchestration for the LLM strategy agent (v2).

One developer command turns a completed V2 play log into a reviewed, validated
and (if it passes) adopted strategy-memory version:

  source    Use a completed ``play_llm_v2.py`` log (``--game-log DIR``) or first
            play a new game (``--play``, Claude Haiku 4.5 at low effort by
            default) into the run directory. Every source file is hashed.
  select    Replay the log exactly (each logged observation is verified) and
            score every step from recorded evidence: a stated expectation the
            observed outcome contradicts, a created/prepared rocket that did not
            materialise, immediate-vs-prepared rocket route confusion, and
            optional human disagreement (``--human-note``/``--human-action``).
            A bounded number of flagged steps become TRAINING cases; a separate
            set becomes HELD-OUT cases (never reviewed, never stored as cases).
  review    Each training case goes through the existing two-stage V2 review
            (``llm_v2_training.review_target``): the agent's logged decision is
            the blind decision (no extra decision call), training rollouts are
            run, and ONE review call is made to Claude Opus 5.5 at medium effort
            with the learning signals in the packet.
  candidates
            Validated model reviews become versioned candidate edits
            (link / refine / propose-strategy) with linked evidence. Detector
            proposals and evidence-derived fallbacks are RETAINED for human
            review, never adopted; generated code is never executed.
  validate  Each candidate is applied to a copy of the parent memory and must
            pass structural checks (schema round-trip, resolved case refs,
            version+1 with the full previous version retained, append-only
            cases, evidence linked to its source step, no held-out leakage,
            bounded summary and held-out prompt size). Optionally (on by
            default, bounded by ``--max-validation-calls``) the held-out states
            are re-decided under the parent and the staged memory with the same
            model and compared on route confusion, human agreement, decision
            failures and one matched single-outcome goal delta.
  activate  Passing edits are adopted as the run's next memory version unless
            the held-out comparison shows a regression. Improvement is claimed
            only when a non-fake held-out comparison actually ran and improved.

The shipped baseline (``llm_v2/strategies.json`` + ``cases.json``) is never
written; its hashes are re-checked. Use the result with
``play_llm_v2.py --memory output/llm-v2-learning/<run>`` or iterate with
``llm_v2_learn.py --play --parent-memory output/llm-v2-learning/<run>``.

Everything is recorded under ``output/llm-v2-learning/<run>/`` (``run.json``,
``events.jsonl``, ``source.json``, ``selection.json``, ``reviews/``,
``candidates.json``, ``validation.json``, ``memory/vNNN/``) and browsable at
``/learning.html`` on the local server. Rerun with ``--resume <run>`` after a
failure or interruption: finished stages and finished case reviews are reused,
so no model call is repeated.
"""
import argparse
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3, canonical_action  # noqa: E402
from agents.match3.llm_v2 import policy, tools  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module  # noqa: E402
from agents.match3.llm_v2.cases import CaseStore  # noqa: E402
from agents.match3.llm_v2.strategies import StrategyStore  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel, ModelError, DEFAULT_MODEL  # noqa: E402
import llm_v2_states as states  # noqa: E402
import llm_v2_training as training  # noqa: E402

RUNS_ROOT = ROOT / 'output' / 'llm-v2-learning'
SCHEMA_VERSION = 1
STAGES = ('source', 'select', 'review', 'candidates', 'validate', 'activate')
REVIEW_MODEL = 'claude-opus-5-5'
REVIEW_EFFORT = 'medium'
EDIT_KINDS = ('link', 'refine', 'propose-strategy')

LEARNING_TASK = (
    'Learning-run context: `revealed.recordedAction` is the move under review: the agent\'s own '
    'logged move, unless `humanNote` supplies a human-preferred move. `learningSignals` lists the '
    'concrete recorded evidence that selected this case (stated expectation vs. observed outcome, '
    'a created/prepared rocket that did not materialise, immediate-vs-prepared rocket route '
    'confusion, human disagreement). Propose at most ONE strategy edit that would help the agent on '
    'similar boards. Tag a case "supporting" when it shows the strategy\'s advice is right (including '
    'an agent move that ignored that advice and did worse) and "counterexample" only when following '
    'the strategy would have been wrong here. For refine or propose-strategy you may add '
    '"revisedSummary": "<complete replacement summary, at most 600 characters>" to the proposal. '
    'Never include code; a detector idea must use kind propose-detector with a one-sentence summary.'
)


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _ms(started):
    return round((time.monotonic() - started) * 1000)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _key(action):
    return json.dumps(canonical_action(action), sort_keys=True)


def _write_json(path, value):
    """Atomic JSON write (temp file + replace) so a crash never leaves half a record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=str(path.parent), prefix='.' + path.name, suffix='.tmp')
    with os.fdopen(handle, 'w', encoding='utf8') as stream:
        stream.write(json.dumps(value, indent=2, default=str) + '\n')
    os.replace(temp, path)
    return path


def _read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else default


def _rel(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _abs(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


# --- run state ---------------------------------------------------------------------

class RunError(RuntimeError):
    """A stage failed; the run is marked failed and can be resumed."""


class Run:
    """``run.json`` (status, settings, stages, budgets, calls, errors) + events."""

    def __init__(self, root):
        self.root = Path(root)
        self.data = _read_json(self.root / 'run.json')
        if self.data is None:
            raise RunError(f'No learning run at {self.root}.')

    @classmethod
    def create(cls, root, settings):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=False)
        data = {'schemaVersion': SCHEMA_VERSION, 'runId': root.name, 'status': 'created',
                'createdUtc': _utc(), 'updatedUtc': _utc(), 'policyId': policy.POLICY_ID,
                'settings': settings, 'activeMemory': None,
                'stages': {name: {'status': 'pending'} for name in STAGES},
                'budgets': {pool: {'limit': limit, 'used': 0} for pool, limit in settings['budgets'].items()},
                'calls': [], 'errors': [], 'summary': {}}
        _write_json(root / 'run.json', data)
        return cls(root)

    def save(self):
        self.data['updatedUtc'] = _utc()
        _write_json(self.root / 'run.json', self.data)

    def event(self, kind, message, **fields):
        record = {'utc': _utc(), 'kind': kind, 'message': message, **fields}
        with (self.root / 'events.jsonl').open('a', encoding='utf8') as stream:
            stream.write(json.dumps(record, default=str) + '\n')
        print(f'[{kind}] {message}', flush=True)

    def done(self, stage):
        return self.data['stages'][stage]['status'] == 'done'

    @contextmanager
    def stage(self, name):
        entry = self.data['stages'][name]
        entry.update(status='running', startedUtc=_utc(), attempts=entry.get('attempts', 0) + 1)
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
            entry.update(status='failed', finishedUtc=_utc(), durationMs=_ms(started), error=message)
            self.data['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            self.data['errors'].append({'utc': _utc(), 'stage': name, 'error': message,
                                        'traceback': traceback.format_exc()[-4000:]})
            self.save()
            self.event('stage-failed', f'{name} failed: {message}', stage=name)
            raise
        entry.update(status='done', finishedUtc=_utc(), durationMs=_ms(started))
        self.save()
        self.event('stage-done', f'{name} done in {entry["durationMs"]} ms', stage=name,
                   summary=entry.get('summary'))

    def path(self, *parts):
        return self.root.joinpath(*parts)


@contextmanager
def run_lock(run):
    """One process per run directory; a stale lock (dead pid) is replaced."""
    lock = run.path('run.lock')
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
            raise RunError(f'Run {run.root.name} is locked by running process {pid}.')
        lock.unlink(missing_ok=True)
        run.event('lock', 'Replaced a stale run lock.')
        handle = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(handle, 'w') as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


class BudgetedModel:
    """Counts and bounds model calls per pool; every call is timed and recorded."""

    def __init__(self, inner, run, pool, role):
        self.inner, self.run, self.pool, self.role = inner, run, pool, role

    def config(self):
        return self.inner.config()

    def remaining(self):
        budget = self.run.data['budgets'][self.pool]
        return budget['limit'] - budget['used']

    def decide(self, prompt_text):
        budget = self.run.data['budgets'][self.pool]
        if budget['used'] >= budget['limit']:
            raise ModelError(f'{self.pool} model-call budget exhausted ({budget["limit"]} calls).')
        budget['used'] += 1
        call = {'utc': _utc(), 'pool': self.pool, 'role': self.role, 'model': self.config().get('model'),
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
            call.setdefault('durationMs', _ms(started))
            call['wallMs'] = _ms(started)
            self.run.data['calls'].append(call)
            self.run.save()


def _model_spec(model, effort, timeout):
    return {'model': model, 'effort': effort, 'timeoutSeconds': timeout}


def make_models(settings):
    """Real CLI adapters (or the offline fake) for each role."""
    if settings.get('fake'):
        return {role: training.FakeDecisionModel(model=f'fake-{role}')
                for role in ('decision', 'review', 'validation')}
    out = {}
    for role in ('decision', 'review', 'validation'):
        spec = settings['models'][role]
        out[role] = ClaudeModel(model=spec['model'], timeout=spec['timeoutSeconds'], effort=spec['effort'])
    return out


# --- stage: source -----------------------------------------------------------------

def _step_files(log_dir):
    files = sorted(p for p in Path(log_dir).glob('[0-9][0-9][0-9].json'))
    for index, path in enumerate(files):
        if path.name != f'{index:03d}.json':
            raise RunError(f'Game log steps are not contiguous at {path.name}.')
    return files


def check_log(log_dir):
    """A completed V2 play log: config + summary + contiguous step records."""
    log_dir = Path(log_dir)
    config, summary = _read_json(log_dir / 'config.json'), _read_json(log_dir / 'summary.json')
    if config is None:
        raise RunError(f'{log_dir} has no config.json; not a play_llm_v2.py log.')
    if summary is None:
        raise RunError(f'{log_dir} has no summary.json; the game log is not complete.')
    if not str(config.get('policyId', '')).startswith('llm-strategy-v2'):
        raise RunError(f'{log_dir} is not a V2 log (policyId {config.get("policyId")!r}).')
    files = _step_files(log_dir)
    if not files:
        raise RunError(f'{log_dir} contains no decision steps.')
    hashes = {p.name: _sha(p) for p in sorted(log_dir.glob('*.json'))}
    return config, summary, files, hashes


def stage_source(run, models):
    settings = run.data['settings']
    if settings.get('play'):
        play = settings['play']
        game = run.path('game')
        if game.exists() and not (game / 'summary.json').exists():
            abandoned = run.path(f'game-abandoned-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}')
            game.rename(abandoned)
            run.event('play', f'Incomplete earlier game moved to {abandoned.name}; replaying.')
        if not game.exists():
            import play_llm_v2
            parent = settings.get('parentMemory')
            run.event('play', f'Playing {play["level"]} / {play["seed"]} for up to {play["maxDecisions"]} '
                              f'decisions with memory {parent or "baseline"}.')
            model = BudgetedModel(models['decision'], run, 'play', 'gameplay')
            play_llm_v2.run_game(model, level=play['level'], seed=play['seed'],
                                 max_decisions=play['maxDecisions'], move_limit=play.get('moveLimit'),
                                 memory=_abs(parent) if parent and parent != memory_module.BASELINE else None,
                                 output=game)
        settings['gameLog'] = _rel(game)
        run.save()
    log_dir = _abs(settings['gameLog'])
    config, summary, files, hashes = check_log(log_dir)
    previous = _read_json(run.path('source.json'))
    if previous and previous['files'] != hashes:
        raise RunError('The source game log changed since this run started; refusing to resume on it.')
    logged_memory = (config.get('memory') or {}).get('memory')
    parent = settings.get('parentMemory')
    if parent is None:
        parent = logged_memory if logged_memory and logged_memory != memory_module.BASELINE else memory_module.BASELINE
        settings['parentMemory'] = parent if parent == memory_module.BASELINE else _rel(parent)
    parent_spec = None if settings['parentMemory'] == memory_module.BASELINE else _abs(settings['parentMemory'])
    parent_info = memory_module.describe(parent_spec)
    baseline = memory_module.describe(None)
    source = {'gameLog': _rel(log_dir), 'files': hashes, 'steps': len(files),
              'level': config.get('level'), 'seed': config.get('seed'), 'moveLimit': config.get('moveLimit'),
              'policyId': config.get('policyId'), 'adapter': config.get('adapter'),
              'memoryAtPlay': config.get('memory') or {'memory': 'baseline (not recorded by this log)'},
              'gameStatus': summary.get('status'), 'decisionsMade': summary.get('decisionsMade'),
              'stopped': summary.get('stopped'), 'parentMemory': parent_info,
              'baselineSha256': {'strategies': baseline['strategiesSha256'], 'cases': baseline['casesSha256']}}
    _write_json(run.path('source.json'), source)
    v0 = run.path('memory', 'v000')
    if not v0.exists():
        v0.mkdir(parents=True)
        shutil.copyfile(parent_info['strategiesPath'], v0 / 'strategies.json')
        shutil.copyfile(parent_info['casesPath'], v0 / 'cases.json')
        _write_json(v0 / 'meta.json', {'version': 'v000', 'status': 'parent-copy', 'createdUtc': _utc(),
                                       'parent': parent_info, 'note': 'Exact copy of the parent memory.'})
    run.data['activeMemory'] = run.data['activeMemory'] or 'v000'
    run.data['stages']['source']['summary'] = {'gameLog': source['gameLog'], 'steps': len(files),
                                               'parentMemory': settings['parentMemory']}


# --- stage: select -----------------------------------------------------------------

_STATED = re.compile(r'(?<![\[,.\d])(\d+)\s+(?:[a-z-]+\s+){0,3}?(?:obstacles?|vases?|ivy|orbs?|crates?|stones?|lanterns?|'
                     r'chains?|goals?|layers?|finish\w*|clear\w*|targets?)', re.I)
_FUTURE = re.compile(r'next turn|set\s*s?\s*up|setting up|prepar\w*|future|follow-?up', re.I)
_NOW = re.compile(r'\b(creat\w*|mak\w*|form\w*)\s+(?:an?\s+|the\s+)?(?:\w+\s+)?rockets?\b(?!.*next turn)', re.I)


def _rockets(observation):
    return sum(1 for row in observation.get('specials') or [] for cell in row
               if isinstance(cell, str) and cell.startswith('rocket'))


def step_signals(record, evidence, row, next_best_rocket):
    """Concrete, evidence-backed reasons a logged step is worth learning from."""
    signals = []
    plan = row['rocketPlan']
    outcome = record.get('observedResult') or {}
    observed = outcome.get('goalsClearedDelta')
    expectation = record.get('expectation') or {}
    observable = expectation.get('observable') or ''
    match = _STATED.search(observable)
    if match and observed is not None:
        stated = int(match.group(1))
        if 0 < stated <= 60 and observed < stated:
            signals.append({'kind': 'expectation-mismatch', 'severity': 2 + min(1.0, (stated - observed) / stated),
                            'detail': f'Stated "{observable[:160]}" (parsed {stated} goal units); the single '
                                      f'observed outcome cleared {observed}.',
                            'evidence': {'stated': stated, 'observed': observed, 'parsedFrom': 'expectation.observable'}})
    if plan['createsRocketNow'] and record.get('after') is not None \
            and _rockets(record['after']) <= _rockets(record['before']):
        signals.append({'kind': 'expectation-mismatch', 'severity': 1,
                        'detail': 'Evidence said this move creates a rocket now, but no additional rocket was on '
                                  'the board afterwards (a cascade may have fired it).',
                        'evidence': {'rocketsBefore': _rockets(record['before']),
                                     'rocketsAfter': _rockets(record['after'])}})
    if plan['preparesRocket'] and plan['preparedRocketReach'] > 0 and next_best_rocket is not None \
            and next_best_rocket < plan['preparedRocketReach']:
        signals.append({'kind': 'expectation-mismatch', 'severity': 2 if next_best_rocket == 0 else 1,
                        'detail': f'Prepared a rocket reaching {plan["preparedRocketReach"]} distinct obstacles; '
                                  f'next turn the best creatable rocket reached {next_best_rocket} (refill-dependent).',
                        'evidence': {'preparedRocketReach': plan['preparedRocketReach'],
                                     'nextBestImmediateRocketReach': next_best_rocket}})
    preferred, best_now, best_prep = training.rule_route(evidence)
    route = training._route(row)
    base = {'route': route, 'ruleRoute': preferred, 'bestImmediateRocketReach': best_now,
            'bestPreparedRocketReach': best_prep, 'chosenImmediateReach': plan['immediateRocketReach'],
            'chosenPreparedReach': plan['preparedRocketReach'], 'prepareVsImmediate': plan.get('prepareVsImmediate')}
    if preferred and route in ('immediate', 'prepare') and route != preferred:
        signals.append({'kind': 'rocket-route-confusion', 'severity': 2,
                        'detail': f'Chose a {route} rocket move while the distinct-reach rule prefers {preferred} '
                                  f'(best now {best_now}, best prepared {best_prep}).', 'evidence': base})
    elif route == 'prepare' and plan.get('prepareVsImmediate') == 'no-payoff-turn-left':
        signals.append({'kind': 'rocket-route-confusion', 'severity': 2,
                        'detail': 'Prepared a rocket with no payoff turn left.', 'evidence': base})
    text = f'{record.get("rationale") or ""} {observable}'
    if 'rocket' in text.lower():
        if _FUTURE.search(text) and not plan['preparesRocket']:
            what = 'an immediate rocket as a future one' if plan['createsRocketNow'] else \
                'a future rocket the evidence does not show'
            signals.append({'kind': 'rocket-route-confusion', 'severity': 1,
                            'detail': f'The rationale describes {what} (text-derived).', 'evidence': base})
        elif _NOW.search(text) and not plan['createsRocketNow'] and plan['preparesRocket']:
            signals.append({'kind': 'rocket-route-confusion', 'severity': 1,
                            'detail': 'The rationale describes a prepared rocket as created now (text-derived).',
                            'evidence': base})
    if preferred and route == 'other' and 'prepare_rocket_vs_immediate' in (record.get('strategiesCited') or []):
        signals.append({'kind': 'rocket-route-confusion', 'severity': 1,
                        'detail': f'Cited the rocket strategy but chose a non-rocket move while the rule prefers '
                                  f'{preferred}.', 'evidence': base})
    if observed == 0 and not signals:
        signals.append({'kind': 'no-progress', 'severity': 0.5,
                        'detail': 'The move cleared no goal units in its single observed outcome.',
                        'evidence': {'observed': observed}})
    return signals


def _human_notes(settings):
    return {int(k): v for k, v in (settings.get('humanNotes') or {}).items()}


def stage_select(run):
    settings = run.data['settings']
    log_dir = _abs(settings['gameLog'])
    source = _read_json(run.path('source.json'))
    config = _read_json(log_dir / 'config.json')
    parameters = policy.load_parameters()
    env = Match3(config['level'])
    env.reset(config['seed'])
    if config.get('moveLimit') is not None:
        env.moves = config['moveLimit']
    notes = _human_notes(settings)
    rows, warnings = [], []
    for path in _step_files(log_dir):
        record = _read_json(path)
        step = record['step']
        if json.loads(json.dumps(env.observe())) != record['before']:
            raise RunError(f'Replayed state differs from the logged state at step {step}.')
        evidence = tools.collect(env, parameters)
        by_key = {_key(r['action']): r for r in evidence['rows']}
        row = by_key.get(_key(record['action']))
        if row is None:
            raise RunError(f'Logged action at step {step} is not legal in the replayed state.')
        if record.get('toolFingerprint') and record['toolFingerprint'] != tools.fingerprint():
            warnings.append(f'step {step}: evidence tools changed since the game was played')
        entry = {'step': step, 'file': path.name, 'sha256': source['files'][path.name],
                 'action': record['action'], 'boardFingerprint': policy.board_fingerprint(env),
                 'decisionSource': record.get('decisionSource'), 'route': training._route(row),
                 'goalsClearedDelta': (record.get('observedResult') or {}).get('goalsClearedDelta'),
                 'bestImmediateRocketReach': evidence['bestImmediateRocketReach'],
                 '_record': record, '_evidence': evidence, '_row': row}
        note = notes.get(step)
        if note:
            entry['humanNote'] = dict(note)
            preferred = note.get('preferredAction')
            if preferred is not None:
                legal = states.match_legal(env, preferred)
                if legal is None:
                    entry['humanNote']['error'] = 'preferredAction is not legal in this state; kept as text only.'
                    entry['humanNote'].pop('preferredAction')
                else:
                    entry['humanNote']['preferredAction'] = legal
        rows.append(entry)
        if not env.step(record['action']).get('ok'):
            raise RunError(f'Logged action at step {step} cannot be replayed.')
    for index, entry in enumerate(rows):
        next_best = rows[index + 1]['bestImmediateRocketReach'] if index + 1 < len(rows) else None
        signals = step_signals(entry['_record'], entry['_evidence'], entry['_row'], next_best)
        note = entry.get('humanNote')
        if note:
            preferred = note.get('preferredAction')
            disagrees = preferred is not None and _key(preferred) != _key(entry['action'])
            if disagrees or note.get('text'):
                signals.append({'kind': 'human-disagreement', 'severity': 3,
                                'detail': ('Human prefers ' + json.dumps(preferred) if disagrees else 'Human note')
                                + (f': "{note.get("text")}"' if note.get('text') else '.'),
                                'evidence': {'preferredAction': preferred, 'text': note.get('text')}})
        entry['signals'] = signals
        entry['score'] = round(sum(s['severity'] for s in signals), 3)
        entry['primarySignal'] = max(signals, key=lambda s: s['severity'])['kind'] if signals else None
    for entry in rows:
        for key in ('_record', '_evidence', '_row'):
            entry.pop(key)
    logged_steps = {e['step'] for e in rows}
    warnings += [f'human note for step {s} ignored: the log has no such step' for s in notes if s not in logged_steps]
    max_cases, held_quota = settings['maxCases'], settings['heldOut']
    human = lambda e: any(s['kind'] == 'human-disagreement' for s in e['signals'])  # noqa: E731
    ranked = sorted((e for e in rows if e['signals'] and e['primarySignal'] != 'no-progress'),
                    key=lambda e: (not human(e), -e['score'], e['step']))
    weak = sorted((e for e in rows if e['primarySignal'] == 'no-progress'), key=lambda e: e['step'])
    train, held = [], []
    for position, entry in enumerate(ranked + weak):
        if len(train) < max_cases and (position % 2 == 0 or len(held) >= held_quota):
            entry['status'], entry['reason'] = 'training', 'Flagged by recorded evidence; selected for review.'
            train.append(entry)
        elif len(held) < held_quota:
            entry['status'], entry['reason'] = 'held-out', 'Flagged; reserved as a held-out validation state.'
            held.append(entry)
        else:
            entry['status'], entry['reason'] = 'rejected', 'Flagged, but the case/held-out quotas are full.'
    unflagged = [e for e in rows if not e['signals']]
    if len(held) < held_quota and unflagged:
        spread = unflagged[::max(1, len(unflagged) // (held_quota - len(held)))][:held_quota - len(held)]
        for entry in spread:
            entry['status'] = 'held-out'
            entry['reason'] = 'Not flagged; held out as a regression-check state.'
            held.append(entry)
    for entry in rows:
        entry.setdefault('status', 'not-selected')
        entry.setdefault('reason', 'No learning signal in the recorded evidence.')
    selection = {'createdUtc': _utc(), 'gameLog': settings['gameLog'], 'maxCases': max_cases,
                 'heldOutQuota': held_quota, 'warnings': warnings,
                 'training': [e['step'] for e in train], 'heldOut': [e['step'] for e in held],
                 'method': 'Rank flagged steps (human disagreement first, then summed signal severity, ties by '
                           'step); alternate training / '
                           'held-out assignment so both sets cover similar signals; fill missing held-out '
                           'slots with evenly spaced unflagged steps. Held-out states are never reviewed or '
                           'stored as cases.',
                 'steps': rows}
    _write_json(run.path('selection.json'), selection)
    run.data['stages']['select']['summary'] = {
        'steps': len(rows), 'flagged': len(ranked) + len(weak), 'training': selection['training'],
        'heldOut': selection['heldOut'], 'warnings': len(warnings)}


# --- stage: review -----------------------------------------------------------------

def _logged_blind(record, env):
    """The agent's own logged decision, used as the stage-1 blind decision."""
    return {'action': record['action'], 'rationale': record.get('rationale'),
            'strategies': record.get('strategiesCited') or [], 'expectation': record.get('expectation'),
            'decisionSource': record.get('decisionSource'), 'excludedCaseIds': [],
            'caseRefsAvailable': record.get('caseRefsAvailable') or [],
            'caseRefsFetched': record.get('caseRefsFetched') or [],
            'actionDetailsFetched': record.get('actionDetailsFetched') or [],
            'timing': record.get('timing'), 'boardFingerprint': policy.board_fingerprint(env),
            'reusedFromLog': True}


def review_path(run, step):
    return run.path('reviews', f'step-{step:03d}.json')


def stage_review(run, models):
    settings = run.data['settings']
    selection = _read_json(run.path('selection.json'))
    log_dir = _abs(settings['gameLog'])
    memory_dir = run.path('memory', 'v000')
    by_step = {e['step']: e for e in selection['steps']}
    reviewer = BudgetedModel(models['review'], run, 'review', 'opus-review')
    failures = []
    for step in selection['training']:
        path = review_path(run, step)
        existing = _read_json(path)
        if existing and existing.get('status') in ('reviewed', 'unresolved'):
            run.event('review-skip', f'step {step}: reusing the saved review ({existing["status"]}).', step=step)
            continue
        entry = by_step[step]
        started = time.monotonic()
        record = {'step': step, 'startedUtc': _utc(), 'signals': entry['signals'],
                  'humanNote': entry.get('humanNote'), 'source': {k: entry[k] for k in ('file', 'sha256')},
                  'reviewModel': models['review'].config(), 'parentMemory': 'v000'}
        try:
            target = states.from_game_log(log_dir, step)
            logged = _read_json(log_dir / entry['file'])
            blind = _logged_blind(logged, target.env)
            note = entry.get('humanNote') or {}
            if note.get('preferredAction') is not None:
                target.recorded = note['preferredAction']
                target.recorded_rationale = {'text': note.get('text'), 'author': 'human'}
                target.meta = dict(target.meta, source='self-play-log-human-note', actor='human')
            run.event('review', f'step {step}: reviewing with {models["review"].config().get("model")} '
                                f'({", ".join(s["kind"] for s in entry["signals"])}).', step=step)
            report = training.review_target(
                target, review_model=reviewer, blind=blind, rollouts=settings['rollouts'],
                alternatives=settings['alternatives'], model_review=True, memory=memory_dir,
                extra_packet={'learningSignals': entry['signals'], 'humanNote': entry.get('humanNote')},
                extra_task=LEARNING_TASK)
            ok = report['stage2Review'].get('ok')
            record.update(status='reviewed' if ok else 'unresolved', report=report,
                          reviewSource=report['proposedCase']['reviewSource'],
                          error=None if ok else report['stage2Review'].get('error'))
        except Exception as exc:  # noqa: BLE001 — recorded, the stage fails and can be resumed
            record.update(status='error', error=f'{type(exc).__name__}: {exc}',
                          traceback=traceback.format_exc()[-3000:])
            failures.append(step)
        record.update(finishedUtc=_utc(), durationMs=_ms(started))
        _write_json(path, record)
        run.event('review-done', f'step {step}: {record["status"]}'
                  + (f' ({record["error"]})' if record.get('error') else ''), step=step)
    if failures:
        raise RunError(f'Review failed for steps {failures}; rerun with --resume to retry them.')
    run.data['stages']['review']['summary'] = {
        'reviewed': len(selection['training']), 'reviewBudget': run.data['budgets']['review']}


# --- stage: candidates -------------------------------------------------------------

def stage_candidates(run):
    selection = _read_json(run.path('selection.json'))
    candidates = []
    for number, step in enumerate(selection['training'], 1):
        saved = _read_json(review_path(run, step))
        report = saved['report']
        final = report['final']
        proposal = final['proposal']
        candidate = {'id': f'c{number:02d}', 'step': step, 'kind': proposal['kind'],
                     'strategy': proposal.get('strategy'), 'tag': proposal.get('tag'),
                     'revisedSummary': proposal.get('revisedSummary'), 'summary': proposal.get('summary'),
                     'proposedCaseId': report['proposedCase']['id'],
                     'review': _rel(review_path(run, step)), 'reviewSource': saved['reviewSource'],
                     'evidence': {'signals': saved['signals'], 'humanNote': saved.get('humanNote'),
                                  'verdict': final['verdict'], 'applicability': final['applicability'],
                                  'decisionImpact': final['decisionImpact'], 'exceptions': final['exceptions'],
                                  'recordedAction': report['reveal']['recordedAction'],
                                  'source': saved['source']}}
        if saved['status'] != 'reviewed' or saved['reviewSource'] != 'model-second-stage':
            candidate.update(status='unresolved', reason='No validated model review (evidence-derived fallback: '
                             f'{saved.get("error")}). Retained for human review; not adopted.')
        elif proposal['kind'] == 'keep':
            candidate.update(status='no-edit', reason='Reviewer proposed keeping the memory unchanged.')
        elif proposal['kind'] == 'propose-detector':
            name = proposal.get('name') or f'learned_gap_step_{step}'
            name = name if name.isidentifier() else f'learned_gap_step_{step}'
            record = {'name': name, 'summary': proposal.get('summary'), 'applicability': final['applicability'],
                      'fromCandidate': candidate['id'], 'step': step, 'review': candidate['review'],
                      'status': 'pending-human-review',
                      'nextSteps': [f'python3 scripts/llm_v2_training.py --draft {name}',
                                    f'implement detect() + FIXTURES, then --validate {name}',
                                    f'--promote {name} --weight-key <key> --reviewer <name> --yes'],
                      'note': 'No code was generated or executed by the learning run.'}
            _write_json(run.path('proposals', f'{name}.json'), record)
            candidate.update(status='retained-for-review', detector=name,
                             reason='Detector proposals need the reviewed draft/validate/promote workflow.')
        elif proposal['kind'] in EDIT_KINDS:
            candidate.update(status='proposed', reason='Validated model review proposed a strategy edit.')
        else:
            candidate.update(status='unresolved', reason=f'Unsupported proposal kind {proposal["kind"]!r}.')
        candidates.append(candidate)
    _write_json(run.path('candidates.json'), {'createdUtc': _utc(), 'candidates': candidates})
    counts = {}
    for candidate in candidates:
        counts[candidate['status']] = counts.get(candidate['status'], 0) + 1
    run.data['stages']['candidates']['summary'] = counts


# --- stage: validate ---------------------------------------------------------------

def _copy_stores(strategy_store, case_store):
    return StrategyStore(strategy_store.strategies()), CaseStore(case_store.cases())


def _save_memory(directory, strategy_store, case_store):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    strategy_store.save(directory / 'strategies.json')
    case_store.save(directory / 'cases.json')
    return directory


def _strip(entry):
    return {k: v for k, v in (entry or {}).items() if k != 'previousVersions'}


def strategy_diff(old_store, new_store):
    """Per strategy: old/new version, changed fields, added case refs, text diff."""
    out = []
    old = {s['id']: s for s in old_store.strategies()}
    for entry in new_store.strategies():
        before = old.get(entry['id'])
        if before is not None and json.dumps(_strip(before), sort_keys=True) == json.dumps(_strip(entry), sort_keys=True):
            continue
        changed = sorted(k for k in set(_strip(entry)) | set(_strip(before))
                         if k not in ('version', 'changeLog', 'caseRefs')
                         and (before or {}).get(k) != entry.get(k))
        old_refs = {r['id'] for r in (before or {}).get('caseRefs', [])}
        text = difflib.unified_diff(
            json.dumps(_strip(before), indent=2, sort_keys=True).splitlines() if before else [],
            json.dumps(_strip(entry), indent=2, sort_keys=True).splitlines(),
            fromfile=f'{entry["id"]}@v{before["version"]}' if before else '(new strategy)',
            tofile=f'{entry["id"]}@v{entry["version"]}', lineterm='')
        out.append({'id': entry['id'], 'oldVersion': before['version'] if before else None,
                    'newVersion': entry['version'], 'changedFields': changed,
                    'before': {k: (before or {}).get(k) for k in changed},
                    'after': {k: entry.get(k) for k in changed},
                    'addedCaseRefs': [r for r in entry['caseRefs'] if r['id'] not in old_refs],
                    'changeLog': entry['changeLog'][-1], 'unifiedDiff': '\n'.join(text)})
    return out


def _held_out_states(run, selection):
    log_dir = _abs(run.data['settings']['gameLog'])
    by_step = {e['step']: e for e in selection['steps']}
    out = []
    for step in selection['heldOut']:
        target = states.from_game_log(log_dir, step)
        out.append({'step': step, 'target': target, 'entry': by_step[step]})
    return out


def _prompt_probe(held, memory_dir):
    rows = []
    for item in held:
        built = policy.build_prompt(item['target'].env, model_config={'adapter': 'probe'}, blind=True,
                                    step=item['step'], memory=memory_dir)
        rows.append({'step': item['step'], 'promptChars': len(built['prompt']),
                     'strategiesOffered': [s['id'] for s in built['strategies']],
                     'caseRefsOffered': built['caseRefIds']})
    return rows


def structural_checks(candidate, parent, trial, held_fps, held_probe_old, trial_dir, held, settings, edit):
    """Deterministic checks of one candidate edit. Returns a list of check results."""
    (old_strategies, old_cases), (new_strategies, new_cases) = parent, trial
    checks = []

    def check(name, passed, detail):
        checks.append({'check': name, 'passed': bool(passed), 'detail': detail})

    try:
        reloaded_s = StrategyStore.load(Path(trial_dir) / 'strategies.json')
        reloaded_c = CaseStore.load(Path(trial_dir) / 'cases.json')
        check('schema-round-trip', reloaded_s.fingerprint() == new_strategies.fingerprint()
              and reloaded_c.fingerprint() == new_cases.fingerprint(), 'Saved stores reload identically.')
    except ValueError as exc:
        check('schema-round-trip', False, str(exc))
    missing = new_strategies.missing_case_refs(new_cases)
    check('case-refs-resolve', not missing, f'Unresolved refs: {missing}' if missing else 'All refs resolve.')
    old_cases_by_id = {c['id']: c for c in old_cases.cases()}
    kept = all(new_cases.get(i) == c for i, c in old_cases_by_id.items())
    check('cases-append-only', kept, 'Every parent case is retained unchanged.' if kept else 'A parent case changed.')
    sid = candidate['strategy']
    before, after = old_strategies.get(sid), new_strategies.get(sid)
    if candidate['kind'] == 'propose-strategy':
        ok = before is None and after is not None and after['version'] == 1
        check('versioning', ok, f'New strategy {sid} at version 1.' if ok else 'Strategy id already existed.')
    else:
        ok = (before is not None and after is not None and after['version'] == before['version'] + 1
              and _strip(after['previousVersions'][-1]) == _strip(before))
        check('versioning', ok, f'{sid}: v{before and before["version"]} -> v{after and after["version"]}, '
                                f'full previous version retained.' if ok else 'Version/previous-version mismatch.')
    others_same = all(new_strategies.get(s['id']) == s for s in old_strategies.strategies() if s['id'] != sid)
    check('other-strategies-unchanged', others_same, 'Only the targeted strategy changed.' if others_same
          else 'Another strategy changed.')
    case = new_cases.get(edit['caseId'])
    provenance = (case or {}).get('provenance', {})
    linked = (case is not None and provenance.get('step') == candidate['step']
              and provenance.get('log') is not None
              and Path(provenance['log']).resolve() == _abs(settings['gameLog']).resolve()
              and _key(case['action']) == _key(candidate['evidence']['recordedAction']))
    check('evidence-linked', linked, f'Case {edit["caseId"]} is step {candidate["step"]} of the source log.'
          if linked else 'The linked case does not trace to this candidate\'s source step.')
    leaked = [c['id'] for c in new_cases.cases() if c['provenance'].get('stateFingerprint') in held_fps]
    check('no-held-out-leakage', not leaked, 'No held-out state is stored as a case.' if not leaked
          else f'Held-out states stored as cases: {leaked}')
    summary = (after or {}).get('summary') or ''
    check('summary-bounded', 0 < len(summary) <= 600, f'Summary length {len(summary)} (1..600).')
    try:
        probe = _prompt_probe(held, trial_dir)
        old_by = {r['step']: r for r in held_probe_old}
        growth = settings['maxPromptGrowth']
        over = [r['step'] for r in probe if r['promptChars'] > old_by[r['step']]['promptChars'] * growth]
        check('held-out-prompt-bounded', not over,
              f'Prompt chars within x{growth} of the parent on {len(probe)} held-out states'
              + (f'; exceeded at steps {over}' if over else '.'))
        offered_before = sum(sid in old_by[r['step']]['strategiesOffered'] for r in probe)
        offered_after = sum(sid in r['strategiesOffered'] for r in probe)
        checks.append({'check': 'held-out-coverage', 'passed': True, 'informational': True,
                       'detail': f'{sid} offered on {offered_before} -> {offered_after} of {len(probe)} '
                                 'held-out states (coverage, not a performance measure).'})
    except ValueError as exc:
        check('held-out-prompt-bounded', False, f'Prompt failed to build: {exc}')
    return checks


def _decision_metrics(item, decision, error):
    env = item['target'].env
    parameters = policy.load_parameters()
    evidence = tools.collect(env, parameters)
    if decision is None:
        return {'step': item['step'], 'ok': False, 'error': error}
    row = next(r for r in evidence['rows'] if _key(r['action']) == _key(decision['action']))
    preferred, _, _ = training.rule_route(evidence)
    route = training._route(row)
    confused = bool((preferred and route in ('immediate', 'prepare') and route != preferred)
                    or (route == 'prepare' and row['rocketPlan'].get('prepareVsImmediate') == 'no-payoff-turn-left'))
    trial = copy.deepcopy(env)
    before = trial.observe()
    trial.step(decision['action'])
    delta = policy.summarize_outcome(before, trial.observe(), action=decision['action'])['goalsClearedDelta']
    human = (item['entry'].get('humanNote') or {}).get('preferredAction')
    return {'step': item['step'], 'ok': True, 'action': decision['action'], 'route': route, 'ruleRoute': preferred,
            'routeConfusion': confused, 'humanAgreement': None if human is None else _key(human) == _key(decision['action']),
            'singleOutcomeGoalDelta': delta, 'modelCalls': decision['modelCalls'],
            'strategiesCited': decision['strategies']}


def _arm_totals(rows):
    ok = [r for r in rows if r['ok']]
    human = [r for r in ok if r['humanAgreement'] is not None]
    return {'decisions': len(ok), 'failures': len(rows) - len(ok),
            'routeConfusions': sum(r['routeConfusion'] for r in ok),
            'humanAgreements': sum(bool(r['humanAgreement']) for r in human), 'humanComparable': len(human),
            'singleOutcomeGoalDelta': sum(r['singleOutcomeGoalDelta'] for r in ok)}


def behavioral_check(run, held, parent_dir, staged_dir, model):
    """Re-decide held-out states under parent vs. staged memory with one model."""
    settings = run.data['settings']
    per_state = 1 + int(policy.load_parameters()['thresholds']['retrieval_rounds'])
    needed = 2 * len(held) * per_state
    if not settings['behavioralValidation']:
        return {'status': 'unavailable', 'reason': 'Disabled with --no-behavioral-validation.'}
    if not held:
        return {'status': 'unavailable', 'reason': 'No held-out states were available.'}
    if model.remaining() < needed:
        return {'status': 'unavailable', 'reason': f'Validation budget has {model.remaining()} calls; up to '
                                                   f'{needed} are needed for {len(held)} held-out states x 2 arms.'}
    arms = {}
    for arm, directory in (('parent', parent_dir), ('candidate', staged_dir)):
        rows = []
        for item in held:
            decision, error = None, None
            try:
                decision = policy.decide(item['target'].env, model=model, model_config=model.config(),
                                         record=False, blind=True, step=item['step'], memory=directory)
            except (ModelError, ValueError) as exc:
                error = str(exc)[:300]
            rows.append(_decision_metrics(item, decision, error))
        arms[arm] = {'perState': rows, 'totals': _arm_totals(rows)}
    old, new = arms['parent']['totals'], arms['candidate']['totals']
    regressions = []
    if new['routeConfusions'] > old['routeConfusions']:
        regressions.append(f'route confusions {old["routeConfusions"]} -> {new["routeConfusions"]}')
    if new['humanAgreements'] < old['humanAgreements']:
        regressions.append(f'human agreements {old["humanAgreements"]} -> {new["humanAgreements"]}')
    if new['failures'] > old['failures']:
        regressions.append(f'decision failures {old["failures"]} -> {new["failures"]}')
    improvements = []
    if new['routeConfusions'] < old['routeConfusions']:
        improvements.append(f'route confusions {old["routeConfusions"]} -> {new["routeConfusions"]}')
    if new['humanAgreements'] > old['humanAgreements']:
        improvements.append(f'human agreements {old["humanAgreements"]} -> {new["humanAgreements"]}')
    fake = model.config().get('adapter') == 'fake'
    return {'status': 'ran', 'model': model.config(), 'heldOutStates': len(held), 'arms': arms,
            'regressions': regressions, 'improvements': improvements, 'fakeModel': fake,
            'note': ('Offline fake model: exercises the pipeline only and says nothing about real models.'
                     if fake else 'One model sample per held-out state and arm; the goal delta is a single '
                     'matched, refill-dependent outcome. Small samples: treat as a regression guard.')}


def stage_validate(run, models):
    settings = run.data['settings']
    selection = _read_json(run.path('selection.json'))
    document = _read_json(run.path('candidates.json'))
    candidates = document['candidates']
    parent_dir = run.path('memory', 'v000')
    parent = memory_module.load(parent_dir)
    held = _held_out_states(run, selection)
    held_fps = {policy.board_fingerprint(item['target'].env) for item in held}
    probe_old = _prompt_probe(held, parent_dir)
    staged = _copy_stores(*parent)
    passed = []
    scratch = run.path('validation-scratch')
    for candidate in candidates:
        # 'passed-checks'/'rejected' only appear if an earlier validate attempt was
        # interrupted before the stage finished; such candidates are re-validated.
        if candidate['status'] not in ('proposed', 'passed-checks', 'rejected') or candidate['kind'] not in EDIT_KINDS \
                or candidate['reviewSource'] != 'model-second-stage':
            continue
        saved = _read_json(_abs(candidate['review']))
        report = saved['report']
        trial = _copy_stores(*staged)
        try:
            edit = training.stage_edit(candidate['kind'], report['proposedCase'], report['final'],
                                       report['derived'], trial[1], trial[0], strategy=candidate['strategy'],
                                       tag=candidate['tag'] or 'uncertain',
                                       rationale=(f'learning run {run.root.name} {candidate["id"]} (step '
                                                  f'{candidate["step"]}): {report["final"]["decisionImpact"]}'),
                                       date=datetime.now(timezone.utc).strftime('%Y-%m-%d'))
        except (ValueError, KeyError, TypeError) as exc:
            candidate.update(status='rejected', reason=f'Edit could not be applied: {exc}',
                             validation={'checks': [{'check': 'apply', 'passed': False, 'detail': str(exc)}]})
            continue
        trial_dir = _save_memory(scratch / candidate['id'], *trial)
        checks = structural_checks(candidate, staged, trial, held_fps, probe_old, trial_dir, held, settings, edit)
        failed = [c['check'] for c in checks if not c['passed']]
        candidate['edit'] = edit
        candidate['validation'] = {'checks': checks, 'failed': failed}
        if failed:
            candidate.update(status='rejected', reason=f'Failed checks: {", ".join(failed)}.')
        else:
            candidate.update(status='passed-checks', reason='Passed all structural checks.')
            candidate['diff'] = strategy_diff(staged[0], trial[0])
            staged = trial
            passed.append(candidate['id'])
    shutil.rmtree(scratch, ignore_errors=True)
    result = {'createdUtc': _utc(), 'heldOut': [i['step'] for i in held], 'heldOutPromptParent': probe_old,
              'passedCandidates': passed}
    if passed:
        staged_dir = _save_memory(run.path('memory', 'v001'), *staged)
        _write_json(staged_dir / 'meta.json', {'version': 'v001', 'status': 'staged', 'parent': 'v000',
                                               'createdUtc': _utc(), 'candidates': passed,
                                               'diff': strategy_diff(parent[0], staged[0])})
        model = BudgetedModel(models['validation'], run, 'validation', 'held-out-validation')
        result['behavioral'] = behavioral_check(run, held, parent_dir, staged_dir, model)
    else:
        result['behavioral'] = {'status': 'unavailable', 'reason': 'No candidate passed the structural checks.'}
    baseline = memory_module.describe(None)
    recorded = _read_json(run.path('source.json'))['baselineSha256']
    result['baselineUnchanged'] = (baseline['strategiesSha256'] == recorded['strategies']
                                   and baseline['casesSha256'] == recorded['cases'])
    _write_json(run.path('validation.json'), result)
    _write_json(run.path('candidates.json'), document)
    run.data['stages']['validate']['summary'] = {'passed': passed, 'behavioral': result['behavioral']['status'],
                                                 'baselineUnchanged': result['baselineUnchanged']}


# --- stage: activate ---------------------------------------------------------------

def stage_activate(run):
    validation = _read_json(run.path('validation.json'))
    document = _read_json(run.path('candidates.json'))
    passed = validation['passedCandidates']
    behavioral = validation['behavioral']
    if not validation['baselineUnchanged']:
        raise RunError('The shipped baseline memory changed during the run; refusing to activate.')
    decision = {'decidedUtc': _utc(), 'parent': 'v000'}
    if not passed:
        decision.update(outcome='no-change', active='v000',
                        reason='No candidate edit passed validation; the parent memory stays active.')
    elif behavioral['status'] == 'ran' and behavioral['regressions']:
        decision.update(outcome='rejected-regression', active='v000',
                        reason='Held-out comparison regressed: ' + '; '.join(behavioral['regressions']))
    else:
        decision.update(outcome='adopted', active='v001',
                        reason='All adopted edits passed structural checks'
                               + ('' if behavioral['status'] == 'ran' else
                                  f'; held-out model comparison unavailable ({behavioral["reason"]})')
                               + ('; no held-out regression' if behavioral['status'] == 'ran' else '') + '.')
    if behavioral['status'] == 'ran' and not behavioral['fakeModel'] and behavioral['improvements'] \
            and decision['outcome'] == 'adopted':
        decision['measuredImprovement'] = ('Held-out comparison (one sample per state): '
                                           + '; '.join(behavioral['improvements']))
    else:
        decision['measuredImprovement'] = None
        decision['improvementNote'] = ('No measured improvement is claimed: '
                                       + ('the held-out comparison used the offline fake model.'
                                          if behavioral.get('fakeModel') else
                                          'the held-out comparison did not run.' if behavioral['status'] != 'ran'
                                          else 'the held-out comparison showed no improvement.'))
    for candidate in document['candidates']:
        if candidate['id'] in passed:
            candidate['status'] = 'adopted' if decision['outcome'] == 'adopted' else 'rejected'
            if decision['outcome'] != 'adopted':
                candidate['reason'] = decision['reason']
    if passed:
        meta_path = run.path('memory', 'v001', 'meta.json')
        meta = _read_json(meta_path)
        meta.update(status='active' if decision['outcome'] == 'adopted' else 'rejected', activation=decision,
                    describe=memory_module.describe(run.path('memory', 'v001')))
        _write_json(meta_path, meta)
    _write_json(run.path('candidates.json'), document)
    run.data['activeMemory'] = decision['active']
    run.data['activation'] = decision
    run.data['stages']['activate']['summary'] = {'outcome': decision['outcome'], 'active': decision['active']}
    run.event('activate', f'{decision["outcome"]}: active memory {decision["active"]}. {decision["reason"]}')


# --- orchestration -----------------------------------------------------------------

def run_pipeline(run, models=None):
    models = models or make_models(run.data['settings'])
    with run_lock(run):
        run.data.setdefault('modelsUsed', []).append({'utc': _utc(), **{role: m.config() for role, m in models.items()}})
        steps = (('source', lambda: stage_source(run, models)), ('select', lambda: stage_select(run)),
                 ('review', lambda: stage_review(run, models)), ('candidates', lambda: stage_candidates(run)),
                 ('validate', lambda: stage_validate(run, models)), ('activate', lambda: stage_activate(run)))
        for name, action in steps:
            if run.done(name):
                run.event('stage-skip', f'{name} already done; reusing its records.', stage=name)
                continue
            with run.stage(name):
                action()
        counts = {}
        for candidate in (_read_json(run.path('candidates.json')) or {}).get('candidates', []):
            counts[candidate['status']] = counts.get(candidate['status'], 0) + 1
        run.data['summary'] = {'candidates': counts, 'activeMemory': run.data['activeMemory'],
                               'activation': run.data.get('activation', {}).get('outcome'),
                               'modelCalls': {k: v['used'] for k, v in run.data['budgets'].items()},
                               'memoryPath': _rel(run.path('memory', run.data['activeMemory']))}
        run.data['status'] = 'completed'
        run.data.pop('currentStage', None)
        run.data['completedUtc'] = _utc()
        run.save()
        run.event('done', f'Run completed. Use: python3 scripts/play_llm_v2.py --memory {_rel(run.root)}')
    return run


def _parse_notes(args):
    notes = {}
    if args.human_notes:
        data = json.loads(Path(args.human_notes).read_text(encoding='utf8'))
        for step, value in data.items():
            notes[str(int(step))] = value if isinstance(value, dict) else {'text': str(value)}
    for item in args.human_note or []:
        step, _, text = item.partition('=')
        notes.setdefault(str(int(step)), {})['text'] = text
    for item in args.human_action or []:
        step, _, action = item.partition('=')
        notes.setdefault(str(int(step)), {})['preferredAction'] = json.loads(action)
    return notes


def settings_from_args(args):
    rounds = int(policy.load_parameters()['thresholds']['retrieval_rounds'])
    play = None
    if args.play:
        play = {'level': args.level, 'seed': args.seed, 'moveLimit': args.move_limit,
                'maxDecisions': args.play_decisions}
    parent = args.parent_memory
    if parent and parent != memory_module.BASELINE:
        memory_module.resolve(_abs(parent))  # validate now (a run dir needs an active version)
        parent = _rel(_abs(parent))
    return {
        'gameLog': _rel(_abs(args.game_log)) if args.game_log else None, 'play': play,
        'parentMemory': parent, 'maxCases': args.max_cases, 'heldOut': args.held_out,
        'humanNotes': _parse_notes(args), 'rollouts': args.rollouts, 'alternatives': args.alternatives,
        'behavioralValidation': not args.no_behavioral_validation, 'maxPromptGrowth': args.max_prompt_growth,
        'fake': args.fake,
        'models': {'decision': _model_spec(args.decision_model, args.decision_effort, args.timeout),
                   'review': _model_spec(args.review_model, args.review_effort, args.review_timeout),
                   'validation': _model_spec(args.decision_model, args.decision_effort, args.timeout)},
        'budgets': {'play': args.max_play_calls if args.max_play_calls is not None
                    else (args.play_decisions * (1 + rounds) if args.play else 0),
                    'review': args.max_review_calls if args.max_review_calls is not None else args.max_cases,
                    'validation': args.max_validation_calls if args.max_validation_calls is not None
                    else 2 * args.held_out * (1 + rounds)},
    }


def list_runs():
    rows = []
    for path in sorted(RUNS_ROOT.glob('*/run.json')):
        data = _read_json(path)
        rows.append({'run': path.parent.name, 'status': data.get('status'),
                     'activeMemory': data.get('activeMemory'),
                     'activation': (data.get('activation') or {}).get('outcome')})
    return rows


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--game-log', help='Completed play_llm_v2.py log directory to learn from.')
    source.add_argument('--play', action='store_true', help='Play a new game first (decision model) and learn from it.')
    source.add_argument('--resume', metavar='RUN', help='Resume a run directory (or run id) after failure/interruption.')
    source.add_argument('--list', action='store_true', help='List learning runs.')
    parser.add_argument('--run-name', help='Optional suffix for the run id (lowercase letters, digits, dashes).')
    parser.add_argument('--parent-memory', help='"baseline", a memory version dir, or a previous learning run '
                                                '(default: the memory recorded in the game log, else baseline).')
    parser.add_argument('--max-cases', type=int, default=3, help='Training cases to review (default 3).')
    parser.add_argument('--held-out', type=int, default=3, help='Held-out validation states (default 3).')
    parser.add_argument('--human-note', action='append', metavar='STEP=TEXT', help='Human disagreement note.')
    parser.add_argument('--human-action', action='append', metavar='STEP=JSON', help='Human-preferred legal action.')
    parser.add_argument('--human-notes', metavar='FILE', help='JSON {step: {"text", "preferredAction"}}.')
    parser.add_argument('--level', default='royal-kingdom-48', help='--play level.')
    parser.add_argument('--seed', default='llm-v2-learn-001', help='--play seed.')
    parser.add_argument('--move-limit', type=int, default=None, help='--play move budget override.')
    parser.add_argument('--play-decisions', type=int, default=20, help='--play decision limit (default 20).')
    parser.add_argument('--decision-model', default=DEFAULT_MODEL, help=f'Gameplay/validation model ({DEFAULT_MODEL}).')
    parser.add_argument('--decision-effort', default='low', choices=('low', 'medium', 'high', 'xhigh', 'max'))
    parser.add_argument('--review-model', default=REVIEW_MODEL, help=f'Review model ({REVIEW_MODEL}).')
    parser.add_argument('--review-effort', default=REVIEW_EFFORT, choices=('low', 'medium', 'high', 'xhigh', 'max'))
    parser.add_argument('--timeout', type=int, default=90, help='Decision CLI timeout (seconds).')
    parser.add_argument('--review-timeout', type=int, default=300, help='Review CLI timeout (seconds).')
    parser.add_argument('--max-play-calls', type=int, help='Model-call budget for --play (default decisions x rounds).')
    parser.add_argument('--max-review-calls', type=int, help='Opus review-call budget (default --max-cases).')
    parser.add_argument('--max-validation-calls', type=int,
                        help='Held-out validation call budget (default 2 x held-out x calls per decision).')
    parser.add_argument('--no-behavioral-validation', action='store_true',
                        help='Skip the held-out model comparison (structural checks still run).')
    parser.add_argument('--max-prompt-growth', type=float, default=1.25,
                        help='Max held-out initial-prompt growth factor vs. the parent (default 1.25).')
    parser.add_argument('--rollouts', type=int, default=2, help='Training rollouts per reviewed candidate.')
    parser.add_argument('--alternatives', type=int, default=2, help='Extra alternatives per review.')
    parser.add_argument('--fake', action='store_true', help='Offline deterministic fake models (no CLI).')
    return parser


RESUME_OVERRIDES = {'max_review_calls': 'review', 'max_validation_calls': 'validation', 'max_play_calls': 'play'}


def main(argv=None, models=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(list_runs(), indent=2))
        return None
    if args.resume:
        root = Path(args.resume)
        root = root if root.exists() else RUNS_ROOT / args.resume
        run = Run(root)
        for option, pool in RESUME_OVERRIDES.items():
            value = getattr(args, option)
            if value is not None:
                run.data['budgets'][pool]['limit'] = value
                run.event('budget', f'{pool} call budget set to {value} on resume.')
        run.event('resume', f'Resuming run {run.root.name} (was {run.data["status"]}).')
    else:
        if min(args.max_cases, args.play_decisions, args.timeout, args.review_timeout, args.rollouts) < 1 \
                or args.held_out < 0 or args.alternatives < 0 or args.max_prompt_growth < 1:
            parser.error('Counts and timeouts must be positive (held-out/alternatives non-negative, growth >= 1).')
        if args.run_name and not re.fullmatch(r'[a-z0-9-]{1,40}', args.run_name):
            parser.error('--run-name may contain lowercase letters, digits and dashes only.')
        try:
            settings = settings_from_args(args)
            if args.game_log:
                check_log(_abs(args.game_log))
        except (ValueError, RunError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + (f'-{args.run_name}' if args.run_name else '')
        run = Run.create(RUNS_ROOT / run_id, settings)
        run.event('create', f'Created run {run_id}: {"play then learn" if args.play else settings["gameLog"]}; '
                            f'budgets {settings["budgets"]}.')
    try:
        run_pipeline(run, models)
    except (RunError, ModelError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'Run {run.root.name} stopped: {exc}\nResume with: python3 scripts/llm_v2_learn.py --resume '
              f'{_rel(run.root)}', file=sys.stderr)
        if models is None:
            sys.exit(1)
        raise
    print(json.dumps(run.data['summary'], indent=2))
    return run


if __name__ == '__main__':
    main()
