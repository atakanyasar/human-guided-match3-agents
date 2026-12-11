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
            Every step also gets a decision type (combination, finish-vs-rocket,
            endgame risk, rocket route, activation, setup, finish, low-signal).
            Training cases are chosen with bounded SEEDED exploration
            (``llm_v2_explore.choose_training``): human disagreement first, then
            strong signals discounted by how often earlier runs in the parent
            provenance chain already trained that decision type, then seeded
            draws from the least-exposed types (informative low-signal steps
            included). HELD-OUT states match the training decision types, are
            distinct from training, and may come from a separate replay
            (``--held-out-log``). They are never reviewed or stored as cases.
  review    Paired blind review (``llm_v2_paired``) of each training case:
            two fresh, independent calls of the decision model (``arms`` pool)
            on the same neutral board/actions/goals view, one WITHOUT and one
            WITH the parent strategy memory (cases of this decision and of this
            game log excluded), both blind to the logged move, its rationale,
            expectation and outcome, to any human note and to each other. Both
            arm records are persisted under ``reviews/arms/step-NNN/`` before
            ONE synthesis call (``llm_v2_training.review_target``; Claude Opus
            5.5 at medium effort, ``review`` pool) that sees both answers, the
            recorded move (the agent's logged move, or a human-preferred one; a
            human note is optional), the logged observed outcome, training
            rollouts, the learning signals, decision type, prior exposure,
            strategy history and the available tools; it assesses each arm,
            names missed opportunities and proposes at most one edit. An arm
            transport error stops the stage (resume reuses answered arms); an
            invalid, leaking or budget-skipped arm leaves the case UNRESOLVED
            (no synthesis call, never adopted). Runs created before paired
            review keep their logged-decision review on resume.
  candidates
            Validated model reviews become versioned candidate edits
            (link / refine / propose-strategy) with linked evidence. Each carries
            a novelty decision (the reviewer's explicit one plus deterministic
            duplicate checks); restatements are downgraded to case-only links.
            Detector proposals and evidence-derived fallbacks are RETAINED for
            human review, never adopted; generated code is never executed.
  author    Conditional Tool Author (``llm_v2_tool_author``): only a validated,
            reviewer-stated new-tool proposal with a well-formed ``toolSpec``
            whose inputs the detector context supports gets ONE call to an
            independently configured author model (Claude Opus 5.5 at medium
            effort by default; ``--max-author-calls`` pool, default 1, counted in
            the series cap). Duplicate, case-only, missing, invalid or
            unsupported specs are recorded with no call. Prompt, reply, AST-gated
            source, fixtures and fingerprints go to ``tool-authoring/``; nothing
            is executed or promoted (handoff: ``llm_v2_training.py
            --stage-authored``).
  validate  Each candidate is applied to a copy of the parent memory and must
            pass structural checks (schema round-trip, resolved case refs,
            version+1 with the full previous version retained, append-only
            cases, evidence linked to its source step, no held-out leakage,
            bounded summary and held-out prompt size). Case-only edits form one
            memory version; behavioral edits (summary/applicability/new
            strategy) form the next. Only behavioral edits are compared: the
            focused held-out states are re-decided under both versions and each
            pair of decisions is rolled out with common refill samples.
  activate  Case-only edits are adopted. Behavioral edits are adopted only when
            the paired comparison improved; a regression rejects them and an
            inconclusive or insufficient comparison keeps them PENDING.

``--rounds N`` (with ``--play``) runs a bounded series: each round plays a new
seeded game with the previous round's active memory and learns from it; the
series record (``series/<id>.json``) is resumable with ``--resume-series``.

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
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3, canonical_action  # noqa: E402
from agents.match3.llm_v2 import plugins, policy, tools  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module  # noqa: E402
from agents.match3.llm_v2.cases import CaseStore  # noqa: E402
from agents.match3.llm_v2.strategies import StrategyStore  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel, ModelError, DEFAULT_MODEL  # noqa: E402
import llm_v2_explore as explore  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
import llm_v2_states as states  # noqa: E402
import llm_v2_tool_author as tool_author  # noqa: E402
import llm_v2_training as training  # noqa: E402

RUNS_ROOT = ROOT / 'output' / 'llm-v2-learning'
SERIES_DIR = 'series'
DEFAULTS = {'exploreFraction': 0.5, 'exploreSeed': None, 'riskMoves': 3, 'heldOutLog': None,
            'minFocusedHeldOut': 2, 'pairedRollouts': 4, 'minPairedEffect': 0.5}
SCHEMA_VERSION = 1
STAGES = ('source', 'select', 'review', 'candidates', 'author', 'validate', 'activate')
REVIEW_MODEL = paired.REVIEW_MODEL
REVIEW_EFFORT = paired.REVIEW_EFFORT
REVIEW_MODE = 'paired'
# Arm states that stop the review stage (resume retries them); other failures leave the case unresolved.
ARM_STOP = ('model-error', 'calling')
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
    'Never include code; a detector idea must use kind propose-detector with a one-sentence summary.\n'
    'NOVELTY. `selection.decisionType` says what kind of decision this case is; teach a lesson specific to it, '
    'not generic rocket advice. Before proposing, compare your lesson with `activeMemory` (current strategies '
    'and their previous versions) and `availableTools` (what the decision model already sees). Add to the '
    'proposal "novelty": {"decision": "no-change|case-only|new-condition|new-strategy|new-tool|restatement", '
    '"closestExisting": "<strategy id or tool name>", "newClaim": "<the one decision rule or tool capability not '
    'already stated by memory or computed by a tool, <= 240 chars; empty for no-change/case-only/restatement>", '
    '"evidence": "<packet values that support it>"}. Use kind keep for no-change and link for case-only (the '
    'case is still stored as evidence). Rewording, reordering or re-emphasising an existing clause is a '
    'restatement: use link, not refine. A rule a tool already computes (for example considerFinishNow) is not '
    'new. A propose-detector must name the missing capability and may add "toolSpec": {"inputs": "...", '
    '"output": "...", "whyToolsLack": "..."}; name in "inputs" the detector-context fields it needs (removedCells, '
    'tileMovements, knownBoard, specials, opportunities, knownCascadeWaves) or the engine evidence that is missing. '
    'It stays a reviewable proposal. `priorExposure` lists decision '
    'types, strategies and tool proposals earlier runs already covered.'
)


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _ms(started):
    return round((time.monotonic() - started) * 1000)


_sha = paired.sha_file
_write_json = paired.write_json  # atomic (temp file + replace): a crash never leaves half a record
_read_json = paired.read_json


def _key(action):
    return json.dumps(canonical_action(action), sort_keys=True)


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
    def create(cls, root, settings, stages=STAGES):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=False)
        data = {'schemaVersion': SCHEMA_VERSION, 'runId': root.name, 'status': 'created',
                'createdUtc': _utc(), 'updatedUtc': _utc(), 'policyId': policy.POLICY_ID,
                'settings': settings, 'activeMemory': None,
                'stages': {name: {'status': 'pending'} for name in stages},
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
def _file_lock(lock, label, on_stale=None):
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
    return _file_lock(run.path('run.lock'), f'Run {run.root.name}',
                      lambda: run.event('lock', 'Replaced a stale run lock.'))


def _setting(run, key):
    """A run setting, defaulting for runs created before the setting existed."""
    value = run.data['settings'].get(key)
    return DEFAULTS[key] if value is None else value


class BudgetedModel:
    """Counts and bounds model calls per pool; every call is timed and recorded."""

    def __init__(self, inner, run, pool, role):
        self.inner, self.run, self.pool, self.role = inner, run, pool, role

    def config(self):
        return self.inner.config()

    def remaining(self):
        """Calls left in this pool, bounded by the series-wide cap when the run is part of a series."""
        budget = self.run.data['budgets'][self.pool]
        left = budget['limit'] - budget['used']
        cap = self.run.data.get('callCap')
        return left if cap is None else min(left, cap['limit'] - cap['used'])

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
    """Real CLI adapters (or the offline fakes) for each role (``arms``/``author`` only when configured)."""
    roles = ('decision', 'review', 'validation') + tuple(r for r in ('arms', 'author') if r in settings['models'])
    if settings.get('fake'):
        out = {role: training.FakeDecisionModel(model=f'fake-{role}') for role in roles if role != 'author'}
        if 'author' in roles:
            out['author'] = tool_author.FakeToolAuthor()
        return out
    out = {}
    for role in roles:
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
    if settings.get('heldOutLog'):
        held_dir = _abs(settings['heldOutLog'])
        if held_dir.resolve() == log_dir.resolve():
            raise RunError('--held-out-log must be a different game log than the training source.')
        held_config, held_summary, held_files, held_hashes = check_log(held_dir)
        if previous and (previous.get('heldOutLog') or {}).get('files') not in (None, held_hashes):
            raise RunError('The held-out game log changed since this run started; refusing to resume on it.')
        source['heldOutLog'] = {'gameLog': _rel(held_dir), 'files': held_hashes, 'steps': len(held_files),
                                'level': held_config.get('level'), 'seed': held_config.get('seed'),
                                'gameStatus': held_summary.get('status')}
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


def profile_log(log_dir, hashes, *, notes=None, risk_moves=3):
    """Replay a log (verifying every observation); signals + decision profile per step."""
    log_dir = Path(log_dir)
    config = _read_json(log_dir / 'config.json')
    parameters = policy.load_parameters()
    env = Match3(config['level'])
    env.reset(config['seed'])
    if config.get('moveLimit') is not None:
        env.moves = config['moveLimit']
    notes = notes or {}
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
        entry = {'step': step, 'file': path.name, 'sha256': hashes[path.name],
                 'action': record['action'], 'boardFingerprint': policy.board_fingerprint(env),
                 'decisionSource': record.get('decisionSource'), 'route': training._route(row),
                 'goalsClearedDelta': (record.get('observedResult') or {}).get('goalsClearedDelta'),
                 'bestImmediateRocketReach': evidence['bestImmediateRocketReach'],
                 'movesLeft': evidence['board']['movesLeft'],
                 **explore.decision_profile(evidence, row, risk_moves=risk_moves),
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
    return rows, warnings


def _explore_seed(run):
    """Recorded exploration seed: explicit, else the play seed, else the log's seed + path."""
    settings = run.data['settings']
    if settings.get('exploreSeed') or settings.get('play'):
        return settings.get('exploreSeed') or settings['play']['seed']
    source = _read_json(run.path('source.json')) or {}
    return f'{source.get("seed")}|{settings["gameLog"]}'


def _parent_case_boards(memory_dir):
    _, case_store = memory_module.load(memory_dir)
    return {c['provenance'].get('stateFingerprint') for c in case_store.cases()} - {None}


def stage_select(run):
    settings = run.data['settings']
    log_dir = _abs(settings['gameLog'])
    source = _read_json(run.path('source.json'))
    risk = _setting(run, 'riskMoves')
    notes = _human_notes(settings)
    rows, warnings = profile_log(log_dir, source['files'], notes=notes, risk_moves=risk)
    max_cases, held_quota = settings['maxCases'], settings['heldOut']
    seed = _explore_seed(run)
    exposure = explore.prior_exposure(settings.get('parentMemory'), root=ROOT)
    reviewed = set(exposure['reviewedBoards']) | _parent_case_boards(run.path('memory', 'v000'))
    train, exploration = explore.choose_training(
        rows, max_cases=max_cases, explore_fraction=_setting(run, 'exploreFraction'), seed=seed,
        exposure=exposure['decisionTypes'], reviewed_boards=reviewed)
    focus = [e['decisionType'] for e in train]
    held_log = (source.get('heldOutLog') or {}).get('gameLog')
    if held_log:
        held_rows, held_warnings = profile_log(_abs(held_log), source['heldOutLog']['files'], risk_moves=risk)
        warnings += [f'held-out log {w}' for w in held_warnings]
        train_boards = {e['boardFingerprint'] for e in train}
        held = explore.choose_held_out(held_rows, quota=held_quota, focus_types=focus, seed=seed, same_game=False,
                                       excluded_boards=reviewed | train_boards)
        for entry in held_rows:
            entry.setdefault('status', 'not-selected')
            entry.setdefault('reason', 'Held-out replay state not needed for the training decision types.')
    else:
        held_rows = None
        held = explore.choose_held_out(rows, quota=held_quota, focus_types=focus, seed=seed,
                                       training_steps=[e['step'] for e in train], excluded_boards=reviewed)
    for entry in rows:
        entry.setdefault('status', 'not-selected')
        entry.setdefault('reason', 'Not chosen: quotas full, a more exposed decision type, or no learning signal '
                                   'and no informative alternative.' if (entry['signals'] or entry['informativeness'])
                         else 'No learning signal and no informative alternative in the recorded evidence.')
    min_focused = _setting(run, 'minFocusedHeldOut')
    coverage = explore.coverage(train, held, min_focused)
    gaps = [kind for kind, item in coverage.items() if not item['sufficient']]
    selection = {'createdUtc': _utc(), 'gameLog': settings['gameLog'], 'maxCases': max_cases,
                 'heldOutQuota': held_quota, 'warnings': warnings,
                 'training': [e['step'] for e in train], 'heldOut': [e['step'] for e in held],
                 'heldOutSource': 'separate-log' if held_log else 'same-game', 'heldOutLog': held_log,
                 'heldOutStates': [{'step': e['step'], 'log': held_log or settings['gameLog'],
                                    'decisionType': e['decisionType'], 'focusType': e.get('focusType'),
                                    'boardFingerprint': e['boardFingerprint'],
                                    'adjacentToTraining': e.get('adjacentToTraining', False)} for e in held],
                 'exploration': exploration, 'priorExposure': exposure, 'coverage': coverage,
                 'coverageGaps': gaps, 'minFocusedHeldOut': min_focused,
                 'method': 'Seeded bounded selection: human disagreement first; then the strongest recorded signal '
                           'discounted by prior exposure of its decision type in the parent provenance chain; then '
                           'seeded exploration of the least-exposed decision types (informative low-signal steps '
                           'qualify). Boards reviewed earlier in the chain are skipped. Held-out states share the '
                           'training decision types and are distinct from training; unmatched types are reported '
                           'as coverage gaps, never filled with unrelated states.',
                 'steps': rows}
    if held_rows is not None:
        selection['heldOutSteps'] = held_rows
    _write_json(run.path('selection.json'), selection)
    run.data['stages']['select']['summary'] = {
        'steps': len(rows), 'flagged': sum(1 for e in rows if e['signals']), 'training': selection['training'],
        'trainingTypes': exploration['pickedTypes'], 'heldOut': selection['heldOut'],
        'heldOutSource': selection['heldOutSource'], 'coverageGaps': gaps, 'warnings': len(warnings)}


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


def arm_paths(run, step):
    return {arm: run.path('reviews', 'arms', f'step-{step:03d}', f'arm-{arm}.json') for arm in paired.ARMS}


def _paired_mode(run):
    """Paired blind review for runs created with it; earlier runs keep their logged-decision review."""
    return run.data['settings'].get('reviewMode') == REVIEW_MODE and 'arms' in run.data['budgets']


def _observed_evidence(logged):
    if not logged or logged.get('observedResult') is None:
        return None
    return {'loggedAction': logged.get('action'), 'observedResult': logged['observedResult'],
            'note': 'The single observed outcome of the agent\'s logged move in this game (refill as it '
                    'happened); a human-preferred move, if any, was not played.'}


def _paired_arms(run, step, target, logged, note, decider, stores):
    """Both blind arms for one training step, each persisted before any synthesis call."""
    texts = paired.recorded_texts(target, logged=logged, human_note=note)
    ctx = paired.case_context(target, texts=texts)
    paths = arm_paths(run, step)
    arms = paired.run_arms(paths, ctx, decider, *stores, case_label=f'step {step}',
                           event=lambda kind, message: run.event(kind, message, step=step))
    summaries = {}
    for arm in paired.ARMS:
        summaries[arm] = paired.arm_summary(arms[arm], target.recorded, paths[arm])
        summaries[arm]['record'] = _rel(paths[arm])
    statuses = [arms[a]['status'] for a in paired.ARMS]
    state = 'complete' if all(s == 'answered' for s in statuses) else \
        'stopped' if any(s in ARM_STOP for s in statuses) else 'incomplete'
    return arms, ctx, {'state': state, 'arms': summaries, 'problem': paired.arms_problem(arms) or None}


def stage_review(run, models):
    settings = run.data['settings']
    selection = _read_json(run.path('selection.json'))
    log_dir = _abs(settings['gameLog'])
    memory_dir = run.path('memory', 'v000')
    by_step = {e['step']: e for e in selection['steps']}
    reviewer = BudgetedModel(models['review'], run, 'review', 'opus-review')
    paired_mode = _paired_mode(run)
    decider = BudgetedModel(models.get('arms') or models['decision'], run, 'arms', 'blind-arm') \
        if paired_mode else None
    strategy_store, case_store = memory_module.load(memory_dir)
    exposure = selection.get('priorExposure') or {}
    context = {'activeMemory': explore.memory_history(strategy_store),
               'availableTools': explore.tool_catalog()['tools'],
               'priorExposure': {'runs': exposure.get('depth', 0),
                                 'decisionTypes': exposure.get('decisionTypes', {}),
                                 'strategiesTargeted': exposure.get('strategiesTargeted', {}),
                                 'toolProposals': (exposure.get('toolProposals') or [])[-6:],
                                 'pendingChanges': [{k: (str(v)[:240] if k == 'revisedSummary' else v)
                                                     for k, v in p.items()}
                                                    for p in (exposure.get('pendingChanges') or [])[-4:]]}}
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
                  'decisionType': entry.get('decisionType'), 'selectionMode': entry.get('selectionMode'),
                  'reviewModel': models['review'].config(), 'parentMemory': 'v000',
                  'reviewMode': REVIEW_MODE if paired_mode else 'logged-blind'}
        try:
            target = states.from_game_log(log_dir, step)
            logged = _read_json(log_dir / entry['file'])
            note = entry.get('humanNote') or {}
            if note.get('preferredAction') is not None:
                target.recorded = note['preferredAction']
                target.recorded_rationale = {'text': note.get('text'), 'author': 'human'}
                target.meta = dict(target.meta, source='self-play-log-human-note', actor='human')
            extra_packet = {'learningSignals': entry['signals'], 'humanNote': entry.get('humanNote'),
                            'selection': {k: entry.get(k) for k in (
                                'decisionType', 'decisionFeatures', 'selectionMode', 'priorExposure',
                                'informativeness', 'reason')},
                            **context}
            if paired_mode:
                arms, ctx, record['paired'] = _paired_arms(run, step, target, logged, note, decider,
                                                           (strategy_store, case_store))
                blind = None
                extra_packet['observedEvidence'] = _observed_evidence(logged)
            else:
                arms = ctx = None
                blind = _logged_blind(logged, target.env)
            if paired_mode and record['paired']['state'] == 'stopped':
                record.update(status='error', error=f'Blind arm failed: {record["paired"]["problem"]}')
                failures.append(step)
            elif paired_mode and record['paired']['state'] == 'incomplete':
                record.update(status='unresolved', reviewSource='paired-incomplete',
                              error=f'Paired review incomplete, no synthesis call: {record["paired"]["problem"]}')
            else:
                run.event('review', f'step {step}: reviewing with {models["review"].config().get("model")} '
                                    f'({", ".join(s["kind"] for s in entry["signals"])}).', step=step)
                report = training.review_target(
                    target, review_model=reviewer, blind=blind, rollouts=settings['rollouts'],
                    alternatives=settings['alternatives'], model_review=True, memory=memory_dir,
                    extra_packet=extra_packet, extra_task=LEARNING_TASK, paired_arms=arms, paired_ctx=ctx)
                ok = report['stage2Review'].get('ok')
                record.update(status='reviewed' if ok else 'unresolved', report=report,
                              reviewSource=report['proposedCase']['reviewSource'],
                              error=None if ok else report['stage2Review'].get('error'))
                if paired_mode:
                    record['paired']['review'] = report['final'].get('paired') if ok else None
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
        'reviewed': len(selection['training']), 'reviewBudget': run.data['budgets']['review'],
        'reviewMode': REVIEW_MODE if paired_mode else 'logged-blind',
        **({'armBudget': run.data['budgets']['arms']} if paired_mode else {})}


# --- stage: candidates -------------------------------------------------------------

def _downgrade_target(kind, proposal, novelty, strategy_store):
    """Strategy a restated proposal's case is linked to instead (or None)."""
    if kind == 'refine':
        return proposal.get('strategy')
    for check in novelty['checks']:
        if check['check'] == 'strategy-duplicate' and strategy_store.get(check.get('closest') or ''):
            return check['closest']
    closest = novelty.get('closestExisting')
    return closest if strategy_store.get(closest or '') else None


def stage_candidates(run):
    selection = _read_json(run.path('selection.json'))
    by_step = {e['step']: e for e in selection['steps']}
    strategy_store, _ = memory_module.load(run.path('memory', 'v000'))
    catalog = explore.tool_catalog()
    known_tools = list((selection.get('priorExposure') or {}).get('toolProposals') or [])
    known_tools += [{'name': p.stem, 'summary': ''} for p in sorted(training.PROPOSALS_DIR.glob('*.py'))
                    if p.stem != '__init__']
    candidates, earlier = [], []
    for number, step in enumerate(selection['training'], 1):
        saved = _read_json(review_path(run, step))
        if saved.get('report') is None:  # paired review stopped before synthesis: nothing to propose
            candidates.append({'id': f'c{number:02d}', 'step': step, 'kind': None, 'strategy': None, 'tag': None,
                               'revisedSummary': None, 'summary': None,
                               'decisionType': by_step.get(step, {}).get('decisionType'),
                               'review': _rel(review_path(run, step)), 'reviewSource': saved.get('reviewSource'),
                               'evidence': {'signals': saved.get('signals'), 'humanNote': saved.get('humanNote'),
                                            'source': saved.get('source')},
                               'status': 'unresolved',
                               'reason': f'No synthesis ({saved.get("error")}). Retained for human review; '
                                         'not adopted.'})
            continue
        report = saved['report']
        final = report['final']
        proposal = final['proposal']
        candidate = {'id': f'c{number:02d}', 'step': step, 'kind': proposal['kind'],
                     'strategy': proposal.get('strategy'), 'tag': proposal.get('tag'),
                     'revisedSummary': proposal.get('revisedSummary'), 'summary': proposal.get('summary'),
                     'decisionType': by_step.get(step, {}).get('decisionType'),
                     'proposedCaseId': report['proposedCase']['id'],
                     'review': _rel(review_path(run, step)), 'reviewSource': saved['reviewSource'],
                     'evidence': {'signals': saved['signals'], 'humanNote': saved.get('humanNote'),
                                  'verdict': final['verdict'], 'applicability': final['applicability'],
                                  'decisionImpact': final['decisionImpact'], 'exceptions': final['exceptions'],
                                  'recordedAction': report['reveal']['recordedAction'],
                                  'source': saved['source']}}
        kind = proposal['kind']
        if saved['status'] != 'reviewed' or saved['reviewSource'] != 'model-second-stage':
            candidate.update(status='unresolved', reason='No validated model review (evidence-derived fallback: '
                             f'{saved.get("error")}). Retained for human review; not adopted.')
            candidates.append(candidate)
            continue
        if kind not in ('keep', 'propose-detector') + EDIT_KINDS:
            candidate.update(status='unresolved', reason=f'Unsupported proposal kind {kind!r}.')
            candidates.append(candidate)
            continue
        novelty = explore.assess_novelty(proposal, strategy_store, catalog, pending_tools=known_tools,
                                         earlier=earlier)
        candidate['novelty'] = novelty
        decision = novelty['decision']
        if kind in ('refine', 'propose-strategy') and decision not in ('restatement', 'case-only', 'no-change'):
            text = proposal.get('revisedSummary') or (proposal.get('summary') if kind == 'propose-strategy' else None)
            if text:
                earlier.append((f'{candidate["id"]} (this run)', text))
        if kind == 'keep' or decision == 'no-change':
            candidate.update(status='no-edit', reason='Reviewer decided no change'
                             + ('' if kind == 'keep' else f' (novelty: no-change; proposed {kind} not applied)')
                             + '; memory unchanged.')
        elif kind == 'propose-detector':
            name = proposal.get('name') or f'learned_gap_step_{step}'
            name = name if name.isidentifier() else f'learned_gap_step_{step}'
            if decision == 'duplicate-tool':
                candidate.update(status='rejected-duplicate', detector=name,
                                 reason='Tool proposal duplicates an existing tool, detector or retained proposal; '
                                        'not retained.')
            else:
                record = {'name': name, 'summary': proposal.get('summary'), 'applicability': final['applicability'],
                          'toolSpec': proposal.get('toolSpec'), 'novelty': novelty,
                          'decisionType': candidate['decisionType'],
                          'fromCandidate': candidate['id'], 'step': step, 'review': candidate['review'],
                          'status': 'pending-human-review',
                          'nextSteps': [f'python3 scripts/llm_v2_training.py --draft {name}',
                                        f'implement detect() + FIXTURES, then --validate {name}',
                                        f'--promote {name} --weight-key <key> --reviewer <name> --yes'],
                          'note': 'No code was generated or executed by the learning run.'}
                _write_json(run.path('proposals', f'{name}.json'), record)
                known_tools.append({'name': name, 'summary': proposal.get('summary') or ''})
                candidate.update(status='retained-for-review', detector=name,
                                 reason='Detector proposals need the reviewed draft/validate/promote workflow.')
        elif kind in ('refine', 'propose-strategy') and decision in ('restatement', 'case-only'):
            target = _downgrade_target(kind, proposal, novelty, strategy_store)
            downgraded = {k: candidate[k] for k in ('kind', 'strategy', 'tag', 'revisedSummary')}
            if target is None:
                candidate.update(status='no-edit', downgradedFrom=downgraded,
                                 reason=f'Novelty: {decision}; no existing strategy to link the case to.')
            else:
                candidate.update(kind='link', strategy=target, revisedSummary=None,
                                 tag=proposal.get('tag') if proposal.get('tag') in ('supporting', 'counterexample',
                                                                                     'uncertain') else 'uncertain',
                                 downgradedFrom=downgraded, status='proposed',
                                 reason=f'Novelty: {decision} of existing memory/tools; downgraded from {kind} to a '
                                        f'case-only link on {target}.')
        else:
            candidate.update(status='proposed', reason=f'Validated model review proposed a strategy edit '
                                                       f'(novelty: {decision}).')
        candidates.append(candidate)
    _write_json(run.path('candidates.json'), {'createdUtc': _utc(), 'candidates': candidates})
    counts = {}
    for candidate in candidates:
        counts[candidate['status']] = counts.get(candidate['status'], 0) + 1
    run.data['stages']['candidates']['summary'] = counts


# --- stage: author (conditional Tool Author) ---------------------------------------

def author_dir(run, candidate):
    name = candidate.get('detector') or f'step_{candidate["step"]}'
    return run.path('tool-authoring', f'{candidate["id"]}-{name}')


def _authored_fingerprints(run, selection):
    """Spec fingerprints already sent to an author (provenance chain + this run); errors excluded."""
    known = {}
    for item in (selection.get('priorExposure') or {}).get('authoredTools') or []:
        known.setdefault(item['specFingerprint'], f'run {item["run"]} ({item["name"]}, {item["outcome"]})')
    for path in sorted(run.path('tool-authoring').glob('*/record.json')):
        record = _read_json(path) or {}
        if record.get('specFingerprint') and record.get('outcome') in tool_author.CALLED \
                and record['outcome'] != 'author-error':
            known.setdefault(record['specFingerprint'], f'this run {record["candidate"]} ({record["outcome"]})')
    return known


def _existing_tools(selection, candidates):
    out = [{'name': t['name'], 'provides': t['provides']} for t in explore.tool_catalog()['tools']]
    out += [{'name': f'staged-proposal:{p.stem[:-len("_proposal")]}', 'provides': 'staged, unvalidated proposal'}
            for p in sorted(training.PROPOSALS_DIR.glob('*_proposal.py'))]
    out += [{'name': f'retained-proposal:{p["name"]}', 'provides': p.get('summary') or ''}
            for p in (selection.get('priorExposure') or {}).get('toolProposals') or []]
    out += [{'name': f'retained-proposal:{c["detector"]}', 'provides': c.get('summary') or ''}
            for c in candidates if c.get('status') == 'retained-for-review' and c.get('detector')]
    return out


def _author_one(run, candidate, *, settings, selection, candidates, known, author, budget_ok):
    """Decide, maybe call, and record ONE detector candidate. Returns the saved record."""
    directory = author_dir(run, candidate)
    saved = _read_json(_abs(candidate['review']))
    report = saved['report']
    final = report['final']
    proposal = final['proposal']
    name = candidate.get('detector') or f'step_{candidate["step"]}'
    gate = tool_author.eligibility(candidate, proposal, known_fingerprints=known)
    record = {'schemaVersion': tool_author.RECORD_SCHEMA, 'run': run.root.name, 'candidate': candidate['id'],
              'step': candidate['step'], 'name': name, 'decisionType': candidate.get('decisionType'),
              'review': candidate['review'], 'createdUtc': _utc(), 'specFingerprint': gate['specFingerprint'],
              'spec': {'summary': proposal.get('summary'), 'toolSpec': proposal.get('toolSpec'),
                       'novelty': candidate.get('novelty')},
              'eligibility': gate, 'missingInputs': gate['missingInputs'], 'modelCalled': False,
              'executed': False, 'promoted': False}

    def finish(outcome, reason, **fields):
        record.update(outcome=outcome, reason=reason, finishedUtc=_utc(), **fields)
        _write_json(directory / 'record.json', record)
        return record

    if not gate['eligible']:
        return finish(gate['outcome'], gate['reason'])
    if not settings['toolAuthor'].get('enabled', True):
        return finish('skipped-disabled', 'Eligible, but the Tool Author is disabled (--no-tool-author).')
    if author is None:
        return finish('skipped-no-model', 'Eligible, but no author model was provided to this run.')
    target = states.from_game_log(_abs(settings['gameLog']), candidate['step'])
    contexts, board = tool_author.decision_contexts(target.env, report)
    decision = next((c for c in contexts if c['id'] == 'decision'), None)
    record['contexts'] = [{'id': c['id'], 'role': c['role'], 'action': c['action'],
                           'supported': c['context'].get('supported'), 'reason': c['context'].get('reason')}
                          for c in contexts]
    if decision is None or not decision['context'].get('supported'):
        why = (decision or {}).get('context', {}).get('reason') or 'no reviewed move'
        return finish('skipped-unsupported-context', f'The reviewed move\'s structural context is unsupported ({why}); '
                      'there is no exact decision evidence to author from.',
                      missingInputs=[{'input': 'supported-decision-context', 'matched': '', 'why': why}])
    ok, why = budget_ok()
    if not ok:
        return finish('skipped-budget', why)
    prompt = tool_author.build_prompt(
        name=name, candidate=candidate, proposal=proposal, final=final,
        decision={'signals': saved.get('signals'), 'humanNote': saved.get('humanNote'),
                  'recordedAction': report['reveal']['recordedAction'],
                  'blindAction': report['stage1Blind']['action'], 'blindRationale': report['stage1Blind']['rationale']},
        contexts=contexts, board=board, existing_tools=_existing_tools(selection, candidates),
        supported_inputs=gate['supportedInputs'])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'prompt.txt').write_text(prompt, encoding='utf8')
    _write_json(directory / 'contexts.json', contexts)
    record.update(model=author.config(), prompt={'file': 'prompt.txt', 'chars': len(prompt),
                                                 'sha256': hashlib.sha256(prompt.encode('utf8')).hexdigest()},
                  outcome='calling', startedUtc=_utc(), modelCalled=True)
    _write_json(directory / 'record.json', record)  # an interrupted call is retried on resume
    run.event('author', f'{candidate["id"]} {name}: calling the Tool Author ({author.config().get("model")}, '
                        f'{author.config().get("effort")}).', candidate=candidate['id'])
    started = time.monotonic()
    try:
        completion = author.decide(prompt)
    except ModelError as exc:
        return finish('author-error', f'Tool Author call failed: {exc}'[:600], timing={'wallMs': _ms(started)})
    raw = completion.get('text') or ''
    (directory / 'raw-response.txt').write_text(raw, encoding='utf8')
    record.update(timing={'wallMs': _ms(started), 'modelDurationMs': completion.get('durationMs'),
                          'costUsd': completion.get('costUsd')}, respondingModel=completion.get('model'),
                  rawResponse={'file': 'raw-response.txt', 'chars': len(raw)})
    try:
        parsed = tool_author.parse_response(raw, contexts)
    except ValueError as exc:
        return finish('invalid-response', f'Reply rejected by the parser: {exc}'[:600])
    if parsed['declined']:
        return finish('declined-unsupported', f'The Tool Author reported missing inputs: {parsed["reason"]}',
                      missingInputs=[{'input': m, 'matched': '', 'why': 'reported by the Tool Author'}
                                     for m in parsed['missingInputs']] or record['missingInputs'])
    source = parsed['source']
    reasons = plugins.ast_gate(source)
    (directory / 'generated_source.txt').write_text(source, encoding='utf8')
    _write_json(directory / 'fixtures.json', parsed['fixtures'])
    record.update(parsed={k: parsed[k] for k in ('name', 'description', 'applicability')},
                  source={'file': 'generated_source.txt', 'chars': len(source)},
                  sourceFingerprint=plugins.source_fingerprint(source),
                  gate={'passed': not reasons, 'reasons': reasons},
                  fixtures=[{k: f.get(k) for k in ('name', 'role', 'expectCount', 'contextRef')}
                            for f in parsed['fixtures']])
    if reasons:
        return finish('gate-rejected', 'Generated source REJECTED by the AST gate: ' + '; '.join(reasons))
    rel = _rel(directory / 'record.json')
    return finish('authored', 'Gated source and fixtures saved for human review; not executed or promoted.',
                  handoff={'command': f'python3 scripts/llm_v2_training.py --stage-authored {rel} --yes',
                           'then': [f'python3 scripts/llm_v2_training.py --validate {name}',
                                    f'python3 scripts/llm_v2_training.py --promote {name} --weight-key <key> '
                                    '--reviewer <name> --yes']})


def stage_author(run, models):
    settings = run.data['settings']
    summary = run.data['stages']['author'].setdefault('summary', {})
    if settings.get('toolAuthor') is None or 'author' not in run.data['budgets']:
        summary.update(status='not-configured', reason='Run created before the Tool Author existed; no calls.')
        return
    selection = _read_json(run.path('selection.json'))
    document = _read_json(run.path('candidates.json'))
    candidates = document['candidates']
    author = BudgetedModel(models['author'], run, 'author', 'tool-author') if models.get('author') else None
    known = _authored_fingerprints(run, selection)

    def budget_ok():
        budget, cap = run.data['budgets']['author'], run.data.get('callCap')
        if budget['used'] >= budget['limit']:
            return False, f'Author call pool exhausted ({budget["used"]}/{budget["limit"]}).'
        if cap is not None and cap['used'] >= cap['limit']:
            return False, f'Series model-call cap exhausted ({cap["used"]}/{cap["limit"]}).'
        return True, None

    counts = {}
    for candidate in candidates:
        if candidate['kind'] != 'propose-detector':
            continue
        path = author_dir(run, candidate) / 'record.json'
        existing = _read_json(path)
        if existing and existing.get('outcome') not in tool_author.RETRY_ON_RESUME:
            record = existing
            run.event('author-skip', f'{candidate["id"]}: reusing the saved Tool Author record ({record["outcome"]}).')
        else:
            record = _author_one(run, candidate, settings=settings, selection=selection, candidates=candidates,
                                 known=known, author=author, budget_ok=budget_ok)
            run.event('author-done', f'{candidate["id"]} {record["name"]}: {record["outcome"]} - {record["reason"]}',
                      candidate=candidate['id'])
        if record['outcome'] in tool_author.CALLED and record['outcome'] != 'author-error' \
                and record.get('specFingerprint'):
            known.setdefault(record['specFingerprint'], f'this run {candidate["id"]} ({record["outcome"]})')
        counts[record['outcome']] = counts.get(record['outcome'], 0) + 1
        link = {'outcome': record['outcome'], 'reason': record['reason'], 'record': _rel(path),
                'specFingerprint': record.get('specFingerprint'), 'sourceFingerprint': record.get('sourceFingerprint')}
        candidate['toolAuthor'] = link
        proposal_path = run.path('proposals', f'{candidate.get("detector")}.json')
        retained = _read_json(proposal_path) if candidate.get('status') == 'retained-for-review' else None
        if retained is not None and retained.get('fromCandidate') == candidate['id']:
            retained['toolAuthor'] = link
            if record['outcome'] == 'authored':
                retained['nextSteps'] = [record['handoff']['command']] + record['handoff']['then']
                retained['note'] = ('Source authored by the Tool Author, AST-gated and saved in the run; it was NOT '
                                    'executed or promoted. Review it before the explicit handoff.')
            _write_json(proposal_path, retained)
    _write_json(run.path('candidates.json'), document)
    summary.update(status='ran', outcomes=counts, enabled=settings['toolAuthor'].get('enabled', True),
                   budget=run.data['budgets']['author'])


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
    """Restored held-out targets; ``decisionType`` is None for pre-typing runs."""
    if selection.get('heldOutStates') is not None:
        steps = selection.get('heldOutSteps') or selection['steps']
        by_step = {e['step']: e for e in steps}
        return [{'step': h['step'], 'target': states.from_game_log(_abs(h['log']), h['step']),
                 'entry': by_step[h['step']], 'decisionType': h.get('decisionType'), 'log': h['log']}
                for h in selection['heldOutStates']]
    log_dir = _abs(run.data['settings']['gameLog'])
    by_step = {e['step']: e for e in selection['steps']}
    return [{'step': step, 'target': states.from_game_log(log_dir, step), 'entry': by_step[step],
             'decisionType': None, 'log': run.data['settings']['gameLog']} for step in selection['heldOut']]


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


def behavioral_check(run, held, parent_dir, staged_dir, model, focus_types=None):
    """Paired comparison of parent vs. staged memory on FOCUSED held-out states.

    Only held-out states whose decision type matches a behavioral edit's training
    case are re-decided (pre-typing runs: all). Each state's two decisions are
    rolled out with the same refill samples, so the goal delta is paired.
    Too few focused states is reported as ``insufficient-coverage`` without
    spending calls.
    """
    settings = run.data['settings']
    per_state = 1 + int(policy.load_parameters()['thresholds']['retrieval_rounds'])
    min_focused = _setting(run, 'minFocusedHeldOut')
    focus = sorted(set(focus_types or []))
    focused = [h for h in held if not focus or h.get('decisionType') is None or h['decisionType'] in focus]
    coverage = {'focusTypes': focus, 'heldOutStates': len(held), 'focusedStates': len(focused),
                'minFocused': min_focused,
                'byType': {t: sum(1 for h in focused if h.get('decisionType') == t) for t in focus}}
    needed = 2 * len(focused) * per_state
    if not settings['behavioralValidation']:
        return {'status': 'unavailable', 'reason': 'Disabled with --no-behavioral-validation.', 'coverage': coverage}
    if len(focused) < max(1, min_focused):
        return {'status': 'insufficient-coverage', 'coverage': coverage,
                'reason': f'{len(focused)} held-out state(s) share the edited decision types {focus}; at least '
                          f'{max(1, min_focused)} are needed for a paired comparison (no calls spent).'}
    if model.remaining() < needed:
        return {'status': 'unavailable', 'coverage': coverage,
                'reason': f'Validation budget has {model.remaining()} calls; up to {needed} are needed for '
                          f'{len(focused)} focused held-out states x 2 arms.'}
    held = focused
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
    samples = _setting(run, 'pairedRollouts')
    paired_states = []
    for item, p, c in zip(held, arms['parent']['perState'], arms['candidate']['perState']):
        state = {'step': item['step'], 'decisionType': item.get('decisionType'), 'ok': p['ok'] and c['ok']}
        if state['ok']:
            state.update(parentAction=p['action'], candidateAction=c['action'],
                         changed=_key(p['action']) != _key(c['action']),
                         paired=explore.paired_outcomes(item['target'].env, p['action'], c['action'], samples))
        paired_states.append(state)
    paired = explore.summarize_paired(paired_states, fake=fake, min_effect=_setting(run, 'minPairedEffect'))
    if paired['verdict'] == 'regressed':
        regressions.append(f'paired goal delta {paired["meanPairedGoalDelta"]} '
                           f'({paired["pairedLosses"]} losses vs {paired["pairedWins"]} wins)')
    elif paired['verdict'] == 'improved':
        improvements.append(f'paired goal delta +{paired["meanPairedGoalDelta"]} '
                            f'({paired["pairedWins"]} wins vs {paired["pairedLosses"]} losses)')
    human_up = new['humanAgreements'] > old['humanAgreements']
    if regressions:
        verdict, why = 'regressed', '; '.join(regressions)
    elif fake:
        verdict, why = 'inconclusive', paired['why']
    elif paired['verdict'] == 'improved' or human_up:
        verdict, why = 'improved', '; '.join(improvements)
    else:
        verdict, why = 'inconclusive', paired['why']
    return {'status': 'ran', 'model': model.config(), 'heldOutStates': len(held), 'arms': arms,
            'coverage': coverage, 'paired': paired, 'pairedStates': paired_states,
            'verdict': verdict, 'why': why,
            'regressions': regressions, 'improvements': improvements, 'fakeModel': fake,
            'note': ('Offline fake model: exercises the pipeline only and says nothing about real models.'
                     if fake else f'One model decision per focused held-out state and arm; each pair of decisions '
                     f'is rolled out with {samples} common refill samples. Small samples: an adoption gate, '
                     'not a performance estimate.')}


def _comparison_verdict(behavioral):
    """Verdict of a comparison record (also for records written before verdicts)."""
    if behavioral.get('status') != 'ran':
        return 'inconclusive'
    if behavioral.get('verdict'):
        return behavioral['verdict']
    if behavioral.get('regressions'):
        return 'regressed'
    return 'improved' if behavioral.get('improvements') and not behavioral.get('fakeModel') else 'inconclusive'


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
    scratch = run.path('validation-scratch')
    date = datetime.now(timezone.utc).strftime('%Y-%m-%d')

    def apply(candidate, stores):
        report = _read_json(_abs(candidate['review']))['report']
        final = report['final']
        if candidate.get('downgradedFrom'):
            final = dict(final, proposal=dict(final['proposal'], kind='link', strategy=candidate['strategy'],
                                              revisedSummary=None))
        trial = _copy_stores(*stores)
        edit = training.stage_edit(candidate['kind'], report['proposedCase'], final, report['derived'],
                                   trial[1], trial[0], strategy=candidate['strategy'],
                                   tag=candidate['tag'] or 'uncertain',
                                   rationale=(f'learning run {run.root.name} {candidate["id"]} (step '
                                              f'{candidate["step"]}): {final["decisionImpact"]}'), date=date)
        return trial, edit

    # 'passed-checks'/'rejected' only appear if an earlier validate attempt was
    # interrupted before the stage finished; such candidates are re-validated.
    eligible = [c for c in candidates if c['status'] in ('proposed', 'passed-checks', 'rejected')
                and c['kind'] in EDIT_KINDS and c['reviewSource'] == 'model-second-stage']
    for candidate in eligible:  # classify each edit against the parent memory
        try:
            trial, _ = apply(candidate, parent)
            candidate['changeClass'] = explore.change_class(strategy_diff(parent[0], trial[0]))
        except (ValueError, KeyError, TypeError) as exc:
            candidate.update(status='rejected', reason=f'Edit could not be applied: {exc}', changeClass=None,
                             validation={'checks': [{'check': 'apply', 'passed': False, 'detail': str(exc)}]})

    def validate_layer(change_class, start):
        staged, passed = start, []
        for candidate in eligible:
            if candidate.get('changeClass') != change_class:
                continue
            try:
                trial, edit = apply(candidate, staged)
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
        return staged, passed

    case_staged, case_passed = validate_layer('case-only', parent)
    behavioral_staged, behavioral_passed = validate_layer('behavioral', case_staged)
    shutil.rmtree(scratch, ignore_errors=True)
    for stale in sorted(run.path('memory').glob('v[0-9][0-9][0-9]')):  # from an interrupted earlier attempt
        if stale.name != 'v000' and (_read_json(stale / 'meta.json') or {}).get('status') in (None, 'staged'):
            shutil.rmtree(stale)
    number, layers = 1, {}
    for name, stores, passed, base, base_name in (
            ('caseOnly', case_staged, case_passed, parent, 'v000'),
            ('behavioralEdits', behavioral_staged, behavioral_passed, case_staged, None)):
        if not passed:
            layers[name] = {'version': None, 'candidates': []}
            continue
        version = f'v{number:03d}'
        number += 1
        base_name = base_name or (layers['caseOnly']['version'] or 'v000')
        directory = _save_memory(run.path('memory', version), *stores)
        _write_json(directory / 'meta.json', {
            'version': version, 'status': 'staged', 'parent': base_name, 'createdUtc': _utc(),
            'changeClass': 'case-only' if name == 'caseOnly' else 'behavioral', 'candidates': passed,
            'diff': strategy_diff(base[0], stores[0])})
        layers[name] = {'version': version, 'parent': base_name, 'candidates': passed}
    passed = case_passed + behavioral_passed
    result = {'createdUtc': _utc(), 'heldOut': [i['step'] for i in held],
              'heldOutStates': [{'step': i['step'], 'decisionType': i.get('decisionType'), 'log': i['log']}
                                for i in held],
              'heldOutPromptParent': probe_old, 'passedCandidates': passed, **layers}
    if layers['behavioralEdits']['version']:
        focus = [c['decisionType'] for c in eligible if c['id'] in behavioral_passed and c.get('decisionType')]
        model = BudgetedModel(models['validation'], run, 'validation', 'held-out-validation')
        result['behavioral'] = behavioral_check(
            run, held, run.path('memory', layers['behavioralEdits']['parent']),
            run.path('memory', layers['behavioralEdits']['version']), model, focus_types=focus)
    elif passed:
        result['behavioral'] = {'status': 'not-needed', 'reason': 'Only case-only edits passed; they change no '
                                                                  'strategy text or conditions.'}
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
    if 'caseOnly' in validation:
        case_layer, edit_layer = validation['caseOnly'], validation['behavioralEdits']
    else:  # validation written before layering: every passed edit is one behavioral version
        case_layer = {'version': None, 'candidates': []}
        edit_layer = {'version': 'v001' if passed else None, 'parent': 'v000', 'candidates': passed}
    case_version, edit_version = case_layer['version'], edit_layer['version']
    verdict = _comparison_verdict(behavioral) if edit_version else None
    active = case_version or 'v000'
    case_note = (f' Case-only edits ({", ".join(case_layer["candidates"])}) are active as {case_version}.'
                 if case_version else '')
    decision = {'decidedUtc': _utc(), 'parent': 'v000', 'caseOnlyVersion': case_version,
                'behavioralVersion': edit_version, 'comparison': verdict,
                'comparisonStatus': behavioral.get('status') if edit_version else None}
    if not passed:
        decision.update(outcome='no-change', reason='No candidate edit passed validation; the parent memory stays '
                                                    'active.')
        edit_status = None
    elif not edit_version:
        decision.update(outcome='adopted', reason='Only case-only edits passed structural checks; they change no '
                                                  'strategy text or conditions, so no comparison was required.')
        edit_status = None
    elif verdict == 'regressed':
        decision.update(outcome='rejected-regression',
                        reason='Held-out paired comparison regressed: ' + behavioral.get('why', '; '.join(
                            behavioral.get('regressions', []))) + '.' + case_note)
        edit_status = 'rejected'
    elif verdict == 'improved':
        active = edit_version
        decision.update(outcome='adopted', reason='Behavioral edits passed structural checks and the focused paired '
                                                  'held-out comparison improved: ' + behavioral.get('why', '') + '.')
        edit_status = 'adopted'
    else:
        why = behavioral.get('why') or behavioral.get('reason') or 'the comparison was inconclusive'
        decision.update(outcome='pending', reason=f'Behavioral edits kept PENDING in {edit_version} (not active): '
                                                  f'{why}.' + case_note)
        edit_status = 'pending-comparison'
    decision['active'] = active
    if verdict == 'improved' and behavioral.get('status') == 'ran' and not behavioral.get('fakeModel'):
        decision['measuredImprovement'] = ('Focused held-out paired comparison: '
                                           + '; '.join(behavioral.get('improvements', [])))
    else:
        decision['measuredImprovement'] = None
        decision['improvementNote'] = 'No measured improvement is claimed: ' + (
            'no behavioral edit needed a comparison.' if not edit_version else
            'the held-out comparison used the offline fake model.' if behavioral.get('fakeModel') else
            f'the held-out comparison did not run ({behavioral.get("status")}: {behavioral.get("reason")}).'
            if behavioral.get('status') != 'ran' else 'the held-out comparison showed no improvement.')
    for candidate in document['candidates']:
        if candidate['id'] in case_layer['candidates']:
            candidate['status'] = 'adopted'
        elif candidate['id'] in edit_layer['candidates']:
            candidate['status'] = {'adopted': 'adopted', 'rejected': 'rejected'}.get(edit_status, edit_status)
            if edit_status != 'adopted':
                candidate['reason'] = decision['reason']
    for version, status in ((case_version, 'active' if active == case_version else 'adopted'),
                            (edit_version, {'adopted': 'active', 'rejected': 'rejected',
                                            'pending-comparison': 'pending'}.get(edit_status))):
        if not version:
            continue
        meta_path = run.path('memory', version, 'meta.json')
        meta = _read_json(meta_path)
        meta.update(status=status, activation=decision, describe=memory_module.describe(run.path('memory', version)))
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
        run.data['stages'].setdefault('author', {'status': 'pending'})  # runs created before the Tool Author
        steps = (('source', lambda: stage_source(run, models)), ('select', lambda: stage_select(run)),
                 ('review', lambda: stage_review(run, models)), ('candidates', lambda: stage_candidates(run)),
                 ('author', lambda: stage_author(run, models)),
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
        'fake': args.fake, 'exploreFraction': args.explore_fraction, 'exploreSeed': args.explore_seed,
        'riskMoves': args.risk_moves, 'heldOutLog': _rel(_abs(args.held_out_log)) if args.held_out_log else None,
        'minFocusedHeldOut': args.min_focused_held_out, 'pairedRollouts': args.paired_rollouts,
        'minPairedEffect': args.min_paired_effect,
        'toolAuthor': {'enabled': not args.no_tool_author},
        'reviewMode': REVIEW_MODE,
        'models': {'decision': _model_spec(args.decision_model, args.decision_effort, args.timeout),
                   'arms': _model_spec(args.decision_model, args.decision_effort, args.timeout),
                   'review': _model_spec(args.review_model, args.review_effort, args.review_timeout),
                   'validation': _model_spec(args.decision_model, args.decision_effort, args.timeout),
                   'author': _model_spec(args.author_model, args.author_effort, args.author_timeout)},
        'budgets': {'play': args.max_play_calls if args.max_play_calls is not None
                    else (args.play_decisions * (1 + rounds) if args.play else 0),
                    'arms': args.max_arm_calls if args.max_arm_calls is not None
                    else len(paired.ARMS) * args.max_cases * (1 + rounds),
                    'review': args.max_review_calls if args.max_review_calls is not None else args.max_cases,
                    'validation': args.max_validation_calls if args.max_validation_calls is not None
                    else 2 * args.held_out * (1 + rounds),
                    'author': 0 if args.no_tool_author else (1 if args.max_author_calls is None
                                                             else args.max_author_calls)},
    }


def list_runs():
    rows = []
    for path in sorted(RUNS_ROOT.glob('*/run.json')):
        data = _read_json(path)
        rows.append({'run': path.parent.name, 'status': data.get('status'),
                     'activeMemory': data.get('activeMemory'),
                     'activation': (data.get('activation') or {}).get('outcome'),
                     'series': (data.get('settings') or {}).get('series')})
    for path in sorted((RUNS_ROOT / SERIES_DIR).glob('*.json')):
        data = _read_json(path)
        rows.append({'series': data.get('seriesId'), 'status': data.get('status'),
                     'rounds': f'{sum(r["status"] == "completed" for r in data.get("rounds", []))}/'
                               f'{data["settings"]["rounds"]}', 'stopReason': data.get('stopReason')})
    return rows


# --- multi-round series ------------------------------------------------------------

def series_path(identity):
    path = Path(identity)
    if path.is_file():
        return path
    if not re.fullmatch(r'[0-9]{8}T[0-9]{6,12}Z(-[a-z0-9-]{1,40})?', str(identity)):
        raise RunError(f'No learning series {identity!r}.')
    path = RUNS_ROOT / SERIES_DIR / f'{identity}.json'
    if not path.is_file():
        raise RunError(f'No learning series {identity!r}.')
    return path


def _save_series(path, data):
    data['updatedUtc'] = _utc()
    _write_json(path, data)


def _series_calls(data):
    used = 0
    for entry in data['rounds']:
        run = _read_json(_abs(entry['run']) / 'run.json') or {}
        used += sum(b['used'] for b in (run.get('budgets') or {}).values())
    return used


def create_series(args, name=None):
    """Write ``series/<id>.json``: per-round seeds, template settings and the call cap."""
    template = settings_from_args(args)
    seeds = list(args.round_seeds) if args.round_seeds else [f'{args.seed}-r{k:02d}' for k in range(1, args.rounds + 1)]
    per_round = sum(template['budgets'].values())
    cap = args.max_series_calls if args.max_series_calls is not None else per_round * args.rounds
    series_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + (f'-{name}' if name else '')
    data = {'schemaVersion': 1, 'seriesId': series_id, 'status': 'created', 'createdUtc': _utc(),
            'updatedUtc': _utc(), 'settings': {'rounds': args.rounds, 'seeds': seeds, 'level': args.level,
                                               'initialParentMemory': template['parentMemory'] or 'baseline',
                                               'maxSeriesCalls': cap, 'perRoundBudgets': template['budgets'],
                                               'roundTemplate': template},
            'rounds': [], 'callsUsed': 0, 'stopReason': None}
    path = RUNS_ROOT / SERIES_DIR / f'{series_id}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, data)
    return path


def _round_record(entry, run):
    activation = run.data.get('activation') or {}
    selection = _read_json(run.path('selection.json')) or {}
    entry.update(status=run.data['status'], activeMemory=run.data.get('activeMemory'),
                 activeMemoryPath=_rel(run.path('memory', run.data['activeMemory'])) if run.data.get('activeMemory')
                 else None, outcome=activation.get('outcome'), comparison=activation.get('comparison'),
                 pendingVersion=activation.get('behavioralVersion') if activation.get('outcome') == 'pending' else None,
                 trainingTypes=(selection.get('exploration') or {}).get('pickedTypes'),
                 coverageGaps=selection.get('coverageGaps'),
                 modelCalls={k: v['used'] for k, v in run.data['budgets'].items()},
                 gameStatus=(_read_json(run.path('source.json')) or {}).get('gameStatus'), finishedUtc=_utc())


def run_series(path, models=None):
    """Run (or resume) every round; round k's parent memory is round k-1's run."""
    path = Path(path)
    with _file_lock(path.with_suffix('.lock'), f'Series {path.stem}'):
        data = _read_json(path)
        settings = data['settings']
        data.update(status='running', stopReason=None)
        _save_series(path, data)
        for number in range(1, settings['rounds'] + 1):
            entry = next((r for r in data['rounds'] if r['round'] == number), None)
            if entry and entry['status'] == 'completed':
                continue
            if entry is None:
                remaining = settings['maxSeriesCalls'] - _series_calls(data)
                if remaining <= 0:
                    data['stopReason'] = f'Series call cap reached before round {number}.'
                    break
                previous = data['rounds'][-1]['run'] if data['rounds'] else settings['initialParentMemory']
                round_settings = copy.deepcopy(settings['roundTemplate'])
                round_settings['play']['seed'] = settings['seeds'][number - 1]
                round_settings['parentMemory'] = None if previous == memory_module.BASELINE and number == 1 \
                    else previous
                if round_settings.get('exploreSeed'):
                    round_settings['exploreSeed'] = f'{settings["roundTemplate"]["exploreSeed"]}-r{number:02d}'
                round_settings['series'] = {'id': data['seriesId'], 'round': number}
                run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + f'-r{number:02d}'
                run = Run.create(RUNS_ROOT / run_id, round_settings)
                run.data['callCap'] = {'limit': remaining, 'used': 0}
                run.save()
                run.event('create', f'Series {data["seriesId"]} round {number}: seed {round_settings["play"]["seed"]}, '
                                    f'parent memory {round_settings["parentMemory"] or "baseline"}, '
                                    f'series calls left {remaining}.')
                entry = {'round': number, 'seed': round_settings['play']['seed'], 'run': _rel(run.root),
                         'runId': run.root.name, 'parentMemory': round_settings['parentMemory'] or 'baseline',
                         'status': 'running', 'startedUtc': _utc()}
                data['rounds'].append(entry)
                _save_series(path, data)
            else:
                run = Run(_abs(entry['run']))
                run.event('resume', f'Series {data["seriesId"]} resumes round {number}.')
                entry['status'] = 'running'
            try:
                run_pipeline(run, models)
            except (RunError, ModelError, ValueError, OSError, KeyboardInterrupt) as exc:
                entry.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                             error=f'{type(exc).__name__}: {exc}')
                data.update(status='failed', callsUsed=_series_calls(data),
                            stopReason=f'Round {number} stopped: {exc}')
                _save_series(path, data)
                raise
            _round_record(entry, run)
            data['callsUsed'] = _series_calls(data)
            _save_series(path, data)
        done = sum(r['status'] == 'completed' for r in data['rounds'])
        data.update(status='completed' if done == settings['rounds'] else 'stopped', callsUsed=_series_calls(data),
                    memoryChain=[{'round': r['round'], 'parent': r['parentMemory'], 'active': r.get('activeMemoryPath'),
                                  'pending': r.get('pendingVersion')} for r in data['rounds']])
        _save_series(path, data)
    return data


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--game-log', help='Completed play_llm_v2.py log directory to learn from.')
    source.add_argument('--play', action='store_true', help='Play a new game first (decision model) and learn from it.')
    source.add_argument('--resume', metavar='RUN', help='Resume a run directory (or run id) after failure/interruption.')
    source.add_argument('--resume-series', metavar='SERIES', help='Resume a multi-round series by id or file.')
    source.add_argument('--list', action='store_true', help='List learning runs and series.')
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
    parser.add_argument('--max-arm-calls', type=int,
                        help='Paired blind-arm call budget (default 2 arms x --max-cases x calls per decision).')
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
    explore_group = parser.add_argument_group('exploration and focused validation')
    explore_group.add_argument('--explore-fraction', type=float, default=DEFAULTS['exploreFraction'],
                               help='Share of non-human training slots drawn by seeded exploration (default 0.5).')
    explore_group.add_argument('--explore-seed', help='Exploration seed (default: the play seed or game-log name).')
    explore_group.add_argument('--risk-moves', type=int, default=DEFAULTS['riskMoves'],
                               help='Moves left at or below which a decision is typed endgame-risk (default 3).')
    explore_group.add_argument('--held-out-log', help='Separate completed play log to draw held-out states from.')
    explore_group.add_argument('--min-focused-held-out', type=int, default=DEFAULTS['minFocusedHeldOut'],
                               help='Focused held-out states needed for a behavioral comparison (default 2).')
    explore_group.add_argument('--paired-rollouts', type=int, default=DEFAULTS['pairedRollouts'],
                               help='Common refill samples per paired held-out comparison (default 4).')
    explore_group.add_argument('--min-paired-effect', type=float, default=DEFAULTS['minPairedEffect'],
                               help='Mean paired goal delta needed to call a comparison improved (default 0.5).')
    author_group = parser.add_argument_group('conditional Tool Author (novel, supported toolSpecs only)')
    author_group.add_argument('--author-model', default=tool_author.AUTHOR_MODEL,
                              help=f'Tool Author model ({tool_author.AUTHOR_MODEL}).')
    author_group.add_argument('--author-effort', default=tool_author.AUTHOR_EFFORT,
                              choices=('low', 'medium', 'high', 'xhigh', 'max'))
    author_group.add_argument('--author-timeout', type=int, default=tool_author.AUTHOR_TIMEOUT,
                              help='Tool Author CLI timeout (seconds).')
    author_group.add_argument('--max-author-calls', type=int,
                              help='Tool Author call pool per run (default 1; counted in --max-series-calls).')
    author_group.add_argument('--no-tool-author', action='store_true',
                              help='Record eligibility only; never call the Tool Author.')
    series_group = parser.add_argument_group('multi-round series (opt-in, with --play)')
    series_group.add_argument('--rounds', type=int, help='Play and learn N rounds; each uses the previous active '
                                                         'memory on a new seeded game.')
    series_group.add_argument('--round-seeds', nargs='+', help='Explicit per-round seeds (default <seed>-rNN).')
    series_group.add_argument('--max-series-calls', type=int,
                              help='Total model-call cap across all rounds and pools (default: sum of round budgets).')
    return parser


RESUME_OVERRIDES = {'max_review_calls': 'review', 'max_validation_calls': 'validation', 'max_play_calls': 'play',
                    'max_author_calls': 'author', 'max_arm_calls': 'arms'}


def main(argv=None, models=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(list_runs(), indent=2))
        return None
    if args.resume_series:
        try:
            path = series_path(args.resume_series)
        except RunError as exc:
            parser.error(str(exc))
        return _series_main(path, models)
    if args.resume:
        root = Path(args.resume)
        root = root if root.exists() else RUNS_ROOT / args.resume
        run = Run(root)
        for option, pool in RESUME_OVERRIDES.items():
            value = getattr(args, option)
            if value is not None and pool not in run.data['budgets']:
                run.event('budget', f'{pool} call budget ignored on resume: this run has no {pool} pool.')
            elif value is not None:
                run.data['budgets'][pool]['limit'] = value
                run.event('budget', f'{pool} call budget set to {value} on resume.')
        run.event('resume', f'Resuming run {run.root.name} (was {run.data["status"]}).')
    else:
        if min(args.max_cases, args.play_decisions, args.timeout, args.review_timeout, args.author_timeout,
               args.rollouts) < 1 or args.held_out < 0 or args.alternatives < 0 or args.max_prompt_growth < 1 \
                or any(v is not None and v < 0 for v in (args.max_author_calls, args.max_arm_calls)):
            parser.error('Counts and timeouts must be positive (held-out/alternatives/author calls non-negative, '
                         'growth >= 1).')
        if args.run_name and not re.fullmatch(r'[a-z0-9-]{1,40}', args.run_name):
            parser.error('--run-name may contain lowercase letters, digits and dashes only.')
        if not 0 <= args.explore_fraction <= 1 or args.risk_moves < 0 or args.min_focused_held_out < 1 \
                or args.paired_rollouts < 1 or args.min_paired_effect < 0:
            parser.error('--explore-fraction must be in [0, 1]; --risk-moves >= 0; --min-focused-held-out and '
                         '--paired-rollouts >= 1; --min-paired-effect >= 0.')
        if args.rounds is None and (args.round_seeds or args.max_series_calls is not None):
            parser.error('--round-seeds and --max-series-calls need --rounds.')
        if args.rounds is not None:
            if not args.play:
                parser.error('--rounds requires --play (each round plays a new seeded game).')
            if not 1 <= args.rounds <= 20:
                parser.error('--rounds must be between 1 and 20.')
            if args.round_seeds and len(args.round_seeds) != args.rounds:
                parser.error('--round-seeds needs exactly one seed per round.')
            if args.human_note or args.human_action or args.human_notes:
                parser.error('Human notes refer to one game\'s steps; they cannot be combined with --rounds.')
            if args.max_series_calls is not None and args.max_series_calls < 1:
                parser.error('--max-series-calls must be positive.')
        try:
            if args.held_out_log:
                check_log(_abs(args.held_out_log))
            if args.rounds is not None:
                series = create_series(args, args.run_name)
            else:
                settings = settings_from_args(args)
                if args.game_log:
                    check_log(_abs(args.game_log))
        except (ValueError, RunError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        if args.rounds is not None:
            return _series_main(series, models)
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


def _series_main(path, models):
    try:
        data = run_series(path, models)
    except (RunError, ModelError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'Series {Path(path).stem} stopped: {exc}\nResume with: python3 scripts/llm_v2_learn.py '
              f'--resume-series {Path(path).stem}', file=sys.stderr)
        if models is None:
            sys.exit(1)
        raise
    print(json.dumps({'series': data['seriesId'], 'status': data['status'], 'stopReason': data['stopReason'],
                      'callsUsed': data['callsUsed'], 'rounds': [
                          {k: r.get(k) for k in ('round', 'seed', 'runId', 'outcome', 'activeMemoryPath')}
                          for r in data['rounds']]}, indent=2))
    return data


if __name__ == '__main__':
    main()
