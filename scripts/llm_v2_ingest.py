#!/usr/bin/env python3
"""Feed a COMPLETED human-reason discovery run into the versioned V2 learning pipeline.

Discovery (``llm_v2_discover.py``) is read-only: its proposals never change a
memory. This command turns its archived syntheses into a normal learning run
under ``output/llm-v2-learning/<run>/``:

  source      Hash every archived artifact and copy the parent memory to v000.
  select      Re-verify each archived case (episode hash, replayed board, human
              move, arm records) and resolve the EXPLICIT held-out states.
  review      Rebuild the normal review report from the archived synthesis: the
              saved JSON answers the review contract, so NO model is called.
  candidates  ``llm_v2_learn.stage_candidates`` unchanged: novelty checks, links,
              edits and retained tool proposals.
  author      Pointers to archived Tool Author records and the recorded requests
              for missing checks; nothing is generated, executed or promoted.
  validate /  ``llm_v2_learn`` unchanged: new strategies and refinements of existing
  activate    ones are registered after the structural, provenance and duplicate
              checks. A refinement whose base text has changed is not applied.
              An archived tool draft goes through the same automatic validation
              and activation as in a learning run (``llm_v2_activation``).

``llm_v2_discover.py`` runs this by itself after a normal finished discovery
(``register_discovery``); use the command for older or ``--research-only`` runs,
or to report a comparison (``--compare-registered``). A registered strategy is a
hypothesis: nothing here claims that it improves play.

Only ``validate`` can call a model (the optional comparison). ``--plan`` stops
before it, so the mapping and the call budget can be read first; ``--resume``
continues. The discovery run is never written to.

Held-out states are always explicit: recorded human decisions
(``--held-out-episode EPISODE[:STEP]``, whose human move gives the existing
human-agreement measure) and/or a completed V2 game (``--held-out-log``).
``--retry-pending <older run>`` registers refinements that an older run, which
still needed an improved comparison, left pending.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_common.model import DEFAULT_MODEL, ModelError  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module, policy, tools  # noqa: E402
import llm_v2_activation as tool_activation  # noqa: E402
import llm_v2_explore as explore  # noqa: E402
import llm_v2_learn as learn  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
import llm_v2_states as states  # noqa: E402
import llm_v2_strategy_generator as generator  # noqa: E402
import llm_v2_tool_author as tool_author  # noqa: E402
import llm_v2_tool_spec as tool_spec  # noqa: E402
import llm_v2_training as training  # noqa: E402

DISCOVERY_KIND = 'human-reason-discovery'
HELD_OUT_SPEC = re.compile(r'([0-9a-f]{32})(?::(\d+))?')
BEHAVIORAL = ('refine', 'propose-strategy')
ARTIFACTS = ('run.json', 'selection.json', 'candidates.json', 'cases/*/arm-*.json', 'cases/*/synthesis.json',
             'proposals/*.json', 'tool-authoring/*/record.json')


class ArchivedSynthesis:
    """Answers the review call with the saved discovery synthesis; never contacts a model."""

    def __init__(self, record):
        self.record = record

    def config(self):
        return {**(self.record.get('modelConfig') or {}), 'adapter': 'archived-discovery-synthesis'}

    def decide(self, prompt_text):
        synthesis = self.record['synthesis']
        rule = synthesis['rule']
        proposal = {**synthesis['proposal'], 'grounding': {
            'overlookedAction': self.record['human']['action'], 'evidence': synthesis['humanReasonAdds'],
            'trigger': rule['when'], 'nearNegative': rule['boundary']}}
        review = {k: synthesis[k] for k in ('verdict', 'applicability', 'decisionImpact', 'exceptions')}
        if synthesis.get('strategyGenerator'):  # archives from before the Strategy Generator have none
            review['strategyGenerator'] = synthesis['strategyGenerator']
        return {'text': json.dumps({**review, 'proposal': proposal}), 'model': self.record.get('model'),
                'durationMs': 0, 'cliDurationMs': None, 'costUsd': None, 'raw': {}}


# --- archived discovery run --------------------------------------------------------------

def open_discovery(spec, *, allow_fake=False):
    """``(root, run.json)`` of a finished discovery run; running, failed or foreign runs are refused."""
    root = learn._abs(spec)
    root = root if (root / 'run.json').is_file() else learn.RUNS_ROOT / 'discovery' / str(spec)
    data = learn._read_json(root / 'run.json')
    if data is None or (data.get('settings') or {}).get('kind') != DISCOVERY_KIND:
        raise learn.RunError(f'{spec} is not a human-reason discovery run.')
    if data.get('status') != 'done' or (root / 'run.lock').exists():
        raise learn.RunError(f'Discovery run {root.name} is not complete (status {data.get("status")!r}); '
                             'finish it first.')
    if data['settings'].get('fake') and not allow_fake:
        raise learn.RunError(f'Discovery run {root.name} used offline fake models; its proposals carry no evidence.')
    return root, data


def discovery_hashes(root):
    return {str(path.relative_to(root)): learn._sha(path)
            for pattern in ARTIFACTS for path in sorted(root.glob(pattern))}


def _discovery_memory(data):
    pinned = data['settings']['memory'].get('memorySpec')
    return learn._abs(pinned) if pinned else None


def _base_summaries(data):
    """Hashes of the strategy texts the syntheses read; empty when that memory is gone or changed."""
    try:
        info = memory_module.describe(_discovery_memory(data))
        if info['strategiesSha256'] != data['settings']['memory']['strategiesSha256']:
            return {}
        store, _ = memory_module.load(_discovery_memory(data))
    except (OSError, ValueError):
        return {}
    return {s['id']: explore.summary_sha(store, s['id']) for s in store.strategies()}


def _case_records(root, entry):
    directory = root / 'cases' / entry['id']
    return (learn._read_json(directory / 'synthesis.json'),
            {arm: directory / f'arm-{arm}.json' for arm in paired.ARMS})


def _restore(episode, step, episodes_dir):
    """Verified replay of one recorded decision; every failure is a ValueError."""
    try:
        return states.from_episode(episode, step, root=episodes_dir)
    except (ValueError, KeyError, OSError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f'cannot be restored: {exc or type(exc).__name__}')


def _profile(target, risk_moves):
    evidence = tools.collect(target.env, policy.load_parameters())
    row = next(r for r in evidence['rows'] if learn._key(r['action']) == learn._key(target.recorded))
    return {'action': target.recorded, 'boardFingerprint': policy.board_fingerprint(target.env),
            'route': training._route(row), 'movesLeft': evidence['board']['movesLeft'],
            **explore.decision_profile(evidence, row, risk_moves=risk_moves)}


def _checked_case(root, entry, episodes_dir):
    """``(synthesis record, target)`` after re-checking the archive against the episode; raises ValueError."""
    record, arms = _case_records(root, entry)
    if not record or record.get('status') != 'synthesized':
        raise ValueError(f'no validated synthesis ({(record or {}).get("status")})')
    for arm, path in arms.items():
        if not path.is_file() or learn._sha(path) != record['armRecordSha256'][arm]:
            raise ValueError(f'the {arm} arm record does not match the one the synthesis read')
    path = episodes_dir / f'{entry["episode"]}.json'
    if not path.is_file() or learn._sha(path) != entry['episodeSha256']:
        raise ValueError('the recorded episode is missing or changed since discovery')
    target = _restore(entry['episode'], entry['step'], episodes_dir)
    if policy.board_fingerprint(target.env) != entry['boardFingerprint']:
        raise ValueError('the restored board differs from the discovery board')
    if learn._key(target.recorded) != learn._key(record['human']['action']):
        raise ValueError('the recorded human move differs from the archived one')
    return record, target


# --- stages ------------------------------------------------------------------------------

def stage_source(run):
    settings = run.data['settings']
    ingest = settings['ingest']
    previous = learn._read_json(run.path('source.json'))
    files, discovery = {}, None
    if ingest['discovery']:
        root, data = open_discovery(ingest['discovery'], allow_fake=settings['fake'])
        files = discovery_hashes(root)
        discovery = {'run': learn._rel(root), 'memory': data['settings']['memory'], 'models': data['settings']['models'],
                     'episodesDir': data['settings']['episodesDir']}
    if previous and previous['files'] != files:
        raise learn.RunError('The discovery artifacts changed since this run started; refusing to resume on them.')
    parent = settings['parentMemory']
    parent_info = memory_module.describe(None if parent == memory_module.BASELINE else learn._abs(parent))
    baseline = memory_module.describe(None)
    source = {'kind': 'human-discovery', 'gameLog': None, 'discovery': discovery, 'files': files,
              'parentMemory': parent_info,
              'baselineSha256': {'strategies': baseline['strategiesSha256'], 'cases': baseline['casesSha256']}}
    held_log = learn.held_out_log_source(settings, previous)
    if held_log:
        source['heldOutLog'] = held_log
    learn._write_json(run.path('source.json'), source)
    learn.copy_parent_memory(run, parent_info)
    run.data['stages']['source']['summary'] = {'discovery': (discovery or {}).get('run'), 'artifacts': len(files),
                                                'parentMemory': parent}


def _training_rows(run, source, learned):
    """One row per archived case: ``training`` when verified, else the reason it was left out.

    ``learned`` is ``prior_exposure(...)['humanEvidence']``. A case is a duplicate when its
    recorded decision, or the same move and reason on the same board, was ingested before.
    A board that earlier runs reviewed only in self-play does not block a human reason.
    """
    settings = run.data['settings']
    decisions, lessons = set(learned['decisions']), set(learned['fingerprints'])
    if not source['discovery']:
        return []
    root, episodes_dir = learn._abs(source['discovery']['run']), learn._abs(source['discovery']['episodesDir'])
    entries = learn._read_json(root / 'selection.json')['cases']
    wanted = settings['ingest']['cases']
    unknown = sorted(set(wanted) - {e['id'] for e in entries})
    if unknown:
        raise learn.RunError(f'{root.name} has no case {unknown}.')
    rows = []
    for number, entry in enumerate(entries, 1):
        if wanted and entry['id'] not in wanted:
            continue
        row = {'step': number, 'file': f'{entry["episode"]}.json', 'sha256': entry['episodeSha256'],
               'boardFingerprint': entry['boardFingerprint'], 'signals': [], 'score': 0, 'informativeness': 0,
               'decisionSource': 'human',
               'origin': {'kind': 'human-discovery', 'run': learn._rel(root), 'case': entry['id'],
                          'episode': entry['episode'], 'step': entry['step'],
                          'episodesDir': source['discovery']['episodesDir']}}
        rows.append(row)
        if f'{entry["episode"]}:{entry["step"]}' in decisions:
            row.update(status='already-reviewed', reason='An earlier run of this memory chain already learned from '
                                                         'this recorded human decision.')
            continue
        if entry.get('level') in settings['ingest'].get('excludedLevels', ()):
            row.update(status='not-ingested', reason=f'{entry["level"]} is excluded from training by default '
                                                     '(--include-level uses it).')
            continue
        try:
            record, target = _checked_case(root, entry, episodes_dir)
        except ValueError as exc:
            row.update(status='not-ingested', reason=f'Archived case not used: {exc}.')
            continue
        lesson = explore.human_fingerprint(entry['boardFingerprint'], target.recorded, record['human']['rationale'])
        if lesson in lessons:
            row.update(status='already-reviewed', reason='The same human move and reason on this board was already '
                                                         'ingested.')
            continue
        lessons.add(lesson)
        row.update(_profile(target, learn._setting(run, 'riskMoves')))
        row.update(status='training', selectionMode='human-discovery', score=3, primarySignal='human-reason',
                   proposalKind=record['synthesis']['proposal']['kind'],
                   reason=f'Archived discovery case {entry["id"]} ({record["synthesis"]["recommendation"]}).',
                   signals=[{'kind': 'human-reason', 'severity': 3, 'evidence': {'recordedAction': target.recorded},
                             'detail': f'{explore.HUMAN_REASON}{record["human"]["rationale"]}"'}])
    return rows


def _held_out_pool(run, source, training_rows, excluded):
    """Every explicitly supplied held-out state, with the reason when it cannot be used."""
    settings = run.data['settings']
    episodes_dir, risk = settings['ingest']['episodesDir'], learn._setting(run, 'riskMoves')
    trained = {(r['origin']['episode'], r['origin']['step']) for r in training_rows if r['status'] == 'training'}
    wanted, pool = {}, []
    for spec in settings['ingest']['heldOutEpisodes']:
        episode, step = HELD_OUT_SPEC.fullmatch(spec).groups()
        if step is not None:
            wanted[(episode, int(step))] = True
            continue
        decisions = states.read_episode(episode, learn._abs(episodes_dir))['decisions']
        for index, decision in enumerate(decisions):
            if decision.get('actor', 'human') in states.HUMAN_ACTORS:
                wanted.setdefault((episode, index), True)
    for episode, step in wanted:
        row = {'episode': episode, 'episodeStep': step, 'episodesDir': episodes_dir, 'signals': [], 'score': 0}
        try:
            target = _restore(episode, step, learn._abs(episodes_dir))
            row.update(_profile(target, risk))
            if target.meta['actor'] in states.HUMAN_ACTORS:
                row['humanNote'] = {'preferredAction': target.recorded}  # the existing human-agreement measure
            if any(episode == e and abs(step - s) <= 1 for e, s in trained):
                row.update(status='rejected', reason='Adjacent to (or the same as) a training decision.')
            elif target.meta['level'] in settings['ingest'].get('excludedLevels', ()):
                row.update(status='rejected', reason=f'{target.meta["level"]} is excluded from evaluation by default '
                                                     '(--include-level uses it).')
        except ValueError as exc:
            row.update(status='rejected', reason=f'State {exc}.')
        pool.append(row)
    warnings = []
    if source.get('heldOutLog'):
        log = source['heldOutLog']
        rows, warnings = learn.profile_log(learn._abs(log['gameLog']), log['files'], risk_moves=risk)
        pool += [{**row, 'log': log['gameLog'], 'logStep': row['step']} for row in rows]
    seen = set(excluded)
    for number, row in enumerate(pool, 1):
        row['step'] = number  # a run-local number: steps repeat across episodes
        if row.get('status') is None and row['boardFingerprint'] in seen:
            row.update(status='rejected', reason='This board is a training case, was reviewed or compared earlier, '
                                                 'or is listed twice.')
        seen.add(row.get('boardFingerprint'))
    return pool, warnings


def stage_select(run):
    settings = run.data['settings']
    source = learn._read_json(run.path('source.json'))
    exposure = explore.prior_exposure(settings['parentMemory'], root=ROOT)
    carried = explore.pending_edits(settings['parentMemory'], root=ROOT)
    # Held-out states must be new boards; a human case only has to be new human evidence.
    reviewed = set(exposure['reviewedBoards']) | learn._parent_case_boards(run.path('memory', 'v000'))
    rows = _training_rows(run, source, exposure['humanEvidence'])
    train = [r for r in rows if r['status'] == 'training']
    if not train and not carried:
        raise learn.RunError('Nothing to ingest: no verified new archived case and no pending edit in the parent '
                             'memory chain. ' + ' '.join(f'{r["origin"]["case"]}: {r["reason"]}' for r in rows))
    pool, warnings = _held_out_pool(run, source, rows, reviewed | {r['boardFingerprint'] for r in train}
                                    | learn.used_boards(carried))
    edits = [(r['proposalKind'], r['decisionType']) for r in train if r['proposalKind'] in BEHAVIORAL]
    edits += [(i['candidate']['kind'], i['candidate'].get('decisionType')) for i in carried]
    # New and refined strategies are registered without a comparison, so they need no held-out states unless one is reported.
    focus = list(dict.fromkeys(decision_type for kind, decision_type in edits
                               if settings.get('compareRegistered') or not learn.registers(settings, {'kind': kind})))
    usable = [r for r in pool if r.get('status') is None]
    held = []
    for kind in focus:  # up to --held-out states for EACH decision type that has an edit to compare
        held += explore.choose_held_out(usable, quota=settings['heldOut'], focus_types=[kind],
                                        seed=settings['exploreSeed'], same_game=False)
    for row in usable:
        row.setdefault('status', 'not-selected')
        row.setdefault('reason', 'Its decision type has no edit to compare, or enough states were chosen.')
    minimum = max(1, learn._setting(run, 'minFocusedHeldOut'))
    available = {kind: sum(1 for r in held if r['decisionType'] == kind) for kind in focus}
    data = learn._read_json(learn._abs(source['discovery']['run']) / 'run.json') if source['discovery'] else None
    types = {}
    for row in train:
        types[row['decisionType']] = types.get(row['decisionType'], 0) + 1
    selection = {
        'createdUtc': learn._utc(), 'gameLog': None, 'maxCases': len(train), 'heldOutQuota': settings['heldOut'],
        'warnings': warnings, 'training': [r['step'] for r in train], 'heldOut': [r['step'] for r in held],
        'heldOutSource': 'explicit', 'heldOutLog': (source.get('heldOutLog') or {}).get('gameLog'),
        'heldOutStates': [{k: r[k] for k in ('step', 'episode', 'episodeStep', 'episodesDir', 'log', 'logStep',
                                             'decisionType', 'focusType', 'boardFingerprint') if k in r}
                          for r in held],
        'exploration': {'seed': settings['exploreSeed'], 'humanPicks': len(train), 'pickedTypes': types},
        'priorExposure': exposure, 'coverage': explore.coverage(train, held, minimum),
        'coverageGaps': [kind for kind, count in available.items() if count < minimum],
        'minFocusedHeldOut': minimum, 'carriedPending': carried, 'baseSummaries': _base_summaries(data) if data else {},
        'method': 'Archived human-discovery cases, re-verified against their recorded episodes. Held-out states are '
                  'only the explicitly supplied ones that match the decision type of an edit; a type without enough '
                  'of them is not compared. Registration never depends on them.',
        'steps': rows, 'heldOutSteps': pool}
    learn._write_json(run.path('selection.json'), selection)
    if settings['ingest']['deriveBudget']:
        rounds = int(policy.load_parameters()['thresholds']['retrieval_rounds'])
        run.data['budgets']['validation']['limit'] = 2 * len(held) * (1 + rounds)
        run.event('budget', f'validation call budget set to {run.data["budgets"]["validation"]["limit"]} for '
                            f'{len(held)} held-out states.')
    run.data['stages']['select']['summary'] = {
        'training': selection['training'], 'trainingTypes': types, 'heldOutByType': available,
        'notIngested': sum(1 for r in rows if r['status'] != 'training'), 'carriedPending': len(carried),
        'heldOutRejected': sum(1 for r in pool if r['status'] == 'rejected'),
        'coverageGaps': selection['coverageGaps']}


def stage_review(run):
    """The normal review report per case, answered by the archived synthesis (no model call)."""
    settings = run.data['settings']
    selection = learn._read_json(run.path('selection.json'))
    by_step = {r['step']: r for r in selection['steps']}
    memory_dir = run.path('memory', 'v000')
    for step in selection['training']:
        path = learn.review_path(run, step)
        if (learn._read_json(path) or {}).get('status') in ('reviewed', 'unresolved'):
            continue
        started, row = time.monotonic(), by_step[step]
        origin = row['origin']
        root = learn._abs(origin['run'])
        entry = next(e for e in learn._read_json(root / 'selection.json')['cases'] if e['id'] == origin['case'])
        try:
            synthesis, target = _checked_case(root, entry, learn._abs(origin['episodesDir']))
        except ValueError as exc:
            raise learn.RunError(f'{origin["case"]} changed since selection: {exc}.')
        _, arm_files = _case_records(root, entry)
        arms = {arm: learn._read_json(file) for arm, file in arm_files.items()}
        archived = ArchivedSynthesis(synthesis)
        report = training.review_target(
            target, review_model=archived, blind=paired.blind_from_arm(arms['memory'], target.env),
            rollouts=settings['rollouts'], alternatives=settings['alternatives'], memory=memory_dir)
        report['proposedCase']['provenance'].update(discoveryRun=root.name, discoveryCase=origin['case'])
        ok = report['stage2Review'].get('ok')
        summaries = {arm: {**paired.arm_summary(arms[arm], target.recorded, arm_files[arm]),
                           'record': learn._rel(arm_files[arm])} for arm in paired.ARMS}
        learn._write_json(path, {
            'step': step, 'startedUtc': learn._utc(), 'signals': row['signals'], 'origin': origin,
            'humanNote': {'text': synthesis['human']['rationale'], 'preferredAction': target.recorded},
            'source': {'file': row['file'], 'sha256': row['sha256']}, 'decisionType': row['decisionType'],
            'selectionMode': row['selectionMode'], 'reviewModel': archived.config(), 'parentMemory': 'v000',
            'reviewMode': 'archived-discovery', 'paired': {'state': 'complete', 'problem': None, 'review': None,
                                                           'arms': summaries},
            'synthesis': {'file': learn._rel(root / 'cases' / origin['case'] / 'synthesis.json'),
                          'sha256': learn._sha(root / 'cases' / origin['case'] / 'synthesis.json')},
            'status': 'reviewed' if ok else 'unresolved', 'report': report,
            'reviewSource': report['proposedCase']['reviewSource'],
            'error': None if ok else report['stage2Review'].get('error'),
            'finishedUtc': learn._utc(), 'durationMs': learn._ms(started)})
        run.event('review-done', f'{origin["case"]}: {"reviewed" if ok else "unresolved"} from the archived synthesis '
                                 '(no model call).', step=step)
    run.data['stages']['review']['summary'] = {'reviewed': len(selection['training']), 'modelCalls': 0,
                                               'reviewMode': 'archived-discovery'}


def stage_author(run):
    """Reference archived Tool Author results; their source stays text until a human stages it."""
    source = learn._read_json(run.path('source.json'))
    records = []
    if source['discovery']:
        for path in sorted((learn._abs(source['discovery']['run']) / 'tool-authoring').glob('*/record.json')):
            record = learn._read_json(path)
            records.append({'record': learn._rel(path), 'name': record.get('name'), 'outcome': record.get('outcome'),
                            'reason': record.get('reason'), 'executed': False, 'promoted': False,
                            'handoff': record.get('handoff')})
    learn._write_json(run.path('archived-tools.json'), {'createdUtc': learn._utc(), 'records': records})
    measurements = measurement_requests(run, learn._read_json(run.path('selection.json')))
    if measurements:  # e.g. the missing check of a strategy that will be registered as unverified
        learn._write_json(run.path(tool_spec.MEASUREMENTS_FILE), {
            'createdUtc': learn._utc(), 'requests': measurements,
            'note': 'Tool Author requests recorded by the Strategy Generator; nothing is executed or promoted.'})
        tool_spec.write_missing_sensors(run.root, extra=tool_spec.measurement_sensors(measurements))
    run.data['stages']['author']['summary'] = {
        'measurementRequests': len(measurements),
        'status': 'archived', 'reason': 'Archived Tool Author records are referenced only; no call, no execution.',
        'outcomes': [r['outcome'] for r in records]}


def measurement_requests(run, selection):
    """``missingMeasurement`` requests of the archived Strategy Generator answers (files only, no call)."""
    by_step, out = {r['step']: r for r in selection['steps']}, []
    for step in selection['training']:
        final = ((learn._read_json(learn.review_path(run, step)) or {}).get('report') or {}).get('final') or {}
        origin = by_step[step]['origin']
        out.append(tool_spec.measurement_request(
            (final.get(generator.KEY) or {}).get('missingMeasurement'), 'strategy-generator', step=origin['step'],
            ref=tool_author.case_ref(origin['episode'], origin['step'])))
    return [request for request in out if request]


STAGE_ACTIONS = {'source': stage_source, 'select': stage_select, 'review': stage_review, 'author': stage_author}


# --- command line ------------------------------------------------------------------------

def settings_from_args(args):
    retry = args.retry_pending
    discovery = parent = None
    if retry:
        root = learn._abs(retry)
        parent = root if (root / 'run.json').is_file() else learn.RUNS_ROOT / retry
    else:
        discovery, data = open_discovery(args.discovery, allow_fake=args.fake)
        parent = args.parent_memory or _discovery_memory(data) or memory_module.BASELINE
    if parent != memory_module.BASELINE:
        memory_module.resolve(learn._abs(parent))
        parent = learn._rel(learn._abs(parent))
    episodes_dir = Path(args.episodes_dir) if args.episodes_dir else states.EPISODES
    for spec in args.held_out_episode or []:
        match = HELD_OUT_SPEC.fullmatch(spec)
        if not match:
            raise ValueError(f'--held-out-episode must be EPISODE_ID or EPISODE_ID:STEP, got {spec!r}.')
        if not (learn._abs(episodes_dir) / f'{match.group(1)}.json').is_file():
            raise ValueError(f'No recorded episode {match.group(1)} in {episodes_dir}.')
    learn.refuse_excluded_levels(args.include_level, logs=(args.held_out_log,))
    return {
        'ingest': {'discovery': learn._rel(discovery) if discovery else None, 'cases': list(args.case or []),
                   'heldOutEpisodes': list(args.held_out_episode or []), 'episodesDir': learn._rel(episodes_dir),
                   'excludedLevels': states.excluded_levels(args.include_level),
                   'deriveBudget': args.max_validation_calls is None},
        'gameLog': None, 'play': None, 'parentMemory': parent, 'maxCases': None, 'heldOut': args.held_out,
        'humanNotes': {}, 'rollouts': args.rollouts, 'alternatives': args.alternatives,
        'behavioralValidation': not args.no_behavioral_validation, 'maxPromptGrowth': args.max_prompt_growth,
        'registerStrategies': True, 'registerRefinements': True, 'compareRegistered': args.compare_registered,
        'toolActivation': {'enabled': not args.no_tool_activation, 'timeoutSeconds': args.tool_activation_timeout},
        'fake': args.fake, 'exploreSeed': args.seed, 'riskMoves': args.risk_moves,
        'heldOutLog': learn._rel(learn._abs(args.held_out_log)) if args.held_out_log else None,
        'minFocusedHeldOut': args.min_focused_held_out, 'pairedRollouts': args.paired_rollouts,
        'minPairedEffect': args.min_paired_effect,
        'models': {'validation': learn._model_spec(args.decision_model, args.decision_effort, args.timeout)},
        'budgets': {'validation': args.max_validation_calls or 0}}


def build_parser():
    defaults = learn.DEFAULTS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--discovery', metavar='RUN', help='Completed discovery run (directory or id); read only.')
    source.add_argument('--retry-pending', metavar='RUN', help='Register the edits that an older learning run left '
                                                               'pending; that run is only read.')
    source.add_argument('--resume', metavar='RUN', help='Continue an ingest run (also after --plan).')
    parser.add_argument('--allow-code-change', action='store_true',
                        help='Resume although code, tools or parameters changed since the run started (recorded).')
    parser.add_argument('--case', action='append', metavar='ID', help='Only this archived case (h01, ...; repeatable).')
    parser.add_argument('--parent-memory', help='"baseline", a memory version or a learning run (default: the memory '
                                                'the discovery run used).')
    parser.add_argument('--held-out-episode', action='append', metavar='EPISODE[:STEP]',
                        help='Held-out human decision, or all human decisions of an episode (repeatable).')
    parser.add_argument('--held-out-log', help='Completed play_llm_v2.py log to draw held-out states from.')
    parser.add_argument('--episodes-dir', help='Directory of the held-out episodes (default data/episodes).')
    states.add_include_level(parser)
    parser.add_argument('--held-out', type=int, default=3, help='Held-out states per decision type (default 3).')
    parser.add_argument('--plan', action='store_true', help='Stop before validation: no model call, then --resume.')
    parser.add_argument('--run-name', help='Optional suffix for the run id.')
    parser.add_argument('--seed', default='ingest', help='Seed of the held-out draw.')
    parser.add_argument('--decision-model', default=DEFAULT_MODEL, help=f'Comparison model ({DEFAULT_MODEL}).')
    parser.add_argument('--decision-effort', default='low', choices=('low', 'medium', 'high', 'xhigh', 'max'))
    parser.add_argument('--timeout', type=int, default=90)
    parser.add_argument('--max-validation-calls', type=int, help='Call limit (default: 2 x states x calls/decision).')
    parser.add_argument('--no-behavioral-validation', action='store_true',
                        help='Never compare, no model call. Registration does not need a comparison.')
    parser.add_argument('--compare-registered', action='store_true',
                        help='Also compare the registered strategies on the held-out states. Reporting only: it never '
                             'decides registration.')
    parser.add_argument('--max-prompt-growth', type=float, default=1.25)
    parser.add_argument('--rollouts', type=int, default=2)
    parser.add_argument('--alternatives', type=int, default=2)
    parser.add_argument('--risk-moves', type=int, default=defaults['riskMoves'])
    parser.add_argument('--min-focused-held-out', type=int, default=defaults['minFocusedHeldOut'])
    parser.add_argument('--paired-rollouts', type=int, default=defaults['pairedRollouts'])
    parser.add_argument('--min-paired-effect', type=float, default=defaults['minPairedEffect'])
    parser.add_argument('--no-tool-activation', action='store_true',
                        help='Only reference the archived Tool Author draft. By default a draft that passes the '
                             'automatic validation becomes active for games that use this run\'s memory.')
    parser.add_argument('--tool-activation-timeout', type=int, default=tool_activation.TIMEOUT,
                        help=f'Seconds per validation process ({tool_activation.TIMEOUT}).')
    parser.add_argument('--fake', action='store_true', help='Offline fake comparison model (never adopts a rule).')
    return parser


def create_run(args, settings):
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + (f'-{args.run_name}' if args.run_name else '')
    run = learn.Run.create(learn.RUNS_ROOT / run_id, settings)
    run.event('create', f'Created ingest run {run_id} from {args.discovery or args.retry_pending}; parent memory '
                        f'{settings["parentMemory"]}.')
    return run


def register_discovery(root, *, parent=None):
    """Register the new strategies of one finished discovery run. No comparison, so no model call.

    ``parent`` is the memory to add to (default: the memory the discovery run used).
    """
    args = build_parser().parse_args(['--discovery', str(root), '--no-behavioral-validation', '--run-name',
                                      'registered', *(['--parent-memory', str(parent)] if parent else [])])
    settings = settings_from_args(args)
    # The discovery run already decided which levels it may learn from.
    discovery = open_discovery(root)[1]['settings']
    chosen = discovery.get('excludedLevels')
    if chosen is not None:
        settings['ingest']['excludedLevels'] = chosen
    # It also decided whether its tool draft may become active; a run made before that choice existed did not.
    settings['toolActivation'] = discovery.get('toolActivation') or {**settings['toolActivation'], 'enabled': False}
    return learn.run_pipeline(create_run(args, settings))


def main(argv=None, models=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume:
        root = Path(args.resume)
        run = learn.Run(root if root.exists() else learn.RUNS_ROOT / args.resume)
        if not run.data['settings'].get('ingest'):
            parser.error(f'{run.root} is not an ingest run; use llm_v2_learn.py --resume.')
        if args.max_validation_calls is not None:
            run.data['budgets']['validation']['limit'] = args.max_validation_calls
            run.data['settings']['ingest']['deriveBudget'] = False
        run.event('resume', f'Resuming run {run.root.name} (was {run.data["status"]}).')
    else:
        if args.retry_pending and (args.case or args.parent_memory):
            parser.error('--retry-pending uses that run as its parent memory and takes no --case or --parent-memory.')
        if min(args.held_out, args.timeout, args.rollouts, args.min_focused_held_out, args.paired_rollouts,
               args.tool_activation_timeout) < 1 \
                or min(args.alternatives, args.risk_moves, args.min_paired_effect,
                       args.max_validation_calls or 0) < 0 or args.max_prompt_growth < 1:
            parser.error('Counts must be positive (alternatives, risk moves, effect and call limits non-negative; '
                         'growth >= 1).')
        if args.run_name and not re.fullmatch(r'[a-z0-9-]{1,40}', args.run_name):
            parser.error('--run-name may contain lowercase letters, digits and dashes only.')
        try:
            settings = settings_from_args(args)
        except (learn.RunError, ValueError, OSError) as exc:
            parser.error(str(exc))
        run = create_run(args, settings)
    try:
        learn.run_pipeline(run, models, stop_before='validate' if args.plan else None,
                           allow_code_change=args.allow_code_change)
    except (learn.RunError, ModelError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'Run {run.root.name} stopped: {exc}\nResume with: python3 scripts/llm_v2_ingest.py --resume '
              f'{learn._rel(run.root)}', file=sys.stderr)
        if models is None:
            sys.exit(1)
        raise
    candidates = learn._read_json(run.path('candidates.json'))['candidates']
    print(json.dumps({
        'run': learn._rel(run.root), 'status': run.data['status'], 'activeMemory': run.data['activeMemory'],
        'activation': (run.data.get('activation') or {}).get('outcome'),
        'registeredStrategies': (run.data.get('activation') or {}).get('registeredStrategies') or [],
        'budgets': run.data['budgets'],
        'heldOutByType': run.data['stages']['select']['summary']['heldOutByType'],
        'candidates': [{'id': c['id'], 'case': (c.get('origin') or {}).get('case'), 'kind': c['kind'],
                        'strategy': c.get('strategy'), 'decisionType': c.get('decisionType'), 'status': c['status'],
                        'reason': c['reason']} for c in candidates],
        'nextGames': f'python3 scripts/llm_v2_learn.py --play --rounds 3 --parent-memory {learn._rel(run.root)}'},
        indent=2))
    return run


if __name__ == '__main__':
    main()
