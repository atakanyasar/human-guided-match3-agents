"""Read-only access to V2 learning runs (``output/llm-v2-learning``) for the site.

Serves run lists and per-run detail (progress, per-case reasons, both paired
blind-arm choices and reasons, candidate edits with before/after strategy
diffs, Tool Author records, validation and
activation records, model calls, errors and events). It never writes and only reads files inside a
validated run directory.
"""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'output' / 'llm-v2-learning'
_RUN_ID = re.compile(r'^[0-9]{8}T[0-9]{6,12}Z(-[a-z0-9-]{1,40})?$')
_EVENT_LIMIT = 400


def _read(path, default=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        return default
    return json.loads(path.read_text(encoding='utf8'))


def _run_dir(run_id, root=None):
    if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
        raise ValueError('Invalid learning run id.')
    path = (root or RUNS) / run_id
    if path.is_symlink() or not (path / 'run.json').is_file():
        raise ValueError('Unknown learning run.')
    return path


def runs(root=None):
    out = []
    base = root or RUNS
    if not base.is_dir():
        return out
    for path in sorted(base.iterdir(), reverse=True):
        if not _RUN_ID.match(path.name) or path.is_symlink():
            continue
        data = _read(path / 'run.json')
        if not data:
            continue
        out.append({'runId': path.name, 'status': data.get('status'), 'createdUtc': data.get('createdUtc'),
                    'updatedUtc': data.get('updatedUtc'), 'currentStage': data.get('currentStage'),
                    'activeMemory': data.get('activeMemory'),
                    'activation': (data.get('activation') or {}).get('outcome'),
                    'gameLog': (data.get('settings') or {}).get('gameLog'),
                    'fake': (data.get('settings') or {}).get('fake'),
                    'series': (data.get('settings') or {}).get('series')})
    return out


def series(series_id, root=None):
    """A multi-round series record (``series/<id>.json``), or None."""
    if not isinstance(series_id, str) or not _RUN_ID.match(series_id):
        return None
    path = (root or RUNS) / 'series' / f'{series_id}.json'
    return _read(path) if not path.is_symlink() else None


_ARM_KEYS = ('status', 'actionId', 'action', 'tag', 'rationale', 'expectation', 'strategiesCited',
             'strategiesOffered', 'caseRefsOffered', 'caseRefsFetched', 'actionDetailsFetched', 'matchesRecorded',
             'modelCalls', 'model', 'effort', 'error', 'blindingProblems', 'record', 'goalSummary',
             'missingMeasurement', 'strategyVerification', 'explanationSource', 'discardedExplanation')


def _paired_summary(record, report):
    """Both blind arm answers of a paired review (None for earlier logged-decision reviews)."""
    info = record.get('paired')
    if not isinstance(info, dict):
        return None
    arms = {}
    for arm, summary in (info.get('arms') or {}).items():
        summary = summary or {}
        isolation = summary.get('isolation') or {}
        arms[arm] = {**{k: summary.get(k) for k in _ARM_KEYS},
                     'excludedCaseIds': isolation.get('excludedCaseIds'),
                     'excludedStrategies': isolation.get('excludedStrategies')}
    return {'state': info.get('state'), 'problem': info.get('problem'), 'arms': arms,
            'review': info.get('review'), 'comparison': (report.get('paired') or {}).get('comparison')}


def _review_summary(record):
    report = record.get('report') or {}
    stage2 = report.get('stage2Review') or {}
    final = report.get('final') or {}
    return {'step': record.get('step'), 'status': record.get('status'), 'signals': record.get('signals'),
            'reviewMode': record.get('reviewMode') or 'logged-blind', 'paired': _paired_summary(record, report),
            'recordedRationale': (report.get('reveal') or {}).get('recordedRationale'),
            'counterfactual': record.get('counterfactual'),
            'decisionType': record.get('decisionType'), 'selectionMode': record.get('selectionMode'),
            'humanNote': record.get('humanNote'), 'reviewModel': record.get('reviewModel'),
            'reviewSource': record.get('reviewSource'), 'error': record.get('error'),
            'startedUtc': record.get('startedUtc'), 'durationMs': record.get('durationMs'),
            'blindAction': (report.get('stage1Blind') or {}).get('action'),
            'blindRationale': (report.get('stage1Blind') or {}).get('rationale'),
            'recordedAction': (report.get('reveal') or {}).get('recordedAction'),
            'verdict': final.get('verdict'), 'proposal': final.get('proposal'),
            'strategyGenerator': final.get('strategyGenerator'),
            'applicability': final.get('applicability'), 'decisionImpact': final.get('decisionImpact'),
            'exceptions': final.get('exceptions'), 'reviewRawText': stage2.get('rawText'),
            'reviewDurationMs': stage2.get('durationMs'), 'reviewCostUsd': stage2.get('costUsd'),
            'candidates': report.get('candidates')}


_TEXT_LIMIT = 60000


def _text(directory, entry):
    """A run-local text artifact named by a record (bounded; no path escapes)."""
    name = (entry or {}).get('file') if isinstance(entry, dict) else None
    if not isinstance(name, str) or '/' in name or '\\' in name or name.startswith('.'):
        return None
    path = directory / name
    if not path.is_file() or path.is_symlink():
        return None
    return path.read_text(encoding='utf8')[:_TEXT_LIMIT]


def _tool_authoring(path):
    out = []
    for record_path in sorted((path / 'tool-authoring').glob('*/record.json')):
        if record_path.is_symlink() or record_path.parent.is_symlink():
            continue
        record = _read(record_path) or {}
        directory = record_path.parent
        out.append({**{k: record.get(k) for k in (
            'candidate', 'step', 'name', 'decisionType', 'outcome', 'reason', 'modelCalled', 'model',
            'respondingModel', 'timing', 'startedUtc', 'finishedUtc', 'specFingerprint', 'sourceFingerprint', 'gate',
            'fixtures', 'missingInputs', 'eligibility', 'contexts', 'parsed', 'handoff', 'spec', 'executed',
            'promoted', 'episodeFingerprint', 'episode', 'evidence', 'reviewerHints', 'answer',
            'runtimeDependency')},
            'kind': record.get('kind') or 'candidate',  # records before the episode author are per-candidate
            'promptText': _text(directory, record.get('prompt')),
            'rawResponseText': _text(directory, record.get('rawResponse')),
            'sourceText': _text(directory, record.get('source'))})
    return out


def read_run(run_id, root=None):
    path = _run_dir(run_id, root)
    events = []
    events_path = path / 'events.jsonl'
    if events_path.is_file() and not events_path.is_symlink():
        lines = events_path.read_text(encoding='utf8').splitlines()[-_EVENT_LIMIT:]
        events = [json.loads(line) for line in lines if line.strip()]
    reviews = [_review_summary(_read(p)) for p in sorted((path / 'reviews').glob('step-*.json'))
               if not p.is_symlink()]
    memory = []
    for version in sorted((path / 'memory').glob('v[0-9][0-9][0-9]')):
        meta = _read(version / 'meta.json', {}) or {}
        memory.append({'version': version.name, 'status': meta.get('status'), 'createdUtc': meta.get('createdUtc'),
                       'candidates': meta.get('candidates'), 'diff': meta.get('diff'),
                       'changeClass': meta.get('changeClass'),
                       'activation': meta.get('activation'),
                       'parent': meta.get('parent') if isinstance(meta.get('parent'), str)
                       else (meta.get('parent') or {}).get('memory')})
    proposals = [_read(p) for p in sorted((path / 'proposals').glob('*.json')) if not p.is_symlink()]
    selection = _read(path / 'selection.json')
    run = _read(path / 'run.json')
    series_info = ((run or {}).get('settings') or {}).get('series') or {}
    return {'runId': run_id, 'run': run, 'source': _read(path / 'source.json'),
            'selection': selection, 'reviews': reviews, 'candidates': _read(path / 'candidates.json'),
            'validation': _read(path / 'validation.json'), 'memory': memory,
            'detectorProposals': proposals, 'toolAuthoring': _tool_authoring(path), 'events': events,
            'toolActivation': (run or {}).get('toolActivation'),
            'missingSensors': (_read(path / 'missing-sensors.json') or {}).get('sensors') or [],
            'series': series(series_info.get('id'), root) if series_info else None}
