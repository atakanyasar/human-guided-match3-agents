"""Read-only browser data for every saved human decision state (``/human-data.html``).

Lists all human decisions in ``data/episodes`` (schema-v2 records) and the
actionless strategic observations in ``data/strategy_observations``, tags each
against the human-opportunity dataset manifest (case, duplicate, unmeasured,
excluded level, no reason, not in dataset) and attaches the saved model answers
of the all-human opportunity iteration rounds. The saved compact observation is
returned as stored: no engine replay, no model call, nothing is written.

Identifiers are validated and looked up in the listing, never joined into paths:
``e-<32 hex episode id>-<step>`` for a decision and ``o-<file stem>`` for a
strategic observation.
"""
import json
from pathlib import Path
import re

from agents.match3.llm_v2.prompt import read_payload

ROOT = Path(__file__).resolve().parents[1]
EPISODES = ROOT / 'data' / 'episodes'
OBSERVATIONS = ROOT / 'data' / 'strategy_observations'
MANIFEST = ROOT / 'output' / 'human-opportunity-all-cases-20261221.json'
ITERATION = ROOT / 'output' / 'llm-v2-learning' / 'all-human-opportunity-iteration-20261221'
HUMAN_ACTORS = ('human', 'human-quick')
EXCLUDED_LEVELS = ('candy-46-royal',)  # the dataset's default exclusion (scripts/llm_v2_states.py)
EPISODE_ID = re.compile(r'^[0-9a-f]{32}$')
DECISION_ID = re.compile(r'^e-([0-9a-f]{32})-(\d{1,4})$')
OBSERVATION_ID = re.compile(r'^o-([A-Za-z0-9][A-Za-z0-9._-]{0,120})$')
CASE_ID = re.compile(r'^h\d{3,4}$')
ROUND_DIR = re.compile(r'^round-(\d{2})$')
MAX_TEXT = 20000


def _read(path):
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return None


def _text(value):
    return value[:MAX_TEXT] if isinstance(value, str) else None


def _action(value):
    """A well-formed swap/activate action with integer coordinates, else None."""
    def point(p):
        return isinstance(p, list) and len(p) == 2 and all(type(v) is int for v in p)
    if not isinstance(value, dict):
        return None
    if value.get('type') == 'swap' and point(value.get('from')) and point(value.get('to')):
        return {'type': 'swap', 'from': value['from'], 'to': value['to']}
    if value.get('type') == 'activate' and point(value.get('at')):
        return {'type': 'activate', 'at': value['at']}
    return None


def manifest():
    """``{(episode, step): tags}`` from the dataset manifest (empty when it is missing)."""
    data = _read(MANIFEST) or {}
    out = {}
    for kind in ('cases', 'duplicates', 'invalid'):
        for item in data.get(kind) or []:
            if not isinstance(item, dict) or not isinstance(item.get('episode'), str):
                continue
            entry = out.setdefault((item['episode'], item.get('step')), {})
            if kind == 'cases' and isinstance(item.get('id'), str) and CASE_ID.match(item['id']):
                entry['caseId'] = item['id']
            entry.setdefault('dataset', kind)
            if kind != 'cases':
                entry['dataset'] = kind
            if kind == 'invalid':
                entry['error'] = _text(item.get('error'))
            for key in ('strong', 'strongEvidence', 'reasonType'):
                if key in item:
                    entry[key] = item[key]
    return out


def _extra_rounds():
    root = ITERATION.parent
    high = root / 'all-human-opportunity-high-20261221'
    yield from ((10 + int(p.name[-2:]), f'High round {int(p.name[-2:])}', p, False)
                for p in sorted(high.glob('round-*')) if ROUND_DIR.fullmatch(p.name))
    for number in (22, 23):
        path = root / f'advisor-v{number + 200}-high-20261221' / 'cases'
        if path.is_dir():
            yield number, f'V2.{number} Opus High', path, True


def rounds():
    """Saved iteration rounds: ``[{round, memory, ...summary}]`` and the best round number."""
    final = _read(ITERATION / 'final.json') or _read(ITERATION / 'progress.json') or {}
    history = {h.get('round'): h for h in final.get('history') or [] if isinstance(h, dict)}
    found = []
    if ITERATION.is_dir():
        for path in sorted(ITERATION.iterdir()):
            match = ROUND_DIR.match(path.name)
            if match and path.is_dir():
                number = int(match.group(1))
                summary = history.get(number) or {}
                found.append({'round': number, **{k: summary[k] for k in (
                    'memory', 'strongSelected', 'strongTotal', 'considered', 'selected', 'total', 'answered')
                    if k in summary}})
    for number, label, path, advisor in _extra_rounds():
        answers = [d for p in path.glob('h*.json') if isinstance((d := _read(p)), dict)
                   and d.get('status') == 'answered']
        found.append(dict(round=number, label=label, answered=len(answers), total=77,
                          selected=sum(d.get('selected') is True for d in answers),
                          considered=sum(d.get('considered') is True for d in answers),
                          strongTotal=19, strongSelected=sum(d.get('strong') is True and d.get('selected') is True for d in answers)))
    best = (final.get('best') or {}).get('round')
    return found, best if any(r['round'] == best for r in found) else (found[0]['round'] if found else None)


def _round_result(number, case_id, *, full=False):
    """The saved answer of one round for one case, or None. ``full`` adds candidates with their actions."""
    if not CASE_ID.match(case_id or '') or type(number) is not int or not 0 <= number <= 99:
        return None
    extra = next(((path, advisor) for n, _, path, advisor in _extra_rounds() if n == number), None)
    data = _read((extra[0] if extra else ITERATION / f'round-{number:02d}') / f'{case_id}.json')
    if isinstance(data, dict) and extra and extra[1]:
        player = data.get('player') or {}
        choice = player.get('choice') or {}
        candidates = list(player.get('consideredActions') or [])
        for role, advisor in (data.get('advisors') or {}).items():
            for candidate in advisor.get('candidates') or []:
                candidates.append({'actionId': candidate.get('actionId'),
                                   'reason': f"{role}: {candidate.get('reasoning', '')} {candidate.get('uncertainty', '')}",
                                   'action': candidate.get('action')})
        data = dict(data, prompt=data.get('playerInitialPrompt'), choice=choice,
                    chosenAction=choice.get('action'), candidates=candidates)
    if not isinstance(data, dict):
        return None
    out = {'round': number, 'status': _text(data.get('status')), 'error': _text(data.get('error')),
           'considered': data.get('considered') is True, 'selected': data.get('selected') is True}
    if not full:
        return out
    actions = {}
    try:
        payload = read_payload(data.get('prompt') or '') or {}
        for row in payload.get('ACTIONS') or []:
            if isinstance(row, dict) and type(row.get('actionId')) is int:
                actions[row['actionId']] = _action(row.get('action'))
    except (TypeError, ValueError):
        payload = {}
    choice = data.get('choice') if isinstance(data.get('choice'), dict) else {}
    chosen_id = choice.get('actionId') if type(choice.get('actionId')) is int else None
    candidates = []
    for item in data.get('candidates') or []:
        if isinstance(item, dict) and type(item.get('actionId')) is int:
            candidates.append({'actionId': item['actionId'], 'reason': _text(item.get('reason')),
                               'action': _action(item.get('action')) or actions.get(item['actionId']),
                               'chosen': item['actionId'] == chosen_id,
                               'human': item['actionId'] == data.get('humanId')})
    checks = [{k: (_text(c.get(k)) if isinstance(c.get(k), str) else c.get(k) if type(c.get(k)) is int else None)
               for k in ('id', 'fit', 'actionId', 'alternativeId', 'evidence')}
              for c in choice.get('strategyChecks') or [] if isinstance(c, dict)]
    out.update(chosenActionId=chosen_id, chosenAction=_action(data.get('chosenAction')),
               humanActionId=data.get('humanId') if type(data.get('humanId')) is int else None,
               rationale=_text(choice.get('rationale')), candidates=candidates, strategyChecks=checks,
               strategies=[s for s in choice.get('strategies') or [] if isinstance(s, str)],
               legalActionCount=len(actions))
    return out


def _tags(level, reason, info):
    tags = []
    if info.get('dataset') == 'cases':
        tags.append('case')
    elif info.get('dataset') == 'duplicates':
        tags.append('duplicate')
    elif info.get('dataset') == 'invalid':
        tags.append('unmeasured')
    if level in EXCLUDED_LEVELS:
        tags.append('excluded')
    if not reason:
        tags.append('no-reason')
    if not info:
        tags.append('not-in-dataset')
    return tags


def _episode_paths():
    if not EPISODES.is_dir():
        return []
    return sorted(p for p in EPISODES.iterdir() if p.suffix == '.json' and EPISODE_ID.match(p.stem))


def _observation_paths():
    if not OBSERVATIONS.is_dir():
        return []
    return sorted(p for p in OBSERVATIONS.iterdir() if p.suffix == '.json' and OBSERVATION_ID.match('o-' + p.stem))


def _decision_texts(decision):
    original = decision.get('humanOriginal')
    if not isinstance(original, str) or not original.strip():
        original = (decision.get('rationaleInput') or {}).get('freeText') if isinstance(
            decision.get('rationaleInput'), dict) else None
    expanded = decision.get('rationale') if isinstance(decision.get('rationale'), str) else ''
    if not isinstance(original, str) or not original.strip():
        original = expanded
    return original.strip(), expanded.strip()


def _states(episode):
    return {s.get('id'): s for s in episode.get('states') or [] if isinstance(s, dict)}


def records():
    """Every human decision and strategic observation as list rows (no board, no long text)."""
    tags_by_state = manifest()
    round_list, _ = rounds()
    rows = []
    for path in _episode_paths():
        episode = _read(path)
        if not isinstance(episode, dict):
            continue  # unreadable file: nothing to show
        env = episode.get('environment') or {}
        level = env.get('levelId') if isinstance(env.get('levelId'), str) else None
        states = _states(episode)
        for step, decision in enumerate(episode.get('decisions') or []):
            if not isinstance(decision, dict) or decision.get('actor', 'human') not in HUMAN_ACTORS:
                continue
            original, expanded = _decision_texts(decision)
            info = tags_by_state.get((path.stem, step), {})
            state = states.get(decision.get('beforeStateId')) or {}
            obs = state.get('observation') if isinstance(state.get('observation'), dict) else {}
            row = {'id': f'e-{path.stem}-{step}', 'kind': 'decision', 'episode': path.stem, 'step': step,
                   'level': level, 'seed': episode.get('seed') if isinstance(episode.get('seed'), str) else None,
                   'schemaVersion': episode.get('schemaVersion'), 'movesLeft': obs.get('moves'),
                   'hasBoard': isinstance(obs.get('grid'), list), 'action': _action(decision.get('action')),
                   'preview': original[:160], 'caseId': info.get('caseId'), 'strong': info.get('strong') is True,
                   'reasonType': info.get('reasonType'), 'tags': _tags(level, original, info)}
            if episode.get('schemaVersion') != 2:
                row['tags'].append('old-schema')
            if row['caseId']:
                row['rounds'] = {str(r['round']): _round_result(r['round'], row['caseId']) for r in round_list}
            rows.append(row)
    for path in _observation_paths():
        data = _read(path)
        if not isinstance(data, dict):
            continue
        text = _text(data.get('humanOriginal')) or _text(data.get('rationale')) or _text(data.get('strategy')) or ''
        obs = data.get('observation') if isinstance(data.get('observation'), dict) else {}
        rows.append({'id': f'o-{path.stem}', 'kind': 'observation', 'episode': data.get('parentEpisode'),
                     'step': data.get('sourceStep'), 'level': data.get('level'), 'seed': data.get('seed'),
                     'movesLeft': obs.get('moves'), 'hasBoard': isinstance(obs.get('grid'), list),
                     'action': _action(data.get('preferredAction')), 'preview': text.strip()[:160],
                     'caseId': None, 'strong': False, 'reasonType': None,
                     'tags': ['strategic-observation'] + ([] if data.get('preferredAction') else ['actionless'])
                     + ([] if text.strip() else ['no-reason'])})
    return rows


def listing():
    round_list, best = rounds()
    rows = records()
    levels = sorted({r['level'] for r in rows if r.get('level')})
    return {'records': rows, 'levels': levels, 'rounds': round_list, 'bestRound': best,
            'manifest': MANIFEST.relative_to(ROOT).as_posix() if MANIFEST.is_file() else None,
            'iteration': ITERATION.relative_to(ROOT).as_posix() if ITERATION.is_dir() else None}


def _observation_view(obs):
    """The saved compact observation, passed through as stored (only the fields the page draws)."""
    if not isinstance(obs, dict):
        return None
    keys = ('grid', 'absent', 'goals', 'moves', 'collected', 'cabinets', 'overlayType', 'curtain', 'status')
    return {k: obs[k] for k in keys if k in obs}


def detail(identity, round_number=None):
    """One record with its board, texts and the saved model answer of a round; None when unknown."""
    if not isinstance(identity, str):
        return None
    match = DECISION_ID.match(identity)
    if match:
        episode_id, step = match.group(1), int(match.group(2))
        path = EPISODES / f'{episode_id}.json'
        if path not in _episode_paths():
            return None
        episode = _read(path)
        if not isinstance(episode, dict):
            return None
        decisions = episode.get('decisions') or []
        if step >= len(decisions) or not isinstance(decisions[step], dict) \
                or decisions[step].get('actor', 'human') not in HUMAN_ACTORS:
            return None
        decision = decisions[step]
        original, expanded = _decision_texts(decision)
        env = episode.get('environment') or {}
        level = env.get('levelId') if isinstance(env.get('levelId'), str) else None
        state = _states(episode).get(decision.get('beforeStateId')) or {}
        info = manifest().get((episode_id, step), {})
        out = {'id': identity, 'kind': 'decision', 'episode': episode_id, 'step': step, 'level': level,
               'levelName': _text(env.get('levelName')), 'seed': episode.get('seed'),
               'rules': _text(env.get('rules')), 'stateId': state.get('id'),
               'observation': _observation_view(state.get('observation')), 'action': _action(decision.get('action')),
               'legalActionCount': len(state.get('legalActions') or []),
               'humanOriginal': original, 'rationale': expanded,
               'selectedReasons': [_text(r) for r in (decision.get('rationaleInput') or {}).get('selectedReasons') or []
                                   if isinstance(r, str)] if isinstance(decision.get('rationaleInput'), dict) else [],
               'context': {k: _text(v) if isinstance(v, str) else v for k, v in (decision.get('context') or {}).items()
                           if k in ('initiatedBy', 'sourceStep', 'sourceGameLog')},
               'caseId': info.get('caseId'), 'strong': info.get('strong') is True,
               'strongEvidence': _text(info.get('strongEvidence')), 'reasonType': info.get('reasonType'),
               'datasetError': info.get('error'), 'tags': _tags(level, original, info)}
        if info.get('caseId'):
            round_list, best = rounds()
            number = round_number if any(r['round'] == round_number for r in round_list) else best
            out['round'] = number
            out['model'] = _round_result(number, info['caseId'], full=True) if number is not None else None
            if out['model'] is None:
                out['modelMissing'] = 'No saved answer for this case in that round.'
        return out
    match = OBSERVATION_ID.match(identity)
    if match:
        path = OBSERVATIONS / f'{match.group(1)}.json'
        if path not in _observation_paths():
            return None
        data = _read(path)
        if not isinstance(data, dict):
            return None
        obs = data.get('observation')
        source = None
        if not isinstance(obs, dict) and isinstance(data.get('parentObservation'), str):
            parent = OBSERVATIONS / data['parentObservation']
            if parent in _observation_paths():  # only a listed file, never a free path
                obs, source = (_read(parent) or {}).get('observation'), f'o-{parent.stem}'
        if not isinstance(obs, dict) and isinstance(data.get('parentEpisode'), str) \
                and EPISODE_ID.match(data['parentEpisode']) and type(data.get('sourceStep')) is int:
            episode_path = EPISODES / f'{data["parentEpisode"]}.json'
            if episode_path in _episode_paths():
                state = _states(_read(episode_path) or {}).get(f's{data["sourceStep"]}')
                if isinstance(state, dict):
                    obs, source = state.get('observation'), f'e-{data["parentEpisode"]}-{data["sourceStep"]}'
        return {'id': identity, 'kind': 'observation', 'episode': data.get('parentEpisode'),
                'step': data.get('sourceStep'), 'level': data.get('level'), 'seed': data.get('seed'),
                'source': _text(data.get('source')), 'createdAt': _text(data.get('createdAt')),
                'gameLog': _text(data.get('gameLog')), 'observation': _observation_view(obs),
                'observationFrom': source, 'action': _action(data.get('preferredAction')),
                'legalActionCount': len(data.get('legalActions') or []),
                'humanOriginal': (_text(data.get('humanOriginal')) or '').strip(),
                'rationale': (_text(data.get('rationale')) or '').strip(),
                'strategy': (_text(data.get('strategy')) or '').strip(),
                'tags': ['strategic-observation'] + ([] if data.get('preferredAction') else ['actionless'])}
    return None
