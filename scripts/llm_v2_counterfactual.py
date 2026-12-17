#!/usr/bin/env python3
"""Counterfactual move exploration for learning runs (opt-in, training only).

On a few selected training boards the decision model is asked again what it would play
if its own move did not exist, and then if that second choice did not exist either::

  logged move  ->  alternative 1 (logged move blocked)  ->  alternative 2 (both blocked)

This is a short chain on ONE board, not a search tree: no alternative is played, nothing
is simulated beyond the move itself, and no refill of the real game is read.

* Every choice is a fresh blind decision (``llm_v2_paired.run_arm`` with the strategy
  memory) on the same restored board. Action ids keep their numbers; blocked actions leave
  the options and are refused in the answer. No prompt holds an earlier rationale, an
  earlier answer or an outcome. The blocked actions are named without a reason.
* The reviewer then gets the compared moves with their reasons and what the engine measures
  for each of them (``engine_facts``). It may draw hypotheses about different mechanisms and
  opportunity costs; an alternative is never presented as an improvement.

Files: ``counterfactual/step-NNN/alternative-<n>.json`` (one full decision record each) and
``lineage.json`` (the chain). Finished choices are reused on resume. This module makes no
model call of its own and imports no review script.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import claims, policy, tactics  # noqa: E402
from agents.match3.llm_v2 import prompt as prompt_module  # noqa: E402
import llm_v2_paired as paired  # noqa: E402

DIRECTORY = 'counterfactual'
LINEAGE = 'lineage.json'
KEY = 'counterfactual'          # packet section, optional answer key and record field
MAX_ALTERNATIVES = 2
DEFAULT_BOARDS, MAX_BOARDS = 2, 6
RELATIONS = ('distinct', 'same', 'unclear')
TEXT_CHARS = 300

# Added to the review task only when the packet has the section; never part of a decision prompt.
REVIEW_TASK = (
    'COUNTERFACTUAL CHOICES. `counterfactual` shows what the same decision model chose on this exact board when its '
    'logged move was unavailable (alternative 1), and then when that choice was unavailable too (alternative 2). Each '
    'choice was made without seeing the earlier reasons or any outcome. `engineFacts` holds the measured short-term '
    'effect of every compared move: known tiles only, with unknown refills and random targets stated as such. No '
    'alternative was played, so nothing shows that one is better; being chosen second does not make a move worse '
    'either. Use the comparison to find strategies: what DIFFERENT mechanism does each move rely on, and what does '
    'choosing it give up? If two moves rely on the same mechanism, say so. A strategy drawn from it is a hypothesis '
    'with a trigger and a boundary. Its grounding may then name one of these actionIds; instead of "it was better", '
    'the grounding evidence states the measured difference and what stays unproven. Proposing no change is a valid '
    'result. Also add to the same JSON object "counterfactual": {"comparisons": [{"actionId": <int of an '
    'alternative>, "relation": "distinct|same|unclear", "mechanism": "<what the move relies on>", '
    '"opportunityCost": "<what it gives up or keeps compared with the logged move>"}]}, one entry per alternative.'
)


def choose_boards(training, limit):
    """Training steps to explore: the most informative board of each decision type first, then the rest.

    ``training`` holds the selected training entries, so a held-out board is never explored.
    """
    ranked = sorted(training, key=lambda e: (-(e.get('score') or 0) - (e.get('informativeness') or 0), e['step']))
    first, seen = [], set()
    for entry in ranked:
        if entry.get('decisionType') not in seen:
            seen.add(entry.get('decisionType'))
            first.append(entry)
    order = first + [e for e in ranked if all(e is not f for f in first)]
    return {'steps': [e['step'] for e in order[:limit]], 'maxBoards': limit,
            'order': [e['step'] for e in order],
            'method': 'Selected training boards only: the strongest recorded signal and informativeness per decision '
                      'type first, then the strongest remaining boards.'}


def engine_facts(ctx, index):
    """What the engine measures for one legal action: the move and its known fall, never a sampled refill."""
    row = ctx['evidence']['rows'][index]
    sensor = ctx['evidence']['_sensor']
    change = sensor.tactical_evidence(row['action'])
    after = sensor.post_fall_facts(row['action'])
    return {
        'actionId': index,
        'measured': next(a for a in ctx['base']['ACTIONS'] if a['actionId'] == index),
        'goalCertainty': {part: sensor.goal_effect(row['action'])[part]['certainty']
                          for part in ('firstWave', 'knownCascade')},
        'tactics': tactics.compact(change) if change['supported'] else {'notMeasured': change['reason']},
        'afterKnownFall': {k: after[k] for k in ('movesAfter', 'goals', 'specials', 'uncertainty')}
        if after['supported'] else {'notMeasured': after['reason']},
    }


def _hidden_reason(choice, label):
    """The reason the model itself wrote (also when engine evidence replaced it), as a text to keep out of prompts."""
    given = choice.get('discardedExplanation') or choice
    return [(label, given['rationale'])] if given.get('rationale') else []


def explore(directory, ctx, model, strategy_store, case_store, *, logged, arms=None, alternatives, case_label=None,
            event=None):
    """Run or resume the chain of one board; returns the lineage record, which is also saved.

    ``logged`` is the game-log step: its move is the first blocked action. ``arms`` are the
    persisted blind-arm records of the same board, whose reasons stay hidden as well.
    ``state`` is ``complete``, ``partial`` (the chain ended early, see ``stopped``) or
    ``stopped`` (a transport failure: resume repeats only that call).
    """
    event = event or (lambda kind, message: None)
    directory, env = Path(directory), ctx['target'].env
    rows = ctx['evidence']['rows']
    board = policy.board_fingerprint(env)
    first = next((i for i, row in enumerate(rows) if paired._key(row['action']) == paired._key(logged['action'])), None)
    if first is None:
        raise ValueError('The logged move is not legal on the restored board.')
    hidden = [text for record in (arms or {}).values()
              for text in _hidden_reason(record.get('choice') or {}, 'blindArmRationale')]
    blocked, found, state, stopped = [first], [], 'complete', None
    for number in range(1, alternatives + 1):
        if len(blocked) >= len(rows):
            state, stopped = 'partial', 'No other legal action is left.'
            break
        path = directory / f'alternative-{number}.json'
        label = f'{case_label} alternative {number}'
        record = paired.read_json(path)
        if paired.reusable(record):
            if (record.get('blockedActionIds'), record.get('boardFingerprint')) != (sorted(blocked), board):
                raise ValueError(f'{path} belongs to another board or chain; it is never overwritten.')
            event('counterfactual-skip', f'{label}: reusing the saved answer ({record["status"]}).')
        else:
            event('counterfactual', f'{label}: fresh decision without actionIds {sorted(blocked)}.')
            record = paired.run_arm(path, 'memory', paired.restricted_context(ctx, blocked, texts=hidden), model,
                                    strategy_store, case_store, case_label=label)
        if policy.board_fingerprint(env) != board:
            raise ValueError('A counterfactual decision changed the reviewed board.')
        found.append({'alternative': number, 'blockedActionIds': sorted(blocked),
                      **paired.arm_summary(record, logged['action'], path), 'record': path.name})
        if record['status'] != 'answered':
            state = 'stopped' if record['status'] in ('model-error', 'calling') else 'partial'
            stopped = f'alternative {number}: {record["status"]}' + (f' ({record["error"]})' if record.get('error') else '')
            break
        blocked.append(record['choice']['actionId'])
        hidden += _hidden_reason(record['choice'], 'alternativeRationale')
    answered = [a for a in found if a['status'] == 'answered']
    lineage = {
        'schemaVersion': 1, 'case': case_label, 'updatedUtc': paired.utc(), 'boardFingerprint': board,
        'state': state, 'stopped': stopped, 'requestedAlternatives': alternatives,
        'logged': {'actionId': first, 'action': rows[first]['action'], 'rationale': logged.get('rationale'),
                   'decisionSource': logged.get('decisionSource'), **claims.withheld(logged)},
        'alternatives': found,
        'engineFacts': [engine_facts(ctx, i) for i in [first, *(a['actionId'] for a in answered)]] if answered else [],
        'note': 'Training only. No alternative was played; the facts cover the move and its known fall.'}
    paired.write_json(directory / LINEAGE, lineage)
    event('counterfactual-done', f'{case_label}: {state}, {len(answered)} of {alternatives} alternatives answered'
          + (f'; {stopped}' if stopped else '') + '.')
    return lineage


def answered_alternatives(lineage):
    """The alternatives of a lineage (or of a record's ``counterfactual`` field) that have a choice."""
    return [a for a in (lineage or {}).get('alternatives') or [] if a.get('status') == 'answered']


def review_section(lineage):
    """The reviewer's packet section, or None when no alternative was answered."""
    answered = answered_alternatives(lineage)
    if not answered:
        return None
    keys = ('alternative', 'blockedActionIds', 'actionId', 'action', 'tag', 'rationale', 'expectation',
            'strategiesCited', 'strategyVerification', 'claimVerification', 'missingMeasurement')
    return {'logged': lineage['logged'],
            'alternatives': [{**{k: a[k] for k in keys}, **claims.withheld(a)} for a in answered],
            'engineFacts': lineage['engineFacts'],
            'limits': 'Short-term effects of one move. No alternative was played and no later move was searched.'}


def parse_review(raw_text, lineage):
    """The reviewer's optional comparisons. A missing or malformed part is recorded and never fails the review."""
    allowed = {a['actionId'] for a in answered_alternatives(lineage)}
    try:
        part = prompt_module._extract_json(raw_text).get(KEY)
        items = part['comparisons']
        out = {}
        for item in items:
            index, relation = item['actionId'], item['relation']
            if type(index) is not int or index not in allowed or relation not in RELATIONS:
                raise ValueError(f'invalid comparison of actionId {index!r}')
            out[index] = {'actionId': index, 'relation': relation,
                          **{k: paired._text(item.get(k), k, TEXT_CHARS) for k in ('mechanism', 'opportunityCost')}}
        return {'comparisons': list(out.values())}
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return {'comparisons': [], 'problem': f'No usable comparison in the review: {type(exc).__name__}: {exc}'[:300]}


def candidate_link(saved):
    """Lineage reference for a candidate made from a review of an explored board; ``{}`` otherwise."""
    part = saved.get(KEY)
    if not part:
        return {}
    return {KEY: {'lineage': part['lineage'], 'state': part['state'], 'loggedActionId': part['logged']['actionId'],
                  'alternativeActionIds': [a['actionId'] for a in answered_alternatives(part)],
                  'comparisons': (part.get('review') or {}).get('comparisons') or []}}
