"""Compact prompt construction, bounded retrieval and strict parsing for v2.

Initial context is deliberately COMPACT: goals/moves, compact strategy summaries
(each with its case-ref ids, tags and one-line case summaries), a one-line
shortlist and an index of EVERY legal action (id, coordinates, tag, distinct
rocket reach). Full case bodies and full per-action evidence are NOT sent up
front; the model may ask for them:

    {"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}}

The caller answers with a ``RETRIEVED`` block and the remaining round budget.
Retrieval is bounded (rounds and items per round) and read-only; only offered
case ids and legal action ids are served. On the last round the model must
decide. A decision is one compact JSON object choosing ANY legal action id.

The model never uses tools, files, external sources or simulation itself: the
Python tools did the analysis and the caller serves retrieval from it.
"""
import json

from .claims import GOAL_TASK, MEASUREMENT_TASK
from .verifiers import VERIFICATION_TASK

TASK = (
    "Choose the Match-3 move that best helps finish all GOALS within the moves left. Read-only tools have already "
    "measured the board; do not use any tools, files, simulation or other agents. Coordinates are zero-based "
    "[row, column]; tile colours are integers.\n"
    "ACTIONS lists every legal action and you may choose any of them. SHORTLIST has more measurements for some: "
    "contacts damage an obstacle, finishes remove one. `rocket` counts the distinct targets a rocket would reach "
    "when fired on a later turn (`now`: this move creates it, `prep`: one more move is needed).\n"
    "STRATEGIES are named conditional rules from earlier play: when the trigger holds, prefer one kind of move over "
    "an alternative, for a stated benefit and inside a boundary. They are advice to test, not orders. " + VERIFICATION_TASK + "\n"
    "1. For each strategy, check its trigger and boundary against the measurements.\n"
    "2. Find the best action for every strategy that applies, and the best action that follows none.\n"
    "3. Compare them: goal progress now, what each prepares or gives up, what depends on unknown refill, moves left.\n"
    "4. Choose. Cite only the strategy ids that decided the choice; cite none if none did.\n"
    "Only if a missing fact could change the choice, reply instead with "
    '{"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}} '
    "to get full evidence (RETRIEVAL shows the budget; at 0 you must decide).\n"
    + GOAL_TASK + "\n" + MEASUREMENT_TASK + "\n"
    "To decide, return a single JSON object and nothing else:\n"
    '{"actionId": <integer from ACTIONS>, "strategies": ["<strategy id>", ...], '
    '"rationale": "<one or two sentences: why this move over the best alternative, with coordinates>", '
    '"goalClaims": [<see GOAL CLAIMS>], '
    '"expectation": {"observable": "<what to watch for>", "conditions": "<when it holds>"}}'
)


def payload(evidence, strategies, rules_digest, *, rounds_left, items_per_round, retrieved=None):
    """The structured prompt payload (the LAST JSON object in the prompt text)."""
    from .tools import shortlist_view, all_actions_view
    board = evidence['board']
    body = {
        'RULES': rules_digest,
        'GOALS': board['goals'],
        'BOARD': {k: board[k] for k in ('width', 'height', 'movesLeft', 'activeGoals',
                                        'paletteIndices', 'coveredCells', 'obstacleCells',
                                        'legalActionCount')},
        'BEST_FINISH_NOW': evidence.get('bestFinishNow'),
        'STRATEGIES': strategies,
        'SHORTLIST': shortlist_view(evidence),
        'ACTIONS': all_actions_view(evidence),
        'RETRIEVAL': {'remainingRounds': rounds_left, 'maxItemsPerRound': items_per_round},
    }
    if retrieved:
        body['RETRIEVED'] = retrieved
    return body


def render(body):
    return TASK + '\n\n' + json.dumps(body, separators=(',', ':'), default=str)


def build(evidence, strategies, rules_digest, *, rounds_left=0, items_per_round=0, retrieved=None):
    """Assemble the bounded prompt text."""
    return render(payload(evidence, strategies, rules_digest, rounds_left=rounds_left,
                          items_per_round=items_per_round, retrieved=retrieved))


def _extract_json(raw):
    """Tolerantly pull the last balanced JSON object out of model output."""
    text = raw.strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.lower().startswith('json'):
            text = text[4:]
    best = None
    depth = 0
    start = None
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}' and depth:
            depth -= 1
            if depth == 0 and start is not None:
                best = text[start:i + 1]
    if best is None:
        raise ValueError('No JSON object found in model output.')
    return json.loads(best)


def _clean_expectation(value, *, max_len=240):
    if not isinstance(value, dict):
        return None
    observable = value.get('observable')
    if not isinstance(observable, str) or not observable.strip():
        return None
    conditions = value.get('conditions')
    conditions = conditions.strip() if isinstance(conditions, str) and conditions.strip() else None
    out = {'observable': observable.strip()[:max_len]}
    if conditions:
        out['conditions'] = conditions[:max_len]
    return out


def clean_measurement(value, *, strategy_ids=None, max_len=300):
    """A bounded ``missingMeasurement`` request, or None when absent or not usable.

    Data for offline training only: it never invalidates or changes the decision.
    ``strategy_ids`` limits the linked strategy to known ids (None: any identifier).
    """
    if not isinstance(value, dict):
        return None
    need, why = value.get('need'), value.get('why')
    if not isinstance(need, str) or len(need.strip()) < 8 or not isinstance(why, str) or not why.strip():
        return None
    strategy = value.get('strategy')
    known = isinstance(strategy, str) and strategy.strip() and (strategy_ids is None or strategy in strategy_ids)
    return {'need': need.strip()[:max_len], 'why': why.strip()[:max_len],
            'actionId': value['actionId'] if type(value.get('actionId')) is int else None,
            'strategy': strategy.strip()[:80] if known else None}


def parse_request(choice):
    """Return a normalised retrieval request, or None when ``choice`` is not one."""
    request = choice.get('request') if isinstance(choice, dict) else None
    if not isinstance(request, dict) or 'actionId' in choice:
        return None
    actions = request.get('actions') or []
    cases = request.get('cases') or []
    if not isinstance(actions, list) or not isinstance(cases, list):
        raise ValueError('Retrieval request must list "actions" and/or "cases".')
    return {'actions': [a for a in actions if type(a) is int],
            'cases': [c for c in cases if isinstance(c, str) and c.strip()]}


def parse(raw, legal_action_ids, strategy_ids, *, max_rationale=600):
    """Validate the model's final choice. Raises ValueError on malformed output.

    The chosen ``actionId`` must be one of the LEGAL action ids. The rationale
    must be a non-empty bounded string. Strategies are normalised to known ids
    (unknown ones dropped but kept as ``proposedStrategies``). An optional
    observable expectation with conditions is accepted and bounded.
    """
    try:
        choice = _extract_json(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f'Unparseable model output: {exc}')
    return validate_choice(choice, legal_action_ids, strategy_ids, max_rationale=max_rationale)


def validate_choice(choice, legal_action_ids, strategy_ids, *, max_rationale=600):
    if not isinstance(choice, dict):
        raise ValueError('Model output is not a JSON object.')
    index = choice.get('actionId')
    if index is None:
        index = choice.get('actionIndex')  # tolerate an older key name
    if type(index) is not int or index not in legal_action_ids:
        raise ValueError('actionId must be one of the legal action ids.')
    rationale = choice.get('rationale')
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError('Missing decision rationale.')
    if len(rationale) > max_rationale:
        rationale = rationale[:max_rationale].rstrip() + '…'
    proposed = choice.get('strategies')
    if isinstance(proposed, str):
        proposed = [proposed]
    if not isinstance(proposed, list):
        proposed = []
    proposed = [s.strip() for s in proposed if isinstance(s, str) and s.strip()]
    known = [s for s in proposed if s in strategy_ids]
    expectation = _clean_expectation(choice.get('expectation'))
    measurement = clean_measurement(choice.get('missingMeasurement'), strategy_ids=strategy_ids)
    if measurement and measurement['actionId'] not in legal_action_ids:
        measurement['actionId'] = index
    return {'actionId': index, 'strategies': known, 'proposedStrategies': proposed,
            'rationale': rationale.strip(), 'expectation': expectation, 'missingMeasurement': measurement,
            'goalClaims': choice.get('goalClaims')}  # checked against the engine in claims.verify


def read_payload(prompt_text):
    """Recover the structured payload from a prompt (used by offline fakes)."""
    return _extract_json(prompt_text)
