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

TASK = (
    "You are selecting one Match-3 move. All analysis is already done for you by "
    "read-only Python tools; do not use any tools, files, external sources, "
    "simulation or other agents. Coordinates are zero-based [row, column]; tile "
    "colours are integer indices.\n\n"
    "Central decision: PREPARE a well-positioned rocket for next turn versus "
    "CREATE an equally useful one immediately. Weigh (a) time to payoff — an "
    "creating a rocket takes one move and firing it takes another; preparing "
    "its creation takes an extra move; (b) distinct "
    "obstacles reached (both routes are counted in distinct obstacle identities; a "
    "multi-cell obstacle counts once); (c) whether the rocket can still be legally "
    "shifted before firing; (d) whether value needs a combination; and (e) the best "
    "immediate alternative (opportunity cost). Prefer creating now when its reach "
    "matches or beats the preparation; prepare only when the prepared reach clearly "
    "dominates and a payoff turn remains. Preparation depends on UNKNOWN refill, so "
    "treat it as evidence, not a guarantee.\n\n"
    "ACTIONS lists every legal action; `rocket.now` / `rocket.prep` are distinct "
    "target estimates on later activation, not finishes this turn. BEST_FINISH_NOW "
    "compares first-wave finishes across all legal actions. A rocket's "
    "considerFinishNow points to an alternative worth checking using a rough "
    "two-move comparison. Contacts and finishes are different; weigh remaining "
    "goals, positioning and combinations before deciding. You may choose ANY actionId, not only a "
    "shortlisted one. Cite the strategy ids you relied on.\n"
    "If you need more evidence, you may instead reply ONLY with "
    '{"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}} '
    "to receive full evidence for those actions and full bodies of offered cases "
    "(see RETRIEVAL for the remaining budget). When the budget is 0 you must decide.\n"
    "To decide, return a single JSON object and nothing else:\n"
    '{"actionId": <integer from ACTIONS>, "strategies": ["<strategy id>", ...], '
    '"rationale": "<one or two sentences citing coordinates>", '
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
        'BEST_IMMEDIATE_ROCKET_REACH': evidence.get('bestImmediateRocketReach', 0),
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
    return {'actionId': index, 'strategies': known, 'proposedStrategies': proposed,
            'rationale': rationale.strip(), 'expectation': expectation}


def read_payload(prompt_text):
    """Recover the structured payload from a prompt (used by offline fakes)."""
    return _extract_json(prompt_text)
