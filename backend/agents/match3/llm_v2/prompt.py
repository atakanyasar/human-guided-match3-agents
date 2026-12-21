"""Compact prompt construction, bounded retrieval and strict parsing for v2.

Initial context is deliberately COMPACT: goals/moves, the same compact facts for
EVERY legal action in scan order (id, coordinates, tag, goal credit, contacts,
creations, distinct rocket reach), what a bounded number of moves open, keep, break
and risk (``TACTICS``) and compact strategy summaries, human reasoning first (each
with its ``origin``, mechanics ``verification``, case-ref ids, tags and one-line case
summaries). TASK step 1 has the player test each strategy on the actual actions and
record the link in ``strategyChecks`` before the comparison of step 2; a check never
chooses (``STRATEGY_CHECKS``). The player owns the decision, so nothing
is ranked, shortlisted or named best. Full case bodies and full per-action
evidence are NOT sent up front; the model may ask for them:

    {"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}}

The caller answers with a ``RETRIEVED`` block and the remaining round budget.
Retrieval is bounded (rounds and items per round) and read-only; only offered
case ids and legal action ids are served. On the last round the model must
decide. A decision is one compact JSON object choosing ANY legal action id.

The model never uses tools, files, external sources or simulation itself: the
Python tools did the analysis and the caller serves retrieval from it.
"""
import json

from . import overlays
from .claims import GOAL_TASK, MEASUREMENT_TASK
from .verifiers import VERIFICATION_TASK

# Shared, neutral prompt text (gameplay prompt and both blind arms): the player owns the decision.
OWNER_TASK = (
    "The decision is yours: the tools measure and recommend nothing. ACTIONS lists every legal action in board scan "
    "order. Its place, tag or text length does not make a move better."
)
TACTICS_TASK = (
    "TACTICS, if present, states what some moves create, keep, use, open and break, and the chances of a random "
    "target; read its legend. A chance is not a guarantee."
)
# Progress against the needed pace over a few moves; certainty is a fact, never a preference (PACE legend: details).
# v2.21: every opportunity the facts show (a special, disco or combo made, a blocker removed), whether or not a
# strategy names it, is weighed on the same horizon; smaller certain credit wins only with a NAMED stronger move or
# urgency (no ranking: the Player still judges the payoff). STRATEGY_CHECKS says how a holding check records that.
COMPARE_TASK = (
    "Compare all ACTIONS on facts: credit, what is conditional or random, what each opens, keeps, uses and breaks. "
    "The unknown is neither gain nor cost, nor zero: call it uncertain. Judge progress against PACE over about 3 "
    "moves: setup cost and its likely payoff on the same horizon, preparation and board-opening moves included. "
    "Smaller certain credit beats an opportunity (special, disco, combo, blocker removed) only for a named stronger "
    "move or urgency. One or two hits below pace are not enough on their own; worthwhile risk beats a predictably "
    "insufficient return, unless it finishes a goal, a goal is time-sensitive or few moves remain. No count or fixed "
    "weight decides."
)
TIE_TASK = (
    "If moves are still tied, pick any of them and say that they are tied; do not invent a reason."
)


def strategy_task(key):
    """Shared first step (gameplay ``STRATEGIES``, blind arms ``STRATEGY_MEMORY``): human reasoning is
    tested on the actual actions before the comparison, and stays advice to weigh, never an order."""
    return (
        f"Start with {key}, earlier rules, human ones (`origin`: human) first. Test each trigger and "
        "boundary here and link it in \"strategyChecks\" to the actionId it prefers over an alternative, for its benefit. "
        "A fit is advice, not an order (`provisional`: later steps unproven). "
    )


# How a strategy is linked to the current actions (payload legend; the same text in every prompt).
MAX_STRATEGY_CHECKS = 8
CHECK_FITS = ('holds', 'absent', 'unclear')
STRATEGY_CHECKS = (
    'One entry per rule you tested, human ones first: {"id": "<rule id>", "fit": "holds|absent|unclear", '
    '"actionId": <the action its plan prefers, or null>, "alternativeId": <the action it is preferred over, or null>, '
    '"evidence": "<visible facts with coordinates; name each plan step that needs a refill or a later turn as '
    'conditional>"}. "holds" needs its trigger met by facts shown here and its boundary not crossed. A case summary '
    'is how a player reasoned on ANOTHER board: reuse the reasoning, never its coordinates or move. '
    '`humanTradeoffs` are what players gave up for a rule, with the real sizes: read the rule and its boundary as '
    'covering them, never as smaller. A check does not choose: weigh it with the other facts, then choose any '
    'actionId. To choose smaller certain credit over the opportunity of a check that holds (a special, disco or '
    'combo made, a blocker removed, the board opened), name in the rationale the stronger move or urgency that '
    'outweighs it.'
)

TASK = (
    "Choose the Match-3 move that best helps finish all GOALS within the moves left. Tools have measured the board; "
    "use no tools, files, simulation or other agents. Coordinates are zero-based [row, column]; tile colours are "
    "integers.\n"
    + OWNER_TASK + " contacts (obstacles damaged) and finishes (removed) are estimates that can miss obstacles; goal "
    "evidence overrides them. A missing contacts, finishes, creates or rocket means none. `rocket` counts distinct "
    "targets a rocket reaches when fired later (`now`: this move creates it, `prep`: after one more move).\n"
    + TACTICS_TASK + "\n"
    "1. " + strategy_task('STRATEGIES') + VERIFICATION_TASK + "\n"
    "2. " + COMPARE_TASK + "\n"
    "3. If a missing fact about an action could change the choice, reply instead with "
    '{"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}} '
    "to get full evidence (RETRIEVAL shows the budget; at 0 you must decide).\n"
    "4. " + TIE_TASK + " Cite only strategy ids that decided it, or none.\n"
    + GOAL_TASK + "\n" + MEASUREMENT_TASK + "\n"
    "To decide, return a single JSON object and nothing else:\n"
    '{"strategyChecks": [<see STRATEGY_CHECKS>], "actionId": <integer from ACTIONS>, "strategies": ["<strategy id>", ...], '
    '"rationale": "<one or two sentences: why this move over the alternatives, or that they are tied, with coordinates>", '
    '"goalClaims": [<see GOAL CLAIMS>], '
    '"expectation": {"observable": "<what to watch for>", "conditions": "<when it holds>"}}'
)


def payload(evidence, strategies, rules_digest, *, rounds_left, items_per_round, retrieved=None):
    """The structured prompt payload (the LAST JSON object in the prompt text)."""
    from .tools import (all_actions_view, conditional_legend, detector_glossary, pace_view, special_legend,
                        tactics_view)
    board = evidence['board']
    actions = all_actions_view(evidence)
    body = {
        'RULES': rules_digest,
        'GOALS': board['goals'],
        'BOARD': {k: board[k] for k in ('width', 'height', 'movesLeft', 'activeGoals',
                                        'paletteIndices', 'coveredCells', 'obstacleCells',
                                        'legalActionCount')},
        **pace_view(evidence),
        'ACTIONS': actions,
        **special_legend(actions),
        **tactics_view(evidence),
        **detector_glossary(evidence),
        **conditional_legend(actions),
        'STRATEGY_CHECKS': STRATEGY_CHECKS,
        'STRATEGIES': strategies,  # tested first (TASK step 1), human reasoning first, then weighed in step 2
        'RETRIEVAL': {'remainingRounds': rounds_left, 'maxItemsPerRound': items_per_round},
    }
    if retrieved:
        body['RETRIEVED'] = retrieved
    return body


def render(body, overlay=None):
    """``overlay``: the memory's prompt overlay (``overlays.py``); None = the one selected with ``overlays.use``."""
    return TASK + overlays.block('player', overlay) + '\n\n' + json.dumps(body, separators=(',', ':'), default=str)


def build(evidence, strategies, rules_digest, *, rounds_left=0, items_per_round=0, retrieved=None, overlay=None):
    """Assemble the bounded prompt text."""
    return render(payload(evidence, strategies, rules_digest, rounds_left=rounds_left,
                          items_per_round=items_per_round, retrieved=retrieved), overlay)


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


def clean_strategy_checks(value, strategy_ids, legal_action_ids, *, max_len=300):
    """The Player's ``strategyChecks`` (see ``STRATEGY_CHECKS``), bounded; never invalidates a decision.

    Entries about unknown strategy ids or with an unknown ``fit`` are dropped; an action id
    that is not legal becomes None. A check links a rule to actions; it does not choose.
    """
    if not isinstance(value, list):
        return []
    out, seen = [], set()
    for item in value[:MAX_STRATEGY_CHECKS]:
        if not isinstance(item, dict) or item.get('id') not in strategy_ids or item['id'] in seen \
                or item.get('fit') not in CHECK_FITS:
            continue
        seen.add(item['id'])
        evidence = item.get('evidence')
        out.append({'id': item['id'], 'fit': item['fit'],
                    **{k: item[k] if type(item.get(k)) is int and item[k] in legal_action_ids else None
                       for k in ('actionId', 'alternativeId')},
                    'evidence': evidence.strip()[:max_len] if isinstance(evidence, str) else None})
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
    measurement = clean_measurement(choice.get('missingMeasurement'), strategy_ids=strategy_ids)
    if measurement and measurement['actionId'] not in legal_action_ids:
        measurement['actionId'] = index
    return {'actionId': index, 'strategies': known, 'proposedStrategies': proposed,
            'rationale': rationale.strip(), 'expectation': expectation, 'missingMeasurement': measurement,
            'strategyChecks': clean_strategy_checks(choice.get('strategyChecks'), strategy_ids, legal_action_ids),
            'goalClaims': choice.get('goalClaims')}  # checked against the engine in claims.verify


def read_payload(prompt_text):
    """Recover the structured payload from a prompt (used by offline fakes)."""
    return _extract_json(prompt_text)
