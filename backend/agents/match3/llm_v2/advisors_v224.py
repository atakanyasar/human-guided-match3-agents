"""Experimental single-Player flow ``llm-strategy-v2.24`` (opt-in; v2.21, v2.22 and v2.23 stay as they are).

No short-term or long-term advisor call: ONE Player sees every legal action (ACTIONS), the
v2.23 engine move facts (``MOVE_FACTS``: credit kept apart from reach, rocket targets, timing
and shifts, opportunities kept, broken, cashed or formed) and the human trade-offs of the
offered strategies (``HUMAN_TRADEOFFS``), and weighs both horizons itself. Its task asks for
the leading move of each horizon, found on that horizon's own facts (``horizons.now`` /
``horizons.later``), before the two are compared with each other and with the rest of ACTIONS.

The decision runs through the unchanged v2 loop (``policy.run_decision``): legality, schema,
goal-claim and special-use checks, trusted explanation and the bounded retrieval budget. A
valid answer without a retrieval request is exactly one model call. The facts come from evidence
the tools already compute on the visible board; nothing is tuned to a case, no refill is read.

The module offers the same interface as ``advisors`` / ``advisors_v223`` (``decide_case``,
``player_record``, ``ROLES`` = none), so ``scripts/play_llm_advisors.py --version 2.24`` and the
human-case runner ``scripts/llm_v2_advisor_eval_v224.py`` drive it unchanged.
"""
import json

from . import advisors as v222
from . import advisors_v223 as v223
from . import claims, overlays, policy, tools, verifiers
from . import prompt as prompt_module

POLICY_ID = 'llm-strategy-v2.24'
PREVIOUS_POLICY_ID = v223.POLICY_ID
BASE_POLICY_ID = policy.POLICY_ID  # the default player whose loop and payload this flow reuses
ROLES = ()  # no advisor
HORIZONS = ('now', 'later')
DESCRIPTION = ('Experimental: one Player call with every legal action, the v2.23 engine move facts and human '
               'trade-offs, comparing immediate and future opportunity itself; no advisor call.')

PLAYER_TASK = (
    "Choose the Match-3 move that best helps finish all GOALS within the moves left. Tools have measured the board; "
    "use no tools, files, simulation or other agents. Coordinates are zero-based [row, column]; tile colours are "
    "integers.\n"
    + prompt_module.OWNER_TASK + " contacts (obstacles damaged) and finishes (removed) are estimates that can miss "
    "obstacles; goal evidence overrides them. A missing contacts, finishes, creates or rocket means none. `rocket` "
    "counts distinct targets a rocket reaches when fired later (`now`: this move creates it, `prep`: after one more "
    "move).\n" + prompt_module.TACTICS_TASK + " MOVE_FACTS adds per-move engine facts (see its legend): goal credit "
    "apart from reach, rocket targets, timing and shifts, and what a move keeps, breaks, cashes or forms. "
    "HUMAN_TRADEOFFS are what human players gave up for an opportunity.\n"
    "Weigh two horizons in this one answer, each on its own facts, before comparing them. NOW: goal credit this move "
    "earns (credit, not reach), obstacles it finishes, specials or ready pairs it cashes, and how urgent progress is "
    "for the moves left (PACE). LATER: rockets it makes or prepares (targets, timing, shifts), the pairs, specials and "
    "disco gaps it keeps, forms or breaks, what HUMAN_TRADEOFFS say players gave up for such chances, and what refills "
    "could undo. Name the leading move of each horizon in \"horizons\" (they may be the same move). Then compare "
    "them with each other and with the rest of ACTIONS: neither horizon wins by default. A guaranteed result is not "
    "better because it is guaranteed, an unknown result is uncertain, not zero, and preparation is worth only what "
    "can still pay off within the moves left. You may choose ANY actionId.\n"
    "1. " + prompt_module.strategy_task('STRATEGIES') + verifiers.VERIFICATION_TASK + "\n"
    "2. " + prompt_module.COMPARE_TASK + "\n"
    "3. If a missing fact about an action could change the choice, reply instead with "
    '{"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}} '
    "to get full evidence (RETRIEVAL shows the budget; at 0 you must decide).\n"
    "4. " + prompt_module.TIE_TASK + " Cite only strategy ids that decided it, or none.\n"
    + claims.GOAL_TASK + "\n" + claims.MEASUREMENT_TASK + "\n"
    "To decide, return a single JSON object and nothing else:\n"
    '{"horizons": {"now": {"actionId": <integer>, "why": "<its immediate facts>"}, '
    '"later": {"actionId": <integer>, "why": "<its future facts and what could undo them>"}}, '
    '"strategyChecks": [<see STRATEGY_CHECKS>], "actionId": <integer from ACTIONS>, "strategies": ["<strategy id>", ...], '
    '"rationale": "<one or two sentences: why this move over the alternatives, or that they are tied, with coordinates>", '
    '"goalClaims": [<see GOAL CLAIMS>], '
    '"expectation": {"observable": "<what to watch for>", "conditions": "<when it holds>"}, '
    '"consideredActions": [{"actionId": <integer>, "reason": "<short reason>"}]} '
    '(consideredActions: up to ' + str(v222.MAX_CONSIDERED) + ' genuinely competitive actions you weighed, the '
    'chosen one included)'
)
FIXED_TEXTS = (v223.FACTS_LEGEND, v223.TRADEOFFS_LEGEND)  # identical in every prompt (blinding checks may skip them)
TASK_TEXTS = (PLAYER_TASK,)

sha_text = v222.sha_text


# --- prompt -----------------------------------------------------------------------------------

def player_payload(evidence, strategies, *, rounds_left, items_per_round, retrieved=None, facts=None,
                   rules_digest=policy.RULES_DIGEST):
    """The v2 payload (every legal action in ACTIONS) with MOVE_FACTS / HUMAN_TRADEOFFS before STRATEGY_CHECKS."""
    base = prompt_module.payload(evidence, strategies, rules_digest, rounds_left=rounds_left,
                                 items_per_round=items_per_round, retrieved=retrieved)
    return v223._with_facts(base, facts if facts is not None else v223.move_facts_block(evidence),
                            v223.human_tradeoffs(strategies), 'STRATEGY_CHECKS')


def player_render(overlay=None, facts=None):
    def render(evidence, strategies, *, rounds_left, items_per_round, retrieved):
        body = player_payload(evidence, strategies, rounds_left=rounds_left, items_per_round=items_per_round,
                              retrieved=retrieved, facts=facts)
        return PLAYER_TASK + overlays.block('player', overlay) + '\n\n' + json.dumps(
            body, separators=(',', ':'), default=str)
    return render


def player_prompt(evidence, strategies, parameters, overlay=None, facts=None):
    """The Player's first prompt (full retrieval budget, nothing retrieved yet)."""
    t = parameters['thresholds']
    return player_render(overlay, facts)(evidence, strategies, rounds_left=int(t['retrieval_rounds']),
                                         items_per_round=int(t['retrieval_items']), retrieved=None)


def advisor_prompt(role, evidence, strategies, *, notice=None):
    raise ValueError(f'{POLICY_ID} has no advisor role ({role!r}).')


# --- the decision -----------------------------------------------------------------------------

def horizons(raw_text, legal_ids):
    """The Player's ``horizons`` (legal ids only, bounded, never fatal): ``{'now': ..., 'later': ...}``."""
    try:
        choice = prompt_module._extract_json(raw_text)
    except (ValueError, TypeError):
        choice = None
    given = choice.get('horizons') if isinstance(choice, dict) else None
    out = {}
    for key in HORIZONS:
        item = given.get(key) if isinstance(given, dict) else None
        action = item.get('actionId') if isinstance(item, dict) else None
        out[key] = ({'actionId': action, 'why': v222._bounded(item.get('why'))}
                    if type(action) is int and action in legal_ids else None)
    return out


def horizon_choice(action_id, found):
    """Which stated horizon leader the choice is: ``both``, ``now``, ``later``, ``neither`` or ``unstated``."""
    by = [key for key in HORIZONS if (found.get(key) or {}).get('actionId') == action_id]
    if len(by) == len(HORIZONS):
        return 'both'
    return by[0] if by else 'neither' if any(found.values()) else 'unstated'


def run_player(evidence, strategies, offered, case_store, strategy_ids, parameters, model, *, overlay=None,
               facts=None):
    loop = policy.run_decision(evidence, strategies, offered, case_store, strategy_ids, parameters, model,
                               render=player_render(overlay, facts), details=tools.player_details)
    legal = set(range(len(evidence['rows'])))
    loop['consideredActions'] = v222.considered_actions(loop['rawText'], legal)
    loop['horizons'] = horizons(loop['rawText'], legal)
    loop['horizonChoice'] = horizon_choice(loop['choice']['actionId'], loop['horizons'])
    return loop


def decide_case(evidence, strategies, offered, case_store, strategy_ids, parameters, models, *, overlay=None,
                previous=None, on_progress=None, before_player=None):
    """One Player decision; same arguments and result keys as ``advisors.decide_case`` (no advisor parts).

    ``models`` needs only ``'player'``; ``previous`` and ``on_progress`` are accepted for the shared
    runners and unused (there is no advisor stage to reuse). ``before_player(prompt_text)`` may
    raise to stop before the call. Raises ``ModelError`` or ``ValueError`` (with ``decisionRecord``)
    from the Player loop.
    """
    facts = v223.move_facts_block(evidence)
    initial = player_prompt(evidence, strategies, parameters, overlay, facts)
    if before_player:
        before_player(initial)
    try:
        loop = run_player(evidence, strategies, offered, case_store, strategy_ids, parameters, models['player'],
                          overlay=overlay, facts=facts)
    except Exception as exc:
        exc.advisors, exc.advice = {}, None
        raise
    return {'advisors': {}, 'advice': None, 'playerInitialPrompt': initial, 'player': loop, 'chosenFrom': None}


def player_record(evidence, loop, strategy_store, strategy_ids, board):
    """``advisors.player_record`` plus the Player's own ``horizons`` and which one it chose."""
    return {**v222.player_record(evidence, loop, strategy_store, strategy_ids, board),
            'horizons': loop.get('horizons'), 'horizonChoice': loop.get('horizonChoice')}
