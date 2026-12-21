"""Experimental advisor decision flow (``llm-strategy-v2.22``), opt-in only.

Two independent advisors read the same measured board and EVERY legal action, then the
Player makes the final choice:

``shortTerm`` advisor
    Direct goal progress against PACE, moves that open the board, urgency and the specials
    or combinations that can be fired right now. It gets no strategy memory.
``longTerm`` advisor
    The strategy memory (human-derived rules first), future combination, disco-ball and
    rocket potential, preparation, opportunity loss and risk.
Player
    The v2.21 factual payload and strategy memory, plus ``ADVICE``: both candidate sets in
    actionId order with the engine's goal evidence next to each candidate. It may choose ANY
    legal action; nothing is ranked or shortlisted for it. Its choice runs through the
    unchanged v2 decision loop (``policy.run_decision``): bounded retrieval, legality and
    goal-claim / special-use verification, engine-evidence replacement of an unproven
    explanation.

Each advisor proposes one to ``MAX_CANDIDATES`` candidate ids with factual reasoning and its
uncertainty. Ids that are not legal are dropped and recorded; an advisor without one usable
candidate gets one correction call, and when that also fails the Player is told the advisor is
unavailable. A model/transport failure is raised (``ModelError``) with the finished parts
attached, so a runner can resume. Advisor text is not trusted as fact: ``fact_check`` flags
goal numbers stated as fact that the engine does not measure and combination statements
about non-combinations. A flag is about the text only, never about the value of the move,
and an uncertain or random result is never treated as zero.

The default player (``policy.POLICY_ID`` v2.21), its prompts, the decision memo and every
shared module are unchanged; this module only composes them. Nothing here simulates a move
or reads refill colours: every fact comes from ``tools.collect`` on the visible board.
"""
import hashlib
import json
import time

from .. import special_use
from ..config import parameter_hash
from ..llm_common.model import ModelError
from . import claims, overlays, policy, tools, verifiers
from . import prompt as prompt_module

POLICY_ID = 'llm-strategy-v2.22'
BASE_POLICY_ID = policy.POLICY_ID  # the default player whose loop and payload this flow reuses
ROLES = ('shortTerm', 'longTerm')
MAX_CANDIDATES = 5
MAX_CONSIDERED = 5
MAX_TEXT = 400
ADVISOR_CALLS = 2  # one answer and at most one correction of an unusable answer
ADVISOR_FINAL = ('answered', 'invalid-output')
DESCRIPTION = ('Experimental: a short-term and a long-term advisor each propose candidate moves with factual '
               'reasoning; the Player sees both, the measured evidence and the strategy memory, and chooses any '
               'legal action through the verified v2 decision loop.')

ADVISOR_COMMON = (
    "You advise a Match-3 Player who will choose one move to finish all GOALS within the moves left. Tools have "
    "measured the board; use no tools, files, simulation or other agents. Coordinates are zero-based [row, column]; "
    "tile colours are integers.\n"
    "You do not decide. You propose candidates from the angle below. Another advisor with a different angle answers "
    "independently, and the Player may choose any legal action. ACTIONS lists every legal action in board scan order; "
    "its place, tag or text length does not make a move better. Read all of it.\n"
    "contacts (obstacles damaged) and finishes (removed) are estimates; goal evidence overrides them and they are not "
    "goal credit. `goalNow` is the exact first-wave credit ({} = none, \"unknown\" = random), `goalNowAtLeast` a "
    "guaranteed minimum, `goalCascadeAtLeast` the guaranteed total after visible tiles fall. "
    + prompt_module.TACTICS_TASK + " Refill colours and random targets are unknown: an unknown result is uncertain, "
    "neither a gain nor zero. Whether a result is certain is a fact about it, not a reason to prefer it."
)
SHORT_TERM_ROLE = (
    "YOUR ANGLE: SHORT TERM (this move and the next one or two). Look for direct goal progress against PACE, moves "
    "that open the board (free space, open access to obstacles), urgency (a goal that needs much work per move, few "
    "moves left, a goal that can be finished now) and specials or combinations that can be fired or combined right "
    "now. For each candidate name the immediate gain and what it spends or breaks (specials used, pairs split)."
)
LONG_TERM_ROLE = (
    "YOUR ANGLE: LONG TERM (the next several moves). Start with STRATEGIES, human ones (`origin`: human) first; test "
    "each trigger and boundary on this board. " + verifiers.VERIFICATION_TASK + " Look for future combination, disco "
    "ball and rocket potential, preparation that sets up a special or a combination, what a move keeps, opens or "
    "breaks (TACTICS), opportunity loss (an opportunity a move destroys or gives up) and risk (dependence on refills "
    "or random targets, too few moves left for the payoff). For each candidate name the plan step it starts and what "
    "it costs now."
)
STRATEGY_NOTE = (
    'A case summary is how a player reasoned on ANOTHER board: reuse the reasoning, never its coordinates or move. '
    '`humanTradeoffs` are what players gave up for a rule, with the real sizes. A strategy is advice to test here, '
    'not an order.'
)
ADVISOR_OUTPUT = (
    "Propose 1 to " + str(MAX_CANDIDATES) + " candidate actions: several when several deserve the Player's attention. "
    "Their order means nothing. For each give \"reasoning\": facts with coordinates from ACTIONS, TACTICS or "
    "STRATEGIES, with your inference labelled as inference, and \"uncertainty\": what is conditional, random or "
    "unmeasured. State a goal number as fact only when goal evidence shows it.\n"
    "Return a single JSON object and nothing else:\n"
    '{"candidates": [{"actionId": <integer from ACTIONS>, "reasoning": "<facts and inference>", '
    '"uncertainty": "<what is unknown>"}], "strategies": ["<STRATEGIES id that shaped a candidate>", ...], '
    '"uncertainties": "<what about this board is unknown overall>"}'
)
ADVICE_LEGEND = (
    'Two independent advisors saw this board and every legal action, but not each other. `shortTerm`: direct '
    'progress, opening the board, urgency, specials and combinations available now. `longTerm`: human-derived '
    'strategies, future combination, disco and rocket potential, preparation, opportunity loss and risk. Candidates '
    'are listed in actionId order; that order, how many advisors name a move and text length mean nothing. '
    '`reasoning` and `uncertainty` are advisor text and can be wrong. `measured` is the engine goal evidence of that '
    'action. `factCheck` flags advisor text that states goal progress the engine does not measure, or calls a move a '
    'combination when it is not; it says nothing about the value of the move. An advisor marked unavailable gave no '
    'usable answer.'
)
PLAYER_TASK = (
    "Choose the Match-3 move that best helps finish all GOALS within the moves left. Tools have measured the board; "
    "use no tools, files, simulation or other agents. Coordinates are zero-based [row, column]; tile colours are "
    "integers.\n"
    + prompt_module.OWNER_TASK + " contacts (obstacles damaged) and finishes (removed) are estimates that can miss "
    "obstacles; goal evidence overrides them. A missing contacts, finishes, creates or rocket means none. `rocket` "
    "counts distinct targets a rocket reaches when fired later (`now`: this move creates it, `prep`: after one more "
    "move).\n" + prompt_module.TACTICS_TASK + "\n"
    "ADVICE holds a short-term and a long-term advisor (see its legend). Weigh both horizons yourself: neither advisor "
    "decides, both may miss the right move, and you may choose ANY actionId in ACTIONS, proposed or not. A guaranteed "
    "result is not better because it is guaranteed, and an unknown result is uncertain, not zero.\n"
    "1. " + prompt_module.strategy_task('STRATEGIES') + verifiers.VERIFICATION_TASK + "\n"
    "2. " + prompt_module.COMPARE_TASK + "\n"
    "3. If a missing fact about an action could change the choice, reply instead with "
    '{"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}} '
    "to get full evidence (RETRIEVAL shows the budget; at 0 you must decide).\n"
    "4. " + prompt_module.TIE_TASK + " Cite only strategy ids that decided it, or none.\n"
    + claims.GOAL_TASK + "\n" + claims.MEASUREMENT_TASK + "\n"
    "To decide, return a single JSON object and nothing else:\n"
    '{"strategyChecks": [<see STRATEGY_CHECKS>], "actionId": <integer from ACTIONS>, "strategies": ["<strategy id>", ...], '
    '"rationale": "<one or two sentences: why this move over the alternatives, or that they are tied, with coordinates>", '
    '"goalClaims": [<see GOAL CLAIMS>], '
    '"expectation": {"observable": "<what to watch for>", "conditions": "<when it holds>"}, '
    '"consideredActions": [{"actionId": <integer>, "reason": "<short reason>"}]} '
    '(consideredActions: up to ' + str(MAX_CONSIDERED) + ' genuinely competitive actions you weighed, proposed by an '
    'advisor or not, the chosen one included)'
)
ROLE_TEXT = {'shortTerm': SHORT_TERM_ROLE, 'longTerm': LONG_TERM_ROLE}
FIXED_TEXTS = (ADVICE_LEGEND, STRATEGY_NOTE)  # identical in every prompt (blinding checks may skip them)
TASK_TEXTS = (PLAYER_TASK, ADVISOR_COMMON, ADVISOR_OUTPUT, SHORT_TERM_ROLE, LONG_TERM_ROLE)  # open every prompt


def sha_text(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def _bounded(value, limit=MAX_TEXT):
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + '…'


# --- advisors -----------------------------------------------------------------------------

def advisor_payload(role, evidence, strategies, rules_digest=policy.RULES_DIGEST, *, notice=None):
    """The v2 factual payload for one advisor: no retrieval; strategy memory for ``longTerm`` only."""
    if role not in ROLES:
        raise ValueError(f'Unknown advisor role: {role!r}.')
    base = prompt_module.payload(evidence, strategies if role == 'longTerm' else [], rules_digest,
                                 rounds_left=0, items_per_round=0)
    body = {k: v for k, v in base.items() if k not in ('RETRIEVAL', 'STRATEGY_CHECKS', 'STRATEGIES')}
    if role == 'longTerm':
        body['STRATEGY_NOTE'] = STRATEGY_NOTE
        body['STRATEGIES'] = strategies
    if notice:
        body['INVALID_ANSWER'] = notice
    return body


def advisor_prompt(role, evidence, strategies, *, notice=None):
    body = advisor_payload(role, evidence, strategies, notice=notice)
    return (ADVISOR_COMMON + '\n' + ROLE_TEXT[role] + '\n' + ADVISOR_OUTPUT + '\n\n'
            + json.dumps(body, separators=(',', ':'), default=str))


def parse_advice(choice, legal_ids, strategy_ids=()):
    """Validated advisor answer; raises ValueError when no usable candidate remains.

    Not-legal, duplicate or surplus ids are dropped and listed in ``dropped`` (never repaired
    into another action). A candidate needs a legal integer ``actionId`` and non-empty reasoning.
    """
    if not isinstance(choice, dict):
        raise ValueError('Advisor output is not a JSON object.')
    raw = choice.get('candidates')
    if not isinstance(raw, list) or not raw:
        raise ValueError('Advisor output needs a non-empty "candidates" list.')
    candidates, dropped, seen = [], [], set()
    for item in raw[:3 * MAX_CANDIDATES]:
        given = item.get('actionId') if isinstance(item, dict) else item
        shown = given if type(given) is int else str(given)[:40]
        if not isinstance(item, dict) or type(given) is not int or given not in legal_ids:
            dropped.append({'actionId': shown, 'reason': 'not a legal action id'})
        elif given in seen:
            dropped.append({'actionId': given, 'reason': 'duplicate'})
        elif _bounded(item.get('reasoning')) is None:
            dropped.append({'actionId': given, 'reason': 'no reasoning'})
        elif len(candidates) >= MAX_CANDIDATES:
            dropped.append({'actionId': given, 'reason': f'more than {MAX_CANDIDATES} candidates'})
        else:
            seen.add(given)
            candidates.append({'actionId': given, 'reasoning': _bounded(item['reasoning']),
                               'uncertainty': _bounded(item.get('uncertainty'))})
    if len(raw) > 3 * MAX_CANDIDATES:
        dropped.append({'actionId': None, 'reason': f'{len(raw) - 3 * MAX_CANDIDATES} further entries ignored'})
    if not candidates:
        raise ValueError('No candidate has a legal actionId and reasoning.')
    cited = choice.get('strategies')
    cited = [cited] if isinstance(cited, str) else cited if isinstance(cited, list) else []
    return {'candidates': candidates, 'dropped': dropped,
            'strategies': [s for s in dict.fromkeys(cited) if isinstance(s, str) and s in strategy_ids],
            'uncertainties': _bounded(choice.get('uncertainties'))}


def _invalid_notice(error, legal_ids):
    return {'error': str(error)[:300], 'legalActionIds': sorted(legal_ids),
            'instruction': 'Your last answer could not be used. Return one JSON object whose candidates each have an '
                           'integer actionId from legalActionIds and reasoning.'}


def fact_check(evidence, action_id, text):
    """Engine flags on one advisor text about ``action_id`` (informational; never a preference).

    ``goal-statement-unproven``: the text states goal progress as fact (hedged clauses are not
    statements) that neither the exact first wave nor a guaranteed minimum supports.
    ``special-use-misstated``: it calls a move a combination that combines no specials.
    """
    issues = []
    effect = tools.goal_effect(evidence, action_id)
    for goal in sorted(evidence['board']['activeGoals']):
        proven = []
        for scope in ('firstWave', 'knownCascade'):
            fact = effect.get(scope) or {}
            if fact.get('certainty') not in (None, 'unknown') and fact.get('goalDelta') is not None:
                proven.append((fact['certainty'], fact['goalDelta'].get(goal, 0)))
        for number in claims._statements(text, goal):
            ok = any((number is None and value > 0) or number == value or (certainty != 'exact' and number is not None
                                                                           and number <= value)
                     for certainty, value in proven)
            if not ok:
                issues.append({'kind': 'goal-statement-unproven', 'goal': goal,
                               'stated': number, 'measured': claims.goal_summary(effect, [goal])['text']})
    row = evidence['rows'][action_id]
    for issue in claims.special_issues({'rationale': text}, action_id, {action_id: row['specialUse']}):
        issues.append({'kind': issue['kind'], 'statement': issue['statement'], 'engine': issue['engine']})
    return issues


def run_advisor(role, evidence, strategies, strategy_ids, model, *, legal_ids=None, prompt_fn=None):
    """One advisor: up to ``ADVISOR_CALLS`` calls; returns its record.

    ``answered`` with validated candidates, or ``invalid-output`` after the correction call
    failed too. A ``ModelError`` is re-raised with ``advisorRecord`` (raw texts so far).
    ``prompt_fn(role, evidence, strategies, notice=...)`` defaults to this version's ``advisor_prompt``
    (later opt-in versions pass their own; this version's prompts are unchanged).
    """
    advisor_prompt_fn = prompt_fn or advisor_prompt
    legal = set(range(len(evidence['rows']))) if legal_ids is None else set(legal_ids)
    record = {'role': role, 'modelConfig': model.config(), 'calls': [], 'invalidAnswers': [], 'status': 'calling'}
    notice = None
    started = time.monotonic()
    for index in range(ADVISOR_CALLS):
        text = advisor_prompt_fn(role, evidence, strategies, notice=notice)
        if index == 0:
            record.update(prompt=text, promptSha256=sha_text(text))
        try:
            completion = model.decide(text)
        except ModelError as exc:
            record.update(status='model-error', error=str(exc)[:600],
                          durationMs=round((time.monotonic() - started) * 1000))
            exc.advisorRecord = record
            raise
        record['calls'].append({'call': index, 'modelMs': completion['durationMs'], 'promptChars': len(text),
                                'model': completion['model'], 'costUsd': completion.get('costUsd'),
                                'rawText': completion['text']})
        try:
            parsed = parse_advice(prompt_module._extract_json(completion['text']), legal, strategy_ids)
        except (ValueError, TypeError) as exc:
            record['invalidAnswers'].append({'call': index, 'error': str(exc)[:300],
                                             'correctionOffered': index + 1 < ADVISOR_CALLS})
            notice = _invalid_notice(exc, legal)
            continue
        for item in parsed['candidates']:
            item['action'] = evidence['rows'][item['actionId']]['action']
            item['tag'] = evidence['rows'][item['actionId']]['tag']
            checks = fact_check(evidence, item['actionId'], ' '.join(
                t for t in (item['reasoning'], item['uncertainty']) if t))
            if checks:
                item['factCheck'] = checks
        record.update(status='answered', model=completion['model'], **parsed)
        break
    else:
        record.update(status='invalid-output', error=record['invalidAnswers'][-1]['error'])
    costs = [c['costUsd'] for c in record['calls'] if c['costUsd'] is not None]
    record.update(costUsd=sum(costs) if costs else None, durationMs=round((time.monotonic() - started) * 1000))
    return record


def advice_view(evidence, records):
    """``ADVICE`` for the Player: both candidate sets in actionId order with measured goal evidence."""
    active = evidence['board']['activeGoals']
    view = {'legend': ADVICE_LEGEND}
    for role in ROLES:
        record = records.get(role) or {}
        if record.get('status') != 'answered':
            view[role] = {'unavailable': True}
            continue
        entries = []
        for item in sorted(record['candidates'], key=lambda c: c['actionId']):
            entry = {'actionId': item['actionId'], 'action': item['action'], 'reasoning': item['reasoning']}
            if item.get('uncertainty'):
                entry['uncertainty'] = item['uncertainty']
            entry['measured'] = claims.goal_summary(tools.goal_effect(evidence, item['actionId']), active)['text']
            use = special_use.describe(evidence['rows'][item['actionId']]['specialUse'])
            if evidence['rows'][item['actionId']]['specialUse'].get('kind') != special_use.NONE:
                entry['measured'] += ' ' + use
            if item.get('factCheck'):
                entry['factCheck'] = item['factCheck']
            entries.append(entry)
        view[role] = {'candidates': entries,
                      **({'strategies': record['strategies']} if record.get('strategies') else {}),
                      **({'uncertainties': record['uncertainties']} if record.get('uncertainties') else {})}
    return view


# --- Player -------------------------------------------------------------------------------

def player_payload(evidence, strategies, advice, *, rounds_left, items_per_round, retrieved=None,
                   rules_digest=policy.RULES_DIGEST):
    """The unchanged v2.21 payload with ``ADVICE`` after the strategy memory."""
    base = prompt_module.payload(evidence, strategies, rules_digest, rounds_left=rounds_left,
                                 items_per_round=items_per_round, retrieved=retrieved)
    body = {}
    for key, value in base.items():
        if key == 'RETRIEVAL':
            body['ADVICE'] = advice
        body[key] = value
    return body


def player_render(advice, overlay=None):
    """A ``policy.run_decision`` renderer: ``PLAYER_TASK``, the memory's Player overlay and the payload."""
    def render(evidence, strategies, *, rounds_left, items_per_round, retrieved):
        body = player_payload(evidence, strategies, advice, rounds_left=rounds_left,
                              items_per_round=items_per_round, retrieved=retrieved)
        return PLAYER_TASK + overlays.block('player', overlay) + '\n\n' + json.dumps(
            body, separators=(',', ':'), default=str)
    return render


def considered_actions(raw_text, legal_ids):
    """The Player's ``consideredActions`` from its final answer (bounded, legal ids only, never fatal)."""
    try:
        choice = prompt_module._extract_json(raw_text)
    except (ValueError, TypeError):
        return []
    items = choice.get('consideredActions') if isinstance(choice, dict) else None
    out, seen = [], set()
    for item in items if isinstance(items, list) else []:
        given = item.get('actionId') if isinstance(item, dict) else item
        if type(given) is int and given in legal_ids and given not in seen and len(out) < MAX_CONSIDERED:
            seen.add(given)
            out.append({'actionId': given, 'reason': _bounded(item.get('reason')) if isinstance(item, dict) else None})
    return out


def chosen_from(action_id, records):
    """Which advisors proposed ``action_id``: ``both``, one role, or ``neither`` (a fact, not a score)."""
    by = [role for role in ROLES if (records.get(role) or {}).get('status') == 'answered'
          and any(c['actionId'] == action_id for c in records[role]['candidates'])]
    return 'both' if len(by) == len(ROLES) else by[0] if by else 'neither'


def run_player(evidence, strategies, offered, case_store, strategy_ids, parameters, model, advice, *, overlay=None):
    """The v2 decision loop with the advisor prompt; returns the loop result plus ``consideredActions``."""
    loop = policy.run_decision(evidence, strategies, offered, case_store, strategy_ids, parameters, model,
                               render=player_render(advice, overlay), details=tools.player_details)
    loop['consideredActions'] = considered_actions(loop['rawText'], set(range(len(evidence['rows']))))
    return loop


def decide_case(evidence, strategies, offered, case_store, strategy_ids, parameters, models, *, overlay=None,
                previous=None, on_progress=None, before_player=None):
    """Advisors (reusing finished ``previous`` advisor records), then the Player.

    ``models``: ``{'shortTerm', 'longTerm', 'player'}``. ``on_progress(part)`` is called after
    each finished stage so a runner can persist it. ``before_player(prompt_text)`` may raise to
    stop before the Player call (for example a blinding check). Raises ``ModelError`` (with
    ``advisors`` attached) or ``ValueError`` from the Player loop (with ``decisionRecord``).
    """
    records = {}
    for role in ROLES:
        old = (previous or {}).get(role)
        expected = sha_text(advisor_prompt(role, evidence, strategies))
        if old and old.get('status') in ADVISOR_FINAL and old.get('promptSha256') == expected \
                and old.get('modelConfig') == models[role].config():
            records[role] = {**old, 'reused': True}
        else:
            try:
                records[role] = run_advisor(role, evidence, strategies, strategy_ids, models[role])
            except ModelError as exc:
                exc.advisors = {**records, role: getattr(exc, 'advisorRecord', None)}
                raise
        if on_progress:
            on_progress({'advisors': dict(records)})
    advice = advice_view(evidence, records)
    t = parameters['thresholds']
    initial = player_render(advice, overlay)(evidence, strategies, rounds_left=int(t['retrieval_rounds']),
                                             items_per_round=int(t['retrieval_items']), retrieved=None)
    if before_player:
        before_player(initial)
    try:
        loop = run_player(evidence, strategies, offered, case_store, strategy_ids, parameters, models['player'],
                          advice, overlay=overlay)
    except (ModelError, ValueError) as exc:
        exc.advisors = records
        exc.advice = advice
        raise
    return {'advisors': records, 'advice': advice, 'playerInitialPrompt': initial, 'player': loop,
            'chosenFrom': chosen_from(loop['choice']['actionId'], records)}


def player_record(evidence, loop, strategy_store, strategy_ids, board):
    """The persisted Player part: validated choice, verification and trace (no prompt dumps but the final one)."""
    choice = loop['choice']
    row = evidence['rows'][choice['actionId']]
    return {'choice': {'actionId': choice['actionId'], 'action': row['action'], 'tag': row['tag'],
                       'rationale': choice['rationale'], 'expectation': choice['expectation'],
                       'explanationSource': choice['explanationSource'],
                       'discardedExplanation': choice['discardedExplanation'],
                       'goalClaims': choice['goalClaims'], 'strategies': choice['strategies'],
                       'proposedStrategies': choice['proposedStrategies'],
                       'strategyChecks': verifiers.for_checks(
                           evidence, {i: strategy_store.get(i) for i in strategy_ids},
                           choice.get('strategyChecks') or []),
                       'missingMeasurement': policy.link_measurement(choice['missingMeasurement'], evidence, board)},
            'consideredActions': loop['consideredActions'],
            'goalSummary': loop['claimVerification']['goalSummary'],
            'claimVerification': loop['claimVerification'], 'finalPrompt': loop['prompt'],
            'rawTexts': [c['rawText'] for c in loop['calls']], 'invalidAnswers': loop['invalidAnswers'],
            'retrieval': loop['retrieval'], 'caseRefsFetched': loop['caseRefsFetched'],
            'actionDetailsFetched': loop['actionDetailsFetched'], 'model': loop['model'],
            'modelCalls': len(loop['calls']), 'costUsd': loop['costUsd'],
            'timing': {'modelMs': loop['modelMs'], 'loopMs': loop['loopMs']}}


def decide(environment, parameters=None, *, models, memory=None, blind=False, exclude_case_ids=(), episode=None,
           step=None, active_tools=None):
    """Opt-in v2.22 decision on a live environment (never memoised; the default player is untouched).

    Uses ``policy.build_prompt`` for evidence, blind exclusions and strategy memory, then
    ``decide_case``. Returns a record with ``policyId`` v2.22; the game is never advanced here.
    """
    parameters = policy.load_parameters() if parameters is None else parameters
    built = policy.build_prompt(environment, parameters, model_config=models['player'].config(), blind=blind,
                                exclude_case_ids=exclude_case_ids, episode=episode, step=step, memory=memory,
                                active_tools=active_tools)
    evidence = built['evidence']
    if not evidence['_legalActions']:
        raise ValueError('No legal move to decide.')
    strategy_ids = {s['id'] for s in built['strategies']}
    result = decide_case(evidence, built['strategies'], built['caseRefIds'], built['caseStore'], strategy_ids,
                         parameters, models, overlay=built['overlay'])
    part = player_record(evidence, result['player'], built['strategyStore'], strategy_ids, built['boardFingerprint'])
    action = part['choice']['action']
    if action not in evidence['_legalActions']:
        raise ValueError('Model chose an action that is not legal.')
    return {'action': action, 'actionId': part['choice']['actionId'], 'decisionSource': 'llm',
            'policyId': POLICY_ID, 'basePolicyId': BASE_POLICY_ID, 'parameterHash': parameter_hash(parameters),
            'modelConfigs': {role: models[role].config() for role in (*ROLES, 'player')},
            'boardFingerprint': built['boardFingerprint'], 'blind': blind,
            'excludedCaseIds': built['excludedCaseIds'], 'excludedStrategies': built['excludedStrategies'],
            'strategiesOffered': [s['id'] for s in built['strategies']],
            'advisors': result['advisors'], 'advice': result['advice'], 'chosenFrom': result['chosenFrom'],
            **part}
