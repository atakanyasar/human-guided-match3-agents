"""LLM strategy agent (v2) policy.

Two clearly separated paths around named conditional strategies, case/strategy
stores and full reachability of every legal action:

``recommend_llm_v2`` (evaluation / snapshot path)
    Deterministic and cheap. Runs the read-only tools, ranks EVERY legal action
    by a transparent evidence score and returns a recommendation. It consults
    the explicit-decision memo READ-ONLY: a memoised model decision for this
    exact state/config is surfaced, labelled ``llm`` and placed first in the
    ranking (so scores, reasons and provenance stay attached to the action that
    is actually played); otherwise the top-evidence action is an
    ``evidence-fallback``. NEVER calls the model and NEVER simulates.

``decide`` (explicit invocation path)
    Builds a COMPACT prompt (strategy summaries with case-ref one-liners and the
    same facts for every legal action in scan order; the evidence score, its ranking
    and any "best" action stay internal), then runs a bounded
    retrieval loop: the model may request full evidence for specific action ids
    and full bodies of offered cases for at most ``retrieval_rounds`` rounds of
    ``retrieval_items`` items, then must choose ANY legal action id. Its goal
    claims are verified against the engine-measured effect of the chosen action
    BEFORE the decision is returned (``claims.py``); a wrong claim may use a
    remaining round for correction. With none left the legal action is kept and only
    the unproven explanation is replaced by engine evidence. A malformed answer or an
    illegal action id also uses a remaining round, but is refused when none is left.
    Returns a full record with per-call timings, retrieval trace and provenance. No
    rollouts or transition sampling happen on this path.
"""
import hashlib
import json
import random
import time
from pathlib import Path

from ..helpers import HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash
from ..llm_common.model import ClaudeModel, ModelError  # version-neutral runtime adapter
from ..llm_common import decision_memo as decision_cache  # version-neutral decision memo
from . import claims, tools, detectors, verifiers
from . import prompt as prompt_module
from . import memory as memory_module

POLICY_ID = 'llm-strategy-v2.12'
# Hand-written examples that seeded the stores. They stay in the files (learned
# memories and old runs reference them) but are not offered to the model.
SEED_CASE_SOURCES = ('strategy-doc',)
DESCRIPTION = ('LLM weighs named conditional strategies against read-only, '
               'engine-measured tool evidence to finish the level goals; '
               'compact context with bounded on-demand case and '
               'action retrieval; versioned strategies reference cases. Every '
               'legal action is reachable. Evaluation is deterministic and '
               'memo-backed with no model call per snapshot and no simulation.')

RULES_DIGEST = (
    'Match-3. Match 3+ to clear tiles; 4-line makes a rocket, 2x2 a propeller, '
    'T/L a TNT, 5-line a disco ball. Specials are colourless. Swapping/tapping a '
    'special activates it; swapping two specials combines them. '
    'A direct blast damages obstacles on covered cells; matches damage '
    'adjacent obstacles. Finish obstacle layers to score obstacle goals. Visible '
    'gravity (tiles falling into cleared cells) is known; the colours that refill '
    'from the top are UNKNOWN, as is the target a propeller draws.'
)


def load_parameters():
    detectors.require_ready()  # selecting this agent with a broken approved detector fails here, not at import
    return _load_parameters(Path(__file__).with_name('parameters.json'))


def _stores(memory=None):
    """Strategy/case stores of a memory spec (default: the shipped baseline)."""
    return memory_module.load(memory)


def _memory_fingerprint(strategy_store, case_store):
    return strategy_store.fingerprint() + ':' + case_store.fingerprint()


def board_fingerprint(environment):
    """Config-independent identity of a board state (level, version, seed, rules
    flags and the full observation). Case provenance and blind exclusion use it,
    so it still matches after the strategy/case store or model config changes."""
    body = json.dumps({
        'level': environment.metadata.get('levelId') or environment.metadata.get('id'),
        'version': environment.metadata.get('version'),
        'seed': environment.seed,
        'directionalSwaps': bool(getattr(environment, 'directional_swaps', False)),
        'observation': environment.observe(),
    }, sort_keys=True, separators=(',', ':'), default=str)
    return 'board:' + hashlib.sha256(body.encode()).hexdigest()[:32]


def _ranking(evidence):
    """Deterministic evidence ranking of EVERY legal action with seeded ties."""
    rng = random.Random(evidence['tieBreakSeed'])
    shortlist = set(evidence['candidateOrder'])
    rows = []
    for index, row in enumerate(evidence['rows']):
        rows.append({'action': row['action'], 'actionId': index, 'score': row['score'],
                     'contributions': row['contributions'],
                     'rocketPlan': row['rocketPlan'], 'tag': row['tag'],
                     'features': {'detectors': row['detectors']},
                     'randomScore': rng.random(), 'candidate': index in shortlist})
    rows.sort(key=lambda r: (r['score'], r['randomScore']), reverse=True)
    for rank, row in enumerate(rows, 1):
        row['evidenceRank'] = rank
    return rows


def _fingerprints(environment, parameters, model_config, strategy_store, case_store):
    tool_fp = tools.fingerprint()
    memory_fp = _memory_fingerprint(strategy_store, case_store)
    key = decision_cache.state_fingerprint(environment, parameters, model_config, tool_fp, memory_fp)
    return tool_fp, memory_fp, detectors.fingerprint(), key


def _surface_llm(result, decision):
    """Make the model's action the preferred AND first-ranked row, keeping its
    own evidence score/contributions so provenance stays with the played action."""
    rows = result['ranking']
    chosen = next((r for r in rows if r['action'] == decision['action']), None)
    if chosen is None:
        return result
    chosen['llmChoice'] = True
    result['ranking'] = [chosen] + [r for r in rows if r is not chosen]
    result['preferredAction'] = decision['action']
    result['strategyIds'] = [t['id'] for t in chosen['contributions']]
    result['decisionSource'] = 'llm'
    result['llmDecisionPending'] = False
    result['llmDecision'] = {k: decision.get(k) for k in (
        'strategies', 'proposedStrategies', 'rationale', 'model', 'modelConfig', 'expectation',
        'explanationSource', 'discardedExplanation',
        'goalClaims', 'claimVerification', 'goalSummary', 'strategyVerification', 'missingMeasurement',
        'invalidAnswers', 'durationMs', 'modelCalls', 'caseRefsFetched', 'actionDetailsFetched', 'stateFingerprint',
        'boardFingerprint')}
    return result


def recommend_llm_v2(environment, parameters=None, *, model_config=None, memory=None):
    parameters = load_parameters() if parameters is None else parameters
    evidence = tools.collect(environment, parameters)
    strategy_store, case_store = _stores(memory)
    model_config = model_config or ClaudeModel().config()
    tool_fp, memory_fp, detector_fp, key = _fingerprints(
        environment, parameters, model_config, strategy_store, case_store)
    rows = _ranking(evidence)
    result = {
        'id': POLICY_ID,
        'description': DESCRIPTION,
        'parameters': parameters,
        'parameterHash': parameter_hash(parameters),
        'helperApiVersion': HELPER_API_VERSION,
        'strategyIds': [term['id'] for term in rows[0]['contributions']] if rows else [],
        'board': evidence['board'],
        'setupAnalysis': evidence['setupStatistics'],
        'bestImmediateRocketReach': evidence['bestImmediateRocketReach'],
        'modelConfig': model_config,
        'toolFingerprint': tool_fp,
        'detectorFingerprint': detector_fp,
        'memoryFingerprint': memory_fp,
        'stateFingerprint': key,
        'boardFingerprint': board_fingerprint(environment),
        'decisionSource': 'evidence-fallback',
        'llmDecisionPending': True,
        'llmDecision': None,
        'reachableActionCount': len(rows),
        'reassessOnChange': True,
        'ranking': rows,
        'preferredAction': rows[0]['action'] if rows else None,
    }
    cached = decision_cache.get(key)
    if cached and cached['action'] in evidence['_legalActions']:
        _surface_llm(result, cached)
    return result


def recommendation_for_decision(environment, decision, parameters=None, *, memory=None):
    """Snapshot recommendation that is guaranteed to describe ``decision``.

    Used when committing an explicit model move: it uses the decision's OWN model
    configuration (so a non-default model/timeout cannot turn into a memo miss)
    and surfaces the decision even if it was not memoised.
    """
    result = recommend_llm_v2(environment, parameters, model_config=decision['modelConfig'], memory=memory)
    if result['decisionSource'] != 'llm' or result['preferredAction'] != decision['action']:
        _surface_llm(result, decision)
    return result


def strategy_context(evidence, strategy_store, case_store, parameters, *, exclude_ids=()):
    """Compact applicable strategies with bounded case-ref one-liners.

    Returns ``(summaries, offered_case_ids)``. Only offered ids can be fetched on
    demand; excluded ids (blind training), hand-written seed examples and
    unresolvable refs are omitted. Each strategy carries ``verification``: the
    per-action check of its mechanics on THIS board, or ``"unverified"``.

    New strategies are registered without a limit, so more can apply than fit.
    Those whose mechanics hold on this board then go first; the remaining places
    are drawn per board, so that every hypothesis is offered on some boards.
    """
    t = parameters['thresholds']
    applicable = strategy_store.applicable(evidence)
    checks = {s['id']: verifiers.strategy_view(evidence, s) for s in applicable}
    places = int(t['strategy_limit'])
    if len(applicable) > places:
        def draw(strategy):
            body = f'{evidence["tieBreakSeed"]}|{strategy["id"]}'
            return verifiers.priority(checks[strategy['id']]), hashlib.sha256(body.encode()).hexdigest()
        chosen = {s['id'] for s in sorted(applicable, key=draw)[:places]}
        applicable = [s for s in applicable if s['id'] in chosen]
    summaries = [{**s, 'verification': checks[s['id']]} for s in strategy_store.compact_summaries(applicable)]
    limit = int(t['case_ref_limit'])
    offered = []
    for summary in summaries:
        refs = []
        for ref in summary['caseRefs']:
            cid = ref['id']
            if cid in exclude_ids:
                continue
            case = case_store.get(cid)
            if case is not None and (case.get('provenance') or {}).get('source') in SEED_CASE_SOURCES:
                continue
            if cid not in offered and len(offered) >= limit:
                continue
            line = case_store.list_refs([cid])
            if not line:
                continue
            refs.append({'id': cid, 'tag': ref['tag'], 'summary': line[0]['summary'][:120]})
            if cid not in offered:
                offered.append(cid)
        summary['caseRefs'] = refs
    return summaries, offered


def _case_for_model(case):
    """Bounded case body served on request (no rollouts dumps, no fingerprints)."""
    expectation = case.get('expectation') or {}
    return {
        'id': case['id'], 'label': case.get('label'),
        'source': case['provenance'].get('source'), 'level': case['provenance'].get('level'),
        'state': (case.get('state') or {}).get('summary'),
        'action': case.get('action'),
        'rationale': case.get('rationale'),
        'expectation': {k: expectation.get(k) for k in ('observable', 'conditions') if expectation.get(k)},
        'outcome': {k: v for k, v in (case.get('outcome') or {}).items() if k != 'note'},
        'applicability': case.get('applicability'),
        'decisionImpact': case.get('decisionImpact'),
        'exceptions': case.get('exceptions'),
    }


def link_measurement(request, evidence, board):
    """Attach the board and the exact action to a ``missingMeasurement`` request (None stays None).

    The request is only recorded; training hands it to the Tool Author later.
    """
    if not request:
        return None
    index, rows = request.get('actionId'), evidence['rows']
    legal = type(index) is int and 0 <= index < len(rows)
    return {**request, 'actionId': index if legal else None, 'action': rows[index]['action'] if legal else None,
            'boardFingerprint': board}


def _default_render(evidence, strategies, *, rounds_left, items_per_round, retrieved):
    return prompt_module.build(evidence, strategies, RULES_DIGEST, rounds_left=rounds_left,
                               items_per_round=items_per_round, retrieved=retrieved)


def _invalid_answer(error, choice, legal_ids):
    """What the model is shown about its last unusable answer: the error and the exact legal ids."""
    given = (choice.get('actionId', choice.get('actionIndex')) if isinstance(choice, dict) else None)
    return {'error': str(error)[:300],
            **({'givenActionId': given if type(given) is int else str(given)[:40]} if given is not None else {}),
            'legalActionIds': sorted(legal_ids),
            'instruction': 'Your last answer could not be used and no move was made. Return one JSON decision whose '
                           'actionId is an integer from legalActionIds, with a rationale.'}


def _with_record(exc, calls, invalid, trace):
    """Attach everything the model answered to a failed decision, so that the caller can log it."""
    exc.decisionRecord = {'invalidAnswers': invalid, 'rawTexts': [c['rawText'] for c in calls],
                          'modelCalls': len(calls), 'retrieval': trace}
    return exc


def run_decision(evidence, strategies, offered_case_ids, case_store, strategy_ids, parameters, model,
                 *, render=None, details=None):
    """The bounded decision loop shared by ``decide`` and the comparison harness.

    ``render`` / ``details`` default to the agent's own prompt and on-demand
    action details. The discovery experiment passes a neutral prompt and
    hint-free details; the loop, budget and validation stay identical.

    The goal claims of a choice are checked against the engine-measured effect of
    the action it selects. Unproven claims spend one of the SAME rounds on a
    correction (the model gets the issues and that action's full evidence). With no
    round left the selected legal action stands, and ``claims.trusted_choice``
    replaces its explanation by engine evidence; the verification stays ``rejected``.
    Unparseable output, an illegal ``actionId`` or another invalid choice also
    spends one of those rounds: the model is shown the error and the legal ids.
    No action is ever chosen for the model.

    Raises ``ModelError`` (transport) or ``ValueError`` (malformed/illegal/over-
    budget output); both carry ``decisionRecord`` with the raw answers and the
    validation reasons so far. Returns the validated choice, the claim
    verification, retrieval trace and timings.
    """
    render = render or _default_render
    details_fn = details or tools.player_details
    t = parameters['thresholds']
    rounds = int(t['retrieval_rounds'])
    items = int(t['retrieval_items'])
    legal_ids = set(range(len(evidence['rows'])))
    offered = list(offered_case_ids)
    served_actions, served_cases, trace, calls, corrections, invalid = [], [], [], [], [], []
    retrieved = None
    started = time.monotonic()
    for round_index in range(rounds + 1):
        left = rounds - round_index
        build_start = time.monotonic()
        text = render(evidence, strategies, rounds_left=left, items_per_round=items, retrieved=retrieved)
        build_ms = round((time.monotonic() - build_start) * 1000)
        try:
            completion = model.decide(text)
        except ModelError as exc:
            _with_record(exc, calls, invalid, trace)
            raise
        calls.append({'round': round_index, 'modelMs': completion['durationMs'], 'promptBuildMs': build_ms,
                      'promptChars': len(text), 'model': completion['model'],
                      'cliDurationMs': completion.get('cliDurationMs'), 'costUsd': completion.get('costUsd'),
                      'rawText': completion['text']})
        # The notice about an unusable answer is only for the next call.
        previous = {k: v for k, v in (retrieved or {'actions': [], 'cases': []}).items() if k != 'invalidAnswer'}
        choice = error = None
        try:
            choice = prompt_module._extract_json(completion['text'])
            request = prompt_module.parse_request(choice)
            if request is None:
                parsed = prompt_module.validate_choice(choice, legal_ids, strategy_ids)
            elif left == 0:
                raise ValueError('Model requested retrieval after its budget was spent.')
        except ValueError as exc:
            error = exc if choice is not None else ValueError(f'Unparseable model output: {exc}')
        if error is not None:
            invalid.append({'round': round_index, 'error': str(error), 'rawText': completion['text'],
                            'correctionOffered': left > 0})
            if left == 0:
                raise _with_record(error, calls, invalid, trace)
            retrieved = {**previous, 'invalidAnswer': _invalid_answer(error, choice, legal_ids)}
            trace.append({'round': round_index + 1, 'kind': 'invalid-answer-correction', 'error': str(error)[:300],
                          'servedActions': [], 'servedCases': []})
            continue
        if request is None:
            index = parsed['actionId']
            verification = claims.verify(parsed, tools.goal_effect(evidence, index), evidence['board']['activeGoals'])
            if verification['status'] == 'rejected' and left > 0:
                corrections.append({'round': round_index, 'actionId': index, 'rationale': parsed['rationale'],
                                    'expectation': parsed['expectation'], 'claims': verification['claims'],
                                    'issues': verification['issues'], 'evidence': verification['evidence']})
                known = {d['actionId'] for d in previous['actions']}
                extra = [] if index in known else details_fn(evidence, [index], limit=1)[0]
                served_actions += [d['actionId'] for d in extra]
                retrieved = {**previous, 'actions': previous['actions'] + extra,
                             'claimCheck': {'rejectedActionId': index, 'claims': verification['claims'],
                                            'issues': verification['issues'],
                                            'measured': verification['goalSummary']['text'],
                                            'instruction': 'Your last answer was not accepted. Correct its goal '
                                                           'claims and text, or choose another action.'}}
                trace.append({'round': round_index + 1, 'kind': 'claim-correction', 'rejectedActionId': index,
                              'servedActions': [d['actionId'] for d in extra], 'servedCases': []})
                continue
            verification['corrections'] = corrections
            total_ms = round((time.monotonic() - started) * 1000)
            model_ms = sum(c['modelMs'] for c in calls)
            costs = [c['costUsd'] for c in calls if c['costUsd'] is not None]
            # The action is legal either way; an unproven explanation is not passed on as the reason.
            return {'choice': claims.trusted_choice(parsed, verification),
                    'claimVerification': verification, 'invalidAnswers': invalid,
                    'prompt': text, 'rawText': completion['text'],
                    'model': completion['model'], 'calls': calls, 'retrieval': trace,
                    'caseRefsFetched': served_cases, 'actionDetailsFetched': served_actions,
                    'modelMs': model_ms, 'loopMs': total_ms, 'overheadMs': max(0, total_ms - model_ms),
                    'costUsd': sum(costs) if costs else None,
                    'cliDurationMs': completion.get('cliDurationMs')}
        details, rejected = details_fn(evidence, request['actions'], limit=items)
        case_ids = [c for c in dict.fromkeys(request['cases']) if c in offered][:items]
        unavailable = [c for c in request['cases'] if c not in case_ids]
        bodies = [_case_for_model(c) for c in case_store.fetch(case_ids)]
        served_actions += [d['actionId'] for d in details]
        served_cases += [b['id'] for b in bodies]
        retrieved = {**previous, 'actions': previous['actions'] + details, 'cases': previous['cases'] + bodies,
                     'unavailable': {'actions': rejected, 'cases': unavailable}}
        trace.append({'round': round_index + 1, 'requested': request,
                      'servedActions': [d['actionId'] for d in details],
                      'servedCases': [b['id'] for b in bodies],
                      'unavailable': {'actions': rejected, 'cases': unavailable}})
    raise ValueError('Retrieval loop ended without a decision.')  # pragma: no cover


def build_prompt(environment, parameters=None, *, model_config=None, blind=False,
                 exclude_case_ids=(), episode=None, step=None, memory=None):
    """Expose the exact evidence, applicable strategies, case refs and initial prompt.

    ``blind=True`` excludes every case recorded for THIS board state or for the
    same recorded episode step, so a training decision is blind to the recorded
    move's own case-specific evidence.
    """
    parameters = load_parameters() if parameters is None else parameters
    tool_start = time.monotonic()
    evidence = tools.collect(environment, parameters)
    tool_ms = round((time.monotonic() - tool_start) * 1000)
    strategy_store, case_store = _stores(memory)
    model_config = model_config or ClaudeModel().config()
    _, _, _, key = _fingerprints(environment, parameters, model_config, strategy_store, case_store)
    board_fp = board_fingerprint(environment)
    exclude = set(exclude_case_ids)
    if blind:
        exclude |= {c['id'] for c in case_store.for_state(board_fp, episode=episode, step=step)}
    summaries, offered = strategy_context(evidence, strategy_store, case_store, parameters,
                                          exclude_ids=exclude)
    t = parameters['thresholds']
    text = prompt_module.build(evidence, summaries, RULES_DIGEST, rounds_left=int(t['retrieval_rounds']),
                               items_per_round=int(t['retrieval_items']))
    return {'evidence': evidence, 'strategies': summaries, 'caseRefIds': offered,
            'prompt': text, 'strategyStore': strategy_store, 'caseStore': case_store,
            'stateFingerprint': key, 'boardFingerprint': board_fp, 'blind': blind,
            'excludedCaseIds': sorted(exclude), 'toolMs': tool_ms}


def decide(environment, parameters=None, *, model=None, model_config=None, record=True, blind=False,
           exclude_case_ids=(), episode=None, step=None, memory=None):
    """Run the bounded decision loop and return a validated decision record.

    ``memory`` selects the strategy/case memory (``None`` = shipped baseline; a
    memory version directory or a learning-run directory, see ``memory.py``).

    Raises ``ModelError`` (recoverable) on transport/model failure and
    ``ValueError`` on malformed/illegal/over-budget output; the game is never
    advanced here. The chosen action may be ANY legal action. ``explanationSource``
    is ``engine-evidence`` when unproven goal claims made the model's own
    explanation unusable (kept in ``discardedExplanation``), else ``model``.
    """
    started = time.monotonic()
    parameters = load_parameters() if parameters is None else parameters
    model = model or ClaudeModel()
    model_config = model_config or model.config()
    built = build_prompt(environment, parameters, model_config=model_config, blind=blind,
                         exclude_case_ids=exclude_case_ids, episode=episode, step=step, memory=memory)
    evidence, summaries = built['evidence'], built['strategies']
    strategy_store, case_store = built['strategyStore'], built['caseStore']
    legal = evidence['_legalActions']
    if not legal:
        raise ValueError('No legal move to decide.')
    strategy_ids = {s['id'] for s in strategy_store.strategies()}
    loop = run_decision(evidence, summaries, built['caseRefIds'], case_store, strategy_ids,
                        parameters, model)
    choice = loop['choice']
    chosen_row = evidence['rows'][choice['actionId']]
    action = chosen_row['action']
    if action not in legal:
        raise ValueError('Model chose an action that is not legal.')
    tool_fp, memory_fp, detector_fp, key = _fingerprints(
        environment, parameters, model_config, strategy_store, case_store)
    total_ms = round((time.monotonic() - started) * 1000)
    decision = {
        'action': action, 'actionId': choice['actionId'], 'decisionSource': 'llm',
        'strategies': choice['strategies'], 'proposedStrategies': choice['proposedStrategies'],
        'rationale': choice['rationale'], 'expectation': choice['expectation'],
        'explanationSource': choice['explanationSource'], 'discardedExplanation': choice['discardedExplanation'],
        'goalClaims': choice['goalClaims'], 'claimVerification': loop['claimVerification'],
        'goalSummary': loop['claimVerification']['goalSummary'],  # engine numbers; the rationale is the preference
        'strategyVerification': verifiers.for_choice(
            evidence, [strategy_store.get(i) for i in dict.fromkeys(choice['strategies'])], choice['actionId']),
        'missingMeasurement': link_measurement(choice['missingMeasurement'], evidence, built['boardFingerprint']),
        'rocketPlan': chosen_row['rocketPlan'], 'tag': chosen_row['tag'],
        'shortlisted': choice['actionId'] in set(evidence['candidateOrder']),
        'model': loop['model'], 'modelConfig': model_config,
        'durationMs': loop['modelMs'], 'modelCalls': len(loop['calls']),
        'cliDurationMs': loop['cliDurationMs'], 'costUsd': loop['costUsd'],
        'timing': {'toolMs': built['toolMs'], 'modelMs': loop['modelMs'],
                   'loopOverheadMs': loop['overheadMs'], 'totalMs': total_ms,
                   'calls': [{k: c[k] for k in ('round', 'modelMs', 'promptBuildMs', 'promptChars')}
                             for c in loop['calls']]},
        'policyId': POLICY_ID, 'parameterHash': parameter_hash(parameters),
        'toolFingerprint': tool_fp, 'memoryFingerprint': memory_fp,
        'detectorFingerprint': detector_fp, 'stateFingerprint': key,
        'boardFingerprint': built['boardFingerprint'],
        'strategyStoreFingerprint': strategy_store.fingerprint(),
        'caseStoreFingerprint': case_store.fingerprint(),
        'strategyVersions': {s['id']: s['version'] for s in summaries},
        'candidateCount': len(evidence['candidateOrder']),
        'reachableActionCount': len(evidence['rows']),
        'strategiesOffered': [s['id'] for s in summaries],
        'caseRefsAvailable': built['caseRefIds'],
        'caseRefsFetched': loop['caseRefsFetched'],
        'actionDetailsFetched': loop['actionDetailsFetched'],
        'retrieval': loop['retrieval'],
        'strategiesCited': bool(choice['strategies']),
        'blind': blind, 'excludedCaseIds': built['excludedCaseIds'],
        'board': evidence['board'], 'initialPrompt': built['prompt'], 'prompt': loop['prompt'],
        'rawText': loop['rawText'], 'rawTexts': [c['rawText'] for c in loop['calls']],
        'invalidAnswers': loop['invalidAnswers'],
        'observedResult': None,
    }
    if record:
        decision_cache.put(key, decision)
    return decision


def summarize_outcome(before_observation, after_observation, expectation=None, *, action=None):
    """One observed outcome of a single applied move (not a probability).

    Reports the goal-cleared delta and moves spent for ``action`` (echoed so the
    outcome stays attached to the move that produced it). Any successful move
    clears tiles and pulls in unknown refill colours, so the result is marked
    refill-dependent. The model's observable expectation is echoed for review.
    """
    def cleared(obs):
        return sum(g['cleared'] for g in obs['goals'])
    spent = before_observation['moves'] - after_observation['moves']
    return {
        'action': action,
        'rolloutsInterpreted': 1,
        'goalsClearedDelta': cleared(after_observation) - cleared(before_observation),
        'movesSpent': spent,
        'refillDependent': spent > 0,
        'expectation': expectation,
        'note': 'One applied move interpreted as a single outcome, not a probability.',
    }
