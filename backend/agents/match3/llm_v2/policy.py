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

from .. import special_use
from ..helpers import HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash
from ..llm_common.model import ClaudeModel, ModelError  # version-neutral runtime adapter
from ..llm_common import decision_memo as decision_cache  # version-neutral decision memo
from . import activated, claims, overlays, tools, detectors, verifiers
from . import prompt as prompt_module
from . import memory as memory_module

# v2.19: hard strategy prerequisites on engine facts (prerequisites.py).
# v2.20: combination vs. activation vs. chain as engine facts (special_use.py) in RULES, ACTIONS, TACTICS
# and details; explanations that call a non-combination a combo are refused like unproven goal claims.
# v2.21: every opportunity the facts show (special, disco, combo, blocker removed) is weighed on the same horizon;
# smaller certain credit wins only for a named stronger move or urgency; strategies show their human trade-offs
# (humanTradeoffs), hidden from decisions blind to their case.
POLICY_ID = 'llm-strategy-v2.21'
# Hand-written examples that seeded the stores. They stay in the files (learned
# memories and old runs reference them) but are not offered to the model.
SEED_CASE_SOURCES = ('strategy-doc',)
# Decisions recorded from a human player; their reasons are offered first (``strategy_context``).
HUMAN_CASE_SOURCES = ('human-episode',)
CASE_SUMMARY_CHARS = 120
HUMAN_CASE_SUMMARY_CHARS = 240  # a human reason in the player's own words
DESCRIPTION = ('LLM weighs named conditional strategies against read-only, '
               'engine-measured tool evidence to finish the level goals; '
               'compact context with bounded on-demand case and '
               'action retrieval; versioned strategies reference cases. Every '
               'legal action is reachable. Evaluation is deterministic and '
               'memo-backed with no model call per snapshot and no simulation.')

RULES_DIGEST = (
    'Match-3. Match 3+ to clear tiles; 4-line makes a rocket, 2x2 a propeller, '
    'T/L a TNT, 5-line a disco ball. Specials are colourless. Tapping a special, or '
    'swapping it with a tile, fires that special alone where it lands; only swapping '
    'two specials with each other combines them into one combined effect. A special '
    'that a blast reaches fires alone afterwards: a chain, not a combination. '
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


def _memory_fingerprint(strategy_store, case_store, overlay=None):
    """Store fingerprints, plus the prompt overlay's when the memory has one (unchanged otherwise)."""
    base = strategy_store.fingerprint() + ':' + case_store.fingerprint()
    return base + ':' + overlay.fingerprint if overlay else base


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


def _fingerprints(environment, parameters, model_config, strategy_store, case_store, active_tools=None,
                  overlay=None):
    tool_fp = tools.fingerprint(active_tools)
    memory_fp = _memory_fingerprint(strategy_store, case_store, overlay)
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
        'goalClaims', 'claimVerification', 'goalSummary', 'strategyVerification', 'strategyChecks',
        'missingMeasurement',
        'invalidAnswers', 'durationMs', 'modelCalls', 'caseRefsFetched', 'actionDetailsFetched', 'stateFingerprint',
        'boardFingerprint')}
    return result


def recommend_llm_v2(environment, parameters=None, *, model_config=None, memory=None, active_tools=None):
    parameters = load_parameters() if parameters is None else parameters
    active_tools = activated.load(memory) if active_tools is None else active_tools
    evidence = tools.collect(environment, parameters, active_tools=active_tools)
    strategy_store, case_store = _stores(memory)
    model_config = model_config or ClaudeModel().config()
    tool_fp, memory_fp, detector_fp, key = _fingerprints(
        environment, parameters, model_config, strategy_store, case_store, active_tools, overlays.load(memory))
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


def recommendation_for_decision(environment, decision, parameters=None, *, memory=None, active_tools=None):
    """Snapshot recommendation that is guaranteed to describe ``decision``.

    Used when committing an explicit model move: it uses the decision's OWN model
    configuration (so a non-default model/timeout cannot turn into a memo miss)
    and surfaces the decision even if it was not memoised.
    """
    result = recommend_llm_v2(environment, parameters, model_config=decision['modelConfig'], memory=memory,
                              active_tools=active_tools)
    if result['decisionSource'] != 'llm' or result['preferredAction'] != decision['action']:
        _surface_llm(result, decision)
    return result


def _provenances(strategy):
    """The provenance of a strategy and of each of its recorded changes (refinements record their own)."""
    found = [strategy.get('provenance')] + [entry.get('provenance') for entry in strategy.get('changeLog') or []]
    return [p for p in found if isinstance(p, dict)]


def _case_source(case_store, case_id):
    return case_store.source(case_id)


def strategy_origin(strategy, case_store, exclude_ids=()):
    """Where a strategy's reasoning comes from, as shown to the Player (no source ids).

    ``origin`` is ``human`` when the strategy or one of its revisions was written from a
    human player's stated or inferred reasoning (``basis``), else its recorded origin
    (``self-play``) or ``unrecorded`` (hand-written seeds). ``humanCases`` counts the
    supporting human cases it references that this decision may see.
    """
    found = _provenances(strategy)
    human = next((p for p in found if p.get('origin') == 'human'), None)
    out = {'origin': 'human' if human else (found[0].get('origin') if found and found[0].get('origin')
                                             else 'unrecorded')}
    if human and human.get('reason'):
        out['basis'] = human['reason']
    supporting = sum(1 for ref in strategy['caseRefs'] if ref['tag'] == 'supporting' and ref['id'] not in exclude_ids
                     and _case_source(case_store, ref['id']) in HUMAN_CASE_SOURCES)
    if supporting:
        out['humanCases'] = supporting
    return out


def human_tier(origin):
    """Offer order of human reasoning: 0 written from it, 1 supported by a human case, 2 neither."""
    return 0 if origin['origin'] == 'human' else 1 if origin.get('humanCases') else 2


def derived_strategy_ids(strategy_store, case_ids, *, board=None, episode=None, step=None, log=None):
    """Strategies learned from ONE decision, which a decision blind to it must not see.

    A strategy is derived when it references one of ``case_ids`` (the cases of that
    decision) or when its provenance, or that of a revision, names the same board, the same
    episode step or the same game-log step.
    """
    def same(p):
        return (bool(board) and p.get('stateFingerprint') == board
                or episode is not None and p.get('episode') == episode and p.get('step') == step
                or bool(log) and bool(p.get('log')) and _same_log(p['log'], log) and p.get('step') == step)
    case_ids = set(case_ids)
    return sorted(s['id'] for s in strategy_store.strategies()
                  if any(r['id'] in case_ids for r in s['caseRefs']) or any(same(p) for p in _provenances(s)))


def _same_log(a, b):
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (TypeError, OSError):
        return False


def _ordered_refs(summary, case_store, exclude_ids):
    """A strategy's offerable case refs: human cases first, then supporting before other tags."""
    refs = []
    for ref in summary['caseRefs']:
        source = _case_source(case_store, ref['id'])
        if ref['id'] in exclude_ids or source is None or source in SEED_CASE_SOURCES:
            continue
        refs.append((source not in HUMAN_CASE_SOURCES, ref['tag'] != 'supporting', len(refs), ref, source))
    return [(ref, source) for *_, ref, source in sorted(refs, key=lambda item: item[:3])]


def strategy_context(evidence, strategy_store, case_store, parameters, *, exclude_ids=(), exclude_strategies=()):
    """Compact applicable strategies with bounded case-ref one-liners, human reasoning first.

    Returns ``(summaries, offered_case_ids)``. Only offered ids can be fetched on
    demand; excluded ids (blind training), hand-written seed examples and
    unresolvable refs are omitted, and so are ``exclude_strategies`` (strategies
    learned from the decision being made blind, ``derived_strategy_ids``). Each
    strategy carries ``verification``: the per-action check of its mechanics on THIS
    board, or ``"unverified"``, and its ``origin`` (``strategy_origin``).

    Order and places: strategies written from human reasoning come first, then those a
    human case supports, then the rest (``human_tier``); within a tier those whose
    mechanics hold on this board go first. When more apply than ``strategy_limit``,
    human tiers keep all but one place and the remaining places are drawn per board, so
    every hypothesis is still offered on some boards. Case refs are dealt one per
    strategy in that order (human cases of each strategy first) up to ``case_ref_limit``.
    """
    t = parameters['thresholds']
    skip = set(exclude_strategies)
    applicable = [s for s in strategy_store.applicable(evidence) if s['id'] not in skip]
    hidden = set(exclude_ids)
    for strategy in applicable:  # copies: a blind decision never sees the trade-off of an excluded case
        if strategy.get('tradeoffs'):
            strategy['tradeoffs'] = [t for t in strategy['tradeoffs'] if t['caseId'] not in hidden]
    checks = {s['id']: verifiers.strategy_view(evidence, s) for s in applicable}
    origins = {s['id']: strategy_origin(s, case_store, exclude_ids) for s in applicable}

    def draw(strategy):
        return hashlib.sha256(f'{evidence["tieBreakSeed"]}|{strategy["id"]}'.encode()).hexdigest()

    def order(strategy):
        return human_tier(origins[strategy['id']]), verifiers.priority(checks[strategy['id']]), draw(strategy)
    applicable.sort(key=order)
    places = int(t['strategy_limit'])
    if len(applicable) > places:
        human = [s for s in applicable if human_tier(origins[s['id']]) < 2]
        kept = human[:places - 1] if len(human) < len(applicable) else human[:places]
        kept_ids = {s['id'] for s in kept}
        drawn = sorted((s for s in applicable if s['id'] not in kept_ids),
                       key=lambda s: (verifiers.priority(checks[s['id']]), draw(s)))
        chosen = kept_ids | {s['id'] for s in drawn[:places - len(kept)]}
        applicable = [s for s in applicable if s['id'] in chosen]
    summaries = [{**s, 'origin': origins[s['id']], 'verification': checks[s['id']]}
                 for s in strategy_store.compact_summaries(applicable)]
    candidates = [_ordered_refs(summary, case_store, exclude_ids) for summary in summaries]
    limit, offered = int(t['case_ref_limit']), []
    for depth in range(max((len(c) for c in candidates), default=0)):
        for refs in candidates:
            if depth < len(refs) and refs[depth][0]['id'] not in offered and len(offered) < limit:
                offered.append(refs[depth][0]['id'])
    for summary, refs in zip(summaries, candidates):
        shown = []
        for ref, source in refs:
            if ref['id'] in offered:
                shown.append({'id': ref['id'], 'tag': ref['tag'], 'source': source,
                              'summary': case_line(case_store.get(ref['id']))})
        summary['caseRefs'] = shown
    return summaries, offered


def case_line(case):
    """One-line case summary: a human case keeps the player's own words (not a later reading of them)."""
    rationale = case.get('rationale') or {}
    human = (case.get('provenance') or {}).get('source') in HUMAN_CASE_SOURCES \
        or rationale.get('originalAuthor') == 'human'
    keys = ('original', 'inferred') if human else ('inferred', 'original')
    texts = [rationale.get(k) for k in keys] + [case.get('decisionImpact')]
    text = next((t.strip() for t in texts if isinstance(t, str) and t.strip()), '')
    return text[:HUMAN_CASE_SUMMARY_CHARS if human else CASE_SUMMARY_CHARS]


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


def _default_render(evidence, strategies, *, rounds_left, items_per_round, retrieved, overlay=None):
    return prompt_module.build(evidence, strategies, RULES_DIGEST, rounds_left=rounds_left,
                               items_per_round=items_per_round, retrieved=retrieved, overlay=overlay)


def _render_with(overlay):
    """The agent's own renderer with the memory's Player overlay fixed for every round."""
    def render(evidence, strategies, *, rounds_left, items_per_round, retrieved):
        return _default_render(evidence, strategies, rounds_left=rounds_left, items_per_round=items_per_round,
                               retrieved=retrieved, overlay=overlay)
    return render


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
                 *, render=None, details=None, blocked_ids=()):
    """The bounded decision loop shared by ``decide`` and the comparison harness.

    ``blocked_ids`` (training only, ``llm_v2_counterfactual``) are legal action ids that
    this decision may neither choose nor retrieve; every other id keeps its number.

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
    legal_ids = set(range(len(evidence['rows']))) - set(blocked_ids)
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
            named = {c['actionId'] for c in parsed['strategyChecks'] if type(c.get('actionId')) is int} - {index}
            verification = claims.verify(parsed, tools.goal_effect(evidence, index), evidence['board']['activeGoals'],
                                         special=tools.special_use_fact(evidence, index),
                                         special_kinds={i: evidence['rows'][i]['specialUse'] for i in named})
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
                                            'specials': special_use.describe(
                                                verification['specialUse'], verification['specialUse']['chained']),
                                            'instruction': 'Your last answer was not accepted. Correct its goal '
                                                           'claims, what it says about combining specials, and its '
                                                           'text, or choose another action.'}}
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
        details, rejected = details_fn(evidence, [i for i in request['actions'] if i not in blocked_ids], limit=items)
        rejected = rejected + [i for i in request['actions'] if i in blocked_ids]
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
                 exclude_case_ids=(), episode=None, step=None, memory=None, active_tools=None, overlay=None):
    """Expose the exact evidence, applicable strategies, case refs and initial prompt.

    ``blind=True`` excludes every case recorded for THIS board state or for the
    same recorded episode step, and every strategy learned from that decision
    (``derived_strategy_ids``), so a training or held-out decision is blind to the
    recorded move's own case-specific evidence and to rules written from it.
    ``active_tools`` defaults to the set of ``memory``, ``overlay`` to its prompt overlay
    (``overlays.py``).
    """
    parameters = load_parameters() if parameters is None else parameters
    active_tools = activated.load(memory) if active_tools is None else active_tools
    overlay = overlays.load(memory) if overlay is None else overlay
    tool_start = time.monotonic()
    evidence = tools.collect(environment, parameters, active_tools=active_tools)
    tool_ms = round((time.monotonic() - tool_start) * 1000)
    strategy_store, case_store = _stores(memory)
    model_config = model_config or ClaudeModel().config()
    _, _, _, key = _fingerprints(environment, parameters, model_config, strategy_store, case_store, active_tools,
                                 overlay)
    board_fp = board_fingerprint(environment)
    exclude, derived = set(exclude_case_ids), []
    if blind:
        own = {c['id'] for c in case_store.for_state(board_fp, episode=episode, step=step)}
        exclude |= own
        derived = derived_strategy_ids(strategy_store, own, board=board_fp, episode=episode, step=step)
    summaries, offered = strategy_context(evidence, strategy_store, case_store, parameters,
                                          exclude_ids=exclude, exclude_strategies=derived)
    t = parameters['thresholds']
    text = prompt_module.build(evidence, summaries, RULES_DIGEST, rounds_left=int(t['retrieval_rounds']),
                               items_per_round=int(t['retrieval_items']), overlay=overlay)
    return {'evidence': evidence, 'strategies': summaries, 'caseRefIds': offered, 'overlay': overlay,
            'prompt': text, 'strategyStore': strategy_store, 'caseStore': case_store,
            'stateFingerprint': key, 'boardFingerprint': board_fp, 'blind': blind,
            'excludedCaseIds': sorted(exclude), 'excludedStrategies': derived, 'toolMs': tool_ms,
            'strategyGate': strategy_gate(evidence, strategy_store)}


def strategy_gate(evidence, strategy_store):
    """Engine facts and the strategies held back by unmet hard prerequisites (for logs and audits)."""
    held = [e for e in strategy_store.gate(evidence)['excluded'] if e['reason'] == 'prerequisites']
    return {'facts': evidence.get('facts'), 'heldByPrerequisites': held}


def decide(environment, parameters=None, *, model=None, model_config=None, record=True, blind=False,
           exclude_case_ids=(), episode=None, step=None, memory=None, active_tools=None):
    """Run the bounded decision loop and return a validated decision record.

    ``memory`` selects the strategy/case memory (``None`` = shipped baseline; a
    memory version directory or a learning-run directory, see ``memory.py``).
    ``active_tools`` is the run's automatically activated tool set. A game loads it
    once and passes it here, so it cannot change between moves (default: the set of ``memory``).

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
    active_tools = activated.load(memory) if active_tools is None else active_tools
    built = build_prompt(environment, parameters, model_config=model_config, blind=blind,
                         exclude_case_ids=exclude_case_ids, episode=episode, step=step, memory=memory,
                         active_tools=active_tools)
    evidence, summaries = built['evidence'], built['strategies']
    strategy_store, case_store = built['strategyStore'], built['caseStore']
    legal = evidence['_legalActions']
    if not legal:
        raise ValueError('No legal move to decide.')
    strategy_ids = {s['id'] for s in strategy_store.strategies()}
    loop = run_decision(evidence, summaries, built['caseRefIds'], case_store, strategy_ids,
                        parameters, model, render=_render_with(built['overlay']))
    choice = loop['choice']
    chosen_row = evidence['rows'][choice['actionId']]
    action = chosen_row['action']
    if action not in legal:
        raise ValueError('Model chose an action that is not legal.')
    tool_fp, memory_fp, detector_fp, key = _fingerprints(
        environment, parameters, model_config, strategy_store, case_store, active_tools, built['overlay'])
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
        'strategyChecks': verifiers.for_checks(evidence, {s['id']: strategy_store.get(s['id']) for s in summaries},
                                               choice.get('strategyChecks') or []),
        'strategyOrigins': {s['id']: s['origin'] for s in summaries},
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
        'strategyGate': built['strategyGate'],
        'caseRefsAvailable': built['caseRefIds'],
        'caseRefsFetched': loop['caseRefsFetched'],
        'actionDetailsFetched': loop['actionDetailsFetched'],
        'retrieval': loop['retrieval'],
        'strategiesCited': bool(choice['strategies']),
        'blind': blind, 'excludedCaseIds': built['excludedCaseIds'],
        'excludedStrategies': built['excludedStrategies'],
        'board': evidence['board'], 'initialPrompt': built['prompt'], 'prompt': loop['prompt'],
        'rawText': loop['rawText'], 'rawTexts': [c['rawText'] for c in loop['calls']],
        'invalidAnswers': loop['invalidAnswers'],
        'observedResult': None,
        **({'promptOverlay': built['overlay'].describe()} if built['overlay'] else {}),
        **tools.active_tools_record(evidence),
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
