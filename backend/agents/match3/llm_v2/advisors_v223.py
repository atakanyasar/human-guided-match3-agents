"""Experimental advisor decision flow ``llm-strategy-v2.23`` (opt-in; v2.22 stays as it is).

Same three roles as v2.22 (``advisors.py``): a short-term and a long-term advisor propose
candidate moves independently, then the Player chooses ANY legal action through the
unchanged v2 decision loop (``policy.run_decision``: retrieval, legality, goal-claim and
special-use checks). What changes is what every role sees, all of it taken from evidence the
tools already compute on the visible board (no new mechanic, no simulation, no refill read):

``MOVE_FACTS`` (advisors and Player)
    Per move, only where it says something ACTIONS does not: goal ``credit`` kept apart from
    ``reach`` (cells and obstacles a blast touches; for a random effect this is one sampled
    realization, never credit); a compact ``rocket`` plan with its distinct target identities,
    timing (made now / one more move first) and whether a one-swap shift exists; and the
    ``opportunities`` it keeps, breaks, cashes or forms: ready special pairs, specials it spends
    or chains, specials at risk, created specials after the known fall, new adjacent pairs and
    disco (XX.XX) gaps opened or broken. ``readyPairs`` lists the pairs a swap can combine now.
``HUMAN_TRADEOFFS`` (advisors and Player)
    The human trade-offs of the offered strategies (already blind-filtered), so the short-term
    advisor sees them too; the long-term advisor and the Player also keep them in STRATEGIES.
``SUGGESTIONS`` (Player, replaces v2.22's ``ADVICE``)
    Each move any advisor proposed appears ONCE, in actionId order, with the same full engine
    facts for every suggestion and the advisors' notes keyed by horizon. The Player reviews each
    suggestion on its own facts (``suggestionReview``) before comparing; the prompt says that how
    many advisors or notes name a move is not evidence. Nothing is ranked, merged into a score or
    marked as agreed.

Nothing here is tuned to a case: every field is computed the same way for every board.
"""
import json

from .. import special_use
from ..llm_common.model import ModelError
from . import advisors as v222
from . import claims, overlays, policy, tactics, tools, verifiers
from . import prompt as prompt_module

POLICY_ID = 'llm-strategy-v2.23'
PREVIOUS_POLICY_ID = v222.POLICY_ID
BASE_POLICY_ID = v222.BASE_POLICY_ID  # the default player whose loop and payload this flow reuses
ROLES = v222.ROLES
ADVISOR_FINAL = v222.ADVISOR_FINAL
MAX_TARGETS_SHOWN = 8
MAX_REVIEW = 2 * v222.MAX_CANDIDATES
RANDOM_CODES = ('random-target', 'random-conversion')
DESCRIPTION = ('Experimental: v2.22 advisors and Player with engine move facts (credit apart from reach, rocket '
               'targets, timing and shifts, opportunities kept, broken or formed), human trade-offs for every role, '
               'and each suggested move shown once with the same facts and reviewed on its own.')

FACTS_LEGEND = (
    'Engine facts per move, in actionId order, only where they add to ACTIONS. A move without an entry keeps every '
    'special and ready pair, has the exact goal credit ACTIONS shows and no rocket plan. '
    'credit: goal credit of the first wave (status exact, atLeast = a guaranteed minimum, or unknown = random; '
    'unknown is neither zero nor a gain); afterFallAtLeast = guaranteed total after visible tiles fall. '
    'reach: cells cleared and obstacles touched; it is NOT goal credit, and with basis "one random realization" it '
    'is one sample of a random effect, not a guarantee. '
    'rocket: a rocket this move makes now (now) or that one more move would make (prep, with followUp moves): reach '
    '= distinct obstacles it can hit when fired later, targets = their identities (cell:row,col or a grouped '
    'obstacle), shiftable = a legal one-swap shift to another line exists before firing, refillDependent = the plan '
    'needs unknown refills, visibleFall = it comes from tiles falling into place. '
    'opportunities: cashes = ready pairs this move combines; breaks = ready pairs it spends or moves apart; atRisk = '
    'pairs or specials kept only in some random outcomes or not measurable; chained = specials its blast sets off '
    'alone; creates = specials made, at their cell after the known fall; formsPair = two specials adjacent after the '
    'move that a later swap could combine (refills may still move them); discoOpens / discoBreaks = XX.XX light-ball '
    'gaps it opens or breaks (status as in TACTICS); unknown = not measurable for this move.'
)
TRADEOFFS_LEGEND = (
    'What human players gave up for an opportunity under a strategy, with the real sizes, from other boards: reuse '
    'the reasoning, never the coordinates. Advice to weigh, not an order.'
)
SUGGESTIONS_LEGEND = (
    'Every move an advisor proposed, once, in actionId order. Each has the same engine facts (facts) and the advisor '
    'notes keyed by horizon (shortTerm: direct progress, opening, urgency, specials now; longTerm: strategies, future '
    'combination, disco and rocket potential, preparation, opportunity loss, risk). Notes are advisor text and can be '
    'wrong; factCheck flags text the engine does not support and says nothing about the value of the move. How many '
    'notes a move has, and their length, are not evidence. unavailable names an advisor that gave no usable answer.'
)
ADVISOR_COMMON = (
    v222.ADVISOR_COMMON + " MOVE_FACTS adds per-move engine facts (see its legend): goal credit apart from reach, "
    "rocket targets, timing and shifts, and the ready pairs, specials and disco gaps a move keeps, breaks, cashes or "
    "forms. HUMAN_TRADEOFFS are what human players gave up for an opportunity. Never read reach as goal credit."
)
SHORT_TERM_ROLE = (
    v222.SHORT_TERM_ROLE + " Check in MOVE_FACTS what each candidate cashes, spends or breaks, and whether its credit "
    "is exact, a minimum or unknown."
)
LONG_TERM_ROLE = (
    v222.LONG_TERM_ROLE + " Use MOVE_FACTS for rocket targets, timing and shifts and for the pairs and disco gaps a "
    "move keeps, breaks or forms; use HUMAN_TRADEOFFS for what players gave up for such opportunities."
)
ADVISOR_OUTPUT = v222.ADVISOR_OUTPUT
ROLE_TEXT = {'shortTerm': SHORT_TERM_ROLE, 'longTerm': LONG_TERM_ROLE}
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
    "SUGGESTIONS lists each move an advisor proposed, once, with the same facts. First review EVERY suggestion on its "
    "own facts in \"suggestionReview\": what it earns now (credit, not reach), what it keeps, breaks, cashes or sets "
    "up, and what is uncertain. Then compare the suggestions with each other and with the rest of ACTIONS. How many "
    "advisors or notes name a move is not evidence: never count them. A move only one horizon named can be the right "
    "one, and you may choose ANY actionId, suggested or not. A guaranteed result is not better because it is "
    "guaranteed, and an unknown result is uncertain, not zero.\n"
    "1. " + prompt_module.strategy_task('STRATEGIES') + verifiers.VERIFICATION_TASK + "\n"
    "2. " + prompt_module.COMPARE_TASK + "\n"
    "3. If a missing fact about an action could change the choice, reply instead with "
    '{"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}} '
    "to get full evidence (RETRIEVAL shows the budget; at 0 you must decide).\n"
    "4. " + prompt_module.TIE_TASK + " Cite only strategy ids that decided it, or none.\n"
    + claims.GOAL_TASK + "\n" + claims.MEASUREMENT_TASK + "\n"
    "To decide, return a single JSON object and nothing else:\n"
    '{"suggestionReview": [{"actionId": <suggested actionId>, "assessment": "<its facts: credit now, what it keeps, '
    'breaks, cashes or sets up, what is uncertain>"}], '
    '"strategyChecks": [<see STRATEGY_CHECKS>], "actionId": <integer from ACTIONS>, "strategies": ["<strategy id>", ...], '
    '"rationale": "<one or two sentences: why this move over the alternatives, or that they are tied, with coordinates>", '
    '"goalClaims": [<see GOAL CLAIMS>], '
    '"expectation": {"observable": "<what to watch for>", "conditions": "<when it holds>"}, '
    '"consideredActions": [{"actionId": <integer>, "reason": "<short reason>"}]} '
    '(suggestionReview: one entry per suggested move; consideredActions: up to ' + str(v222.MAX_CONSIDERED) + ' '
    'genuinely competitive actions you weighed, suggested or not, the chosen one included)'
)
FIXED_TEXTS = (FACTS_LEGEND, TRADEOFFS_LEGEND, SUGGESTIONS_LEGEND, v222.STRATEGY_NOTE)
TASK_TEXTS = (PLAYER_TASK, ADVISOR_COMMON, ADVISOR_OUTPUT, SHORT_TERM_ROLE, LONG_TERM_ROLE)

sha_text = v222.sha_text


# --- engine facts per move ----------------------------------------------------------------

def _nonzero(delta):
    return {k: v for k, v in (delta or {}).items() if v}


def credit_and_reach(evidence, index):
    """``(credit, reach)`` of one move: goal credit with its certainty, and what the blast touches (not credit)."""
    effect = tools.goal_effect(evidence, index)
    first, cascade = effect['firstWave'], effect['knownCascade']
    codes = sorted({u['code'] for u in effect.get('uncertainty') or [] if isinstance(u, dict) and u.get('code')})
    if first.get('certainty') in (None, 'unknown') or first.get('goalDelta') is None:
        credit = {'status': 'unknown', 'because': [c for c in codes if c != 'unknown-refill'] or ['random']}
    else:
        credit = {'status': 'exact' if first['certainty'] == 'exact' else 'atLeast',
                  'firstWave': _nonzero(first['goalDelta'])}
        later = _nonzero(cascade.get('goalDelta')) if cascade.get('goalDelta') is not None else None
        if later is not None and later != credit['firstWave']:
            credit['afterFallAtLeast'] = later
    signals = ((evidence['rows'][index].get('detectors') or {}).get('immediate_effect') or {}).get('signals') or {}
    random = bool(set(codes) & set(RANDOM_CODES))
    reach = {'clearedCells': signals.get('immediateClearCount'), 'obstacleContacts': signals.get('obstacleContacts'),
             'basis': 'one random realization' if random else 'fixed first wave'}
    return credit, reach


def rocket_view(row):
    """Compact rocket plan of one row: targets, timing and shifts (no verdict or comparison fields)."""
    plan, out = row['rocketPlan'], {}

    def targets(ids):
        shown = list(ids)[:MAX_TARGETS_SHOWN]
        return {'targets': shown, **({'moreTargets': len(ids) - len(shown)} if len(ids) > len(shown) else {})}
    if plan.get('createsRocketNow'):
        out['now'] = {'reach': plan['immediateRocketReach'], **targets(plan.get('immediateTargets') or []),
                      'timing': 'made by this move; fire it on a later turn',
                      'shiftable': bool(plan.get('immediateRepositionable'))}
    if plan.get('preparesRocket'):
        out['prep'] = {'reach': plan['preparedRocketReach'], **targets(plan.get('preparedTargets') or []),
                       'timing': 'one more move makes it; fire it after that',
                       'followUp': (plan.get('followupActions') or [])[:2],
                       'shiftable': bool(plan.get('preparationRepositionable')),
                       'refillDependent': bool(plan.get('preparationRefillDependent')),
                       'visibleFall': bool(plan.get('fallEnabled'))}
    return out


def ready_pairs(evidence):
    """Pairs of adjacent specials a swap can combine now: ``[{'cells', 'label', 'actionIds'}]``."""
    found = {}
    for index, row in enumerate(evidence['rows']):
        use = row.get('specialUse') or {}
        if use.get('kind') != special_use.COMBINATION:
            continue
        cells = tuple(sorted(tuple(s['at']) for s in use['specials']))
        entry = found.setdefault(cells, {'cells': cells, 'actionIds': [],
                                         'label': '+'.join(special_use.label(s) for s in
                                                           sorted(use['specials'], key=lambda s: s['at']))})
        entry['actionIds'].append(index)
    return [found[k] for k in sorted(found)]


def _adjacent(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def opportunity_view(evidence, index, pairs):
    """What one move keeps, breaks, cashes or forms (one engine step, the cheap tactical form); {} = keeps all."""
    row = evidence['rows'][index]
    change = evidence['_sensor'].tactical_evidence(row['action'], full=False)
    if not change['supported']:
        return {'unknown': change.get('missingInput') or 'not measurable'}
    specials = change['specials']
    used = {tuple(s['from']) for s in specials['uses']}
    kept = {tuple(s['from']): (tuple(s['at']) if s.get('at') else None) for s in specials['keeps']}
    known = change.get('settledBoard') == 'known'
    out: dict = {'cashes': [], 'breaks': [], 'atRisk': []}
    if not known:  # a random target: only the specials every outcome spends are certain
        out['unknown'] = 'board after a random target: what is kept, created or opened is not measured'
    for pair in pairs:
        a, b = pair['cells']
        if index in pair['actionIds']:
            out['cashes'].append(pair['label'])
        elif a in used or b in used:
            out['breaks'].append(pair['label'] + ' (spent)')
        elif known and kept.get(a) and kept.get(b):
            if not _adjacent(kept[a], kept[b]):
                out['breaks'].append(pair['label'] + ' (moved apart)')
        else:
            out['atRisk'].append(pair['label'])
    out['atRisk'] += [f'{special_use.label({"type": s["type"], "at": s["from"]})} kept in {s["keptIn"]}/{s["of"]}'
                      for s in specials['atRisk']]
    out['chained'] = [special_use.label(s) for s in change.get('chained') or []]
    out['creates'] = [special_use.label(s) + (' (known cascade)' if s.get('source') == 'cascade' else '')
                      for s in specials['creates']]
    if known:
        pair_cells = {p['cells'] for p in pairs}
        after = [(s['type'], tuple(s['at']), None) for s in specials['creates']] + \
                [(s['type'], tuple(s['at']), tuple(s['from'])) for s in specials['keeps'] if s.get('at')]
        forms = []
        for i, first in enumerate(after):
            for second in after[i + 1:]:
                if not _adjacent(first[1], second[1]):
                    continue
                if first[2] and second[2] and tuple(sorted((first[2], second[2]))) in pair_cells:
                    continue  # an existing ready pair that stays together is kept, not formed
                forms.append('+'.join(special_use.label({'type': t, 'at': list(c)}) for t, c, _ in (first, second)))
        out['formsPair'] = forms
    out['discoOpens'] = [{k: v for k, v in shape.items() if k in ('colour', 'gap', 'status', 'was')}
                         for shape in tactics._usable(change)[:tactics.MAX_SHAPES_SHOWN]]
    out['discoBreaks'] = [{k: v for k, v in shape.items() if k in ('colour', 'gap', 'status', 'now')}
                          for shape in change['shapes']['breaks'][:tactics.MAX_SHAPES_SHOWN]]
    return {k: v for k, v in out.items() if v}


def move_facts(evidence, index, pairs, *, full=False):
    """MOVE_FACTS entry of one move (without ``actionId``); {} when it adds nothing to ACTIONS.

    ``full`` (SUGGESTIONS): always credit, reach and the engine summary, plus the random-target
    distribution and blast-only means of the full tactical form.
    """
    row = evidence['rows'][index]
    credit, reach = credit_and_reach(evidence, index)
    facts = {}
    if full or credit['status'] != 'exact':
        facts.update(credit=credit, reach=reach)
    if full:
        facts['measured'] = claims.goal_summary(tools.goal_effect(evidence, index),
                                                evidence['board']['activeGoals'])['text']
    rocket = rocket_view(row)
    if rocket:
        facts['rocket'] = rocket
    opportunities = opportunity_view(evidence, index, pairs)
    if opportunities:
        facts['opportunities'] = opportunities
    if full:
        change = evidence['_sensor'].tactical_evidence(row['action'])
        if change['supported']:
            compact = tactics.compact(change)
            facts.update({k: compact[k] for k in ('random', 'blastOnly') if k in compact})
    return facts


def move_facts_block(evidence, pairs=None):
    pairs = ready_pairs(evidence) if pairs is None else pairs
    moves = []
    for index in range(len(evidence['rows'])):
        facts = move_facts(evidence, index, pairs)
        if facts:
            moves.append({'actionId': index, **facts})
    return {'legend': FACTS_LEGEND, 'readyPairs': [p['label'] for p in pairs], 'moves': moves}


def human_tradeoffs(strategies):
    """``HUMAN_TRADEOFFS`` of the offered strategy summaries (already filtered for blind decisions)."""
    found = [{'strategy': s['id'], 'tradeoffs': s['humanTradeoffs']} for s in strategies if s.get('humanTradeoffs')]
    return {'legend': TRADEOFFS_LEGEND, 'strategies': found} if found else None


# --- prompts --------------------------------------------------------------------------------

def _with_facts(body, facts, tradeoffs, before):
    """``body`` with MOVE_FACTS / HUMAN_TRADEOFFS (and nothing else changed) inserted before key ``before``."""
    out, placed = {}, False
    for key, value in body.items():
        if key == before and not placed:
            out['MOVE_FACTS'] = facts
            if tradeoffs:
                out['HUMAN_TRADEOFFS'] = tradeoffs
            placed = True
        out[key] = value
    if not placed:
        out['MOVE_FACTS'] = facts
        if tradeoffs:
            out['HUMAN_TRADEOFFS'] = tradeoffs
    return out


def advisor_payload(role, evidence, strategies, rules_digest=policy.RULES_DIGEST, *, notice=None):
    body = v222.advisor_payload(role, evidence, strategies, rules_digest)
    anchor = 'STRATEGY_NOTE' if role == 'longTerm' else None
    body = _with_facts(body, move_facts_block(evidence), human_tradeoffs(strategies), anchor)
    if notice:
        body['INVALID_ANSWER'] = notice
    return body


def advisor_prompt(role, evidence, strategies, *, notice=None):
    body = advisor_payload(role, evidence, strategies, notice=notice)
    return (ADVISOR_COMMON + '\n' + ROLE_TEXT[role] + '\n' + ADVISOR_OUTPUT + '\n\n'
            + json.dumps(body, separators=(',', ':'), default=str))


def suggestions_view(evidence, records, pairs=None):
    """``SUGGESTIONS``: each proposed move once, in actionId order, same facts for all, notes keyed by horizon."""
    pairs = ready_pairs(evidence) if pairs is None else pairs
    notes, unavailable = {}, []
    for role in ROLES:
        record = records.get(role) or {}
        if record.get('status') != 'answered':
            unavailable.append(role)
            continue
        for item in record['candidates']:
            note = {'reasoning': item['reasoning'], **({'uncertainty': item['uncertainty']}
                                                       if item.get('uncertainty') else {}),
                    **({'factCheck': item['factCheck']} if item.get('factCheck') else {})}
            notes.setdefault(item['actionId'], {})[role] = note
    moves = [{'actionId': i, 'action': evidence['rows'][i]['action'],
              'facts': move_facts(evidence, i, pairs, full=True), 'notes': notes[i]} for i in sorted(notes)]
    return {'legend': SUGGESTIONS_LEGEND, **({'unavailable': unavailable} if unavailable else {}), 'moves': moves}


def player_payload(evidence, strategies, suggestions, *, rounds_left, items_per_round, retrieved=None,
                   facts=None, rules_digest=policy.RULES_DIGEST):
    base = prompt_module.payload(evidence, strategies, rules_digest, rounds_left=rounds_left,
                                 items_per_round=items_per_round, retrieved=retrieved)
    body = _with_facts(base, facts if facts is not None else move_facts_block(evidence), human_tradeoffs(strategies),
                       'STRATEGY_CHECKS')
    out = {}
    for key, value in body.items():
        if key == 'RETRIEVAL':
            out['SUGGESTIONS'] = suggestions
        out[key] = value
    return out


def player_render(suggestions, overlay=None, facts=None):
    def render(evidence, strategies, *, rounds_left, items_per_round, retrieved):
        body = player_payload(evidence, strategies, suggestions, rounds_left=rounds_left,
                              items_per_round=items_per_round, retrieved=retrieved, facts=facts)
        return PLAYER_TASK + overlays.block('player', overlay) + '\n\n' + json.dumps(
            body, separators=(',', ':'), default=str)
    return render


def suggestion_review(raw_text, suggested_ids):
    """The Player's ``suggestionReview`` (suggested ids only, bounded, never fatal) and its coverage."""
    try:
        choice = prompt_module._extract_json(raw_text)
    except (ValueError, TypeError):
        choice = None
    items = choice.get('suggestionReview') if isinstance(choice, dict) else None
    out, seen = [], set()
    for item in items if isinstance(items, list) else []:
        given = item.get('actionId') if isinstance(item, dict) else None
        if type(given) is int and given in suggested_ids and given not in seen and len(out) < MAX_REVIEW:
            seen.add(given)
            out.append({'actionId': given, 'assessment': v222._bounded(item.get('assessment'))})
    return out, {'reviewed': len(seen), 'suggested': len(suggested_ids),
                 'missing': sorted(set(suggested_ids) - seen)}


# --- the decision -----------------------------------------------------------------------------

def run_player(evidence, strategies, offered, case_store, strategy_ids, parameters, model, suggestions, *,
               overlay=None, facts=None):
    loop = policy.run_decision(evidence, strategies, offered, case_store, strategy_ids, parameters, model,
                               render=player_render(suggestions, overlay, facts), details=tools.player_details)
    loop['consideredActions'] = v222.considered_actions(loop['rawText'], set(range(len(evidence['rows']))))
    loop['suggestionReview'], loop['reviewCoverage'] = suggestion_review(
        loop['rawText'], {m['actionId'] for m in suggestions['moves']})
    return loop


def decide_case(evidence, strategies, offered, case_store, strategy_ids, parameters, models, *, overlay=None,
                previous=None, on_progress=None, before_player=None):
    """As ``advisors.decide_case``, with v2.23 prompts; same arguments, result keys and exceptions."""
    records = {}
    for role in ROLES:
        old = (previous or {}).get(role)
        if old and old.get('status') in ADVISOR_FINAL and old.get('modelConfig') == models[role].config() \
                and old.get('promptSha256') == sha_text(advisor_prompt(role, evidence, strategies)):
            records[role] = {**old, 'reused': True}
        else:
            try:
                records[role] = v222.run_advisor(role, evidence, strategies, strategy_ids, models[role],
                                                 prompt_fn=advisor_prompt)
            except ModelError as exc:
                exc.advisors = {**records, role: getattr(exc, 'advisorRecord', None)}
                raise
        if on_progress:
            on_progress({'advisors': dict(records)})
    pairs = ready_pairs(evidence)
    facts = move_facts_block(evidence, pairs)
    suggestions = suggestions_view(evidence, records, pairs)
    t = parameters['thresholds']
    initial = player_render(suggestions, overlay, facts)(evidence, strategies, rounds_left=int(t['retrieval_rounds']),
                                                          items_per_round=int(t['retrieval_items']), retrieved=None)
    if before_player:
        before_player(initial)
    try:
        loop = run_player(evidence, strategies, offered, case_store, strategy_ids, parameters, models['player'],
                          suggestions, overlay=overlay, facts=facts)
    except (ModelError, ValueError) as exc:
        exc.advisors = records
        exc.advice = suggestions
        raise
    return {'advisors': records, 'advice': suggestions, 'playerInitialPrompt': initial, 'player': loop,
            'chosenFrom': v222.chosen_from(loop['choice']['actionId'], records)}


def player_record(evidence, loop, strategy_store, strategy_ids, board):
    """``advisors.player_record`` plus the Player's ``suggestionReview`` and its coverage."""
    return {**v222.player_record(evidence, loop, strategy_store, strategy_ids, board),
            'suggestionReview': loop.get('suggestionReview') or [], 'reviewCoverage': loop.get('reviewCoverage')}
