"""Read-only evidence tools for the LLM strategy agent (v2).

These run stable sensors on a private copy of the environment
(``Match3Features`` deep-copies and never advances the real game or its RNG) and
return explicit, JSON-compatible evidence with concrete coordinates and
uncertainty notes. Nothing here samples a transition or runs a rollout.

* A per-action ``rocketPlan`` frames the central strategy family — preparing a
  well-positioned rocket versus creating an equally useful one now — along
  explicit dimensions: time to payoff, legal rocket shifting, distinct targets,
  combination needs and the best immediate alternative (opportunity cost).
  BOTH routes count reach in the same unit: distinct obstacle identities from
  the activation sensor (a grouped multi-cell obstacle counts once).
* Two prompt views: COMPACT facts of every legal action in scan order (initial
  context) and bounded on-demand ``player_details`` for ids the model asks about.
  The player owns the decision: scores, ranks and "best" actions serve the fallback
  ranking and training only and are never in a prompt.

Promoted v2 detectors (``detectors.DETECTORS``) run here. ``fall_enabled_rocket``
feeds the ``rocketPlan``; every other approved detector reaches the model without
further wiring: a count per action (``detectorFindings``) and its bounded
opportunities on demand (``approvedDetectors``). Automatically activated tools of the
memory in use (``activated.py``) arrive through the same fields, but carry no weight.
"""
import hashlib
import json

from .. import special_use
from ..helpers import Match3Features, HELPER_API_VERSION
from . import detectors as detector_surface
from . import pace, plugins, prerequisites, tactics
from .detectors import DETECTORS, FROZEN_IDS
from .verifiers import VERIFIERS

# v2.11: conditional tool findings on their action in the initial view; v2.12: PACE (remaining work per move).
# v2.13: engine facts for hard strategy prerequisites.
TOOLS_VERSION = 'tools-v2.14'  # v2.14: combines / fires / chained by the engine's swap rule (special_use.py)
MAX_GOAL_LEADERS = 4
# ``rocketPlan`` fields that judge an action or compare it with a "best" one. The fallback
# ranking and training use them; the player and the blind arms never see them.
VERDICT_KEYS = frozenset({'finishNowComparison', 'prepareVsImmediate', 'bestImmediateRocketReach',
                          'preparedAdvantage', 'preparedNewTargets'})

# Approved detectors that already have their own fields (``rocketPlan``, ``fallEnabledRocket``).
DEDICATED_DETECTORS = ('fall_enabled_rocket',)
MAX_DETECTOR_OPPORTUNITIES = 3
MAX_OPPORTUNITY_CHARS = 400
# Conditional findings of detectors and activated tools (Tool Author ``CONDITIONAL_GUIDANCE``): shown on their own
# action in the initial prompt, apart from the measured fields, in scan order and bounded.
CONDITIONAL_FIELDS = ('condition', 'missing', 'probability', 'probabilityBasis')
UNKNOWN_BASIS = 'unknown'
MAX_CONDITIONAL_PER_ACTION = 2
MAX_CONDITIONAL_TOTAL = 40
MAX_CONDITIONAL_TEXT = 160
CONDITIONAL_LEGEND = (
    "`conditional` on an action lists tool findings that hold only if `condition` is met; `missing` is what must "
    "still arrive (for example a colour at a cell). They are not measured facts like the other fields. `probability` "
    "is the chance of that one condition, with `probabilityBasis` naming the mechanic or assumption behind it; null "
    "means unknown, which is neither zero nor a guarantee. No value is the chance that a whole plan works. "
    "`conditionalMore` counts further findings: request the action for them."
)
# The engine's swap rule as a per-action fact (``special_use``); shown with ACTIONS that fire or combine specials.
SPECIAL_LEGEND = (
    '`fires` names the one special a move sets off by itself, alone ("fires at": the cell a swap moves it to); '
    '`combines` names the two specials it swaps with each other, fired as one combined effect. Only a move with '
    '`combines` is a combination (combo). A special that a blast reaches fires alone afterwards (TACTICS `chained`): '
    'a chain, not a combination. The engine checks the text for this too.'
)


def _horizon(features, t):
    return min(1.0, max(0, features['movesLeft'] - 1) / t['horizon'])


def board_summary(sensor):
    """Mechanics sensor: goals, palette, dimensions, moves left and coverage counts."""
    s = sensor.observation()
    covered = sum(1 for row in s['covered'] for v in row if v)
    obstacles = sum(1 for row in s['obstacles'] for v in row if v)
    palette = sorted({c for row in s['board'] for c in row if c is not None})
    active = [g['type'] for g in s['goals'] if g['cleared'] < g['target']]
    return {
        'width': s['width'], 'height': s['height'], 'moves': s['moves'], 'movesLeft': s['moves'],
        'goals': [{'type': g['type'], 'cleared': g['cleared'], 'target': g['target']} for g in s['goals']],
        'activeGoals': active,
        'paletteIndices': palette,
        'coveredCells': covered, 'obstacleCells': obstacles,
        'legalActionCount': len(sensor.legal_actions()),
    }


def _reposition_options(options):
    """Legal one-swap repositions among a rocket's activation options (not the tap)."""
    return [o for o in (options or []) if isinstance(o.get('action'), dict)
            and o['action'].get('type') == 'swap']


def _best_identities(options):
    """Largest distinct-obstacle identity set over a rocket's activation options."""
    best = []
    for option in options or []:
        ids = sorted({str(x) for x in option.get('obstacleIdentities', [])})
        if len(ids) > len(best):
            best = ids
    return best


def _prep_items(detector_results, context):
    """NEW next-turn rocket opportunities with distinct identities.

    Prefers the approved fall-enabled detector (visible-gravity-caused). Without
    it, the generic preparation detector's rocket opportunities are matched back
    to the structural context to recover their activation options, so the
    fallback route is also counted in distinct identities.
    """
    fall = detector_results.get('fall_enabled_rocket')
    if fall and fall.get('signals', {}).get('supported'):
        items = []
        for o in fall.get('opportunities', []):
            items.append({'type': o.get('type'), 'position': o.get('position'),
                          'followupAction': o.get('followupAction'),
                          'identities': list(o.get('obstacleIdentities') or []),
                          'repositionable': bool(o.get('repositionable')),
                          'fallenInto': o.get('fallenInto', [])})
        return 'fall_enabled_rocket', items
    by_key = {}
    for item in context.get('opportunities', []) if context.get('supported') else []:
        by_key[(item.get('type'), tuple(item.get('position') or ()), repr(item.get('followupAction')))] = item
    items = []
    for o in detector_results.get('preparation', {}).get('opportunities', []):
        if not str(o.get('type', '')).startswith('rocket'):
            continue
        source = by_key.get((o.get('type'), tuple(o.get('position') or ()), repr(o.get('followupAction'))), {})
        options = source.get('activationOptions', [])
        items.append({'type': o.get('type'), 'position': o.get('position'),
                      'followupAction': o.get('followupAction'),
                      'identities': _best_identities(options),
                      'repositionable': bool(_reposition_options(options)), 'fallenInto': []})
    return 'preparation', items


def _rocket_plan(features, context, rockets, detector_results):
    """Compare preparing a rocket vs. creating one now along the family's dimensions.

    Both routes are measured in distinct obstacle identities. Visible gravity
    (``fall_enabled_rocket``) is kept distinct from refill: any preparation is
    marked refill-dependent. Board-level opportunity cost is filled in by
    ``collect`` once every action is known.
    """
    immediate_ids = []
    for r in rockets:
        ids = _best_identities(r.get('activationOptions'))
        if len(ids) > len(immediate_ids):
            immediate_ids = ids
    immediate_reposition = any(_reposition_options(r.get('activationOptions')) for r in rockets)
    source, prep = _prep_items(detector_results, context)
    prepared_ids = max((o['identities'] for o in prep), key=len, default=[])
    creates_now = bool(rockets)
    return {
        'createsRocketNow': creates_now,
        'immediateRocketReach': len(immediate_ids),
        'immediateTargets': immediate_ids[:12],
        'immediateRepositionable': immediate_reposition,
        'preparesRocket': bool(prep),
        'preparationSource': source if prep else None,
        'preparedRocketReach': len(prepared_ids),
        'preparedTargets': prepared_ids[:12],
        'preparationRepositionable': any(o['repositionable'] for o in prep),
        'preparationRefillDependent': bool(prep),
        'fallEnabled': source == 'fall_enabled_rocket' and bool(prep),
        'timeToPayoffTurns': 0 if creates_now else 1 if prep else None,
        'targetUnit': 'distinct-obstacle',
        'needsCombination': bool(features.get('combinesSpecials') or features.get('colorCombo')),
        'followupActions': [o['followupAction'] for o in prep if o.get('followupAction')][:4],
    }


def _opportunity_cost(plan, best_ids, moves_left):
    """Board-level comparison against the best immediate rocket (same unit)."""
    new_targets = sorted(set(plan['preparedTargets']) - set(best_ids))
    best = len(best_ids)
    if not plan['preparesRocket']:
        verdict = None
    elif moves_left < 2:
        verdict = 'no-payoff-turn-left'
    elif plan['preparedRocketReach'] > best:
        verdict = 'preparation-dominates'
    else:
        verdict = 'immediate-matches-or-beats'
    plan.update({'bestImmediateRocketReach': best,
                 'preparedNewTargets': len(new_targets),
                 'preparedAdvantage': plan['preparedRocketReach'] - best if plan['preparesRocket'] else None,
                 'prepareVsImmediate': verdict})
    return plan


def _action_tag(detector_results, plan):
    """One-word tag for the compact all-actions listing."""
    if detector_results.get('combination', {}).get('signals', {}).get('combinesSpecials'):
        return 'combine'
    if plan['createsRocketNow']:
        return 'create-rocket'
    if detector_results.get('power_up_creation', {}).get('signals', {}).get('createdSpecials'):
        return 'create-special'
    if plan['preparesRocket']:
        return 'prepare-rocket'
    if detector_results.get('immediate_effect', {}).get('signals', {}).get('obstacleFinishes'):
        return 'finish'
    if detector_results.get('immediate_effect', {}).get('signals', {}).get('obstacleContacts'):
        return 'clear'
    return 'move'


def runtime_contexts(sensor):
    """The focused setup contexts that detectors get during play."""
    return sensor.focused_setup_contexts(centered_disco=True)


def runtime_context(focused, action):
    """One action's detector context during play: unsupported unless the action opens a focused route.

    Detector validation uses this same function, so a promoted detector was tested on what it will receive.
    """
    return focused['contexts'].get(repr(action),
                                   {'supported': False, 'reason': 'No currently clearable local color target.',
                                    'opportunities': [], 'beforeOpportunities': []})


def with_post_fall(sensor, action, context):
    """The context plus ``postFall``, the engine facts after the move's known fall (play, validation, authoring)."""
    return {**context, plugins.POST_FALL: sensor.post_fall_facts(action)}


def _action_evidence(sensor, action, focused, t, detector_set):
    features = sensor.rationale_features(action, grouped_targets=True)
    rockets = sensor.created_rocket_activation_options(action, grouped_targets=True)
    features['createdRocketReach'] = max((r['bestObstacleReach'] for r in rockets), default=0)
    context = runtime_context(focused, action)
    detector_results = {}
    contributions = []
    horizon = _horizon(features, t)
    for detector in detector_set:
        wants_facts = getattr(detector.detect, 'reads_post_fall', False)
        result = detector.detect(features, with_post_fall(sensor, action, context) if wants_facts else context, rockets)
        if detector.weight_key is None:  # an automatically activated tool: facts only, never part of the score
            detector_results[detector.id] = result
            continue
        value = detector.value(result, t)
        # Next-turn value is discounted by the move horizon so late-game setups
        # are not over-rewarded; approved detectors report next-turn setups and share it.
        next_turn = detector.id in ('power_up_creation', 'preparation') or detector.id not in FROZEN_IDS
        discount = horizon if next_turn else 1.0
        detector_results[detector.id] = result
        contributions.append({'id': detector.weight_key, 'detector': detector.id,
                              'value': value * discount, 'weight': 0.0, 'score': 0.0})
    plan = _rocket_plan(features, context, rockets, detector_results)
    return {'action': action, 'features': features, 'detectors': detector_results,
            'rocketPlan': plan, 'tag': _action_tag(detector_results, plan),
            'specialUse': sensor.special_use(action), 'contributions': contributions}


def _finish_now_comparison(rows, moves_left):
    """Compare all legal actions against the approximate two-move rocket route.

    Returns the best estimated finish, or None when no action has one: naming an
    arbitrary action with 0 finishes would read as "nothing useful can be done now".
    ``obstacleFinishes`` is an estimate (it misses some match-damaged items, such as
    vases); ``goal_effect`` is the measurement.
    """
    finishes = [row['detectors']['immediate_effect']['signals']['obstacleFinishes']
                for row in rows]
    if not finishes:
        return None
    best = max(range(len(rows)), key=finishes.__getitem__)
    for index, row in enumerate(rows):
        plan = row['rocketPlan']
        if not plan['createsRocketNow'] or plan['needsCombination']:
            continue
        reach = plan['immediateRocketReach']
        plan['finishNowComparison'] = {
            'finishesNow': finishes[index],
            'contactsOnLaterActivation': reach,
            'turnsIncludingCreationAndActivation': 2,
            'canActivateNextTurn': moves_left > 1,
            'bestFinishNowActionId': best,
            'bestEstimatedFinishesNow': finishes[best],
            'reviewFinishNow': finishes[best] > finishes[index] and (
                moves_left <= 1 or finishes[index] + reach <= 2 * finishes[best]),
        }
    return {'actionId': best, 'estimatedFinishes': finishes[best]} if finishes[best] else None


def collect(environment, parameters, *, detector_set=None, active_tools=None):
    """Build full evidence: board summary, per-action detector results and plans.

    Returns every legal action's evidence (recording, fallback ranking, full
    reachability) and a bounded candidate order for the compact shortlist.
    ``detector_set`` defaults to the active ``DETECTORS``; the comparison harness
    passes a subset to isolate the approved-detector arm. ``active_tools``
    (``activated.ActiveTools`` of the memory in use) adds facts and changes no score.
    """
    detector_surface.require_ready()
    t = parameters['thresholds']
    w = parameters['weights']
    detector_set = DETECTORS if detector_set is None else tuple(detector_set)
    if active_tools:
        detector_set += active_tools.detectors
    sensor = Match3Features(environment)
    focused = runtime_contexts(sensor)
    legal = sensor.legal_actions()
    rows = []
    for action in legal:
        row = _action_evidence(sensor, action, focused, t, detector_set)
        for term in row['contributions']:
            term['weight'] = w[term['id']]
            term['score'] = term['value'] * term['weight']
        row['score'] = sum(term['score'] for term in row['contributions'])
        rows.append(row)
    best_ids = max((r['rocketPlan']['immediateTargets'] for r in rows), key=len, default=[])
    board = board_summary(sensor)
    for row in rows:
        _opportunity_cost(row['rocketPlan'], best_ids, board['movesLeft'])
    finish_now = _finish_now_comparison(rows, board['movesLeft'])
    limit = int(t['candidate_limit'])
    ranked = sorted(range(len(rows)), key=lambda i: rows[i]['score'], reverse=True)
    # Engine facts for hard strategy prerequisites only: they change no score and are not rendered in the prompt.
    facts = prerequisites.engine_facts(sensor.observation(), rows)
    return {'board': board, 'pace': pace.measure(environment), 'rows': rows, 'candidateOrder': ranked[:limit],
            'facts': facts, 'bestImmediateRocketReach': len(best_ids), 'bestFinishNow': finish_now,
            'detectorIds': [d.id for d in detector_set],
            **({'activeTools': active_tools.describe()} if active_tools else {}),
            'setupStatistics': focused['statistics'], 'helperApiVersion': HELPER_API_VERSION,
            'tieBreakSeed': sensor.tie_break_seed(), '_legalActions': legal, '_sensor': sensor}


def goal_effect(evidence, index):
    """Engine-measured goal credit of one legal action id (typed, with certainty).

    Computed on demand and cached by the sensor, so a snapshot that never asks
    for it costs nothing extra. See ``goal_effects.py`` for the contract.
    """
    return evidence['_sensor'].goal_effect(evidence['rows'][index]['action'])


def special_use_view(row):
    """``{'combines': [a, b]}`` or ``{'fires': label}`` of one row, or {} when the move sets off no special.

    The engine's swap rule (``special_use``): only two specials swapped with each other combine.
    """
    use = row.get('specialUse') or {}
    if use.get('kind') == special_use.COMBINATION:
        return {'combines': [special_use.label(s) for s in use['specials']]}
    if use.get('kind') == special_use.ACTIVATION:
        return {'fires': special_use.fires_label(use)}
    return {}


def special_legend(actions):
    """``{'SPECIALS': legend}`` when an action in ``actions`` (prompt entries) fires or combines specials."""
    return {'SPECIALS': SPECIAL_LEGEND} if any('fires' in a or 'combines' in a for a in actions) else {}


def special_use_fact(evidence, index):
    """How one legal action spends specials: the row's ``specialUse`` plus ``chained``.

    ``chained`` comes from the cheap engine run (``tactical_evidence(full=False)``): the
    specials that a blast of the move surely reaches, each fired alone. None when the run
    is not supported (hidden cells, random conversion); the kind is known either way.
    """
    row = evidence['rows'][index]
    change = evidence['_sensor'].tactical_evidence(row['action'], full=False)
    return {**row['specialUse'], 'chained': change['chained'] if change['supported'] else None}


def goal_view(evidence, index):
    """Compact goal evidence of one action: what is known, under names that state the certainty."""
    effect = goal_effect(evidence, index)
    first, cascade = effect['firstWave'], effect['knownCascade']
    if first['certainty'] == 'unknown':
        return {'goalNow': 'unknown'}
    now = {kind: value for kind, value in first['goalDelta'].items() if value}
    later = {kind: value for kind, value in cascade['goalDelta'].items() if value}
    out = {'goalNow' if first['certainty'] == 'exact' else 'goalNowAtLeast': now}
    if later != now:
        out['goalCascadeAtLeast'] = later
    return out


def _guaranteed_credit(evidence, index):
    """``(first wave, known cascade)`` goal units that still count; unknown credit counts as 0."""
    effect = goal_effect(evidence, index)
    remaining = {goal['type']: goal['remaining'] for goal in effect['activeGoals']}
    return tuple(sum(min(value, remaining[kind]) for kind, value in (effect[scope]['goalDelta'] or {}).items())
                 for scope in ('firstWave', 'knownCascade'))


def goal_leaders(evidence, limit=MAX_GOAL_LEADERS):
    """The best guaranteed goal progress over EVERY legal action, shortlisted or not.

    Ordered by direct (first-wave) credit, then known-cascade credit, then id. For
    diagnostics only: a ranking is never part of a player or blind-arm prompt.
    """
    credit = {index: _guaranteed_credit(evidence, index) for index in range(len(evidence['rows']))}
    ranked = sorted((i for i in credit if any(credit[i])), key=lambda i: (-credit[i][0], -credit[i][1], i))
    return [{'actionId': index, **goal_view(evidence, index)} for index in ranked[:limit]]


def pace_view(evidence):
    """``{'PACE': {...}}``: remaining goal work and the work per move it needs (``pace.py``), or nothing.

    Board-level, identical for every action and both prompts; no move is named or rated.
    """
    found = evidence.get('pace')
    return {'PACE': {**found, 'legend': pace.LEGEND}} if found and found.get('goals') else {}


def tactics_view(evidence, limit=tactics.MAX_TACTICS):
    """``{'TACTICS': {...}}``: what a bounded number of moves open, keep, break and risk, or nothing.

    In scan order, with the ids of consequential moves that were left out. Each entry repeats the
    move's guaranteed goal credit, so a chance is never shown without it.
    """
    found = tactics.view(evidence, goal_view, limit)
    return {'TACTICS': found} if found else {}


def _compact_plan(plan):
    """Measured reach only; the rule-like comparisons stay in the on-demand ``rocketPlan``."""
    out = {'now': plan['immediateRocketReach'] if plan['createsRocketNow'] else None,
           'prep': plan['preparedRocketReach'] if plan['preparesRocket'] else None}
    return {k: v for k, v in out.items() if v is not None}


def _generic_detectors(row):
    """Results of approved detectors without dedicated fields that reported something for this action."""
    return {name: result for name, result in row['detectors'].items()
            if name not in FROZEN_IDS and name not in DEDICATED_DETECTORS and result.get('opportunities')}


def _finding_count(result):
    return result['signals'].get('newOpportunities', len(result['opportunities']))


def detector_findings(row):
    """``{'detectorFindings': {id: count}}``, or nothing when no generic approved detector fired."""
    counts = {name: _finding_count(result) for name, result in _generic_detectors(row).items()}
    return {'detectorFindings': counts} if counts else {}


def _applies_when(name, result):
    """An activated tool brings its own text; a globally approved one has it in the manifest."""
    return str(result.get('appliesWhen') or detector_surface.APPLICABILITY.get(name, ''))[:200]


def detector_glossary(evidence):
    """``{'DETECTORS': {id: meaning}}`` for the ``detectorFindings`` on this board, or nothing."""
    fired = {name: result for row in evidence['rows'] for name, result in _generic_detectors(row).items()}
    return {'DETECTORS': {name: 'detectorFindings counts its next-turn setups; request the action for details. '
                                + _applies_when(name, result) for name, result in fired.items()}} if fired else {}


def active_tools_record(evidence):
    """``{'activeTools': {...}}`` with the tools in use and their failed calls; nothing when none is active."""
    if 'activeTools' not in evidence:
        return {}
    errors = [{'tool': name, 'actionId': index, 'error': result['error']}
              for index, row in enumerate(evidence['rows'])
              for name, result in row['detectors'].items() if result.get('error')]
    return {'activeTools': {**evidence['activeTools'], 'errorCount': len(errors), 'errors': errors[:5]}}


def _bounded_opportunity(item):
    """The opportunity as reported, or only its position and short scalar fields when it is too long."""
    if len(json.dumps(item, default=str)) <= MAX_OPPORTUNITY_CHARS:
        return item
    out = {'truncated': True}
    for key in ('position', *item):
        value = item.get(key)
        if key == 'position' or isinstance(value, (bool, int, float)) or (isinstance(value, str) and len(value) <= 60):
            trial = {**out, key: value}
            if len(json.dumps(trial, default=str)) <= MAX_OPPORTUNITY_CHARS:
                out = trial
    return out


def _short(value):
    return str(value).strip()[:MAX_CONDITIONAL_TEXT]


def _conditional_summary(name, item):
    """One conditional finding as the player sees it: the tool, what fired and its stated condition. Nothing else.

    A probability is kept only as a number from 0 to 1 with a stated basis; otherwise it is
    shown as unknown (null), never invented or dropped to zero.
    """
    out = {'tool': name}
    if isinstance(item.get('type'), str):
        out['type'] = item['type'][:60]
    position = item.get('position')
    if isinstance(position, (list, tuple)) and len(position) == 2 and all(type(v) is int for v in position):
        out['position'] = list(position)
    if isinstance(item.get('condition'), str) and item['condition'].strip():
        out['condition'] = _short(item['condition'])
    missing = item.get('missing')
    if missing is not None:
        text = json.dumps(missing, default=str, separators=(',', ':'))
        out['missing'] = missing if len(text) <= MAX_CONDITIONAL_TEXT else _short(text)
    probability, basis = item.get('probability'), str(item.get('probabilityBasis') or '').strip()
    justified = (type(probability) in (int, float) and 0 <= probability <= 1 and basis
                 and basis.lower() != UNKNOWN_BASIS)
    out['probability'] = probability if justified else None
    out['probabilityBasis'] = _short(basis) if justified else UNKNOWN_BASIS
    return out


def conditional_summaries(evidence, *, total=MAX_CONDITIONAL_TOTAL, skip=()):
    """``{actionId: {'conditional': [...], 'conditionalMore': n?}}`` for every action with a conditional finding.

    Any action, shortlisted or not, in scan order; at most ``MAX_CONDITIONAL_PER_ACTION``
    per action and ``total`` per prompt (the rest is counted in ``conditionalMore``).
    Nothing is sorted by probability or by any other value. ``skip``: blocked action ids,
    which neither appear nor use the budget.
    """
    out, shown, skip = {}, 0, set(skip)
    for index, row in enumerate(evidence['rows']):
        if index in skip:
            continue
        found = [(name, o) for name, result in _generic_detectors(row).items()
                 for o in result['opportunities'] if isinstance(o, dict) and any(k in o for k in CONDITIONAL_FIELDS)]
        if not found:
            continue
        keep = max(0, min(MAX_CONDITIONAL_PER_ACTION, total - shown))
        entry = {'conditional': [_conditional_summary(name, o) for name, o in found[:keep]]} if keep else {}
        if len(found) > keep:
            entry['conditionalMore'] = len(found) - keep
        shown += keep
        out[index] = entry
    return out


def conditional_legend(actions):
    """``{'CONDITIONAL': legend}`` when an action in ``actions`` (prompt entries) has a conditional field."""
    return {'CONDITIONAL': CONDITIONAL_LEGEND} if any(
        'conditional' in a or 'conditionalMore' in a for a in actions) else {}


def approved_detector_view(row):
    """Bounded evidence of every generic approved detector that fired, for ``action_detail``."""
    return [{'id': name, 'appliesWhen': _applies_when(name, result),
             'count': _finding_count(result),
             'opportunities': [_bounded_opportunity(o) for o in result['opportunities'][:MAX_DETECTOR_OPPORTUNITIES]],
             'uncertainty': result.get('uncertainty')}
            for name, result in _generic_detectors(row).items()]


def all_actions_view(evidence):
    """COMPACT facts of EVERY legal action, in the engine's scan order.

    This is the reachability surface: the model may choose any id here and compares
    all of them on the same measurements. Nothing shows a score, a rank or whether an
    action is in the internal candidate order. The goal credit is always present;
    ``contacts``, ``finishes``, ``creates`` and ``rocket`` are left out when there is none.
    Conditional tool findings (``conditional_summaries``) follow on their own action.
    """
    view, conditional = [], conditional_summaries(evidence)
    for index, row in enumerate(evidence['rows']):
        imm = row['detectors']['immediate_effect']['signals']
        item = {'actionId': index, 'action': row['action'], 'tag': row['tag'], **goal_view(evidence, index),
                'cleared': imm['immediateClearCount']}
        for key, value in (('contacts', imm['obstacleContacts']), ('finishes', imm['obstacleFinishes']),
                           ('creates', row['detectors']['power_up_creation']['signals']['createdSpecials'])):
            if value:
                item[key] = value
        item.update(special_use_view(row))
        plan = _compact_plan(row['rocketPlan'])
        if plan:
            item['rocket'] = plan
        item.update(detector_findings(row))
        item.update(conditional.get(index, {}))
        view.append(item)
    return view


def shortlist_view(evidence):
    """Compact evidence in score order, for training tools. Never part of a player or blind-arm prompt."""
    view = []
    for index in evidence['candidateOrder']:
        row = evidence['rows'][index]
        imm = row['detectors']['immediate_effect']['signals']
        view.append({'actionId': index, 'tag': row['tag'],
                     'contacts': imm['obstacleContacts'], 'finishes': imm['obstacleFinishes'],
                     'cleared': imm['immediateClearCount'],
                     'creates': row['detectors']['power_up_creation']['signals']['createdSpecials'],
                     'rocket': _compact_plan(row['rocketPlan']), **goal_view(evidence, index)})
    return view


def action_detail(evidence, index):
    """Full on-demand evidence for one legal action id (no scores leaked)."""
    row = evidence['rows'][index]
    d = row['detectors']
    fall = d.get('fall_enabled_rocket', {})
    approved = approved_detector_view(row)
    tactical = evidence['_sensor'].tactical_evidence(row['action'])
    return {
        'actionId': index,
        'action': row['action'],
        'tag': row['tag'],
        # Only ``kind`` combination combines; ``chained`` specials fire alone, set off by a blast of this move.
        'specialUse': {**row['specialUse'], 'chained': tactical['chained'] if tactical['supported'] else None},
        'goalEffect': goal_effect(evidence, index),
        'tactics': tactical,
        'immediate': d['immediate_effect']['signals'],
        'immediateCells': d['immediate_effect']['coordinates'],
        'createsSpecials': d['power_up_creation']['signals']['createdSpecials'],
        'creationCoords': d['power_up_creation']['coordinates'],
        'createdGoalReach': d['power_up_creation']['signals']['createdGoalReach'],
        'rocketActivations': d['power_up_creation']['rocketActivations'],
        'combination': d['combination']['signals'],
        'rocketPlan': row['rocketPlan'],
        'fallEnabledRocket': fall.get('opportunities', []),
        'preparation': d['preparation'].get('opportunities', []),
        **({'approvedDetectors': approved} if approved else {}),
        'uncertainty': [d[name]['uncertainty'] for name in
                        ('immediate_effect', 'power_up_creation', 'preparation')
                        if d.get(name, {}).get('uncertainty')],
    }


def action_details(evidence, ids, *, limit):
    """Bounded on-demand details: legal ids only, at most ``limit`` per request."""
    out, rejected = [], []
    for value in ids:
        if type(value) is int and 0 <= value < len(evidence['rows']) and len(out) < limit:
            if all(item['actionId'] != value for item in out):
                out.append(action_detail(evidence, value))
        else:
            rejected.append(value)
    return out, rejected


def player_details(evidence, ids, *, limit):
    """``action_details`` as the player gets them: without verdicts or comparisons with a "best" action."""
    details, rejected = action_details(evidence, ids, limit=limit)
    return [{**detail, 'rocketPlan': {k: v for k, v in detail['rocketPlan'].items() if k not in VERDICT_KEYS}}
            for detail in details], rejected


def candidate_view(evidence):
    """Detailed view of the whole shortlist (diagnostics/tests; not the prompt)."""
    return [action_detail(evidence, index) for index in evidence['candidateOrder']]


def fingerprint(active_tools=None):
    """Stable identity of the tool surface (version, helper API, detectors, strategy verifiers).

    With automatically activated tools it is ``<surface>+<set fingerprint>``; the first part stays comparable.
    """
    body = '|'.join([TOOLS_VERSION, str(HELPER_API_VERSION)] + [d.id for d in DETECTORS] + sorted(VERIFIERS)
                    + [prerequisites.fingerprint()])  # the facts and legacy table that gate offered strategies
    surface = hashlib.sha256(body.encode()).hexdigest()[:16]
    return f'{surface}+{active_tools.fingerprint}' if active_tools else surface
