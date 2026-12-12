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
* Two prompt views: a COMPACT index of every legal action (initial context) and
  bounded on-demand ``action_details`` for ids the model asks about. Evidence
  scores order the shortlist only; they never restrict the choice or leak.

Promoted v2 detectors (``detectors.DETECTORS``) run here, so approved detector
evidence — including ``fall_enabled_rocket`` — reaches the model.
"""
import hashlib

from ..helpers import Match3Features, HELPER_API_VERSION
from .detectors import DETECTORS
from .verifiers import VERIFIERS

TOOLS_VERSION = 'tools-v2.6'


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


def _action_evidence(sensor, action, focused, t, detector_set):
    features = sensor.rationale_features(action, grouped_targets=True)
    rockets = sensor.created_rocket_activation_options(action, grouped_targets=True)
    features['createdRocketReach'] = max((r['bestObstacleReach'] for r in rockets), default=0)
    context = focused['contexts'].get(repr(action),
                                      {'supported': False, 'reason': 'No currently clearable local color target.',
                                       'opportunities': [], 'beforeOpportunities': []})
    detector_results = {}
    contributions = []
    horizon = _horizon(features, t)
    for detector in detector_set:
        result = detector.detect(features, context, rockets)
        value = detector.value(result, t)
        # Next-turn value is discounted by the move horizon so late-game setups
        # are not over-rewarded; the approved fall-enabled detector shares it.
        discount = horizon if detector.id in ('power_up_creation', 'preparation',
                                              'fall_enabled_rocket') else 1.0
        detector_results[detector.id] = result
        contributions.append({'id': detector.weight_key, 'detector': detector.id,
                              'value': value * discount, 'weight': 0.0, 'score': 0.0})
    plan = _rocket_plan(features, context, rockets, detector_results)
    return {'action': action, 'features': features, 'detectors': detector_results,
            'rocketPlan': plan, 'tag': _action_tag(detector_results, plan),
            'contributions': contributions}


def _finish_now_comparison(rows, moves_left):
    """Compare all legal actions against the approximate two-move rocket route."""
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
    return {'actionId': best, 'estimatedFinishes': finishes[best]}


def collect(environment, parameters, *, detector_set=None):
    """Build full evidence: board summary, per-action detector results and plans.

    Returns every legal action's evidence (recording, fallback ranking, full
    reachability) and a bounded candidate order for the compact shortlist.
    ``detector_set`` defaults to the active ``DETECTORS``; the comparison harness
    passes a subset to isolate the approved-detector arm.
    """
    t = parameters['thresholds']
    w = parameters['weights']
    detector_set = DETECTORS if detector_set is None else tuple(detector_set)
    sensor = Match3Features(environment)
    focused = sensor.focused_setup_contexts(centered_disco=True)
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
    return {'board': board, 'rows': rows, 'candidateOrder': ranked[:limit],
            'bestImmediateRocketReach': len(best_ids), 'bestFinishNow': finish_now,
            'detectorIds': [d.id for d in detector_set],
            'setupStatistics': focused['statistics'], 'helperApiVersion': HELPER_API_VERSION,
            'tieBreakSeed': sensor.tie_break_seed(), '_legalActions': legal, '_sensor': sensor}


def goal_effect(evidence, index):
    """Engine-measured goal credit of one legal action id (typed, with certainty).

    Computed on demand and cached by the sensor, so a snapshot that never asks
    for it costs nothing extra. See ``goal_effects.py`` for the contract.
    """
    return evidence['_sensor'].goal_effect(evidence['rows'][index]['action'])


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


def _compact_plan(plan):
    """Measured reach only; the rule-like comparisons stay in the on-demand ``rocketPlan``."""
    out = {'now': plan['immediateRocketReach'] if plan['createsRocketNow'] else None,
           'prep': plan['preparedRocketReach'] if plan['preparesRocket'] else None}
    return {k: v for k, v in out.items() if v is not None}


def all_actions_view(evidence):
    """COMPACT index of EVERY legal action: id, coordinates, tag, shortlist flag.

    This is the reachability surface: the model may choose any id here. Rocket
    routes appear as distinct-target counts only; details are on demand. Scores
    are not leaked.
    """
    shortlist = set(evidence['candidateOrder'])
    view = []
    for index, row in enumerate(evidence['rows']):
        item = {'actionId': index, 'action': row['action'], 'tag': row['tag']}
        if index in shortlist:
            item['shortlisted'] = True
        plan = _compact_plan(row['rocketPlan'])
        if plan:
            item['rocket'] = plan
        view.append(item)
    return view


def shortlist_view(evidence):
    """Compact one-line evidence for the shortlisted ids (initial context)."""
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
    return {
        'actionId': index,
        'action': row['action'],
        'tag': row['tag'],
        'goalEffect': goal_effect(evidence, index),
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


def candidate_view(evidence):
    """Detailed view of the whole shortlist (diagnostics/tests; not the prompt)."""
    return [action_detail(evidence, index) for index in evidence['candidateOrder']]


def fingerprint():
    """Stable identity of the tool surface (version, helper API, detectors, strategy verifiers)."""
    body = '|'.join([TOOLS_VERSION, str(HELPER_API_VERSION)] + [d.id for d in DETECTORS] + sorted(VERIFIERS))
    return hashlib.sha256(body.encode()).hexdigest()[:16]
