"""Executable read-only tools that turn engine state into structured evidence.

The LLM never touches the engine. These tools run stable sensors on a private
copy of the environment (``Match3Features`` deep-copies and never advances the
real game or its RNG) and return explicit, inspectable, JSON-compatible evidence
with concrete coordinates and uncertainty notes.

Guarantees for evaluation:
  * No sampled/random future rollout. Special targeting uses the established
    single-realization proxy in ``helpers`` (not the game's future RNG), and no
    refill colors are invented.
  * A *bounded* candidate list is surfaced to the model (``candidate_limit``),
    ranked by a transparent, deterministic evidence score.
  * Palettes, grouped obstacles and current engine rules are respected because
    every signal is derived from the engine's own sensors.
"""
import hashlib
from ..helpers import Match3Features, HELPER_API_VERSION
from .detectors import DETECTORS, require_ready


def _horizon(features, t):
    return min(1.0, max(0, features['movesLeft'] - 1) / t['horizon'])


def board_summary(sensor):
    """Mechanics sensor: goals, palette, dimensions and coverage counts."""
    s = sensor.observation()
    covered = sum(1 for row in s['covered'] for v in row if v)
    obstacles = sum(1 for row in s['obstacles'] for v in row if v)
    palette = sorted({c for row in s['board'] for c in row if c is not None})
    return {
        'width': s['width'], 'height': s['height'], 'moves': s['moves'],
        'goals': [{'type': g['type'], 'cleared': g['cleared'], 'target': g['target']} for g in s['goals']],
        'paletteIndices': palette,
        'coveredCells': covered, 'obstacleCells': obstacles,
        'legalActionCount': len(sensor.legal_actions()),
    }


def _action_evidence(sensor, action, focused, t):
    features = sensor.rationale_features(action, grouped_targets=True)
    rockets = sensor.created_rocket_activation_options(action, grouped_targets=True)
    features['createdRocketReach'] = max((r['bestObstacleReach'] for r in rockets), default=0)
    context = focused['contexts'].get(repr(action),
                                      {'supported': False, 'reason': 'No currently clearable local color target.',
                                       'opportunities': [], 'beforeOpportunities': []})
    detectors = {}
    score = 0.0
    contributions = []
    horizon = _horizon(features, t)
    for detector in DETECTORS:
        result = detector.detect(features, context, rockets)
        value = detector.value(result, t)
        # Preparation and created-special value is a next-turn opportunity: discount
        # by the move horizon so late-game evidence does not over-reward setups.
        discount = horizon if detector.id in ('power_up_creation', 'preparation') else 1.0
        detectors[detector.id] = result
        contributions.append({'id': detector.weight_key, 'detector': detector.id,
                              'value': value * discount, 'weight': 0.0, 'score': 0.0})
    return {'action': action, 'features': features, 'detectors': detectors,
            'contributions': contributions}


def collect(environment, parameters):
    """Build full evidence: board summary plus per-action detector results.

    Returns every legal action's evidence (for recording and the deterministic
    fallback ranking) and a bounded candidate list for the model prompt.
    """
    require_ready()
    t = parameters['thresholds']
    w = parameters['weights']
    sensor = Match3Features(environment)
    focused = sensor.focused_setup_contexts(centered_disco=True)
    legal = sensor.legal_actions()
    rows = []
    for action in legal:
        row = _action_evidence(sensor, action, focused, t)
        for term in row['contributions']:
            term['weight'] = w[term['id']]
            term['score'] = term['value'] * term['weight']
        row['score'] = sum(term['score'] for term in row['contributions'])
        rows.append(row)
    limit = int(t['candidate_limit'])
    ranked = sorted(range(len(rows)), key=lambda i: rows[i]['score'], reverse=True)
    candidates = ranked[:limit]
    return {'board': board_summary(sensor), 'rows': rows, 'candidateOrder': candidates,
            'setupStatistics': focused['statistics'], 'helperApiVersion': HELPER_API_VERSION,
            'tieBreakSeed': sensor.tie_break_seed(), '_legalActions': legal}


def candidate_view(evidence):
    """Compact, LLM-facing view of the bounded candidate list (no scores leaked)."""
    view = []
    for rank, index in enumerate(evidence['candidateOrder']):
        row = evidence['rows'][index]
        d = row['detectors']
        view.append({
            'actionIndex': index,
            'action': row['action'],
            'immediate': d['immediate_effect']['signals'],
            'immediateCells': d['immediate_effect']['coordinates'],
            'createsSpecials': d['power_up_creation']['signals']['createdSpecials'],
            'creationCoords': d['power_up_creation']['coordinates'],
            'createdGoalReach': d['power_up_creation']['signals']['createdGoalReach'],
            'rocketActivations': d['power_up_creation']['rocketActivations'],
            'combination': d['combination']['signals'],
            'preparation': d['preparation'].get('opportunities', []),
            'uncertainty': [d[name]['uncertainty'] for name in
                            ('immediate_effect', 'power_up_creation', 'preparation')
                            if d[name].get('uncertainty')],
        })
    return view


def fingerprint():
    """Stable identity of the tool surface (names + helper API version)."""
    body = '|'.join(['tools-v1', str(HELPER_API_VERSION)]
                    + [d.id for d in DETECTORS])
    return hashlib.sha256(body.encode()).hexdigest()[:16]
