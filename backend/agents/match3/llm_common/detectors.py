"""Version-neutral, read-only strategy detector kit.

Each detector inspects stable sensor evidence for ONE legal action and reports
actionable opportunities with concrete zero-based coordinates and an explicit
uncertainty note. Detectors are pure functions: they never call the engine
directly, never advance the real game or its RNG and never sample future
refills. Random special targeting that appears here comes from the established
single-realization proxy in ``helpers`` (not the game's future RNG).

This module provides the frozen six detectors, the ``Detector`` record and the
approved-plugin adapter/value helpers. Each agent version composes its own active
``DETECTORS`` tuple (frozen set plus its own reviewed, manifest-approved plugins)
and its own fingerprint; the pure functions here are shared so they cannot drift
between versions.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Detector:
    id: str
    detect: object       # (features, context, rockets) -> opportunity dict
    value: object        # (opportunity, thresholds) -> float contribution in [0, inf)
    weight_key: str      # parameters['weights'] key used to score this detector


def _clamp(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else float(x)


def immediate_effect(features, context, rockets):
    """Tiles cleared and obstacles touched by the first wave (pre-gravity)."""
    cells = features['affectedCells']
    return {
        'signals': {
            'immediateClearCount': features['immediateClearCount'],
            'adjacentObstacleCount': features['adjacentObstacleCount'],
            'obstacleContacts': features['obstacleContacts'],
            'obstacleFinishes': features['obstacleFinishes'],
            'owlReleases': features['owlReleases'],
            'usesSpecial': features['usesSpecial'],
        },
        'coordinates': [list(p) for p in cells[:8]],
        'coordinateCount': len(cells),
        'uncertainty': 'First wave only; gravity, refills and cascades are excluded.',
    }


def power_up_creation(features, context, rockets):
    """Power-ups created by the immediate match and the goals they can reach."""
    created = features['createdSpecials']
    best = [{'type': r['type'], 'position': r['position'],
             'bestActivation': r.get('bestActivation'), 'bestObstacleReach': r['bestObstacleReach']}
            for r in rockets]
    return {
        'signals': {
            'createdSpecials': [c['type'] for c in created],
            'createsColorBall': features['createsColorBall'],
            'createdGoalReach': features['createdGoalReach'],
            'createdRocketReach': features.get('createdRocketReach', 0),
            'createsNearSpecial': features['createsNearSpecial'],
        },
        'coordinates': [c['position'] for c in created],
        'rocketActivations': best,
        'uncertainty': 'Reach is measured before gravity; random special targets use a single realization.',
    }


def combination(features, context, rockets):
    """Combining two existing power-ups, including disco-ball combinations."""
    return {
        'signals': {
            'combinesSpecials': features['combinesSpecials'],
            'colorCombo': features['colorCombo'],
            'ordinaryCombo': features['ordinaryCombo'],
            'hasColorBall': features['hasColorBall'],
        },
        'coordinates': [],
        'uncertainty': 'Combination footprints follow current engine rules; cascades are not expanded.',
    }


def preparation(features, context, rockets):
    """Known-tile setups that would make a power-up creatable next turn.

    Reuses the version-independent structural setup context: a projection over
    known removals/gravity with unknown refill slots. Opportunities already
    available before the move are excluded so only new setups are reported.
    """
    if not context.get('supported'):
        return {'signals': {'supported': False},
                'coordinates': [],
                'opportunities': [],
                'uncertainty': context.get('reason') or context.get('uncertainty')
                or 'No currently clearable local color target.'}

    def identity(item):
        return (item['type'], tuple(item['position']), repr(item['followupAction']))
    existing = {identity(x) for x in context.get('beforeOpportunities', [])}
    found = []
    for item in context.get('opportunities', []):
        if identity(item) in existing:
            continue
        found.append({'type': item['type'], 'position': list(item['position']),
                      'followupAction': item['followupAction'],
                      'goalReach': item.get('goalReach', 0),
                      'obstacleReach': item.get('bestObstacleReach', item.get('obstacleReach', 0)),
                      'certainty': 'conditional-known-tiles'})
    return {
        'signals': {'supported': True, 'newOpportunities': len(found)},
        'coordinates': [f['position'] for f in found[:6]],
        'opportunities': found[:6],
        'uncertainty': 'Setup depends on unknown refill slots; not a guaranteed next-turn creation.',
    }


def _value_immediate(opportunity, t):
    s = opportunity['signals']
    return max(_clamp(s['obstacleContacts'] / t['hit_scale']),
               _clamp(s['immediateClearCount'] / (t['hit_scale'] * 2)))


def _value_finish(opportunity, t):
    s = opportunity['signals']
    return _clamp((s['obstacleFinishes'] + s['owlReleases']) / t['hit_scale'])


def _value_created(opportunity, t):
    s = opportunity['signals']
    base = _clamp(s['createdGoalReach'] / t['reach_scale'])
    rocket = _clamp(s['createdRocketReach'] / t['rocket_scale'])
    return max(base, rocket)


def _value_color(opportunity, t):
    s = opportunity['signals']
    return 1.0 if s['createsColorBall'] else 0.0


def _value_combo(opportunity, t):
    s = opportunity['signals']
    return 1.0 if s['colorCombo'] else 0.7 if s['ordinaryCombo'] else 0.0


def _value_preparation(opportunity, t):
    s = opportunity['signals']
    if not s.get('supported'):
        return 0.0
    best = max((max(o['obstacleReach'] / t['rocket_scale'], o['goalReach'] / t['reach_scale'])
                for o in opportunity.get('opportunities', [])), default=0.0)
    return _clamp(best)


# Frozen, hand-reviewed detector set that is ALWAYS active at evaluation.
_FROZEN = (
    Detector('immediate_effect', immediate_effect, _value_immediate, 'goal_contact'),
    Detector('obstacle_finish', immediate_effect, _value_finish, 'obstacle_finish'),
    Detector('power_up_creation', power_up_creation, _value_created, 'created_reach'),
    Detector('color_ball', power_up_creation, _value_color, 'color_ball'),
    Detector('combination', combination, _value_combo, 'combine_specials'),
    Detector('preparation', preparation, _value_preparation, 'preparation'),
)


def _plugin_detect(detect):
    """Adapt an approved plugin ``detect(context)`` to the detector signature.

    A plugin reports opportunities over the version-independent structural setup
    context, like ``preparation``. It never sees the engine or the sampled
    future; it is a pure function of the known-tile ``context`` only.
    """
    def run(features, context, rockets):
        if not context.get('supported'):
            return {'signals': {'supported': False}, 'coordinates': [], 'opportunities': [],
                    'uncertainty': context.get('reason') or 'No currently clearable local color target.'}
        found = [o for o in detect(context) if isinstance(o, dict)]
        return {
            'signals': {'supported': True, 'newOpportunities': len(found)},
            'coordinates': [list(o['position']) for o in found[:6] if 'position' in o],
            'opportunities': found[:6],
            'uncertainty': 'Approved plugin over known-tile setup context; refills are unknown.',
        }
    return run


def _value_plugin(opportunity, t):
    if not opportunity['signals'].get('supported'):
        return 0.0
    best = max((max(o.get('obstacleReach', 0) / t['rocket_scale'],
                    o.get('goalReach', 0) / t['reach_scale'])
                for o in opportunity.get('opportunities', [])), default=0.0)
    return _clamp(best)
