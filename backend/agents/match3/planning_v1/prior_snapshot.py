"""Frozen prior scoring for planning-v1; independent of the live prior agent.

Use only the public feature API from helpers.py. Do not import the engine,
read helper private fields, or duplicate game mechanics here. Add new sensors to
helpers.py without altering existing helper contracts. Increment POLICY_ID
whenever scoring/ordering changes, so saved demonstrations remain traceable.
"""
import random
from ..helpers import Match3Features, HELPER_API_VERSION
from ..config import load_parameters, parameter_hash

POLICY_ID = 'prior-knowledge-v1'

# (stable strategy ID, pure function(features, parameters)). Add only approved
# human strategies here. Functions return a finite contribution in [-1, 1];
# weights belong in parameters.json, keyed by the same ID.
def objective_progress(f, p):
    return min(1, f['goalHitEstimate'] / p['thresholds']['hit_scale'])


def open_board(f, p):
    return min(1, f['blockerHitEstimate'] / p['thresholds']['hit_scale'])


def build_special(f, p):
    value = sum(p['thresholds']['value_' + x['type']] for x in f['createdSpecials'])
    return min(1, value) * min(1, max(0, f['movesLeft']-1) / p['thresholds']['planning_moves'])


def efficient_clear(f, p):
    return min(1, f['immediateClearCount'] / p['thresholds']['clear_scale'])


def conserve_special(f, p):
    return -int(f['usesSpecial'] and not f['blockerHitEstimate'])


# Authored without demonstrations. These are hypotheses, not tuned strategies.
STRATEGIES = (('objective_progress', objective_progress), ('open_board', open_board),
              ('build_special', build_special), ('efficient_clear', efficient_clear),
              ('conserve_special', conserve_special))


def strategy_contributions(features, parameters):
    """Return auditable raw values, weights and weighted contributions."""
    import math
    result = []
    seen = set()
    for strategy_id, evaluate in STRATEGIES:
        if strategy_id in seen:
            raise ValueError('Duplicate strategy ID: ' + strategy_id)
        seen.add(strategy_id)
        value = evaluate(features, parameters)
        if type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError('Strategy must return a finite value in [-1, 1]: ' + strategy_id)
        weight = parameters['weights'][strategy_id]
        contribution = value * weight
        if not math.isfinite(contribution):
            raise ValueError('Nonfinite contribution: ' + strategy_id)
        result.append({'id': strategy_id, 'value': value, 'weight': weight, 'score': contribution})
    return result


def score_move(features, parameters=None):
    parameters = load_parameters() if parameters is None else parameters
    return sum(item['score'] for item in strategy_contributions(features, parameters))


def create_policy():
    """Freeze validated parameters for one episode; reload on the next episode."""
    parameters = load_parameters()
    return lambda environment: recommend(environment, parameters)


def recommend(environment, parameters=None):
    parameters = load_parameters() if parameters is None else parameters
    helpers = Match3Features(environment)
    tie_rng = random.Random(helpers.tie_break_seed())
    ranked = []
    for action in helpers.legal_actions():
        features = helpers.strategic_features(action)
        contributions = strategy_contributions(features, parameters)
        score = sum(x['score'] for x in contributions)
        ranked.append({'action': action, 'score': score, 'contributions': contributions,
                       'randomScore': tie_rng.random(), 'features': features})
    ranked.sort(key=lambda item: (item['score'], item['randomScore']), reverse=True)
    return {'id': POLICY_ID, 'strategyIds': [key for key, _ in STRATEGIES], 'parameters': parameters, 'parameterHash': parameter_hash(parameters), 'helperApiVersion': HELPER_API_VERSION,
            'description': ('No strategies yet; all moves score zero.' if not STRATEGIES else 'Prior-knowledge heuristic; no human demonstrations or tuning.') + ' Seeded random tie-breaking.',
            'ranking': ranked, 'preferredAction': ranked[0]['action'] if ranked else None}
