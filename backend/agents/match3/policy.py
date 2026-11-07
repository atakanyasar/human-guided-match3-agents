"""Editable move-scoring policy. LLM strategy changes belong HERE.

Use only the public feature API from helpers.py. Do not import the engine,
read helper private fields, or duplicate game mechanics here. Add new sensors to
helpers.py without altering existing helper contracts. Increment POLICY_ID
whenever scoring/ordering changes, so saved demonstrations remain traceable.
"""
import random
from .helpers import Match3Features, HELPER_API_VERSION
from .config import load_parameters, parameter_hash

POLICY_ID = 'configurable-greedy-v1'


def score_move(features, parameters=None):
    """Change weights/conditions here. No engine interaction or side effects.

    Examples of available features: immediateClearCount, createdSpecials,
    combinesSpecials, adjacentObstacleCount. Current policy stays pure greedy.
    """
    parameters = load_parameters() if parameters is None else parameters
    weights = parameters['weights']
    return (weights['immediate_clear'] * features['immediateClearCount']
            + weights['create_special'] * len(features['createdSpecials'])
            + weights['combine_specials'] * int(features['combinesSpecials'])
            + weights['adjacent_crates'] * features['adjacentObstacleCount'])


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
        features = helpers.analyze_action(action)
        ranked.append({'action': action, 'score': score_move(features, parameters),
                       'randomScore': tie_rng.random(), 'features': features})
    ranked.sort(key=lambda item: (item['score'], item['randomScore']), reverse=True)
    return {'id': POLICY_ID, 'parameters': parameters, 'parameterHash': parameter_hash(parameters), 'helperApiVersion': HELPER_API_VERSION,
            'description': 'Weighted immediate features; no cascade rollout. Seeded random tie-breaking.',
            'ranking': ranked, 'preferredAction': ranked[0]['action'] if ranked else None}
