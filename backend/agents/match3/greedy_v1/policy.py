"""Version-owned scoring logic; numeric configuration is in parameters.json."""
import random
from pathlib import Path
from ..helpers import Match3Features, HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash

def load_parameters():
    return _load_parameters(Path(__file__).with_name('parameters.json'))

def greedy_score_move(features, parameters=None):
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


def recommend_greedy(environment, parameters=None):
    parameters=load_parameters() if parameters is None else parameters
    sensor=Match3Features(environment)
    rng=random.Random(sensor.tie_break_seed())
    rows=[]
    for action in sensor.legal_actions():
        features=sensor.analyze_action(action)
        rows.append({'action':action,'score':greedy_score_move(features,parameters),
                     'contributions':[],'randomScore':rng.random(),'features':features})
    rows.sort(key=lambda x:(x['score'],x['randomScore']),reverse=True)
    return {'id':'configurable-greedy-v1','strategyIds':[],'parameters':parameters,
            'parameterHash':parameter_hash(parameters),'helperApiVersion':HELPER_API_VERSION,
            'description':'Greedy baseline. Seeded random tie-breaking.',
            'ranking':rows,'preferredAction':rows[0]['action'] if rows else None}
