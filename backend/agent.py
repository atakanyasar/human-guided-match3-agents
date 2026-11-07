"""Editable move-scoring policy. LLM strategy changes belong HERE.

Use only the public feature API from agent_helpers.py. Do not import the engine,
read helper private fields, or duplicate game mechanics here. Add new sensors to
agent_helpers.py without altering existing helper contracts. Increment POLICY_ID
whenever scoring/ordering changes, so saved demonstrations remain traceable.
"""
import random
from agent_helpers import Match3Features, HELPER_API_VERSION

POLICY_ID = 'immediate-clear-random-ties-v1'


def score_move(features):
    """Change weights/conditions here. No engine interaction or side effects.

    Examples of available features: immediateClearCount, createdSpecials,
    combinesSpecials, adjacentObstacleCount. Current policy stays pure greedy.
    """
    return features['immediateClearCount']


def recommend(environment):
    helpers = Match3Features(environment)
    tie_rng = random.Random(helpers.tie_break_seed())
    ranked = []
    for action in helpers.legal_actions():
        features = helpers.analyze_action(action)
        ranked.append({'action': action, 'score': score_move(features),
                       'randomScore': tie_rng.random(), 'features': features})
    ranked.sort(key=lambda item: (item['score'], item['randomScore']), reverse=True)
    return {'id': POLICY_ID, 'helperApiVersion': HELPER_API_VERSION,
            'description': 'Immediate affected tiles; no cascades, chain effects or objective weighting. Seeded random tie-breaking.',
            'ranking': ranked, 'preferredAction': ranked[0]['action'] if ranked else None}
