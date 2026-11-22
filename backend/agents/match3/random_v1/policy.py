"""Version-owned scoring logic; numeric configuration is in parameters.json."""
import random
from pathlib import Path
from ..helpers import Match3Features, HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash

def load_parameters():
    return _load_parameters(Path(__file__).with_name('parameters.json'))

def recommend_random(environment, parameters=None):
    """Uniform seeded ranking of legal actions, with no strategy contributions."""
    parameters = load_parameters() if parameters is None else parameters
    helpers = Match3Features(environment)
    rng = random.Random(helpers.tie_break_seed())
    ranked = [{'action': action, 'score': 0, 'contributions': [],
               'features': {}, 'randomScore': rng.random()}
              for action in helpers.legal_actions()]
    ranked.sort(key=lambda item: item['randomScore'], reverse=True)
    return {'id': 'random-v1', 'strategyIds': [], 'parameters': parameters,
            'parameterHash': parameter_hash(parameters), 'helperApiVersion': HELPER_API_VERSION,
            'description': 'Uniform legal-action baseline; seeded random ranking.',
            'ranking': ranked, 'preferredAction': ranked[0]['action'] if ranked else None}
