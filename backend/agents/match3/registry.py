"""Agent selection and episode-scoped configuration; scoring stays in policy.py."""
from .config import load_parameters
from .policy import recommend, recommend_random, recommend_planning, recommend_human

DEFAULT_AGENT = 'prior'
AGENTS = (
    {'id': 'human-v1', 'name': 'Human rationales · v1'},
    {'id': 'planning', 'name': 'Planning · two moves'},
    {'id': 'prior', 'name': 'Prior knowledge'},
    {'id': 'greedy', 'name': 'Greedy baseline'},
    {'id': 'random', 'name': 'Random baseline'},
)


def agent_options():
    return [dict(item) for item in AGENTS]


def create_agent(agent_id=DEFAULT_AGENT):
    if not isinstance(agent_id, str) or agent_id not in {x['id'] for x in AGENTS}:
        raise ValueError('Unknown agent selection.')
    parameters = load_parameters()

    def run(environment):
        result = (recommend_human(environment, parameters) if agent_id == 'human-v1' else recommend_planning(environment, parameters) if agent_id == 'planning' else recommend_random(environment, parameters) if agent_id == 'random'
                  else recommend(environment, parameters, baseline=agent_id == 'greedy'))
        result['selectionId'] = agent_id
        return result
    return run
