"""Agent selection and episode-scoped configuration; each version owns its scoring and parameters."""
from .config import load_parameters
from .explanations import annotate
from .prior_v1 import policy as prior_v1
from .greedy_v1 import policy as greedy_v1
from .random_v1 import policy as random_v1
from .planning_v1 import policy as planning_v1
from .human_v1 import policy as human_v1
from .human_v2 import policy as human_v2
from .human_v2_2 import policy as human_v2_2

from .human_v3 import policy as human_v3

from .human_v3_4 import policy as human_v3_4

from .llm_v1 import policy as llm_v1

from .llm_v2 import policy as llm_v2

LATEST_AGENT = 'human-v3.4'
DEFAULT_AGENT = LATEST_AGENT
AGENTS = (
    {'id':'human-v3.4','name':'Human rationales · v3.4'},
    {'id': 'llm-v2', 'name': 'LLM strategy · v2 (prepare vs. immediate)'},
    {'id': 'llm-v1', 'name': 'LLM strategy · v1 (tool-assisted)'},
    {'id': 'human-v3', 'name': 'Human rationales · v3'},
    {'id': 'human-v2.2', 'name': 'Human rationales · v2.2 (structural patterns)'},
    {'id': 'human-v2', 'name': 'Human rationales · v2 (no Prior)'},
    {'id': 'human-v1', 'name': 'Human rationales · v1'},
    {'id': 'planning', 'name': 'Planning · two moves'},
    {'id': 'prior', 'name': 'Prior knowledge'},
    {'id': 'greedy', 'name': 'Greedy baseline'},
    {'id': 'random', 'name': 'Random baseline'},
)


def agent_options():
    return [dict(item,latest=item['id']==LATEST_AGENT) for item in AGENTS]


# Each entry owns recommendation and parameter loading. Add future versions here
# without modifying earlier versions or adding a dispatch conditional elsewhere.
IMPLEMENTATIONS = {
    'human-v3.4': (human_v3_4.recommend_human_v3_4, human_v3_4.load_parameters),
    'llm-v2': (llm_v2.recommend_llm_v2, llm_v2.load_parameters),
    'llm-v1': (llm_v1.recommend_llm_v1, llm_v1.load_parameters),
    'human-v3': (human_v3.recommend_human_v3, human_v3.load_parameters),
    'human-v2.2': (human_v2_2.recommend_human_v2_2, human_v2_2.load_parameters),
    'prior': (prior_v1.recommend, load_parameters),
    'greedy': (greedy_v1.recommend_greedy, greedy_v1.load_parameters),
    'random': (random_v1.recommend_random, random_v1.load_parameters),
    'planning': (planning_v1.recommend_planning, planning_v1.load_parameters),
    'human-v1': (human_v1.recommend_human, human_v1.load_parameters),
    'human-v2': (human_v2.recommend_human_v2, human_v2.load_parameters),
}


def recommend_agent(agent_id, environment, parameters):
    return annotate(IMPLEMENTATIONS[agent_id][0](environment, parameters),agent_id)


def create_agent(agent_id='latest'):
    if agent_id=='latest':agent_id=LATEST_AGENT
    if not isinstance(agent_id, str) or agent_id not in IMPLEMENTATIONS:
        raise ValueError('Unknown agent selection.')
    evaluate, load = IMPLEMENTATIONS[agent_id]
    parameters = load()

    def run(environment):
        result = recommend_agent(agent_id, environment, parameters)
        result['selectionId'] = agent_id
        return result
    return run
