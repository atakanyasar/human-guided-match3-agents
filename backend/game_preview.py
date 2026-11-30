"""Ephemeral agent play from the current live board."""
from copy import deepcopy
from agents.match3.registry import recommend_agent
from agents.match3.config import with_weights


def inspect(session,body):
    if type(body.get('step')) is not int or body['step']!=session.index:
        raise ValueError('The source board changed. Reload the preview.')
    branch=body.get('branch',[])
    if not isinstance(branch,list) or len(branch)>200:
        raise ValueError('Invalid preview history.')
    env=deepcopy(session.environment)
    for action in branch:
        if not env.step(action)['ok']:
            raise ValueError('Invalid preview move.')
    original=session.agent(env)
    parameters=with_weights(original['parameters'],body.get('weights',{}))
    agent_id=original['selectionId']
    agent=recommend_agent(agent_id,env,parameters)
    if body.get('forward'):
        action=agent['preferredAction']
        if action is None or not env.step(action)['ok']:
            raise ValueError('No agent move is available.')
        branch=branch+[action]
        agent=recommend_agent(agent_id,env,parameters)
    agent['selectionId']=agent_id
    return dict(ok=True,branch=branch,snapshot=dict(
        environment=env.metadata,seed=session.seed,step=session.index,canUndo=False,
        observation=env.observe(),legalActions=env.legal_actions(),outcome=env.outcome(),agent=agent))
