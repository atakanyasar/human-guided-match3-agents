"""Ephemeral replay/scenario exploration; never modifies research records."""
from copy import deepcopy
from match3 import Match3, canonical_action
from agents.match3.registry import recommend_agent
from agents.match3.config import validate_parameters, parameter_hash, with_weights
import evaluation_results
from level_loader import historical_version


def inspect(body):
    run=evaluation_results.read_run(body.get('run'))
    index=body.get('episode')
    if type(index) is not int or not 0<=index<len(run['episodes']):raise ValueError('Invalid episode.')
    return inspect_episode(run['episodes'][index],body)


def inspect_episode(row,body):
    step=body.get('step',0);branch=body.get('branch',[])
    actions=row.get('actions',[])
    if row.get('status') not in ('won','lost'):raise ValueError('Only completed episodes can be replayed.')
    if type(step) is not int or not 0<=step<=len(actions):raise ValueError('Invalid step.')
    if not isinstance(branch,list) or len(branch)>100:raise ValueError('Invalid scenario branch.')
    version=row['environment']['version']
    env=Match3(row['level'],directional_swaps=version in ('0.8.0','0.9.0'),stationary_lanterns=version in ('0.8.0','0.9.0','0.10.0','0.11.0'),
               rules_version=historical_version(row['level'],version));env.reset(row['seed'])
    if env.metadata['version']!=row['environment']['version']:raise ValueError('Environment version differs from this run.')
    env.moves=row['moveLimit']
    for action in actions[:step]:
        if action not in env.legal_actions():raise ValueError('Replay action is illegal under the current engine.')
        if not env.step(action)['ok']:raise ValueError('Replay transition failed.')
    env.directional_swaps=False
    for action in branch:
        if not env.step(action)['ok']:raise ValueError('Invalid scenario action.')
    cfg=row['agentConfig'];parameters=validate_parameters(cfg['parameters'])
    if parameter_hash(parameters)!=cfg['parameterHash']:raise ValueError('Saved parameter hash mismatch.')
    original_parameters=deepcopy(parameters)
    if 'weights' in body:parameters=with_weights(parameters,body['weights'])
    recommendation=recommend_agent(row.get('policyAgent',row['agent']),env,parameters)
    if recommendation['id']!=cfg['id']:raise ValueError('Policy version differs from this run.')
    return {'ok':True,'observation':env.observe(),'status':env.status,'ranking':recommendation['ranking'],
            'parameters':parameters,'originalParameters':original_parameters,
            'recordedAction':canonical_action(actions[step]) if step<len(actions) and not branch else None,
            'step':step,'branchLength':len(branch),'totalSteps':len(actions),
            'seed':row['seed'],'agent':row['agent'],'simulationCalls':recommendation.get('simulationCalls',0),
            'note':'Scores regenerated using current code, unordered swaps and the displayed weights. Historical states retain their original replay semantics. Scenario branches use the episode RNG; hypothetical outcomes are not observable predictions.'}
