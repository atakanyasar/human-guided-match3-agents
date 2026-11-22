"""Version-owned scoring logic. Keep numeric values in parameters.json."""
import random
from pathlib import Path
from ..helpers import Match3Features, HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash

def load_parameters():
    return _load_parameters(Path(__file__).with_name("parameters.json"))

HUMAN_POLICY_ID = 'human-rationale-v1'


def human_contributions(features, parameters, best_creation):
    """Pilot hypotheses from human demonstrations; see docs/HUMAN_AGENT_V1.md."""
    t=parameters['thresholds'];w=parameters['weights'];f=features
    time=min(1,max(0,f['movesLeft']-1)/t['planning_moves'])
    aimed=min(1,f['createdGoalReach']/t['hit_scale'])*time
    color=int(f['createsColorBall'])*time
    # Prefer an available productive setup over spending an unproductive special.
    defer=-best_creation if f['usesSpecial'] and f['goalHitEstimate']<t['human_direct_goal_min'] else 0
    return [{'id':key,'value':value,'weight':w[key],'score':value*w[key]}
            for key,value in [('human_aimed_special',aimed),('human_color_ball',color),
                              ('human_defer_special',defer)]]


def recommend_human(environment, parameters=None):
    from .prior_snapshot import recommend
    parameters=load_parameters() if parameters is None else parameters
    result=recommend(environment,parameters)
    sensor=Match3Features(environment)
    features=[sensor.human_strategy_features(item['action']) for item in result['ranking']]
    t=parameters['thresholds']
    best=max((max(min(1,f['createdGoalReach']/t['hit_scale']),int(f['createsColorBall']))
              *min(1,max(0,f['movesLeft']-1)/t['planning_moves']) for f in features),default=0)
    for item,f in zip(result['ranking'],features):
        extra=human_contributions(f,parameters,best)
        item['features']=f;item['contributions']+=extra
        item['score']=sum(x['score'] for x in item['contributions'])
    result['ranking'].sort(key=lambda x:(x['score'],x['randomScore']),reverse=True)
    result['id']=HUMAN_POLICY_ID
    result['strategyIds']+=['human_aimed_special','human_color_ball','human_defer_special']
    result['preferredAction']=result['ranking'][0]['action'] if result['ranking'] else None
    result['description']='Human rationale pilot v1: productive special placement, color creation and conditional special conservation; no rollout.'
    return result
