"""Version-owned scoring logic; numeric configuration is in parameters.json."""
import random
from pathlib import Path
from ..helpers import Match3Features, HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash

def load_parameters():
    return _load_parameters(Path(__file__).with_name('parameters.json'))

from .prior_snapshot import recommend, score_move

PLANNING_POLICY_ID = 'planning-v1'


def recommend_planning(environment, parameters=None):
    """Two-ply sampled beam search, authored without human demonstrations.

    Position and direction matter through actual simulated effects. Keeping a
    special/combo earns value when it offers productive continuation actions.
    No guarantee of reaching plans requiring more than two moves.
    """
    parameters=load_parameters() if parameters is None else parameters
    root=Match3Features(environment)
    result=recommend(environment, parameters)
    result['id']=PLANNING_POLICY_ID
    if any(any(row) for row in root.observation()['covered']):
        result['description']='Planning fallback: visible prior heuristic while cells are hidden.'
        result['simulationCalls']=0
        return result
    t=parameters['thresholds'];w=parameters['weights'];calls=0
    initial=root.planning_state()

    def value(sensor):
        s=sensor.planning_state()
        return {
            'plan_goal':w['plan_goal']*(s['cleared']-initial['cleared']),
            'plan_damage':w['plan_damage']*(initial['remainingLayers']-s['remainingLayers']),
            'plan_access':w['plan_access']*(initial['blockers']-s['blockers']),
            'plan_inventory':w['plan_inventory']*(s['specials']-initial['specials']) if s['moves']>0 else 0,
            'plan_mobility':w['plan_mobility']*(s['mobility']-initial['mobility']),
            'plan_tempo':-w['plan_tempo']*(initial['moves']-s['moves']),
            'plan_terminal':w['plan_win']*int(s['won'])-w['plan_loss']*int(s['lost']),
        }
    for item in result['ranking']:
        totals={};sample_scores=[]
        for sample in range(int(t['plan_samples'])):
            child=root.sample_transition(item['action'],sample);calls+=1
            chosen=value(child);best=sum(chosen.values())
            candidates=[]
            for action in child.legal_actions():
                f=child.strategic_features(action)
                candidates.append((score_move(f,parameters),action))
            candidates.sort(key=lambda x:x[0],reverse=True)
            for _,action in candidates[:int(t['plan_beam'])]:
                leaf=child.sample_transition(action,sample);calls+=1
                terms=value(leaf)
                score=sum(terms.values())
                if score>best:best=score;chosen=terms
            sample_scores.append(best)
            for key,v in chosen.items():totals[key]=totals.get(key,0)+v/t['plan_samples']
        risk=w['plan_risk']*(max(sample_scores)-min(sample_scores))
        item['contributions']=[{'id':key,'score':v,'value':v/w.get(key,1) if w.get(key,1) else 0,'weight':w.get(key,1)} for key,v in totals.items()]
        item['contributions'].append({'id':'plan_risk','score':-risk,'value':-(max(sample_scores)-min(sample_scores)),'weight':w['plan_risk']})
        item['score']=sum(totals.values())-risk
    result['ranking'].sort(key=lambda x:(x['score'],x['randomScore']),reverse=True)
    result['preferredAction']=result['ranking'][0]['action'] if result['ranking'] else None
    result['strategyIds']=list(value(root))+['plan_risk']
    result['simulationCalls']=calls
    result['description']='Two-ply sampled planning; independent RNG; beam-limited continuations.'
    return result
