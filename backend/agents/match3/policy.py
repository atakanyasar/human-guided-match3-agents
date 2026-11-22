"""Editable move-scoring policy. LLM strategy changes belong HERE.

Use only the public feature API from helpers.py. Do not import the engine,
read helper private fields, or duplicate game mechanics here. Add new sensors to
helpers.py without altering existing helper contracts. Increment POLICY_ID
whenever scoring/ordering changes, so saved demonstrations remain traceable.
"""
import random
from .helpers import Match3Features, HELPER_API_VERSION
from .config import load_parameters, parameter_hash

POLICY_ID = 'prior-knowledge-v1'

# (stable strategy ID, pure function(features, parameters)). Add only approved
# human strategies here. Functions return a finite contribution in [-1, 1];
# weights belong in parameters.json, keyed by the same ID.
def objective_progress(f, p):
    return min(1, f['goalHitEstimate'] / p['thresholds']['hit_scale'])


def open_board(f, p):
    return min(1, f['blockerHitEstimate'] / p['thresholds']['hit_scale'])


def build_special(f, p):
    value = sum(p['thresholds']['value_' + x['type']] for x in f['createdSpecials'])
    return min(1, value) * min(1, max(0, f['movesLeft']-1) / p['thresholds']['planning_moves'])


def efficient_clear(f, p):
    return min(1, f['immediateClearCount'] / p['thresholds']['clear_scale'])


def conserve_special(f, p):
    return -int(f['usesSpecial'] and not f['blockerHitEstimate'])


# Authored without demonstrations. These are hypotheses, not tuned strategies.
STRATEGIES = (('objective_progress', objective_progress), ('open_board', open_board),
              ('build_special', build_special), ('efficient_clear', efficient_clear),
              ('conserve_special', conserve_special))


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


def strategy_contributions(features, parameters):
    """Return auditable raw values, weights and weighted contributions."""
    import math
    result = []
    seen = set()
    for strategy_id, evaluate in STRATEGIES:
        if strategy_id in seen:
            raise ValueError('Duplicate strategy ID: ' + strategy_id)
        seen.add(strategy_id)
        value = evaluate(features, parameters)
        if type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError('Strategy must return a finite value in [-1, 1]: ' + strategy_id)
        weight = parameters['weights'][strategy_id]
        contribution = value * weight
        if not math.isfinite(contribution):
            raise ValueError('Nonfinite contribution: ' + strategy_id)
        result.append({'id': strategy_id, 'value': value, 'weight': weight, 'score': contribution})
    return result


def score_move(features, parameters=None):
    parameters = load_parameters() if parameters is None else parameters
    return sum(item['score'] for item in strategy_contributions(features, parameters))


def create_policy():
    """Freeze validated parameters for one episode; reload on the next episode."""
    parameters = load_parameters()
    return lambda environment: recommend(environment, parameters)


def recommend(environment, parameters=None, *, baseline=False):
    parameters = load_parameters() if parameters is None else parameters
    helpers = Match3Features(environment)
    tie_rng = random.Random(helpers.tie_break_seed())
    ranked = []
    for action in helpers.legal_actions():
        features = helpers.analyze_action(action) if baseline else helpers.strategic_features(action)
        contributions = [] if baseline else strategy_contributions(features, parameters)
        score = greedy_score_move(features, parameters) if baseline else sum(x['score'] for x in contributions)
        ranked.append({'action': action, 'score': score, 'contributions': contributions,
                       'randomScore': tie_rng.random(), 'features': features})
    ranked.sort(key=lambda item: (item['score'], item['randomScore']), reverse=True)
    return {'id': 'configurable-greedy-v1' if baseline else POLICY_ID, 'strategyIds': [] if baseline else [key for key, _ in STRATEGIES], 'parameters': parameters, 'parameterHash': parameter_hash(parameters), 'helperApiVersion': HELPER_API_VERSION,
            'description': ('Greedy baseline.' if baseline else 'No strategies yet; all moves score zero.' if not STRATEGIES else 'Prior-knowledge heuristic; no human demonstrations or tuning.') + ' Seeded random tie-breaking.',
            'ranking': ranked, 'preferredAction': ranked[0]['action'] if ranked else None}


def recommend_greedy(environment, parameters=None):
    """Original configurable greedy baseline, kept separate from human strategies."""
    return recommend(environment, parameters, baseline=True)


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
