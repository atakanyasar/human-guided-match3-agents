"""Version-owned scoring logic. Keep numeric values in parameters.json."""
import random
from pathlib import Path
from ..helpers import Match3Features, HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash

def load_parameters():
    return _load_parameters(Path(__file__).with_name("parameters.json"))

HUMAN_V2_POLICY_ID = 'human-rationale-v2'


def rationale_v2_contributions(f, p, opportunity):
    """No Prior terms. Rationale provenance and assumptions: agent-reviews/human-rationale-v2.md."""
    w=p['weights'];t=p['thresholds']
    horizon=min(1,max(0,f['movesLeft']-1)/t['v2_horizon'])
    reach=min(1,f['createdGoalReach']/t['v2_hit_scale'])
    creates=bool(f['createdSpecials'])
    color=bool(f['createsColorBall'])
    before=f['colorDistanceBefore'];after=f['colorDistancePreview']
    approaches=before is not None and after is not None and after<before
    terms={
        'v2_color_combo':int(f['colorCombo']),
        'v2_combo':int(f['ordinaryCombo']),
        'v2_color_create':int(color)*horizon,
        'v2_aimed_create':reach*horizon,
        'v2_special_create':int(creates)*horizon,
        'v2_finish':min(1,f['obstacleFinishes']/t['v2_hit_scale']),
        'v2_special_hits':min(1,f['obstacleContacts']/t['v2_hit_scale']) if f['usesSpecial'] else 0,
        'v2_owl':min(1,f['owlReleases']/t['v2_hit_scale']),
        'v2_near_create':int(f['createsNearSpecial'])*horizon,
        'v2_approach_color':int(approaches)*horizon,
        'v2_setup':f.get('nextCreationValue',0)*horizon,
        'v2_defer_color':-int(f['hasColorBall'] and f['usesSpecial'] and not f['colorCombo'] and f['obstacleContacts']==0),
        'v2_clear_opportunity':min(1,f['immediateClearCount']/t['v2_clear_scale']) if f['hasColorBall'] or opportunity else 0,
        'v2_fallback_hits':min(1,f['obstacleContacts']/t['v2_hit_scale']) if not opportunity else 0,
    }
    return [{'id':k,'value':v,'weight':w[k],'score':v*w[k]} for k,v in terms.items()]


def recommend_human_v2(environment, parameters=None):
    """Rationale-only policy, bounded sampled setup analysis, no inherited Prior score."""
    parameters=load_parameters() if parameters is None else parameters
    sensor=Match3Features(environment);rng=random.Random(sensor.tie_break_seed())
    rows=[{'action':a,'features':sensor.rationale_features(a),'randomScore':rng.random()} for a in sensor.legal_actions()]
    t=parameters['thresholds'];calls=0
    # Prioritize structural candidates for bounded lookahead; this order uses no Prior.
    candidates=sorted(rows,key=lambda x:(bool(x['features']['createdSpecials']),x['features']['immediateClearCount'],x['randomScore']),reverse=True)
    curtain=sensor.observation().get('curtain')
    if not curtain or curtain['open']:
        for row in candidates[:int(t['v2_setup_candidates'])]:
            if row['features']['movesLeft']<2:continue
            samples=[]
            for sample in range(int(t['v2_setup_samples'])):
                child=sensor.rationale_transition(row['action'],sample);calls+=1
                best=0
                for a in child.legal_actions():
                    f=child.human_strategy_features(a)
                    if f['createdSpecials']:
                        best=max(best,1 if f['createsColorBall'] else min(1,f['createdGoalReach']/t['v2_hit_scale']))
                samples.append(best)
            row['features']['nextCreationValue']=sum(samples)/len(samples)
    opportunity=any(f['movesLeft']>1 and (f['createdSpecials'] or f['colorCombo'] or f['ordinaryCombo'] or f.get('nextCreationValue',0) or f['createsNearSpecial']) for f in (r['features'] for r in rows))
    for row in rows:
        row['contributions']=rationale_v2_contributions(row['features'],parameters,opportunity)
        row['score']=sum(x['score'] for x in row['contributions'])
    rows.sort(key=lambda x:(x['score'],x['randomScore']),reverse=True)
    return {'id':HUMAN_V2_POLICY_ID,'strategyIds':[x['id'] for x in rows[0]['contributions']] if rows else [],'parameters':parameters,'parameterHash':parameter_hash(parameters),'helperApiVersion':HELPER_API_VERSION,'description':'Rationale-only v2; no Prior terms; bounded independent-sample setup estimates.','simulationCalls':calls,'ranking':rows,'preferredAction':rows[0]['action'] if rows else None}
