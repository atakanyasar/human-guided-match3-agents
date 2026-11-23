"""Version-owned scoring logic. Keep numeric values in parameters.json."""
import random
from pathlib import Path
from ..helpers import Match3Features, HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash

def load_parameters():
    return _load_parameters(Path(__file__).with_name("parameters.json"))

HUMAN_V2_POLICY_ID = 'human-rationale-v2.2.3'


def rationale_v2_contributions(f, p, opportunity):
    """No Prior terms. Rationale provenance and assumptions: agent-reviews/human-rationale-v2.md."""
    w=p['weights'];t=p['thresholds']
    horizon=min(1,max(0,f['movesLeft']-1)/t['v2_horizon'])
    reach=max(min(1,f['createdGoalReach']/t['v2_hit_scale']),
              f.get('createdRocketReach',0)/t['rocket_hit_scale'])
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


def recommend_human_v2_2(environment, parameters=None):
    """Version-owned rationale scoring plus extensible structural preparation evidence."""
    parameters=load_parameters() if parameters is None else parameters
    sensor=Match3Features(environment);rng=random.Random(sensor.tie_break_seed())
    rows=[{'action':a,'features':sensor.rationale_features(a),'randomScore':rng.random()} for a in sensor.legal_actions()]
    t=parameters['thresholds'];calls=0
    from .patterns import detect, PATTERNS
    focused=sensor.focused_setup_contexts()
    for row in rows:
        rockets=sensor.created_rocket_activation_options(row['action'])
        row['features']['createdRocketActivations']=rockets
        row['features']['createdRocketReach']=max((x['bestObstacleReach'] for x in rockets),default=0)
        context=focused['contexts'].get(repr(row['action']),
            {'supported':False,'reason':'No currently clearable local color target.','opportunities':[]})
        row['features']['setupSupported']=context['supported']
        row['features']['setupLimitation']=context.get('reason',context.get('uncertainty'))
        row['patterns']=detect(context) if context['supported'] else {}
        row['features']['patternEvidence']=row['patterns']
        for pattern in PATTERNS:
            identity=pattern.id
            evidence=row['patterns'].get(identity,[])
            # Rocket reach is not capped: six reachable obstacles must exceed three.
            row['features'][identity]=max((x['bestObstacleReach']/t['rocket_hit_scale'] if identity=='rocket_preparation' else min(1,x['goalReach']/t['pattern_hit_scale'])
                if pattern.value_mode=='reach' else 1 for x in evidence),default=0)
        row['features']['nextCreationValue']=0
    opportunity=any(f['movesLeft']>1 and (any(f.get(p.id,0) for p in PATTERNS) or f['createdSpecials'] or f['colorCombo'] or f['ordinaryCombo'] or f.get('nextCreationValue',0) or f['createsNearSpecial']) for f in (r['features'] for r in rows))
    for row in rows:
        row['contributions']=rationale_v2_contributions(row['features'],parameters,opportunity)
        horizon=min(1,max(0,row['features']['movesLeft']-1)/t['v2_horizon'])
        for pattern in PATTERNS:
            identity=pattern.id
            value=row['features'][identity]*horizon;weight=parameters['weights'][identity]
            row['contributions'].append({'id':identity,'value':value,'weight':weight,'score':value*weight})
        row['score']=sum(x['score'] for x in row['contributions'])
    rows.sort(key=lambda x:(x['score'],x['randomScore']),reverse=True)
    return {'id':HUMAN_V2_POLICY_ID,'strategyIds':[x['id'] for x in rows[0]['contributions']] if rows else [],'parameters':parameters,'parameterHash':parameter_hash(parameters),'helperApiVersion':HELPER_API_VERSION,'description':'V2.2: structural known-tile preparations; no sampled setup lookahead.','simulationCalls':calls,'setupAnalysis':focused['statistics'],'ranking':rows,'preferredAction':rows[0]['action'] if rows else None}
