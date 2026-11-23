"""Read-only comparison of recorded human choices with current V2."""
import json
from pathlib import Path
from match3 import Match3, canonical_action
from agents.match3.human_v2.policy import recommend_human_v2, load_parameters
from recording import compact_observation

DATA=Path(__file__).resolve().parents[1]/'data'/'episodes'


def read_episode(identity):
    if not isinstance(identity,str) or len(identity)!=32 or any(c not in '0123456789abcdef' for c in identity):raise ValueError('Invalid episode ID.')
    path=DATA/(identity+'.json')
    if path.is_symlink():raise ValueError('Invalid episode path.')
    return json.loads(path.read_text())


def episodes():
    rows=[]
    for path in sorted(DATA.glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        try:x=read_episode(path.stem)
        except (ValueError,OSError):continue
        if x.get('schemaVersion')!=2 or not x.get('decisions'):continue
        rows.append({'id':path.stem,'level':x['environment'].get('levelId'),'seed':x['seed'],'decisions':len(x['decisions'])})
    return rows


def inspect(body, *, parameters=None, agent_id='human-v2'):
    x=read_episode(body.get('humanEpisode'));step=body.get('step',0)
    if x.get('schemaVersion')!=2:raise ValueError('Only schema-v2 human episodes are supported.')
    decisions=x['decisions']
    if type(step) is not int or not 0<=step<len(decisions):raise ValueError('Invalid human decision index.')
    env=Match3(x['environment']['levelId'],directional_swaps=x['environment']['version'] in ('0.8.0','0.9.0'));env.reset(x['seed'])
    if env.metadata['version']!=x['environment']['version']:raise ValueError('Environment version mismatch.')
    for d in decisions[:step]:
        if not env.step(d['action'])['ok']:raise ValueError('Recorded trajectory cannot be reconstructed.')
    d=decisions[step];saved=next(s for s in x['states'] if s['id']==d['beforeStateId'])
    observation=compact_observation(env.observe())
    # Legacy rectangular boards predate the optional absent-cell mask.
    if 'absent' not in saved['observation'] and not any(any(row) for row in observation.get('absent',[])):
        observation.pop('absent',None)
    if observation!=saved['observation']:raise ValueError('Reconstructed state differs from saved human observation.')
    env.directional_swaps=False
    from agents.match3.registry import IMPLEMENTATIONS
    if agent_id not in ('human-v2','human-v2.2'):raise ValueError('Unsupported human-review agent.')
    recommend,load=IMPLEMENTATIONS[agent_id]
    result=recommend(env,load() if parameters is None else parameters);ranking=result['ranking']
    human=next((r for r in ranking if r['action']==canonical_action(d['action'])),None)
    if human is None:raise ValueError('Human action is not legal in the reconstructed state.')
    best=ranking[0];hm={t['id']:t for t in human['contributions']};am={t['id']:t for t in best['contributions']}
    comparison=[{'id':key,'human':hm[key]['score'],'agent':am[key]['score'],'difference':hm[key]['score']-am[key]['score'],'weight':hm[key]['weight'],'humanValue':hm[key]['value'],'agentValue':am[key]['value']} for key in hm]
    return {'ok':True,'observation':env.observe(),'status':env.status,'ranking':ranking,'policyId':result['id'],'recordedAction':canonical_action(d['action']),'step':step,'branchLength':0,'totalSteps':len(decisions),'seed':x['seed'],'agent':agent_id,'note':agent_id+' with supplied/current weights and unordered swaps evaluated on the verified recorded human state; not the agent shown during collection. Positive difference favors the human choice.', 'humanReview':{'reason':d.get('rationale',''),'rejectedAlternatives':d.get('rejectedAlternatives',[]),'humanAction':human['action'],'agentAction':best['action'],'humanScore':human['score'],'agentScore':best['score'],'rank':ranking.index(human)+1,'agreement':human['action']==best['action'],'terms':comparison,'humanFeatures':human['features'],'agentFeatures':best['features']}}
