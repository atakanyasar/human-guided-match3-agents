#!/usr/bin/env python3
"""Extract verified human states and fit versioned offline V2 weight candidates."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
import human_review
from agents.match3.registry import IMPLEMENTATIONS
from agents.match3.config import parameter_hash
from optimization.ranking import fit,metrics
from optimization.report import render

DEFAULT_EPISODES=['3e0c866a4b9642e28113d4b04e88f3c8','39b3cc6602af48328e4ad7609261bb12']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(episodes,parameters,agent_id='human-v2'):
    decisions=[];sources=[];names=None;policy_id=None
    for identity in episodes:
        episode=human_review.read_episode(identity)
        sources.append({'episode':identity,'sha256':sha(human_review.DATA/(identity+'.json')),
                        'environment':episode['environment']['version'],'level':episode['environment']['levelId']})
        for step in range(len(episode['decisions'])):
            if episode['decisions'][step].get('actor') in ('agent','human-quick'):continue
            result=human_review.inspect({'humanEpisode':identity,'step':step},parameters=parameters,agent_id=agent_id)
            if policy_id is None:policy_id=result['policyId']
            rows=result['ranking'];current=[t['id'] for t in rows[0]['contributions']]
            if names is None:names=current
            if names!=current:raise ValueError('Inconsistent strategy order.')
            candidates=[{'action':r['action'],'randomScore':r['randomScore'],
                         'values':[t['value'] for t in r['contributions']]} for r in rows]
            human=result['humanReview']['humanAction']
            decisions.append({'episode':identity,'step':step,'reason':result['humanReview']['reason'],
                              'humanIndex':next(i for i,c in enumerate(candidates) if c['action']==human),
                              'candidates':candidates})
            print(f'Extracted {identity[:8]} decision {step+1}/{len(episode["decisions"])}',flush=True)
    return {'schemaVersion':1,'policyId':policy_id,'parameterHash':parameter_hash(parameters),
            'agentId':agent_id,'parameters':parameters,'strategyIds':names,'sources':sources,'decisions':decisions,
            'codeHashes':{str(p.relative_to(ROOT)):sha(p) for p in
                          [ROOT/'backend/match3.py',ROOT/'backend/human_review.py']+
                          sorted((ROOT/'backend/agents/match3').rglob('*.py'))}}



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent',choices=['human-v2','human-v2.2','human-v3'],default='human-v2')
    parser.add_argument('--episode',action='append',help='Repeat to select curated training episodes.')
    parser.add_argument('--dataset',type=Path,help='Reuse a previously extracted frozen dataset.')
    parser.add_argument('--sweeps',type=int,default=300)
    args=parser.parse_args()
    parameters=IMPLEMENTATIONS[args.agent][1]()
    if args.dataset:
        dataset=json.loads(args.dataset.read_text())
        if dataset.get('agentId','human-v2')!=args.agent:raise ValueError('Dataset belongs to a different agent.')
        if dataset['parameterHash']!=parameter_hash(parameters):raise ValueError('Dataset parameters differ; re-extract features.')
        for path,digest in dataset['codeHashes'].items():
            if sha(ROOT/path)!=digest:raise ValueError('Feature code changed; re-extract dataset.')
    else:dataset=extract(args.episode or DEFAULT_EPISODES,parameters,args.agent)
    policy_id=dataset['policyId']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'output/weight-tuning'/stamp;out.mkdir(parents=True)
    (out/'dataset.json').write_text(json.dumps(dataset,indent=2)+'\n')
    names=dataset['strategyIds'];initial=[parameters['weights'][n] for n in names]
    runs=[]
    for reg in (0.0,0.0001,0.001,0.01):
        print(f'Optimizing lambda={reg}',flush=True)
        run=fit(dataset['decisions'],initial,regularization=reg,max_sweeps=args.sweeps)
        runs.append(run)
    winner=min(runs,key=lambda r:(-r['selected']['matches'],r['selected']['meanRank'],r['selected']['meanPositiveGap'],
                                  sum((a-b)**2 for a,b in zip(r['selected']['weights'],initial))))
    weights=winner['selected']['weights'];candidate=deepcopy(parameters)
    candidate['weights'].update(zip(names,weights))
    before=metrics(dataset['decisions'],initial);after=metrics(dataset['decisions'],weights)
    # Verify actual runtime ranking, not only matrix arithmetic. Candidate weights
    # must not change features (including setup shortlisting and random tie keys).
    for d,expected in zip(dataset['decisions'],after['decisions']):
        actual=human_review.inspect({'humanEpisode':d['episode'],'step':d['step']},parameters=candidate,agent_id=args.agent)
        rows=actual['ranking']
        by_action={json.dumps(c['action'],sort_keys=True):c for c in d['candidates']}
        for row in rows:
            frozen=by_action[json.dumps(row['action'],sort_keys=True)]
            if [t['value'] for t in row['contributions']]!=frozen['values']:
                raise ValueError('Weights changed feature extraction; linear fitting invalid.')
        if actual['humanReview']['rank']!=expected['rank']:
            raise ValueError('Runtime ranking differs from offline ranking.')
    results={'schemaVersion' :1,'policyId':policy_id,'trainingOnly':True,'runtimeVerifiedDecisions':len(dataset['decisions']),
             'strategyIds':names,'baseline':before,'candidate':after,'runs':runs,
             'selectedRegularization':winner['regularization'],'selectedSweep':winner['selected']['sweep'],
             'candidateParameterHash':parameter_hash(candidate),
             'strictFeasibility':'certified by found weights' if after['strictMarginDecisions']==after['count'] else
              'impossible: identical feature vectors' if any(d['identicalFeatureAlternatives'] for d in after['decisions']) else
              'unresolved: iterative optimization is not an infeasibility proof'}
    results['optimizationCodeHashes']={str(p.relative_to(ROOT)):sha(p) for p in
        [ROOT/'backend/optimization/ranking.py',ROOT/'backend/optimization/report.py',Path(__file__).resolve()]}
    (out/'report.md').write_text(render(dataset,results,candidate))
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    (out/'candidate.parameters.json').write_text(json.dumps(candidate,indent=2)+'\n')
    print(f'Baseline {before["matches"]}/{before["count"]}; candidate {after["matches"]}/{after["count"]}')
    print(out)

if __name__=='__main__':main()
