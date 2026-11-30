#!/usr/bin/env python3
"""Time-bounded random coordinate search on fresh paired seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

from evaluate import ROOT, bounded_episode, provenance
from search_weights import save, heatmap
sys.path.insert(0,str(ROOT/'backend'))
from agents.match3.config import load_parameters, parameter_hash
from agents.match3.human_v3.policy import load_parameters as defaults, STRATEGIES
from optimization.decision_screen import changed_choices
from optimization.random_search import summarize_levels, dominates, propose

LEVELS=('royal-kingdom-64','royal-kingdom-69')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--initial-parameters',type=Path,required=True)
    parser.add_argument('--minutes',type=float,default=30)
    parser.add_argument('--seed-count',type=int,default=4)
    parser.add_argument('--confirmation-seeds',type=int,default=6)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--timeout',type=float,default=180)
    parser.add_argument('--status-file',type=Path,default=ROOT/'match3/tuning-status.json')
    parser.add_argument('--agent', choices=('human-v3','human-v3.4'), default='human-v3')
    parser.add_argument('--decision-screen', action='store_true',
                        help='Skip candidates unchanged on fresh initial-board probes.')
    args=parser.parse_args()
    from agents.match3.registry import IMPLEMENTATIONS
    policy_defaults = IMPLEMENTATIONS[args.agent][1]
    from importlib import import_module
    strategy_ids = import_module(IMPLEMENTATIONS[args.agent][0].__module__).STRATEGIES
    if not 0<args.minutes<float('inf') or not 0<args.timeout<float('inf') or args.seed_count<1 or args.confirmation_seeds<1 or args.workers<1:
        parser.error('Budgets and counts must be positive and finite.')
    args.output.mkdir(parents=True,exist_ok=True)
    initial=load_parameters(args.initial_parameters)
    strategies=tuple(k for k in initial['weights'] if k.startswith('v2_') and k!='v2_setup')
    strategies+=('rocket_preparation','bomb_preparation','propeller_preparation','color_preparation')+strategy_ids
    files=provenance()['fileHashes']
    files['scripts/search_random_weights.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config=dict(agent=args.agent,decisionScreen=args.decision_screen,minutes=args.minutes,seedsPerLevel=args.seed_count,workers=args.workers,confirmationSeeds=args.confirmation_seeds,timeout=args.timeout,
                initialParameterHash=parameter_hash(initial),
                fingerprint=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    path=args.output/'search.json'
    if path.exists():
        state=json.loads(path.read_text())
        if state['config']!=config:raise ValueError('Configuration/code changed. Use another output directory.')
    else:
        state=dict(config=config,runSeed=uuid4().hex,startedAt=datetime.now(timezone.utc).isoformat(),
                   strategies=strategies,current=initial,momentum=None,trials=[],evaluations={},elapsedSeconds=0)
    started=time.monotonic()
    previous_elapsed=state['elapsedSeconds']
    deadline=started+max(0,args.minutes*60-previous_elapsed)

    def publish(stage):
        elapsed=previous_elapsed+time.monotonic()-started
        state['elapsedSeconds']=elapsed
        save(path,state)
        save(args.output/'current-parameters.json',state['current'])
        count=sum(len(e['rows']) for e in state['evaluations'].values())
        save(args.status_file,dict(mode='random-paired',stage=stage,complete=state.get('complete',False),
             elapsedSeconds=elapsed,timeBudgetSeconds=args.minutes*60,
             remainingUpperSeconds=max(0,deadline-time.monotonic()),completedEpisodes=count,
             skippedCandidates=len(state.get('skippedCandidates',[])),workers=args.workers,seedsPerLevel=args.seed_count,confirmationSeeds=args.confirmation_seeds,trials=state['trials'],levels=LEVELS,
             searchDirectory=args.output.name,updatedAt=datetime.now(timezone.utc).isoformat()))

    def episode(level, seed, parameters):
        remaining=deadline-time.monotonic()
        if remaining<=0:return None
        return bounded_episode(args.agent,level,seed,min(args.timeout,remaining),100,parameters)

    def evaluate_pair(trial,stages,seeds,label):
        for role,key in stages.items():
            state['evaluations'].setdefault(key,dict(parameters=trial['incumbent'] if role=='incumbent'
                                                      else trial['parameters'],rows=[]))
        jobs=[]
        for role,key in stages.items():
            record=state['evaluations'][key]
            for level in LEVELS:
                for seed in seeds:
                    if not any(r['level']==level and r['seed']==seed for r in record['rows']):
                        jobs.append((key,level,seed,record['parameters']))
        publish(label)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(episode,level,seed,p):(key,level,seed) for key,level,seed,p in jobs}
            for future in as_completed(futures):
                row=future.result()
                if row is None:continue
                key,level,seed=futures[future]
                state['evaluations'][key]['rows'].append(row)
                publish(label)
                print(key,level,seed,row['status'],flush=True)
        expected=len(LEVELS)*len(seeds)
        return time.monotonic()<deadline and all(len(state['evaluations'][key]['rows'])==expected for key in stages.values())

    publish('Starting random paired search')
    while time.monotonic()<deadline:
        trial=state.get('pending')
        if trial is None:
            index=state.get('proposalCount',len(state['trials']))
            candidate,change=propose(state['current'],policy_defaults(),strategies,index,state['runSeed'],state['momentum'])
            trial=dict(index=index,change=change,parameters=candidate,
                       incumbent=deepcopy(state['current']),
                       seeds=[f"random-search-{state['runSeed']}-{index}-{i}" for i in range(args.seed_count)])
            state['pending']=trial
        if args.decision_screen:
            probe = changed_choices(args.agent, trial['incumbent'], trial['parameters'],
                                    LEVELS, trial['seeds'][:2])
            trial['decisionScreen'] = probe
            if not probe['changed']:
                state.setdefault('skippedCandidates', []).append(dict(
                    index=trial['index'], change=trial['change'], **probe))
                state['momentum'] = None
                state.pop('pending', None)
                # Count skipped proposals so the random generator advances.
                state['proposalCount'] = state.get('proposalCount', len(state['trials'])) + 1
                publish('Skipped unchanged decisions')
                continue
        stages={role:f"random/{trial['index']}/{role}" for role in ('incumbent','candidate')}
        if not evaluate_pair(trial,stages,trial['seeds'],
                             f"Screen {trial['index']+1} · {trial['change']['weight']}"):
            break
        before=summarize_levels(state['evaluations'][stages['incumbent']]['rows'],LEVELS)
        after=summarize_levels(state['evaluations'][stages['candidate']]['rows'],LEVELS)
        accepted=dominates(after,before,LEVELS)
        screening=dict(incumbent=before,candidate=after)
        confirmation=None
        confirmation_seeds=[]
        if accepted:
            confirmation_seeds=[f"random-confirm-{state['runSeed']}-{trial['index']}-{i}"
                                for i in range(args.confirmation_seeds)]
            confirmation_stages={role:f"confirm/{trial['index']}/{role}" for role in ('incumbent','candidate')}
            if not evaluate_pair(trial,confirmation_stages,confirmation_seeds,
                                 f"Confirm {trial['index']+1} · {args.confirmation_seeds} fresh seeds per level"):
                break
            before=summarize_levels(state['evaluations'][confirmation_stages['incumbent']]['rows'],LEVELS)
            after=summarize_levels(state['evaluations'][confirmation_stages['candidate']]['rows'],LEVELS)
            confirmation=dict(incumbent=before,candidate=after)
            accepted=dominates(after,before,LEVELS)
        state['proposalCount'] = trial['index'] + 1
        change=trial['change']
        state['trials'].append(dict(stage=stages['candidate'],change=change,accepted=accepted,
             weights={k:trial['parameters']['weights'][k] for k in strategies},
             levelResults=after,incumbentResults=before,
             objective=[sum(v['failures'] for v in after.values()),
                        sum(v['meanMoves'] for v in after.values())/len(LEVELS)],
             seeds=trial['seeds'],confirmationSeeds=confirmation_seeds,
             screening=screening,confirmation=confirmation))
        unchanged = all(after[level]['failures'] == before[level]['failures']
                        and abs(after[level]['meanMoves'] - before[level]['meanMoves']) < 1e-12
                        for level in LEVELS)
        can_expand = change['direction'] > 0 or change['after'] > 0
        state['trials'][-1]['expandedUnchanged'] = unchanged and can_expand
        if accepted:
            state['current']=trial['parameters']
            state['momentum']=dict(weight=change['weight'],direction=change['direction'],step=change['step']*1.5)
        elif unchanged and can_expand:
            state['momentum']=dict(weight=change['weight'],direction=change['direction'],step=change['step']*1.5)
        else:
            state['momentum']=None
        state.pop('pending',None)
        heatmap(args.output,state)
        publish('Accepted' if accepted else 'Unchanged · increasing step' if unchanged and can_expand else 'Rejected')
    state['complete']=True
    state['stopReason']='time-budget'
    publish('Time budget complete')
    heatmap(args.output,state)
    print('Results:',args.output,flush=True)


if __name__=='__main__':
    main()
