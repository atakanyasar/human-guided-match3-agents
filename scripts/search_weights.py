#!/usr/bin/env python3
"""Resumable coordinate search for V3; export a standalone sensitivity heatmap."""
import argparse
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import sys
import time

from evaluate import bounded_episode, provenance, ROOT, LEVELS
sys.path.insert(0,str(ROOT/'backend'))
from agents.match3.human_v3.policy import load_parameters, STRATEGIES
from agents.match3.config import parameter_hash, load_parameters as read_parameters


def save(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def objective(rows):
    # Failures consume the full evaluation budget. Levels have equal seed counts.
    return (sum(r['status']!='won' for r in rows),
            sum(r['movesUsed'] if r['status']=='won' else 100 for r in rows)/len(rows))


def heatmap(directory, state):
    trials=state['trials']
    cells=[]
    for trial in trials:
        score=trial['objective']
        color='hsl('+str(max(0,120-score[1]))+' 55% 85%)'
        cells.append('<tr><td>'+html.escape(trial['stage'])+'</td>'+
                     ''.join('<td style="background:hsl(210 65% '+str(max(35,95-trial['weights'][k]*2))+'%)">'+str(trial['weights'][k])+'</td>' for k in state.get('strategies',STRATEGIES))+
                     '<td style="background:'+color+'">'+str(round(score[1],2))+
                     '</td><td>'+str(score[0])+'</td></tr>')
    page="""<!doctype html><meta charset="utf-8"><title>V3 weight search</title>
<style>body{font:16px system-ui;margin:40px;color:#172b3a}table{border-collapse:collapse}
td,th{padding:12px;border:1px solid #ddd}th{position:sticky;top:0;background:white}</style>
<h1>V3 weight sensitivity</h1><p>Each row changes one coordinate of its current incumbent.
Colors show mean budget-adjusted moves. Lower is greener. Failures rank before moves.
Rows from different rounds have different surrounding weights, so this is conditional sensitivity.</p>
<table><tr><th>Trial</th>"""
    page+=''.join('<th>'+k+'</th>' for k in state.get('strategies',STRATEGIES))
    page+='<th>Moves (loss = 100)</th><th>Failures</th></tr>'+''.join(cells)+'</table>'
    (directory/'heatmap.html').write_text(page)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status-file',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed-count',type=int,default=2)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--initial-parameters',type=Path)
    parser.add_argument('--weights',choices=('new','all'),default='new')
    parser.add_argument('--starts',nargs='+',choices=('current','zero'),default=['current','zero'])
    parser.add_argument('--levels',nargs='+',choices=LEVELS,default=['royal-kingdom-64','royal-kingdom-69'])
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--timeout',type=float,default=180)
    args=parser.parse_args()
    if args.seed_count<1 or args.rounds<1 or args.timeout<=0 or args.workers<1:parser.error('Arguments must be positive.')
    directory=args.output
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'search.json'
    baseline=read_parameters(args.initial_parameters) if args.initial_parameters else load_parameters()
    defaults=load_parameters()
    # Contribution order is part of the policy contract. v2_setup is always zero in V3.
    strategies=tuple(k for k in baseline['weights'] if k.startswith('v2_') and k!='v2_setup')
    strategies+=('rocket_preparation','bomb_preparation','propeller_preparation','color_preparation')+STRATEGIES
    if args.weights=='new':strategies=STRATEGIES
    if len(set(args.starts))!=len(args.starts) or len(set(args.levels))!=len(args.levels):
        parser.error('Duplicate starts/levels are not supported.')
    code=provenance()['fileHashes']
    code['scripts/search_weights.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprint=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    config=dict(seedCount=args.seed_count,rounds=args.rounds,timeout=args.timeout,fingerprint=fingerprint,
                initialParameterHash=parameter_hash(baseline),strategies=strategies,
                starts=args.starts,levels=args.levels,workers=args.workers)
    config=json.loads(json.dumps(config))
    if path.exists():
        state=json.loads(path.read_text())
        if state['config']!=config:raise ValueError('Configuration/code changed. Use a new output directory.')
    else:
        state=dict(config=config,strategies=strategies,startedAt=datetime.now(timezone.utc).isoformat(),trials=[],evaluations={},best={})
        save(path,state)
    previously_completed=sum(len(c['rows']) for c in state['evaluations'].values())
    previous_elapsed=state.get('elapsedSeconds',0)
    started=time.monotonic()
    def progress(stage, active=False):
        count=sum(len(c['rows']) for c in state['evaluations'].values())
        bound=len(args.starts)*(1+args.rounds*len(strategies)*4)*len(args.levels)*args.seed_count
        session_elapsed=time.monotonic()-started
        elapsed=previous_elapsed+session_elapsed
        state['elapsedSeconds']=elapsed
        newly_completed=count-previously_completed
        rate=session_elapsed/newly_completed if newly_completed else None
        payload=dict(stage=stage,completedEpisodes=count,maximumEpisodes=bound,
                     elapsedSeconds=elapsed,remainingUpperSeconds=0 if state.get('complete') else (bound-count)*rate if rate else None,
                     workers=args.workers,
                     complete=state.get('complete',False),trials=state['trials'],best=state['best'],
                     updatedAt=datetime.now(timezone.utc).isoformat(),active=active)
        if args.status_file:save(args.status_file,payload)
    progress('Starting')
    def evaluate(parameters,stage):
        key=parameter_hash(parameters)
        saved=state['evaluations'].get(stage)
        rows=saved['rows'] if saved else []
        jobs=[(level,'weight-search-'+str(i)) for level in args.levels
              for i in range(args.seed_count)]
        missing=[(level,seed) for level,seed in jobs
                 if not any(r['level']==level and r['seed']==seed for r in rows)]
        state['evaluations'][stage]=dict(parameters=parameters,rows=rows)
        progress(stage,True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(bounded_episode,'human-v3',level,seed,args.timeout,100,parameters)
                     for level,seed in missing]
            for future in as_completed(futures):
                row=future.result()
                rows.append(row)
                progress(stage,True)
                save(path,state)
                print(stage,row['level'],row['seed'],row['status'],flush=True)
        # Stable artifact ordering regardless of worker completion order.
        rows.sort(key=lambda r:(r['level'],r['seed']))
        score=objective(rows)
        if not any(t['stage']==stage for t in state['trials']):
            state['trials'].append(dict(stage=stage,hash=key,weights={k:parameters['weights'][k] for k in strategies},objective=score))
            save(path,state);heatmap(directory,state)
        return score
    for start in args.starts:
        current=deepcopy(baseline)
        if start=='zero':
            for k in strategies:current['weights'][k]=0
        score=evaluate(current,start+'/baseline')
        for turn in range(args.rounds):
            improved=False
            for name in strategies:
                winner=current;best=score
                center=current['weights'][name]
                step=max(abs(baseline['weights'][name]),abs(defaults['weights'][name]),1)/(2**turn)
                for value in sorted({0,max(0,center-step),center+step,center+step/2}):
                    if value==center:continue
                    candidate=deepcopy(current);candidate['weights'][name]=value
                    result=evaluate(candidate,f'{start}/{turn}/{name}/{value}')
                    if result<best:best=result;winner=candidate
                if best<score:improved=True
                current,score=winner,best
            if not improved:continue  # Next round reduces step size.
        state['best'][start]=dict(parameters=current,objective=score)
        save(path,state)
        save(directory/(start+'-parameters.json'),current)
    state['complete']=True
    save(path,state);heatmap(directory,state)
    progress('Complete')
    print('Results:',directory)


if __name__=='__main__':
    main()
