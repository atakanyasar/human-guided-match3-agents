#!/usr/bin/env python3
"""Build a new paired comparison from completed runs without rewriting sources."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
sys.path.insert(0,str(ROOT))
import evaluation_results
from scripts.evaluate import summarize


def assemble(sources,count,title):
    if count<1 or len(sources)<2:raise ValueError('At least two sources and one seed required.')
    if len({agent for run,agent in sources})!=len(sources):raise ValueError('Agent labels must be distinct.')
    engine_hashes={run['manifest']['provenance']['fileHashes']['backend/match3.py'] for run,agent in sources}
    if len(engine_hashes)!=1:raise ValueError('Source engine hashes differ.')
    levels=sorted(set.intersection(*(set(run['manifest']['levels']) for run,agent in sources)))
    if not levels:raise ValueError('No common levels.')
    indexes=[]
    for run,agent in sources:
        index={}
        for i,row in enumerate(run['episodes']):
            if row['agent']!=agent or row['level'] not in levels:continue
            key=(row['level'],row['seed'])
            if key in index:raise ValueError('Duplicate source episode.')
            index[key]=(i,row)
        indexes.append(index)
    seeds=[s for s in sources[0][0]['manifest']['seeds']
           if all((level,s) in index and index[level,s][1]['status'] in ('won','lost')
                  for index in indexes for level in levels)]
    if len(seeds)<count:raise ValueError('Not enough completed shared seeds.')
    seeds=seeds[:count];rows=[];limits=set()
    for level in levels:
        for seed in seeds:
            original=[index[level,seed][1] for index in indexes]
            if any(r['environment']!=original[0]['environment'] for r in original):raise ValueError('Episode environments differ.')
            if len({r['moveLimit'] for r in original})!=1:raise ValueError('Episode move budgets differ.')
            for (run,agent),index in zip(sources,indexes):
                i,row=index[level,seed];copy=deepcopy(row)
                copy['sourceEpisode']={'run':run['id'],'index':i}
                rows.append(copy);limits.add(row['moveLimit'])
    if len(limits)!=1:raise ValueError('Comparison requires one move budget.')
    manifest={'schemaVersion':1,'title':title,'startedAt':datetime.now(timezone.utc).isoformat(),
              'split':'paired comparison','seeds':seeds,'agents':[agent for run,agent in sources],
              'levels':levels,'moveLimit':limits.pop(),'derivedComparison':True,
              'sources':[{'run':run['id'],'agent':agent,'provenance':run['manifest']['provenance']} for run,agent in sources],
              'comparisonNote':'Same seeds, engine and move limits. Episodes come from separate runs; timing comparisons are approximate.'}
    return manifest,rows,summarize(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',action='append',required=True,metavar='RUN:AGENT')
    p.add_argument('--seed-count',type=int,required=True)
    p.add_argument('--title',required=True)
    args=p.parse_args()
    sources=[]
    for spec in args.source:
        run,agent=spec.rsplit(':',1);sources.append((evaluation_results.read_run(run),agent))
    manifest,rows,summary=assemble(sources,args.seed_count,args.title)
    out=ROOT/'output/evaluations'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'episodes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(out)

if __name__=='__main__':main()
