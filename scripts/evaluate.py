#!/usr/bin/env python3
"""Headless paired-seed benchmark. Never writes human demonstration records."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from match3 import Match3
from level_loader import playable_levels
from agents.match3.registry import agent_options, create_agent, recommend_agent
from agents.match3.config import load_parameters, parameter_hash

LEVELS = playable_levels()
# This runner never calls a model: these agents play their deterministic evidence ranking here.
FALLBACK_LABELS = {'llm-v1': 'llm-v1-fallback', 'llm-v2': 'llm-v2-fallback'}
FALLBACK_NOTE = ('LLM agents are evaluated WITHOUT model calls or learned memory: their rows measure the deterministic '
                 'evidence fallback, not the live agent. Play the live agent with scripts/play_llm_v2.py.')


def display_label(agent_id):
    """Row label of a registered agent; ``policyAgent`` always keeps the registry id."""
    return FALLBACK_LABELS.get(agent_id, agent_id)


def decision_sources(rows):
    """How the moves were chosen, e.g. ``evidence-fallback``; older rows only recorded the first move."""
    found = set()
    for row in rows:
        config = row.get('agentConfig') or {}
        found.update(row.get('decisionSources') or [config.get('decisionSource') or 'policy'])
    return '+'.join(sorted(found)) or None


def run_episode(agent_id, level, seed, move_limit=100, parameters=None):
    env = Match3(level); env.reset(seed)
    if type(move_limit) is not int or move_limit <= 0:raise ValueError('Move limit must be a positive integer.')
    original_moves=env.moves
    env.moves=move_limit
    agent = create_agent(agent_id) if parameters is None else lambda state: recommend_agent(agent_id,state,parameters)
    start = time.perf_counter(); decision_seconds = 0; simulations = 0; actions = []
    initial_moves = env.observe()['moves']; identity = None; sources = set()
    while not env.outcome()['terminated']:
        if len(actions) >= initial_moves:
            raise ValueError('Environment exceeded initial move budget.')
        tick = time.perf_counter(); recommendation = agent(env)
        decision_seconds += time.perf_counter() - tick
        if identity is None:
            identity = {k:v for k,v in recommendation.items()
                        if k not in ('ranking', 'preferredAction', 'simulationCalls')}
        sources.add(recommendation.get('decisionSource') or 'policy')
        action = recommendation['preferredAction']
        if action not in env.legal_actions():raise ValueError('Agent selected an illegal action.')
        simulations += recommendation.get('simulationCalls', 0)
        result = env.step(action)
        if not result['ok']:raise ValueError('Engine rejected action.')
        actions.append(action)
    s = env.observe(); goals = s['goals']
    total = sum(g['target'] for g in goals)
    return dict(status=env.outcome()['status'], won=bool(env.outcome()['success']),
                moveLimit=move_limit, originalMoveLimit=original_moves,
                movesUsed=len(actions), movesRemaining=s['moves'], goals=goals,
                goalProgress=sum(g['cleared'] for g in goals)/total if total else 1.0,
                seconds=time.perf_counter()-start, decisionSeconds=decision_seconds,
                simulationCalls=simulations, actions=actions, agentConfig=identity,
                decisionSources=sorted(sources),
                environment=env.metadata)


def worker(connection, agent, level, seed, move_limit, parameters=None):
    try:connection.send(run_episode(agent, level, seed, move_limit, parameters))
    except Exception as exc:connection.send({'status':'error', 'error':type(exc).__name__+': '+str(exc)})
    finally:connection.close()


def bounded_episode(agent, level, seed, timeout, move_limit=100, parameters=None, label=None):
    ctx = mp.get_context('spawn'); reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(writer, agent, level, seed, move_limit, parameters))
    process.start(); writer.close()
    try:
        if reader.poll(timeout):
            try:result = reader.recv()
            except EOFError:result = {'status':'error','error':'Worker exited without result.'}
        else:result = {'status':'timeout','error':'Episode exceeded timeout.'}
    finally:
        if process.is_alive():process.terminate()
        process.join(); reader.close()
    result.setdefault('moveLimit',move_limit)
    return dict(agent=label or agent, policyAgent=agent, level=level, seed=seed, **result)


def summarize(rows):
    groups = []
    for agent, level in sorted({(r['agent'],r['level']) for r in rows}):
        selected = [r for r in rows if (r['agent'],r['level']) == (agent,level)]
        completed = [r for r in selected if r['status'] in ('won','lost')]
        wins = [r for r in completed if r['won']]
        avg = lambda key: statistics.mean(r[key] for r in completed) if completed else None
        groups.append(dict(agent=agent, level=level, decisionSource=decision_sources(completed),
                           attempted=len(selected), completed=len(completed),
                           errors=sum(r['status']=='error' for r in selected),
                           timeouts=sum(r['status']=='timeout' for r in selected), wins=len(wins),
                           winRateCompleted=len(wins)/len(completed) if completed else None,
                           winRateAttempted=len(wins)/len(selected), meanGoalProgress=avg('goalProgress'),
                           meanSeconds=avg('seconds'), meanDecisionSeconds=avg('decisionSeconds'),
                           meanSimulationCalls=avg('simulationCalls'),
                           meanMovesUsed=avg('movesUsed'),
                           meanMovesToWin=statistics.mean(r['movesUsed'] for r in wins) if wins else None,
                           bestMovesToWin=min((r['movesUsed'] for r in wins),default=None),
                           meanMovesRemainingOnWin=statistics.mean(r['movesRemaining'] for r in wins) if wins else None))
    return groups


def provenance():
    def git(*args):
        return subprocess.run(['git',*args],cwd=ROOT,text=True,capture_output=True).stdout.strip()
    paths = list((ROOT/'backend').rglob('*.py')) + list((ROOT/'backend').rglob('*.json'))
    paths += list((ROOT/'levels').rglob('*.json')) + [Path(__file__), ROOT/'evaluation/seeds.json']
    return dict(python=platform.python_version(), platform=platform.platform(),
                gitRevision=git('rev-parse','HEAD'), gitStatus=git('status','--short'),
                fileHashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})


def select_seeds(splits,split,count=None):
    values=splits[split]
    if count is not None and (type(count) is not int or not 1<=count<=len(values)):
        raise ValueError('Seed count must be between 1 and the selected split size.')
    return list(values if count is None else values[:count])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agents',nargs='+',choices=[a['id'] for a in agent_options()],default=['random','greedy','prior','planning'])
    parser.add_argument('--variants-only',action='store_true',help='Evaluate only explicitly supplied parameter variants.')
    parser.add_argument('--variant',action='append',default=[],metavar='LABEL=AGENT=PARAMETERS_JSON',help='Additional independently named parameter variant; source agent remains unchanged.')
    parser.add_argument('--levels',nargs='+',choices=LEVELS,default=['royal-kingdom-64'],
                        help='Levels to evaluate. Candy 46 is too easy to separate agents and runs only when named.')
    parser.add_argument('--split',choices=['smoke','train','validation','test'],default='smoke')
    parser.add_argument('--seed-prefix',help='Use a new explicitly named seed batch instead of saved split seeds.')
    parser.add_argument('--workers',type=int,default=1,help='Concurrent isolated episodes.')
    parser.add_argument('--seed-count',type=int,help='Use the first N seeds of the selected split.')
    parser.add_argument('--timeout',type=float,default=180,help='Maximum seconds per episode, including worker startup.')
    parser.add_argument('--move-limit',type=int,default=100,help='Evaluation-only move limit; default 100.')
    parser.add_argument('--output',type=Path,help='New directory; existing directories are never overwritten.')
    args = parser.parse_args()
    if args.variants_only:
        args.agents=[]
        if not args.variant:parser.error('--variants-only requires a variant')
    if args.workers<1:parser.error('--workers must be positive')
    if args.move_limit<=0:parser.error('--move-limit must be positive')
    if not 0 < args.timeout < float('inf'):parser.error('--timeout must be positive and finite')
    variants=[]
    for value in args.variant:
        try:
            label,agent,path=value.split('=',2)
            if not label or agent not in {a['id'] for a in agent_options()} or label in args.agents or label in map(display_label,args.agents) or any(v['label']==label for v in variants):raise ValueError('Invalid or duplicate variant label/agent.')
            parameters=load_parameters(path)
            variants.append(dict(label=label,agent=agent,path=str(Path(path).resolve()),parameters=parameters,parameterHash=parameter_hash(parameters)))
        except (ValueError,OSError) as exc:parser.error(str(exc))
    splits = json.loads((ROOT/'evaluation/seeds.json').read_text())
    seeds = [s for values in splits.values() for s in values]
    if len(seeds) != len(set(seeds)):parser.error('Seed splits overlap.')
    try:
        if args.seed_prefix:
            if args.seed_count is None or args.seed_count<1:raise ValueError('Custom seeds require a positive --seed-count.')
            selected_seeds=[args.seed_prefix+'-'+str(i+1).zfill(3) for i in range(args.seed_count)]
            if set(selected_seeds)&set(seeds):raise ValueError('Custom batch overlaps configured seeds.')
        else:selected_seeds=select_seeds(splits,args.split,args.seed_count)
    except ValueError as exc:parser.error(str(exc))
    output = args.output or ROOT/'output/evaluations'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True,exist_ok=False)
    entries=[dict(agent=a,label=display_label(a),parameters=None) for a in args.agents]+variants
    fallback = [v['label'] for v in entries if v['agent'] in FALLBACK_LABELS]
    if fallback:print('NOTE (' + ', '.join(fallback) + '): ' + FALLBACK_NOTE,file=sys.stderr,flush=True)
    manifest = dict(schemaVersion=1, startedAt=datetime.now(timezone.utc).isoformat(), split='custom' if args.seed_prefix else args.split,
                    seedPrefix=args.seed_prefix,workers=args.workers,seeds=selected_seeds, agents=[v['label'] for v in entries], variants=variants, levels=args.levels,
                    moveLimit=args.move_limit, timeoutSeconds=args.timeout, provenance=provenance(),
                    budgetNote='Natural agent budgets; planning uses extra simulations. Not an equal-compute comparison.')
    if fallback:manifest['evidenceFallback'] = dict(agents=fallback, note=FALLBACK_NOTE)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows = []
    with (output/'episodes.jsonl').open('w') as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(bounded_episode,v['agent'],level,seed,args.timeout,args.move_limit,v['parameters'],v['label'])
                 for level in args.levels for seed in selected_seeds for v in entries]
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            print(f"{row['agent']:9} {row['level']:16} {row['seed']}: {row['status']}",flush=True)
    summary = summarize(rows)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    with (output/'summary.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print('Results:',output)
    return int(any(r['status'] in ('error','timeout') for r in rows))


if __name__ == '__main__':
    sys.exit(main())
