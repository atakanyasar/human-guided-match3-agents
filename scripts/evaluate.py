#!/usr/bin/env python3
"""Headless paired-seed benchmark. Never writes human demonstration records."""
import argparse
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
from agents.match3.registry import agent_options, create_agent

LEVELS = ('candy-46-royal', 'pilot', 'curtain-garden', 'royal-kingdom-69')


def run_episode(agent_id, level, seed, move_limit=100):
    env = Match3(level); env.reset(seed)
    if type(move_limit) is not int or move_limit <= 0:raise ValueError('Move limit must be a positive integer.')
    original_moves=env.moves
    env.moves=move_limit
    agent = create_agent(agent_id)
    start = time.perf_counter(); decision_seconds = 0; simulations = 0; actions = []
    initial_moves = env.observe()['moves']; identity = None
    while not env.outcome()['terminated']:
        if len(actions) >= initial_moves:
            raise ValueError('Environment exceeded initial move budget.')
        tick = time.perf_counter(); recommendation = agent(env)
        decision_seconds += time.perf_counter() - tick
        if identity is None:
            identity = {k:v for k,v in recommendation.items()
                        if k not in ('ranking', 'preferredAction', 'simulationCalls')}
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
                environment=env.metadata)


def worker(connection, agent, level, seed, move_limit):
    try:connection.send(run_episode(agent, level, seed, move_limit))
    except Exception as exc:connection.send({'status':'error', 'error':type(exc).__name__+': '+str(exc)})
    finally:connection.close()


def bounded_episode(agent, level, seed, timeout, move_limit=100):
    ctx = mp.get_context('spawn'); reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(writer, agent, level, seed, move_limit))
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
    return dict(agent=agent, level=level, seed=seed, **result)


def summarize(rows):
    groups = []
    for agent, level in sorted({(r['agent'],r['level']) for r in rows}):
        selected = [r for r in rows if (r['agent'],r['level']) == (agent,level)]
        completed = [r for r in selected if r['status'] in ('won','lost')]
        wins = [r for r in completed if r['won']]
        avg = lambda key: statistics.mean(r[key] for r in completed) if completed else None
        groups.append(dict(agent=agent, level=level, attempted=len(selected), completed=len(completed),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agents',nargs='+',choices=[a['id'] for a in agent_options()],default=['random','greedy','prior','planning'])
    parser.add_argument('--levels',nargs='+',choices=LEVELS,default=['candy-46-royal'])
    parser.add_argument('--split',choices=['smoke','train','validation','test'],default='smoke')
    parser.add_argument('--timeout',type=float,default=180,help='Maximum seconds per episode, including worker startup.')
    parser.add_argument('--move-limit',type=int,default=100,help='Evaluation-only move limit; default 100.')
    parser.add_argument('--output',type=Path,help='New directory; existing directories are never overwritten.')
    args = parser.parse_args()
    if args.move_limit<=0:parser.error('--move-limit must be positive')
    if not 0 < args.timeout < float('inf'):parser.error('--timeout must be positive and finite')
    splits = json.loads((ROOT/'evaluation/seeds.json').read_text())
    seeds = [s for values in splits.values() for s in values]
    if len(seeds) != len(set(seeds)):parser.error('Seed splits overlap.')
    output = args.output or ROOT/'output/evaluations'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True,exist_ok=False)
    manifest = dict(schemaVersion=1, startedAt=datetime.now(timezone.utc).isoformat(), split=args.split,
                    seeds=splits[args.split], agents=args.agents, levels=args.levels,
                    moveLimit=args.move_limit, timeoutSeconds=args.timeout, provenance=provenance(),
                    budgetNote='Natural agent budgets; planning uses extra simulations. Not an equal-compute comparison.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    rows = []
    with (output/'episodes.jsonl').open('w') as stream:
        for level in args.levels:
            for seed in splits[args.split]:
                for agent in args.agents:
                    row = bounded_episode(agent,level,seed,args.timeout,args.move_limit); rows.append(row)
                    stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                    print(f'{agent:9} {level:16} {seed}: {row["status"]}',flush=True)
    summary = summarize(rows)
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    with (output/'summary.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print('Results:',output)
    return int(any(r['status'] in ('error','timeout') for r in rows))


if __name__ == '__main__':
    sys.exit(main())
