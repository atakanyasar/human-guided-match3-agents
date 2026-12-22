#!/usr/bin/env python3
"""Play a reproducible full game with an opt-in three-role LLM advisor policy."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from match3 import Match3
from agents.match3.llm_v2 import advisors, advisors_v223, advisors_v224, activated, policy, memory as memory_module
from agents.match3.llm_common.model import ClaudeModel, CodexModel, ModelError
from llm_v2_paired import write_json


def play(args, models):
    flow = {'2.22': advisors, '2.23': advisors_v223, '2.24': advisors_v224}[args.version]
    env = Match3(args.level)
    env.reset(args.seed)
    env.moves = args.move_limit
    parameters = policy.load_parameters()
    active_tools = activated.load(args.memory)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(policyId=flow.POLICY_ID, level=args.level, seed=args.seed,
                  moveLimit=args.move_limit, environment=env.metadata,
                  memory=memory_module.describe(args.memory),
                  models={role: model.config() for role, model in models.items()})
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Existing game has different configuration.')
    write_json(config_path, config)
    completed = []
    stopped = None
    for step in range(args.move_limit):
        if env.status != 'playing':
            break
        path = output / f'{step:03}.json'
        before = env.observe()
        old = json.loads(path.read_text()) if path.exists() else {}
        if old and old['before'] != before:
            raise ValueError(f'Board mismatch at saved step {step}.')
        if old.get('status') == 'applied':
            if not env.step(old['action']).get('ok') or env.observe() != old['after']:
                raise ValueError(f'Replay mismatch at step {step}.')
            completed.append(old)
            continue
        started = time.monotonic()
        built = policy.build_prompt(env, parameters, memory=args.memory, active_tools=active_tools,
                                    model_config=models['player'].config())
        evidence = built['evidence']
        strategy_ids = {s['id'] for s in built['strategies']}
        record = dict(step=step, before=before, status='calling', advisors=old.get('advisors', {}))
        write_json(path, record)

        def progress(part):
            record.update(part)
            write_json(path, record)

        try:
            result = flow.decide_case(evidence, built['strategies'], built['caseRefIds'],
                                      built['caseStore'], strategy_ids, parameters, models,
                                      overlay=built['overlay'], previous=old.get('advisors'),
                                      on_progress=progress)
            player = flow.player_record(evidence, result['player'], built['strategyStore'],
                                        strategy_ids, built['boardFingerprint'])
            action = player['choice']['action']
            if action not in evidence['_legalActions'] or not env.step(action).get('ok'):
                raise ValueError('Engine rejected action.')
        except (ModelError, ValueError) as exc:
            stopped = dict(step=step, error=str(exc))
            record.update(status='error', error=str(exc))
            write_json(path, record)
            print('STOP', stopped, flush=True)
            break
        after = env.observe()
        cost = sum(a.get('costUsd') or 0 for a in result['advisors'].values()) + (player.get('costUsd') or 0)
        record.update(status='applied', action=action, after=after, advisors=result['advisors'],
                      player=player, rationale=player['choice']['rationale'],
                      chosenFrom=result['chosenFrom'], costUsd=cost,
                      totalDecisionMs=round((time.monotonic()-started)*1000),
                      observedResult=policy.summarize_outcome(before, after, action=action))
        write_json(path, record)
        completed.append(record)
        print(f"{flow.POLICY_ID} step {step+1}: {action} | {after['goals']} | {env.status}", flush=True)
    summary = dict(policyId=flow.POLICY_ID, level=args.level, seed=args.seed, status=env.status,
                   decisionsMade=len(completed), stopped=stopped, observation=env.observe(),
                   costUsd=sum(r['costUsd'] for r in completed),
                   averageDecisionMs=(sum(r['totalDecisionMs'] for r in completed)/len(completed) if completed else None))
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=['2.22', '2.23', '2.24'], required=True)
    parser.add_argument('--level', default='chalice-terrace')
    parser.add_argument('--seed', default='terrace-pilot-001')
    parser.add_argument('--move-limit', type=int, default=100)
    parser.add_argument('--memory', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--adapter', choices=['claude', 'codex'], default='claude')
    parser.add_argument('--model', default='claude-opus-5-5')
    parser.add_argument('--effort', default='high')
    args = parser.parse_args()
    if args.move_limit < 1:
        parser.error('move limit must be positive')
    model_class = CodexModel if args.adapter == 'codex' else ClaudeModel
    models = {role: model_class(model=args.model, effort=args.effort, timeout=300)
              for role in (('player',) if args.version == '2.24' else ('shortTerm', 'longTerm', 'player'))}
    play(args, models)


if __name__ == '__main__':
    main()
