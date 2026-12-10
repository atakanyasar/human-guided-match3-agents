#!/usr/bin/env python3
"""Play Kingdom 48 through independent Codex CLI decisions."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from match3 import Match3, RULES
from mechanics.orbs import color

INSTRUCTIONS = """Choose the legal move most likely to finish all goals in the
fewest additional moves. Inspect only the supplied board. Do not use tools,
files, external sources, simulation or other agents. Future refills and random
propeller targets are unknown. Evaluate visible opportunities and explain your
choice using concrete coordinates. Coordinates are zero-based.
Return JSON only: {"actionIndex": integer, "reason": string,
"alternativeIndex": integer or null, "alternativeReason": string}.
Specials are colorless. Tile colors are 0=red, 1=yellow, 4=blue.
A swap with a power-up both activates it and resolves any new normal match.
Each activated power-up deals its own hit to an obstacle, even in the same wave. Ivy locks its underlying item and protects it for the
wave in which ivy is removed. Vases fall when uncovered and unsupported.
Each 2x2 orb case is stationary. First hit opens its shared curtain. Then an
adjacent match of the orb color, or a direct blast, collects an orb. Empty orb
slots remain solid until all four orbs in that case are collected.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='gpt-6.1-sol')
    parser.add_argument('--seed', default='llm-kingdom48-001')
    parser.add_argument('--move-limit', type=int, default=100)
    parser.add_argument('--max-decisions', type=int, default=100)
    parser.add_argument('--timeout', type=int, default=180)
    args = parser.parse_args()
    if min(args.move_limit, args.max_decisions, args.timeout) < 1:
        parser.error('Limits must be positive.')
    env = Match3('royal-kingdom-48')
    env.reset(args.seed)
    env.moves = args.move_limit
    output = ROOT / 'output/llm-games' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    (output / 'config.json').write_text(json.dumps(dict(
        model=args.model, reasoning='medium', seed=args.seed,
        moveLimit=args.move_limit, environment=env.metadata), indent=2))
    print(output, flush=True)
    with tempfile.TemporaryDirectory(prefix='match3-llm-') as directory:
        for step in range(args.max_decisions):
            if env.status != 'playing':
                break
            actions = env.legal_actions()
            observation = env.observe()
            state = dict(observation=observation, legalActions=actions,
                         orbColors=[[r,c,color(r,c,env.tile_colors)] for r in range(env.height)
                                    for c in range(env.size)
                                    if env.obstacle_types[r][c]=='magic-orb' and env.obstacles[r][c]==1])
            prompt = INSTRUCTIONS + '\nRULES:\n' + RULES.replace('Obstacle layers take at most one hit per resolution wave', 'Each activated power-up deals a separate obstacle hit') + '\nSTATE:\n' + json.dumps(state)
            prefix = output / str(step).zfill(3)
            prefix.with_suffix('.prompt.txt').write_text(prompt)
            answer = Path(directory) / 'answer.json'
            answer.unlink(missing_ok=True)
            started = time.monotonic()
            result = subprocess.run([
                'codex','exec','--ignore-user-config','--ephemeral',
                '--skip-git-repo-check','--sandbox','read-only',
                '--model',args.model,'-c','model_reasoning_effort="medium"',
                '--output-last-message',str(answer),'-'],
                input=prompt, text=True, cwd=directory, capture_output=True,
                timeout=args.timeout)
            prefix.with_suffix('.cli.log').write_text(result.stdout+'\n'+result.stderr)
            if result.returncode:
                raise RuntimeError('Codex failed; inspect '+str(prefix.with_suffix('.cli.log')))
            raw = answer.read_text()
            prefix.with_suffix('.response.txt').write_text(raw)
            choice = json.loads(raw)
            index = choice['actionIndex']
            if type(index) is not int or not 0 <= index < len(actions):
                raise ValueError('Invalid action index; state was not advanced.')
            if not isinstance(choice.get('reason'), str) or not choice['reason'].strip():
                raise ValueError('Missing decision reason.')
            action = actions[index]
            if not env.step(action)['ok']:
                raise ValueError('Rejected action.')
            record = dict(step=step, before=observation, action=action,
                          response=choice, seconds=time.monotonic()-started,
                          after=env.observe())
            prefix.with_suffix('.json').write_text(json.dumps(record,indent=2))
            print(step+1, action, env.status, flush=True)
        (output / 'summary.json').write_text(json.dumps(dict(
            status=env.status, movesUsed=args.move_limit-env.moves,
            observation=env.observe()), indent=2))


if __name__ == '__main__':
    main()
