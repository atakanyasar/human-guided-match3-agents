#!/usr/bin/env python3
"""Before/after strategy offer counts for hard prerequisites, replayed from logged games.

Reads ``play_llm_v2.py``-style game directories (``config.json`` + ``NNN.json``,
for example ``output/evaluations/<run>/trained/<seed>/``), replays each game
deterministically, verifies every logged ``before`` state, and rebuilds the
offered strategy set with the CURRENT gate (``policy.build_prompt``) against the
memory the game used. "Before" is the logged ``strategiesOffered``.

No model call is made and nothing is written unless ``--output`` is given.
The rebuilt set is exact for the current code; places freed by excluded
strategies may go to other applicable ones (``strategy_limit``), so an "after"
count can also rise.

    python3 scripts/llm_v2_prerequisite_audit.py output/evaluations/<run>/trained/*
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import policy  # noqa: E402
import llm_v2_states as states  # noqa: E402


def _normalised(value):
    return json.loads(json.dumps(value))


def _memory(config, override):
    if override:
        return override
    spec = config.get('memory')
    return spec.get('memory') if isinstance(spec, dict) else spec


def audit_game(directory, *, memory=None, parameters=None):
    """Per-step ``{'step', 'before', 'after', 'facts', 'held'}`` of one logged game."""
    root = Path(directory)
    config = json.loads((root / 'config.json').read_text(encoding='utf8'))
    memory = _memory(config, memory)
    if memory and not Path(memory).is_absolute():
        memory = str(ROOT / memory)
    parameters = parameters or policy.load_parameters()
    env = states.log_environment(config)
    out = []
    for path in sorted(root.glob('[0-9][0-9][0-9].json')):
        record = json.loads(path.read_text(encoding='utf8'))
        if _normalised(env.observe()) != record['before']:
            raise ValueError(f'{path}: replayed state differs from the logged state.')
        built = policy.build_prompt(env, parameters, model_config=config.get('adapter') or {}, memory=memory)
        out.append({'step': int(path.stem), 'before': list(record.get('strategiesOffered') or []),
                    'after': [s['id'] for s in built['strategies']],
                    'facts': built['strategyGate']['facts'],
                    'held': [h['id'] for h in built['strategyGate']['heldByPrerequisites']]})
        if env.status != 'playing' or not env.step(record['action']).get('ok'):
            break
    return out


def summarize(steps):
    before, after, held = Counter(), Counter(), Counter()
    discos = defaultdict(lambda: Counter())
    for step in steps:
        before.update(step['before'])
        after.update(step['after'])
        held.update(step['held'])
        balls = step['facts'].get('discoBalls', 0)
        for side in ('before', 'after'):
            if 'sequence_multiple_discos_to_preserve' in step[side]:
                discos[side][balls] += 1
    names = sorted(set(before) | set(after) | set(held))
    return {'moves': len(steps),
            'strategies': {n: {'before': before[n], 'after': after[n], 'heldByPrerequisites': held[n]}
                           for n in names},
            'sequenceMultipleDiscosByVisibleDiscos': {side: dict(sorted(c.items())) for side, c in discos.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('games', nargs='+', help='game log directories (config.json + NNN.json)')
    parser.add_argument('--memory', help='override the memory recorded in each config.json')
    parser.add_argument('--output', help='write the per-step rows and the summary as JSON')
    args = parser.parse_args(argv)
    parameters = policy.load_parameters()
    steps = []
    for game in args.games:
        if (Path(game) / 'config.json').exists():
            steps += audit_game(game, memory=args.memory, parameters=parameters)
    summary = summarize(steps)
    print(f'{summary["moves"]} logged moves')
    print(f'{"strategy":46} {"before":>7} {"after":>7} {"held":>6}')
    for name, row in summary['strategies'].items():
        print(f'{name:46} {row["before"]:7} {row["after"]:7} {row["heldByPrerequisites"]:6}')
    print('sequence_multiple_discos_to_preserve by visible disco balls:',
          json.dumps(summary['sequenceMultipleDiscosByVisibleDiscos']))
    if args.output:
        Path(args.output).write_text(json.dumps({'summary': summary, 'steps': steps}, indent=2) + '\n',
                                     encoding='utf8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
