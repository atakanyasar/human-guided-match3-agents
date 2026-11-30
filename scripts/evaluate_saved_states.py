#!/usr/bin/env python3
"""Compare parameter variants from verified human before-states."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from episode_state import restore
from human_review import read_episode
from agents.match3.registry import IMPLEMENTATIONS
from agents.match3.config import load_parameters, parameter_hash


def continuation(env, recommend, parameters, budget):
    env = deepcopy(env)
    env.moves = budget
    if env.status == 'lost':
        env.status = 'playing'
    actions = []
    while env.status == 'playing' and len(actions) < budget:
        action = recommend(env, parameters)['preferredAction']
        if action is None:
            break
        if not env.step(action)['ok']:
            raise ValueError('Agent proposed an invalid continuation.')
        actions.append(action)
    return dict(status=env.status, moves=len(actions), actions=actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True)
    parser.add_argument('--agent', default='human-v3.4', choices=IMPLEMENTATIONS)
    parser.add_argument('--variant', action='append', default=[], help='LABEL=PARAMETERS_JSON')
    parser.add_argument('--limit', type=int, default=10)
    parser.add_argument('--move-limit', type=int, default=100)
    args = parser.parse_args()
    if args.limit < 1 or args.move_limit < 1:
        parser.error('Limits must be positive.')
    episode = read_episode(args.episode)
    recommend, defaults = IMPLEMENTATIONS[args.agent]
    variants = [('baseline', defaults())]
    for specification in args.variant:
        label, path = specification.split('=', 1)
        if not label or label in [name for name, _ in variants]:
            parser.error('Variant labels must be nonempty and unique.')
        variants.append((label, load_parameters(path)))
    output = ROOT / 'output/state-evaluations' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    manifest = dict(episode=args.episode, agent=args.agent, moveLimit=args.move_limit,
                    variants={label:dict(parameters=p, parameterHash=parameter_hash(p)) for label,p in variants})
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    count = 0
    with (output / 'results.jsonl').open('w') as stream:
        for index, decision in enumerate(episode['decisions']):
            if decision.get('actor') == 'agent' or not decision.get('rationale'):
                continue
            env = restore(episode, index, read_episode)
            if env.status == 'won':
                continue
            baseline = recommend(env, variants[0][1])['ranking']
            coverage = {term['id']:max(r['contributions'][i]['value'] for r in baseline)
                        - min(r['contributions'][i]['value'] for r in baseline)
                        for i,term in enumerate(baseline[0]['contributions'])}
            for label, parameters in variants:
                result = continuation(env, recommend, parameters, args.move_limit)
                row = dict(step=index, state=decision['beforeStateId'], reason=decision['rationale'],
                           variant=label, featureSpread=coverage, **result)
                stream.write(json.dumps(row)+'\n')
                stream.flush()
                print(index, label, result['status'], result['moves'], flush=True)
            count += 1
            if count >= args.limit:
                break
    print(output)


if __name__ == '__main__':
    main()
