"""Read and independently replay the saved paired final-report game logs."""
import json
from pathlib import Path

from match3 import Match3
from recording import compact_observation
from level_loader import historical_version

ROOT = Path(__file__).resolve().parents[1] / 'output' / 'evaluations'
GROUPS = (
    ('final-hard-levels-20261222', 'games', ('baseline', 'v2.24')),
    ('final-paired-experiments-20261222', 'chalice', ('baseline', 'v2.24')),
    ('final-paired-experiments-20261222', 'ablation', ('action-only', 'action-plus-rationale')),
)


def read(path):
    return json.loads(path.read_text())


def pairs():
    found = {}
    for run, group, arms in GROUPS:
        folder = ROOT / run / group
        for path in sorted((folder / arms[0]).glob('*/config.json')):
            seed = path.parent.name
            other = folder / arms[1] / seed
            if not (other / 'config.json').is_file():
                continue
            config = read(path)
            identity = f'{group}:{seed}'
            found[identity] = (config['level'], seed, arms, (path.parent, other))
    return found


def listing():
    out = []
    for identity, (level, seed, arms, paths) in pairs().items():
        games = []
        for arm, path in zip(arms, paths):
            summary = read(path / 'summary.json') if (path / 'summary.json').exists() else {}
            games.append(dict(arm=arm, status=summary.get('status'), moves=summary.get('decisionsMade')))
        out.append(dict(id=identity, level=level, seed=seed, games=games))
    return {'pairs': out}


def replay(path, arm):
    config = read(path / 'config.json')
    version = config['environment']['version']
    env = Match3(config['level'], rules_version=historical_version(config['level'], version))
    env.reset(config['seed'])
    if env.metadata['version'] != version:
        raise ValueError('Saved game engine version differs from current engine.')
    env.moves = config['moveLimit']
    initial = compact_observation(env.observe())
    frames = []
    for file in sorted(path.glob('[0-9][0-9][0-9].json')):
        row = read(file)
        if not row.get('after'):
            break
        if row['before'] != env.observe():
            raise ValueError(f'{arm}: saved board differs before move {len(frames)+1}.')
        if row['action'] not in env.legal_actions() or not env.step(row['action']).get('ok'):
            raise ValueError(f'{arm}: illegal recorded action at move {len(frames)+1}.')
        if row['after'] != env.observe():
            raise ValueError(f'{arm}: recorded outcome differs after move {len(frames)+1}.')
        frames.append(dict(action=row['action'], after=compact_observation(env.observe()),
                           rationale=row.get('rationale') or (row.get('player') or {}).get('choice', {}).get('rationale'),
                           durationMs=row.get('totalDecisionMs')))
    if (path / 'summary.json').exists():
        summary = read(path / 'summary.json')
        if summary['observation'] != env.observe() or summary['decisionsMade'] != len(frames) or summary['status'] != env.status:
            raise ValueError(f'{arm}: final summary differs from replay.')
    return dict(arm=arm, policyId=config['policyId'], initial=initial, frames=frames,
                status=env.status, verified=True, moves=len(frames), moveLimit=config['moveLimit'])


def detail(identity):
    entry = pairs().get(identity)
    if entry is None:
        raise ValueError('Unknown replay pair.')
    level, seed, arms, paths = entry
    return dict(level=level, seed=seed, games=[replay(path, arm) for arm, path in zip(arms, paths)])
