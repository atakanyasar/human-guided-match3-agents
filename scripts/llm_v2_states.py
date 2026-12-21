"""Exact pre-move state restoration for the v2 training and comparison scripts.

Version-neutral with respect to agents: imports only the engine and the shared
episode reconstruction (``episode_state``), never an agent version. Sources:

* a recorded episode step (``data/episodes/<id>.json``). The step's ``actor``
  decides the mode: a human (or quick human) move is a human example; an
  ``agent`` move is a RECORDED SELF-PLAY step (e.g. committed through the
  browser's "Ask the LLM" button) whose recorded rationale is the model's, not a
  human's;
* a ``scripts/play_llm_v2.py`` game log directory plus step (self-play log): the
  level/seed/move budget are replayed and every earlier observation is verified;
* a fresh level/seed state (no recorded move).

Every source returns the same ``Target`` shape so review/compare code is shared.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

from match3 import Match3, canonical_action
from level_loader import historical_version

ROOT = Path(__file__).resolve().parents[1]
EPISODES = ROOT / 'data' / 'episodes'
HUMAN_ACTORS = ('human', 'human-quick')
# Too easy to teach or measure much: not selected as discovery, training or evaluation
# cases unless asked for (--include-level). Recorded episodes, logs and replay are unaffected.
DEFAULT_EXCLUDED_LEVELS = ('candy-46-royal',)


def excluded_levels(include=None):
    """Levels left out of automatic case selection, minus the explicitly included ones."""
    return [level for level in DEFAULT_EXCLUDED_LEVELS if level not in (include or ())]


def add_include_level(parser):
    parser.add_argument('--include-level', action='append', choices=DEFAULT_EXCLUDED_LEVELS, metavar='LEVEL',
                        help='Use cases of a level that is excluded by default '
                             f'({", ".join(DEFAULT_EXCLUDED_LEVELS)}; repeatable).')


@dataclass
class Target:
    env: object
    recorded: object            # legal action dict, or None for a fresh state
    recorded_rationale: object  # {'text', 'author'} or None
    meta: dict = field(default_factory=dict)


def read_episode(identity, root=None):
    """Validated read of one schema-v2 episode file (id = 32 lowercase hex).

    ``root`` defaults to ``data/episodes``; the discovery experiment and its
    tests pass another directory of the same layout.
    """
    if (not isinstance(identity, str) or len(identity) != 32
            or any(c not in '0123456789abcdef' for c in identity)):
        raise ValueError('Invalid episode ID.')
    path = Path(root or EPISODES) / (identity + '.json')
    if path.is_symlink():
        raise ValueError('Invalid episode path.')
    return json.loads(path.read_text(encoding='utf8'))


def match_legal(env, action):
    target = canonical_action(action)
    for legal in env.legal_actions():
        if canonical_action(legal) == target:
            return legal
    return None


def _normalised(value):
    return json.loads(json.dumps(value))


def _authorship(record):
    """``author`` of an agent explanation: engine evidence that replaced refused model text is not the model's reason."""
    if not record.get('discardedExplanation'):
        return {'author': 'agent-model'}
    return {'author': record['explanationSource'],
            **{k: record[k] for k in ('explanationSource', 'discardedExplanation')}}


def _agent_rationale(decision):
    context = decision.get('context') or {}
    source = context if context.get('rationale') else (decision.get('agentConfig') or {}).get('llmDecision') or {}
    text = source.get('rationale')
    return {'text': text, **_authorship(source),
            'initiatedBy': context.get('initiatedBy'), 'model': context.get('model')} if text else None


def from_episode(episode_id, step, *, root=None):
    from episode_state import restore
    episode = read_episode(episode_id, root) if root is not None else read_episode(episode_id)
    decisions = episode.get('decisions', [])
    if type(step) is not int or not 0 <= step < len(decisions):
        raise ValueError('step is out of range for this episode.')
    load = (lambda identity: read_episode(identity, root)) if root is not None else read_episode
    env = restore(episode, step, load)
    env.directional_swaps = False
    decision = decisions[step]
    recorded = match_legal(env, decision['action'])
    if recorded is None:
        raise ValueError('Recorded action is not legal in the reconstructed state.')
    actor = decision.get('actor', 'human')
    if actor in HUMAN_ACTORS:
        text = decision.get('rationale') or None
        rationale = {'text': text, 'author': 'human'} if text else None
        source = 'human-episode'
    else:
        rationale = _agent_rationale(decision)
        source = 'recorded-self-play'
    meta = {'source': source, 'actor': actor, 'episode': episode_id, 'step': step,
            'level': episode['environment'].get('levelId'), 'seed': episode.get('seed'),
            'version': episode['environment'].get('version'),
            'agentSelection': ((decision.get('agentConfig') or {}).get('selectionId'))}
    return Target(env, recorded, rationale, meta)


def log_environment(config):
    """Fresh environment of a game-log ``config.json`` under the rules it was recorded with.

    A version the level lists in ``runtime.historicalVersions`` (for example Chalice Terrace
    0.15.0) is selected explicitly; otherwise the current rules apply, as before (callers
    still verify every logged observation).
    """
    version = (config.get('environment') or {}).get('version')
    env = Match3(config['level'], rules_version=historical_version(config['level'], version))
    env.reset(config['seed'])
    if config.get('moveLimit') is not None:
        env.moves = config['moveLimit']
    return env


def from_game_log(directory, step):
    """Replay a ``play_llm_v2.py`` log up to ``step``; verify each observation."""
    root = Path(directory)
    config = json.loads((root / 'config.json').read_text(encoding='utf8'))
    env = log_environment(config)
    if type(step) is not int or step < 0:
        raise ValueError('step must be a non-negative integer.')
    record = None
    for index in range(step + 1):
        path = root / f'{index:03d}.json'
        if not path.exists():
            raise ValueError(f'Game log has no step {index}.')
        record = json.loads(path.read_text(encoding='utf8'))
        if _normalised(env.observe()) != record['before']:
            raise ValueError(f'Replayed state differs from the logged state at step {index}.')
        if index < step and not env.step(record['action']).get('ok'):
            raise ValueError(f'Logged action at step {index} cannot be replayed.')
    recorded = match_legal(env, record['action'])
    if recorded is None:
        raise ValueError('Logged action is not legal in the replayed state.')
    rationale = ({'text': record.get('rationale'), **_authorship(record),
                  'decisionSource': record.get('decisionSource'), 'model': record.get('model')}
                 if record.get('rationale') else None)
    meta = {'source': 'self-play-log', 'actor': 'agent', 'episode': None, 'step': step,
            'log': str(root), 'level': config['level'], 'seed': config['seed'],
            'version': env.metadata.get('version'), 'decisionSource': record.get('decisionSource')}
    return Target(env, recorded, rationale, meta)


def fresh(level, seed):
    env = Match3(level)
    env.reset(seed)
    meta = {'source': 'fresh-self-play', 'actor': None, 'episode': None, 'step': None,
            'level': level, 'seed': seed, 'version': env.metadata.get('version')}
    return Target(env, None, None, meta)


def select(args):
    """Pick the review/compare target from parsed CLI arguments."""
    if getattr(args, 'game_log', None):
        if args.step is None:
            raise ValueError('--game-log requires --step.')
        return from_game_log(args.game_log, args.step)
    if getattr(args, 'episode', None):
        if args.step is None:
            raise ValueError('--episode requires --step.')
        return from_episode(args.episode, args.step)
    return fresh(args.level, args.seed)
