"""The board a move leaves after its known fall, and what a rocket or TNT it made can hit next turn.

Backs ``Match3Features.post_fall_facts``; offered to authored detectors as ``context['postFall']``.
The move runs once on a private engine copy with unknown refills (``tactical._run``). Each
way to fire a created rocket/TNT next turn (tap, or one legal swap onto an ordinary cell) then runs
once on a copy of that board (``goal_effects.measure``), so shields, layers, grouped obstacles and
chained specials follow the real rules. Nothing is sampled and the game's RNG is never read.

A move that draws a random target, converts tiles at random or happens behind a closed curtain
has no single known board and is reported as unsupported.
"""
from . import goal_effects
from .tactical import _run
from .visible_fall import UnknownDraw

CONTRACT = 'post-fall-v1'
FIRED = ('rocket-h', 'rocket-v', 'bomb')
MAX_FIRED = 3
CAVEAT = ('Visible tiles only: unknown refills may add matches that change the board first, or a match when a refill '
          'tile is swapped.')
UNSUPPORTED = {
    'hidden-curtain-cells': 'Hidden curtain cells.',
    'propeller-random-target': 'A propeller draws its target at random, so the settled board is not known.',
    'light-ball-effect': 'The light ball converts tiles to rockets with random directions.',
}


def _unsupported(code):
    return {'contract': CONTRACT, 'supported': False, 'missingInput': code, 'reason': UNSUPPORTED[code]}


def _obstacles(env, active):
    """``{type: {'goal', 'cells': [[row, column, layers]]}}`` of every visible obstacle and cover."""
    out = {}
    for (kind, r, c), layers in sorted(goal_effects._layers(env).items()):
        goal = kind in active or kind == 'birdhouse' and 'owl' in active or env.item_goal(kind) in active
        out.setdefault(kind, {'goal': goal, 'cells': []})['cells'].append([r, c, layers])
    return out


def _activations(env, r, c):
    """Every way to fire the special at ``(r, c)`` next turn, with the engine's first-wave result."""
    out = []
    for i in [r * env.size + c] + sorted(env.neighbors(r * env.size + c)):
        y, x = divmod(i, env.size)
        tap = (y, x) == (r, c)
        if not tap and (env.locked(y, x) or env.specials[y][x]):
            continue  # not a legal swap, or a combination of two specials
        action = ({'type': 'activate', 'at': [r, c]} if tap else
                  env.normalize_action({'type': 'swap', 'from': [r, c], 'to': [y, x]}))
        wave = goal_effects.measure(env, action)['firstWave']
        known = wave['goalDelta'] is not None
        out.append({'action': action, 'firesAt': [y, x], 'certainty': wave['certainty'],
                    'goalUnits': {kind: n for kind, n in wave['goalDelta'].items() if n} if known else None,
                    'hits': [{'type': hit['type'], 'goal': hit['activeGoal'], 'removed': hit['removedCells'],
                              'damaged': hit['damagedCells']} for hit in wave['effects']]})
    return out


def measure(environment, action):
    """Post-fall facts of one LEGAL action (the caller checks legality); see the module docstring."""
    if environment.curtain and not environment.curtain['open']:
        return _unsupported('hidden-curtain-cells')
    try:
        run = _run(environment, environment.normalize_action(action))
    except UnknownDraw:
        return _unsupported('light-ball-effect')
    if run['draws']:
        return _unsupported('propeller-random-target')
    env, moves_after = run['env'], environment.moves - 1
    goals = [{'type': kind, 'remaining': target - env.goal_cleared[kind]} for kind, target in env.goal_targets.items()
             if target > env.goal_cleared[kind]]
    specials, fired = [], 0
    for r in range(env.height):
        for c in range(env.size):
            kind = env.specials[r][c]
            if not kind:
                continue
            origin = getattr(kind, 'origin', None)
            source = 'kept' if origin else 'move' if hasattr(kind, 'origin') else 'cascade'
            item = {'type': str(kind), 'at': [r, c], 'from': list(origin) if origin else None, 'source': source}
            if source != 'kept' and kind in FIRED and goals and moves_after >= 1 and not env.locked(r, c):
                fired += 1
                if fired <= MAX_FIRED:
                    item['activations'] = _activations(env, r, c)
            specials.append(item)
    return {'contract': CONTRACT, 'supported': True, 'movesAfter': moves_after, 'goals': goals,
            'obstacles': _obstacles(env, {goal['type'] for goal in goals}), 'specials': specials,
            'unmeasuredSpecials': max(0, fired - MAX_FIRED), 'uncertainty': CAVEAT}
