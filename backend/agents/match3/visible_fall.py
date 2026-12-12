"""Visible-fall replay: run the REAL engine step with everything unseen kept unknown.

The engine stays the only authority for matches, blasts, damage and gravity. This
module only prepares a private copy of it and reads the result:

* ``unknown_future_copy`` the copy itself: each refill is a distinct unknown that can
                          never match, and a random draw is refused instead of sampled;
* ``replay``              one legal action up to the settled board, with the starting
                          cell of every visible tile/item.

Used by ``known_gravity`` (setup context), ``color_setup`` (disco-ball setup) and, for
the copy only, ``goal_effects``, which has its own stopping rules. The older
``pattern_sensors.context`` is a separate projection that frozen policies score from; it
does not use this module. Depends on the engine object alone: no sensors, no policies.
"""
from collections import defaultdict
from copy import deepcopy
from itertools import count

DETERMINISTIC = frozenset({'rocket-h', 'rocket-v', 'bomb'})
UNCERTAIN = {
    'propeller': ('propeller-random-target', 'The propeller draws its remote target at random; only its neighbour '
                                             'clears are known, so the settled board is not determined.'),
    'color': ('light-ball-effect', 'The light-ball effect depends on colour counts or random conversions and is not '
                                   'projected.'),
}


class UnknownDraw(Exception):
    """The move needs a value that the visible board does not determine."""


class _Dice:
    """Stands in for the engine RNG: a choice among ONE option is known, any other draw is not."""

    def choice(self, options):
        if len(options) == 1:
            return options[0]
        raise UnknownDraw('random-draw')

    def _refuse(self, *args, **kwargs):
        raise UnknownDraw('random-draw')

    randrange = random = shuffle = _refuse


def unknown_future_copy(environment):
    """Private engine copy that samples nothing; ``UnknownDraw`` is raised where it would have to."""
    env = deepcopy(environment, {id(environment.rng): _Dice(), id(environment.metadata): environment.metadata})
    refill = count(-1, -1)
    env.random_color = lambda: next(refill)  # distinct negative colours: they match no tile and no other refill
    env.collected = defaultdict(int, enumerate(env.collected))  # unknown refills have no colour index
    return env


class _Tile(int):
    """A board value (or turtle marker) that remembers its starting cell."""


class _Item(str):
    """A solid-item kind that remembers its starting cell."""


def _tag(value, origin):
    value.origin = origin
    return value


def _unsupported(missing, reason):
    return {'supported': False, 'reason': reason, 'missingInput': missing}


def _guard(kind):
    if kind not in DETERMINISTIC:
        raise UnknownDraw(kind)


def replay(environment, action):
    """Engine replay of one legal action up to the settled board; unknown refills are ``None``.

    ``env`` is the settled private copy and ``fallen[r][c]`` the starting cell of
    the visible tile/item now at that cell (``None`` for a refill or empty cell).
    A move that needs a random draw or hidden cells returns ``supported: False``
    with ``missingInput``. ``action`` must be legal; the engine refuses others.
    """
    if environment.curtain and not environment.curtain['open']:
        return _unsupported('hidden-curtain-cells', 'Hidden curtain cells.')
    env = unknown_future_copy(environment)
    action = env.normalize_action(action)
    cells = [(r, c) for r in range(env.height) for c in range(env.size)]
    for r, c in cells:
        if env.board[r][c] is not None:
            env.board[r][c] = _tag(_Tile(env.board[r][c]), [r, c])
        if env.obstacle_types[r][c]:
            env.obstacle_types[r][c] = _tag(_Item(env.obstacle_types[r][c]), [r, c])
        if env.turtles[r][c]:
            env.turtles[r][c] = _tag(_Tile(1), [r, c])

    def occupied():
        return {cell for cell in cells if env.board[cell[0]][cell[1]] is not None}

    # Occupancy before the first wave, after the swap itself (a turtle can be swapped).
    if action['type'] == 'swap':
        env.swap(action['from'], action['to'])
        filled = occupied()
        env.swap(action['from'], action['to'])
    else:
        filled = occupied()
    removed = set()
    effect, combination, gravity = env.effect, env.combination, env.gravity

    def known_effect(kind, i, color=None):
        _guard(kind)
        return effect(kind, i, color)

    def known_combination(ka, kb, ai, bi):
        _guard(ka)
        _guard(kb)
        return combination(ka, kb, ai, bi)

    def observed_gravity():
        nonlocal filled
        removed.update(filled - occupied())
        gravity()
        filled = occupied()

    hooks = {'effect': known_effect, 'combination': known_combination, 'gravity': observed_gravity,
             'legal_actions': lambda: [action]}  # never reshuffle (random); keep the settled known board
    vars(env).update(hooks)
    env.moves = max(2, env.moves)  # the replay describes the board, not the move budget
    try:
        result = env.step(action)
    except UnknownDraw as exc:
        return _unsupported(*UNCERTAIN.get(str(exc), ('random-or-colour-dependent-effects',
                                                      'The move needs a random draw.')))
    if not result['ok']:
        raise ValueError(result['message'])
    for name in (*hooks, 'random_color'):  # the settled copy has the engine's own methods again
        del vars(env)[name]
    won = env.status == 'won'
    env.status = 'playing'

    fallen = [[None] * env.size for _ in range(env.height)]
    for r, c in cells:
        for value in (env.board[r][c], env.turtles[r][c], env.obstacle_types[r][c]):
            origin = getattr(value, 'origin', None)
            if origin is not None:
                fallen[r][c] = list(origin)
                break
        value = env.board[r][c]
        env.board[r][c] = None if value is None or value < 0 else int(value)
        if env.obstacle_types[r][c]:
            env.obstacle_types[r][c] = str(env.obstacle_types[r][c])
        env.turtles[r][c] = True if env.turtles[r][c] else None
    return {'supported': True, 'env': env, 'fallen': fallen, 'removed': removed, 'waves': result['cascades'],
            'won': won}
