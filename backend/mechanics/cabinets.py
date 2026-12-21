"""Stationary multi-cell cabinets holding goal items (for example chalices).

Every cell of a group stores the group's remaining item count, and the group is
one obstacle (one distinct target for reach and remaining-work metrics).

Hit multiplicity (``env.cabinet_hits``):

* ``'cell'`` (current, v0.16.0+): each event hits every DISTINCT cabinet cell it
  contacts once. An adjacent match touching two cells of a cabinet removes two
  items, a rocket crossing two cells removes two, a TNT covering all four removes
  four. Independent events (separate blasts, the match and a blast) count again.
  Credit is capped at the items left; the group leaves the board at zero.
* ``'group'`` (historical v0.15.0 replays only): one item per group per event,
  however many of its cells the event reaches.

The official Chalice Box help page confirms that adjacent matches hit it; the
per-cell multiplicity is the user's observation of the game.
"""
CELL, GROUP = 'cell', 'group'


def mode(env):
    return getattr(env, 'cabinet_hits', CELL)


def group_at(env, r, c):
    return next((key for key, cells in env.cabinets.items() if [r, c] in cells), None)


def wave_key(env, r, c, i):
    """Deduplication key of one cabinet cell in a damage wave (see ``columns.damage_wave``)."""
    return ('cabinet', group_at(env, r, c)) if mode(env) == GROUP else ('cell', i)


def hit(env, r, c):
    """Remove one item from the group at (r, c) and credit one goal unit."""
    key = group_at(env, r, c)
    if key is None:
        raise ValueError('No cabinet at this cell.')
    cells = env.cabinets[key]
    for y, x in cells:
        env.obstacles[y][x] -= 1
    goal = env.item_goal('cabinet')
    env.goal_cleared[goal] = env.goal_cleared.get(goal, 0) + 1
    if not env.obstacles[r][c]:
        for y, x in cells:
            env.obstacles[y][x] = env.obstacle_types[y][x] = None
        del env.cabinets[key]


def hits_for(env, cells):
    """Items an event removes from ONE group when it contacts ``cells`` of it (capped at the items left)."""
    cells = {tuple(cell) for cell in cells}
    if not cells:
        return 0
    r, c = next(iter(cells))
    left = env.obstacles[r][c] or 0
    return min(left, 1 if mode(env) == GROUP else len(cells))
