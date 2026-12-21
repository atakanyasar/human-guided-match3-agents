"""Floor overlays: layered per-cell goals that lie beneath items.

A floor uses the overlay layer (``env.grass``) and is active when a level names
it (``env.floor_goal``). Unlike legacy grass and ivy it never shields an item.
While an item or chain sits on the cell the floor is protected; the event that
removes the item does not also damage the floor. Every later discrete event on
the exposed cell (a match on the cell, or each blast event covering it) removes
one layer, so a match and a blast in the same wave remove two.
"""


def hit_floor(env, cells):
    """One discrete event over ``cells`` (flat indices); returns the layers removed."""
    count = 0
    for i in sorted(cells):
        r, c = divmod(i, env.size)
        if env.covered(r, c) or not env.grass[r][c] or env.obstacles[r][c] or env.chains[r][c]:
            continue
        env.grass[r][c] -= 1
        count += 1
        if not env.grass[r][c]:
            env.grass[r][c] = None
            env.goal_cleared[env.floor_goal] = env.goal_cleared.get(env.floor_goal, 0) + 1
    return count


def resolve_events(env, matched, adjacency, blast_events):
    """Engine order for one wave: the match event, then each blast event.

    ``adjacency`` holds the item cells hit by adjacent matches (already
    excluding blasted cells). Each blast event first hits exposed floors, then
    items, so the event that removes an item does not reach the floor beneath.
    Without a named floor only the item events run (sensors reuse this order).
    """
    floor = (lambda cells: hit_floor(env, cells)) if env.floor_goal else (lambda cells: 0)
    damaged = floor(matched)
    damaged += env.damage_wave(adjacency)
    for event in blast_events:
        targets = {i for i in event if not env.covered(*divmod(i, env.size))}
        damaged += floor(targets)
        damaged += env.damage_wave(targets)
    return damaged
