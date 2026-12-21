"""Tolerant reads of optional board fields for read-only sensors (no mechanics).

Sensors accept any duck-typed board with the core engine fields. Fields added later
(the floor overlay and cabinets) may be missing from older boards and fixtures; these
helpers give the value the engine itself would report for such a board.
"""

ITEM_GOALS = {'birdhouse': 'owl', 'cabinet': 'chalice'}


def floor_goal(env):
    """Named floor overlay goal (for example ``'ice'``), or None."""
    return getattr(env, 'floor_goal', None)


def overlay_goal(env):
    """Goal type of the per-cell overlay layer: ``'ivy'``, a named floor, or ``'grass'``."""
    value = getattr(env, 'overlay_goal', None)
    if value:
        return value
    return 'ivy' if getattr(env, 'uses_ivy', False) else floor_goal(env) or 'grass'


def cabinets(env):
    """``{group: [[r, c], ...]}`` of cabinets; empty for boards without them."""
    return getattr(env, 'cabinets', None) or {}


def item_goal(env, kind):
    """Goal type credited by hits on an item kind (the engine's mapping when the board has one)."""
    method = getattr(env, 'item_goal', None)
    return method(kind) if callable(method) else ITEM_GOALS.get(kind, kind)
