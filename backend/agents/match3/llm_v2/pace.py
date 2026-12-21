"""Remaining goal work and the pace it needs (read-only, from the engine state; no step, no refill).

For every active goal: ``remaining`` goal units (exact, from the engine's goal counters) and the
obstacle hits still needed to earn them, counted the way the rules count them:

* a layered obstacle or grass needs one hit per layer and credits one unit when removed;
* a chain or ivy cell is removed by one hit;
* a column group credits one unit when its last cell goes, and one hit removes one cell;
* a curtained orb group needs one hit to open (once per group, not per cell), then one per orb;
* a birdhouse credits one owl per hit;
* a cabinet group is one obstacle whose items (for example chalices) each need one hit; an event hits every
  distinct cabinet cell it reaches once (v0.16+; historical 0.15.0: once per group), so one event can remove several;
* a floor (for example ice) is one layered unit per cell, hit only after the item above it is gone.

``hits`` is exact only when every unit still needed is visible and no visible extra unit could
be chosen instead; otherwise ``hitsAtLeast`` is a lower bound (hidden or covered cells, unseen
units, or more visible units than needed: the cheapest ones). Goals whose work the board does
not show (for example collected items) give ``remaining`` only. ``perMove`` divides the hits (or
their lower bound, else the units) by the moves left. Nothing here ranks or rates a move.
"""
from .. import board_contract, goal_effects

ONE_HIT = ('chain', 'ivy')  # removed by one hit whatever the layer count
GROUP_KINDS = ('column', 'magic-orb', 'cabinet')
LEGEND = (
    "PACE is engine-measured remaining goal work. `remaining`: goal units still needed. `hits`: obstacle hits still "
    "needed for them (layers; a multi-cell group counted once, as the rules count it); `hitsAtLeast` when the exact "
    "total is hidden (covered cells, unseen units, or more visible units than needed); neither when the board does "
    "not show the work. `perMove`: that work divided by the moves left, the average progress each move needs. "
    "Compare each move's progress over about 3 moves with this pace: its contacts and finishes, conditional findings "
    "and random chances at their stated probabilities, and what it sets up, counting the setup's cost and its likely "
    "payoff on the same horizon. Use absolute hits and the share of the remaining work: for example 10 hits or 20% "
    "of it can be a lot, but only as an illustration, never a threshold. Hits are not goal credit unless GOAL "
    "EVIDENCE says so. Do not invent the odds of a whole plan or predict refills."
)


def _units(env):
    """``{goal type: [hits of each visible unit]}`` under the crediting rules above."""
    out = {}
    for (kind, r, c), layers in goal_effects._layers(env).items():
        if kind in GROUP_KINDS or kind == 'magic-orb-empty':
            continue
        if kind == 'birdhouse':
            out.setdefault('owl-birdhouse', []).append(1)
            continue
        out.setdefault(kind, []).append(1 if kind in ONE_HIT else max(1, int(layers)))
    for cells in (getattr(env, 'columns', None) or {}).values():
        visible = [cell for cell in cells if not env.covered(*cell)]
        if visible:
            out.setdefault('column', []).append(len(cells))
    for group in (getattr(env, 'orb_groups', None) or {}).values():
        orbs = [(r, c) for r, c in group if env.obstacle_types[r][c] == 'magic-orb']
        if not orbs or any(env.covered(r, c) for r, c in group):
            continue
        curtained = any(env.obstacles[r][c] == 2 for r, c in orbs)
        hits = [1] * len(orbs)
        hits[0] += int(curtained)  # one hit opens the whole curtain
        out.setdefault('magic-orb', []).extend(hits)
    for cells in board_contract.cabinets(env).values():
        if cells and not any(env.covered(r, c) for r, c in cells):
            r, c = cells[0]  # every cell stores the group's remaining items; one hit credits one
            out.setdefault(board_contract.item_goal(env, 'cabinet'), []).extend([1] * env.obstacles[r][c])
    return out


def _covered(env):
    """Whether a cell hides its contents (a closed curtain); absent cells hide nothing."""
    absent = getattr(env, 'absent', ())
    return any(env.covered(r, c) and (r, c) not in absent for r in range(env.height) for c in range(env.size))


def measure(env):
    """``{'movesLeft', 'goals': [...], 'total': {...}}`` of the active goals."""
    moves, units, hidden = env.moves, _units(env), _covered(env)
    goals, total_work, all_known, all_exact = [], 0, True, True
    for goal in env.goals():
        remaining = goal['target'] - goal['cleared']
        if remaining <= 0:
            continue
        work, exact = goal_work(goal['type'], remaining, units, hidden)
        entry = {'type': goal['type'], 'remaining': remaining}
        if work is None:
            all_known = False
        else:
            entry['hits' if exact else 'hitsAtLeast'] = work
            total_work += work
            all_exact = all_exact and exact
        entry['perMove'] = _per_move(work if work is not None else remaining, moves)
        goals.append(entry)
    total = ({'hits' if all_exact else 'hitsAtLeast': total_work, 'perMove': _per_move(total_work, moves)}
             if goals and all_known else {})
    return {'movesLeft': moves, 'goals': goals, **({'total': total} if total else {})}


def goal_work(kind, remaining, units, hidden):
    """``(hits, exact)`` for one goal with ``remaining`` units; ``(None, False)`` when the board does not show it."""
    if kind == 'owl':  # each hit on a visible birdhouse credits one owl
        return (remaining, not hidden) if units.get('owl-birdhouse') else (None, False)
    seen = sorted(units.get(kind) or [])
    if not seen:
        return None, False
    if len(seen) == remaining and not hidden:
        return sum(seen), True
    # The cheapest units that could be enough, plus at least one hit per unit not seen: a lower bound.
    return sum(seen[:remaining]) + max(0, remaining - len(seen)), False


def _per_move(work, moves):
    return round(work / moves, 2) if moves > 0 else None
