"""Does a move make a disco ball (five in a row) available as next turn's swap?

Backs ``Match3Features.color_ball_setup`` ("color" is the engine's name of the disco ball).
The move is replayed by the engine up to its settled board (``visible_fall.replay``),
so visible tiles are at their real cells and every refill is unknown. Each candidate
follow-up swap is then executed on that board with the engine's own match and
special-creation rules. Three kinds of setup stay apart:

* ``supported``    the line of five uses visible tiles only and at least one of them fell;
* ``conditional``  exactly ONE needed cell is an unknown refill; the colour it needs is
                   listed and never assumed;
* ``contradicted`` neither exists, the line was already there before the move, no tile of
                   it fell, or no turn is left to play the follow-up.

A move with a random effect or hidden cells is ``unknown``. Nothing is sampled and the
given environment is not changed. "Supported" is about the visible tiles: real refills can
still add matches that change the board before the follow-up.
"""
from copy import deepcopy

from .visible_fall import replay

CAVEAT = 'Built from visible tiles only; matches made by unknown refills may still change the board first.'
ORDER = ('contradicted', 'unknown', 'conditional', 'supported')  # the overall status is the weaker part
OTHER_COLOUR = -1  # stands for "any other colour" in a gap; it never matches a tile


def _is_refill(env, cell):
    r, c = cell
    return (env.valid([r, c]) and env.board[r][c] is None and not env.specials[r][c] and not env.turtles[r][c]
            and not env.locked(r, c))


def _windows(env):
    for r in range(env.height):
        for c in range(env.size):
            for dr, dc in ((0, 1), (1, 0)):
                if r + 4 * dr < env.height and c + 4 * dc < env.size:
                    yield [(r + i * dr, c + i * dc) for i in range(5)]


def _execute(env, donor, gap, fills):
    """Run the follow-up swap with the engine rules; ``(action, disco cell)`` or None.

    ``fills`` states the colour an unknown cell would need. If that colour already
    matches on its own, the cells clear at once and there is no next-turn setup.
    """
    for (r, c), colour in fills.items():
        env.board[r][c] = colour
    try:
        if fills and env.runs():
            return None
        action = env.normalize_action({'type': 'swap', 'from': list(donor), 'to': list(gap)})
        a, b = action['from'], action['to']
        env.swap(a, b)
        made = env.creations(env.runs(), [b[0] * env.size + b[1], a[0] * env.size + a[1]])
        env.swap(a, b)
    finally:
        for r, c in fills:
            env.board[r][c] = None
    created = next((i for i, kind in made.items() if kind == 'color'), None)
    return None if created is None else (action, list(divmod(created, env.size)))


def five_line_swaps(environment, *, max_unknown=0):
    """Legal swaps that create a disco ball on this board, with at most ``max_unknown`` refill cells."""
    env, found = deepcopy(environment), []
    for line in _windows(env):
        for gap in line:
            others = [cell for cell in line if cell != gap]
            blank = [cell for cell in others if env.match_color(*cell) is None]
            colours = {env.match_color(*cell) for cell in others} - {None}
            if len(colours) != 1 or len(blank) > max_unknown or not all(_is_refill(env, cell) for cell in blank):
                continue
            colour, gap_colour = colours.pop(), env.match_color(*gap)
            if gap_colour == colour or (gap_colour is None and not _is_refill(env, gap)):
                continue
            for index in sorted(env.neighbors(gap[0] * env.size + gap[1])):
                donor = divmod(index, env.size)
                if donor in line:
                    continue
                value = env.match_color(*donor)
                if value != colour and not (value is None and _is_refill(env, donor)):
                    continue
                fills = {cell: colour for cell in blank}
                if gap_colour is None:
                    fills[gap] = OTHER_COLOUR
                if value is None:
                    fills[donor] = colour
                if len(fills) > max_unknown:
                    continue
                result = _execute(env, donor, gap, fills)
                if result:
                    found.append({'followupAction': result[0], 'createdAt': result[1], 'colour': colour,
                                  'line': [list(cell) for cell in line], 'gap': list(gap), 'donor': list(donor),
                                  'dependsOn': [{'cell': list(cell), 'needsColour': 'any other colour'
                                                 if need == OTHER_COLOUR else need} for cell, need in fills.items()]})
    found.sort(key=lambda item: len(item['dependsOn']))
    unique = {}
    for item in found:  # overlapping windows of one longer line give the same swap
        unique.setdefault(repr(item['followupAction']), item)
    return list(unique.values())


def _cells(setup):
    """Cells of the five matching tiles before the follow-up swap, unknown refills left out."""
    unknown = [item['cell'] for item in setup['dependsOn']]
    return [cell for cell in [c for c in setup['line'] if c != setup['gap']] + [setup['donor']] if cell not in unknown]


def _result(trigger, effect, evidence):
    status = min(trigger['status'], effect['status'], key=ORDER.index)
    return {'status': status, 'trigger': trigger, 'effect': effect, 'evidence': evidence,
            'uncertainty': CAVEAT if status in ('supported', 'conditional') else None}


def _part(status, detail):
    return {'status': status, 'detail': detail}


def check(environment, action, available=None):
    """Structured evidence for "visible tiles fall into place, so next turn's swap makes a disco ball".

    ``trigger`` (tiles fall into a line of five with one gap) and ``effect`` (a legal
    follow-up swap then makes the disco ball) are judged separately. ``available``
    may pass the current board's ``five_line_swaps`` so it is computed only once.
    """
    available = five_line_swaps(environment) if available is None else available
    evidence = {'movesLeft': environment.moves, 'availableBefore': [item['followupAction'] for item in available][:3]}
    settled = replay(environment, action)
    if not settled['supported']:
        reason = _part('unknown', settled['reason'])
        return _result(reason, dict(reason), {**evidence, 'missingInput': settled['missingInput']})
    action, fallen = environment.normalize_action(action), settled['fallen']
    swapped = {}
    if action['type'] == 'swap':
        a, b = action['from'], action['to']
        swapped = {tuple(a): b, tuple(b): a}

    def tile(cell):
        start = fallen[cell[0]][cell[1]]
        return {'at': cell, 'startedAt': start, 'fell': swapped.get(tuple(start), start)[0] < cell[0]}

    old_lines = {frozenset(map(tuple, _cells(item))) for item in available}
    setups = []
    for setup in five_line_swaps(settled['env'], max_unknown=1):
        tiles = [tile(cell) for cell in _cells(setup)]
        if not setup['dependsOn'] and frozenset(tuple(t['startedAt']) for t in tiles) in old_lines:
            continue  # the same five tiles already allowed this swap before the move
        setups.append({**setup, 'tiles': tiles})
    setups.sort(key=lambda item: (len(item['dependsOn']), not any(t['fell'] for t in item['tiles'])))
    if not setups:
        already = ' The disco swap that is already available is not caused by this move.' if available else ''
        return _result(_part('contradicted', 'No visible tiles fall into a new line of five with one gap.' + already),
                       _part('contradicted', 'No next-turn disco swap exists with at most one unknown refill.'),
                       evidence)
    best = setups[0]
    evidence.update({k: best[k] for k in ('followupAction', 'createdAt', 'colour', 'line', 'gap', 'tiles', 'dependsOn')},
                    otherSetups=len(setups) - 1)
    if best['dependsOn']:
        needs = '; '.join(f'{item["cell"]} must refill with {item["needsColour"]}' for item in best['dependsOn'])
        trigger = _part('conditional', f'The line needs an unknown refill: {needs}.')
        effect = _part('conditional', f'The follow-up swap makes a disco ball only if {needs}.')
    else:
        trigger = (_part('supported', 'Visible tiles fall into a line of five with one gap.')
                   if any(t['fell'] for t in best['tiles']) else
                   _part('contradicted', 'The line exists, but none of its tiles fell: gravity did not make it.'))
        effect = _part('supported', 'A legal swap next turn makes a disco ball from visible tiles.')
    if settled['won'] or environment.moves < 2:
        effect = _part('contradicted', 'No next turn: ' + ('the known effects already finish the level.'
                                                          if settled['won'] else 'this is the last move.'))
    return _result(trigger, effect, evidence)
