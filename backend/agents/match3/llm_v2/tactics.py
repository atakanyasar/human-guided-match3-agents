"""Which moves get tactical evidence in the first prompt, and its compact form.

The measurement is ``Match3Features.tactical_evidence`` (``tactical.py``). It runs when a
prompt is built, never in ``tools.collect``, so a snapshot does not pay for it. Every legal
action gets the cheap form; a bounded number gets the full one. The player decides, so
coverage follows scan order and never a score, a goal credit or a preference. Consequential
moves that did not fit are named, and the complete evidence of any action is in
``tools.action_detail``.
"""
from .. import special_use

MAX_TACTICS = 8
MAX_SHAPES_SHOWN = 2
KINDS = ('combine', 'create', 'shape', 'use')

# Fixed, strategy-free text. Both the player and the blind review arms get it with the facts.
LEGEND = (
    'Facts about moves that create, use or combine specials or change a light-ball shape, in actionId order. An entry '
    'is not a recommendation. A move in neither moves nor omitted has no such effect. '
    'creates / keeps: specials as type@row,column after the known fall. '
    'combines / fires / chained: the specials the move spends, at their cells before the move. combines = the two '
    'specials it swaps with each other, fired as ONE combined effect: the only combination (combo). fires = the one '
    'special it sets off by itself, alone (tapped, or swapped with a tile: fires at names the cell it moves to). '
    'chained = specials a blast of the move reaches; each fires alone afterwards, never combined with the first. '
    'atRisk: kept only in some random outcomes, chained in the others. '
    'opens / breaks: a line XX.XX of one colour whose gap [row,column] would complete a light ball; opens is left out '
    'when too few moves remain to fire it. Its status: '
    'ready = a visible tile beside the gap can be swapped in next turn; refill = only if an unknown refill at needsAt '
    'has the colour; needsTile = a tile of the colour must still be brought to one of needsAt, nothing promises it. '
    'random: the engine ran the move for every equally likely propeller target; creditIn and expected are chances, '
    'never guarantees; units is the least and most first-wave credit of one target, all goals added together. '
    'goalNowAtLeast is per goal, so it can be empty although the least units is above 0: every target earns '
    'something, but not always for the same goal. '
    'blastOnly: goals that matches cannot damage and that stay open after the move in openIn outcomes, counted by '
    'what could hit them next: ready = a remaining special surely hits it next turn, creation = one visible swap '
    'creates a special that reaches it, chance = only if a propeller happens to draw it, none = nothing visible found.'
)
OMITTED_NOTE = (
    'These moves were left out only to keep this text short, or because their effect cannot be computed. That says '
    'nothing about their value; request an actionId to get its full evidence.'
)
FIXED_TEXTS = (LEGEND, OMITTED_NOTE)


def _usable(change):
    """Opened shapes that can still pay off within the moves left after this one."""
    return [shape for shape in change['shapes']['opens'] if shape['movesNeeded'] <= change['movesAfter']]


def _kind(row, change):
    """The kind of tactical consequence of a measured move, or None when it has none."""
    if row['features'].get('combinesSpecials'):
        return 'combine'
    if any(item['source'] == 'move' for item in change['specials']['creates']):
        return 'create'
    if change['specials']['uses']:
        return 'use'
    broken = any(shape['status'] == 'ready' for shape in change['shapes']['breaks'])
    return 'shape' if broken or _usable(change) else None


def select(evidence, limit=MAX_TACTICS):
    """``(covered, omitted)`` action ids, both in scan order.

    The kinds take turns, each in scan order, so that a board with many moves of one kind
    still shows the others. Moves that cannot be measured are always omitted, never silent.
    """
    queues, omitted = {kind: [] for kind in KINDS}, []
    for index, row in enumerate(evidence['rows']):
        change = evidence['_sensor'].tactical_evidence(row['action'], full=False)
        if not change['supported']:
            omitted.append(index)
            continue
        kind = _kind(row, change)
        if kind:
            queues[kind].append(index)
    covered = []
    while len(covered) < limit and any(queues.values()):
        for kind in KINDS:
            if queues[kind] and len(covered) < limit:
                covered.append(queues[kind].pop(0))
    return sorted(covered), sorted(omitted + [index for queue in queues.values() for index in queue])


def _label(item, cell):
    return f'{item["type"]}@{cell[0]},{cell[1]}' if cell else f'{item["type"]}@depends on the target'


def _shape(view):
    keys = ('colour', 'gap', 'status', 'needsAt', 'was', 'now')
    return {key: view[key] for key in keys if key in view}


def _random(found):
    if found['status'] != 'enumerated':
        return {'notMeasured': f'{found["draws"]} random draws' if found['draws'] > 1 else
                f'{found["targets"]} possible targets'}
    total = found['targets']
    out = {'targets': total, 'creditIn': {kind: f'{hits}/{total}' for kind, hits in found['creditIn'].items()},
           'expected' if found['expectedIs'] == 'average' else 'expectedAtLeast': found['expected'],
           'units': found['units']}
    if found['winsIn']:
        out['winsIn'] = f'{found["winsIn"]}/{total}'
    return out


def spends(change):
    """``combines`` / ``fires`` / ``chained`` of a measured move (``special_use``); empty parts left out.

    A measurement without ``moveUse`` (built outside ``Match3Features``) keeps the older
    undivided ``uses`` list, so it never claims a kind it did not measure.
    """
    use = change.get('moveUse')
    if use is None:
        return {'uses': [_label(s, s['from']) for s in change['specials']['uses']]}
    own = [special_use.label(s) for s in use['specials']]
    return {'combines': own if use['kind'] == special_use.COMBINATION else [],
            'fires': [special_use.fires_label(use)] if use['kind'] == special_use.ACTIVATION else [],
            'chained': [special_use.label(s) for s in change['chained']]}


def compact(change):
    """One ``TACTICS`` entry; empty parts are left out."""
    specials = change['specials']
    out = {
        'creates': [_label(s, s['at']) + (' (known cascade)' if s['source'] == 'cascade' else '')
                    for s in specials['creates']],
        'keeps': [_label(s, s['at']) for s in specials['keeps']],
        **spends(change),
        'atRisk': [f'{_label(s, s["from"])} kept in {s["keptIn"]}/{s["of"]}' for s in specials['atRisk']],
        'opens': [_shape(shape) for shape in _usable(change)[:MAX_SHAPES_SHOWN]],
        'breaks': [_shape(shape) for shape in change['shapes']['breaks'][:MAX_SHAPES_SHOWN]],
    }
    if change['randomTargets']:
        out['random'] = _random(change['randomTargets'])
    out['blastOnly'] = {goal['type']: {'openIn': f'{goal["openIn"]}/{goal["of"]}', 'next': goal['means']}
                        for goal in change['blastOnlyGoals'] or []}
    return {key: value for key, value in out.items() if value}


def view(evidence, goal_view, limit=MAX_TACTICS):
    """The ``TACTICS`` block: ``moves`` with their legend, ``omitted`` ids (or ``'all'``) with their note, or {}."""
    covered, omitted = select(evidence, limit)
    out = {}
    if covered:
        out.update(legend=LEGEND, moves=[
            {'actionId': index, **goal_view(evidence, index),
             **compact(evidence['_sensor'].tactical_evidence(evidence['rows'][index]['action']))} for index in covered])
    if omitted:
        out.update(omitted='all' if len(omitted) == len(evidence['rows']) else omitted, omittedNote=OMITTED_NOTE)
    return out
