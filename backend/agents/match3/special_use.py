"""How one legal move spends specials, by the engine's own rule (``Match3.step``).

``combination``  a swap of two specials. The engine consumes both and fires ONE combined
                 effect (``Match3.combination``) at the swap's destination cell.
``activation``   a tap, or a swap of one special with a tile. That special fires ALONE where
                 it lands (``Match3.effect``): at the tapped cell, or at the cell it was
                 swapped into.
``none``         neither cell holds a special.

Any other special that a blast of the move reaches fires afterwards on its own, as a
separate blast event: a chain. The engine never combines it with the first special, even
when the two end up side by side. Which specials chain is measured by the engine run in
``tactical.py`` (``chained``); deciding the kind needs no engine step.

Only visible specials count: a covered cell can be neither swapped nor tapped.
Pure functions; nothing here changes a board.
"""
CONTRACT = 'special-use-v1'
COMBINATION, ACTIVATION, NONE = 'combination', 'activation', 'none'
KINDS = (COMBINATION, ACTIVATION, NONE)


def visible_specials(env):
    """The special grid of ``env`` with covered cells left out."""
    return [[env.specials[r][c] if env.specials[r][c] and not env.covered(r, c) else None
             for c in range(env.size)] for r in range(env.height)]


def _special(specials, cell):
    kind = specials[cell[0]][cell[1]]
    return {'type': str(kind), 'at': list(cell)} if kind else None


def direct(specials, action):
    """``{'contract', 'kind', 'specials', 'firesAt'}`` of one legal, normalised action.

    ``specials`` is the grid before the move. ``specials`` in the result lists what the
    move itself sets off, at its cell before the move (two for a combination, one for an
    activation, none otherwise); ``firesAt`` is where that effect is centred.
    """
    if action['type'] == 'activate':
        own = [s for s in (_special(specials, action['at']),) if s]
        return {'contract': CONTRACT, 'kind': ACTIVATION if own else NONE, 'specials': own,
                'firesAt': list(action['at']) if own else None}
    a, b = action['from'], action['to']
    first, second = _special(specials, a), _special(specials, b)
    if first and second:
        return {'contract': CONTRACT, 'kind': COMBINATION, 'specials': [first, second], 'firesAt': list(b)}
    if first or second:
        # The special moves into the other cell and fires there (``special_at`` in Match3.step).
        return {'contract': CONTRACT, 'kind': ACTIVATION, 'specials': [first or second],
                'firesAt': list(b if first else a)}
    return {'contract': CONTRACT, 'kind': NONE, 'specials': [], 'firesAt': None}


def chained(fact, used):
    """Specials in ``used`` (``tactical`` ``uses``: ``{'type', 'from'}``) that the move did not set off itself."""
    own = {tuple(s['at']) for s in fact['specials']}
    return [{'type': s['type'], 'at': list(s['from'])} for s in used if tuple(s['from']) not in own]


def label(item):
    return f'{item["type"]}@{item["at"][0]},{item["at"][1]}'


def fires_label(fact):
    """``type@r,c``, plus ``fires at r,c`` when a swap carries the special to another cell."""
    [item] = fact['specials']
    moved = fact['firesAt'] != item['at']
    return label(item) + (f' fires at {fact["firesAt"][0]},{fact["firesAt"][1]}' if moved else '')


def describe(fact, chain=None):
    """One truthful sentence for an engine-written explanation. ``chain``: None = not measured."""
    kind = fact['kind']
    if kind == COMBINATION:
        text = ('It combines ' + ' and '.join(label(s) for s in fact['specials']) +
                ': both are swapped together and fire one combined effect.')
    elif kind == ACTIVATION:
        [item] = fact['specials']
        moved = fact['firesAt'] != item['at']
        text = (f'It fires {label(item)} alone' + (f', at {fact["firesAt"][0]},{fact["firesAt"][1]} where the swap '
                                                   'moves it' if moved else '') + '; it combines no specials.')
    else:
        text = 'It sets off no special by itself and combines none.'
    if chain:
        text += (' Its blast then sets off ' + ', '.join(label(s) for s in chain) +
                 ', each on its own (a chain, not a combination).')
    return text
