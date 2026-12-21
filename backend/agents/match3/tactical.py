"""What one legal move opens, keeps, breaks and uses, measured by the real engine.

Backs ``Match3Features.tactical_evidence``. The move is run on a private copy whose
refills are unknown and never match (``visible_fall.unknown_future_copy``), up to the
settled board. Only this one move is run: no follow-up turn is played and the game's
RNG is never read.

A propeller draws its remote target uniformly among the visible obstacles. With exactly
ONE such draw the move is run once per possible target, so the result is the complete
distribution and not a sample. With several draws, or more than ``MAX_TARGETS`` targets,
the outcome is reported as not enumerated.

How certain each part is:

``specials``, ``shapes``  hold in EVERY outcome of the move, for visible tiles. Unknown
                          refills can still add matches.
``uses``                  every special the move spends, whether it set it off itself or a blast
                          reached it. ``Match3Features.tactical_evidence`` adds ``moveUse`` and
                          ``chained`` (``special_use.py``) to tell the two apart.
``randomTargets``         ``creditIn`` / ``expected`` are chances over the targets, not promises.
shape ``status``          ``ready``: a visible tile beside the gap can be swapped in next turn;
                          ``refill``: only if an unknown refill there has the colour;
                          ``needsTile``: a tile of the colour must still be brought there.
``blastOnlyGoals``        visible means left to hit a goal that matches cannot damage. ``none``
                          means that none was found among single specials and one-swap
                          creations; combinations of two specials are not examined.
"""
from collections import Counter

from .first_wave import _donors, _gaps
from .pattern_sensors import creation_opportunities
from .visible_fall import UnknownDraw, _Dice, _Item, _Tile, _tag, unknown_future_copy

CONTRACT = 'tactical-v1'
MAX_TARGETS = 40
MAX_OUTCOMES = 12
MAX_SHAPES = 4
STATUS_ORDER = ('ready', 'refill', 'needsTile')
# Later moves until a light ball from the shape has been fired (fewest possible).
MOVES_NEEDED = {'ready': 2, 'refill': 2, 'needsTile': 3}
CAVEAT = 'Built from visible tiles only; unknown refills may add matches that change the board first.'
UNSUPPORTED = {
    'hidden-curtain-cells': 'Hidden curtain cells.',
    'random-conversion': 'The light ball converts tiles to rockets with random directions.',
}


class _Chooser(_Dice):
    """Engine RNG stand-in: records a target draw and answers the first one with option ``pick``."""

    def __init__(self, pick):
        self.pick, self.draws = pick, []

    def choice(self, options):
        if len(options) == 1:
            return options[0]
        if isinstance(options[0], str):  # rocket directions, not a target cell
            raise UnknownDraw('random-conversion')
        self.draws.append(list(options))
        if self.pick is not None and len(self.draws) == 1:
            return options[self.pick]
        raise UnknownDraw('random-target')


def _cells(env):
    return [(r, c) for r in range(env.height) for c in range(env.size)]


def _run(environment, action, pick=None):
    """The settled private copy after this move. An open target draw hits nothing.

    Existing tiles and specials carry their start cell in ``origin``; a special made by
    the move's own match has ``origin`` None, one made by a later known cascade has none.
    """
    env = unknown_future_copy(environment)
    chooser = env.rng = _Chooser(pick)
    start, credit = dict(env.goal_cleared), {}
    for r, c in _cells(env):
        if env.board[r][c] is not None:
            env.board[r][c] = _tag(_Tile(env.board[r][c]), (r, c))
        if env.specials[r][c]:
            env.specials[r][c] = _tag(_Item(env.specials[r][c]), (r, c))
    draw, gravity = env.target, env.gravity

    def target(excluded):
        try:
            return draw(excluded)
        except UnknownDraw:
            return None

    def observed_gravity():
        if not credit:
            credit.update({kind: env.goal_cleared[kind] - start[kind] for kind in start})
            for r, c in _cells(env):
                if env.specials[r][c] and not hasattr(env.specials[r][c], 'origin'):
                    env.specials[r][c] = _tag(_Item(env.specials[r][c]), None)
        gravity()

    hooks = {'target': target, 'gravity': observed_gravity,
             'legal_actions': lambda: [action]}  # never reshuffle: that would be a random board
    vars(env).update(hooks)
    env.moves = max(2, env.moves)  # describes the board, not the move budget
    result = env.step(action)
    if not result['ok']:
        raise ValueError(result['message'])
    for name in hooks:
        del vars(env)[name]
    won, env.status = env.status == 'won', 'playing'
    return {'env': env, 'draws': chooser.draws, 'credit': credit, 'won': won}


# --- specials ------------------------------------------------------------------------

def _specials(env):
    """``({start cell: cell now}, {(type, cell, source)})`` of the specials on a settled copy."""
    kept, made = {}, set()
    for r, c in _cells(env):
        kind = env.specials[r][c]
        if not kind:
            continue
        origin = getattr(kind, 'origin', None)
        if origin:
            kept[origin] = (r, c)
        else:
            made.add((str(kind), (r, c), 'move' if hasattr(kind, 'origin') else 'cascade'))
    return kept, made


def _special_changes(environment, runs):
    before = {(r, c): environment.specials[r][c] for r, c in _cells(environment)
              if environment.specials[r][c] and not environment.covered(r, c)}
    results = [_specials(run['env']) for run in runs]
    out = {'creates': [{'type': kind, 'at': list(cell), 'source': source}
                       for kind, cell, source in sorted(set.intersection(*(made for _, made in results)))],
           'keeps': [], 'uses': [], 'atRisk': []}
    for cell, kind in sorted(before.items()):
        ends = [kept[cell] for kept, _ in results if cell in kept]
        item = {'type': str(kind), 'from': list(cell)}
        if not ends:
            out['uses'].append(item)
        elif len(ends) < len(runs):
            out['atRisk'].append({**item, 'keptIn': len(ends), 'of': len(runs)})
        else:  # None: where it lands depends on the random target
            out['keeps'].append({**item, 'at': list(ends[0]) if len(set(ends)) == 1 else None})
    return out


# --- light-ball shapes ---------------------------------------------------------------

def _shapes(env):
    """Every usable ``XX.XX`` line with what its gap still needs."""
    out = {}
    for gap in sorted(_gaps(env)):
        r, c, dr, dc, colour, (y, x) = gap
        beside = [[y + sign * dc, x + sign * dr] for sign in (-1, 1)]
        beside = [p for p in beside if env.valid(p) and not env.locked(*p) and not env.turtles[p[0]][p[1]]]
        if not beside:
            continue  # nothing can ever be swapped into the gap from outside the line
        refills = [p for p in beside if not env.specials[p[0]][p[1]] and (env.board[p[0]][p[1]] or 0) < 0]
        donors = sorted(list(p) for p in _donors(env, gap))
        status, needs = (('ready', donors) if donors else ('refill', refills) if refills else ('needsTile', beside))
        cells = [(r + i * dr, c + i * dc) for i in (0, 1, 3, 4)]
        out[r, c, dr, dc, int(colour)] = {
            'tiles': frozenset(getattr(env.board[a][b], 'origin', (a, b)) for a, b in cells),
            'view': {'shape': 'XX.XX', 'colour': int(colour), 'gap': [y, x], 'cells': [list(p) for p in cells],
                     'status': status, 'needsAt': needs, 'movesNeeded': MOVES_NEEDED[status]}}
    return out


def _compare_shapes(before, after):
    """``(opened, broken)``. A shape that fell as a whole is the same shape."""
    opened, broken, seen = {}, {}, set()
    for key, shape in after.items():
        old = key if key in before else next((k for k, b in before.items() if b['tiles'] == shape['tiles']), None)
        if old is None:
            opened[key] = shape['view']
            continue
        seen.add(old)
        was, now = before[old]['view']['status'], shape['view']['status']
        if now == 'ready' != was:
            opened[key] = {**shape['view'], 'was': was}
        elif was == 'ready' != now:
            broken[old] = {**before[old]['view'], 'now': now}
    broken.update({key: shape['view'] for key, shape in before.items() if key not in seen})
    return opened, broken


def _shape_changes(environment, action, runs, creates):
    before = _shapes(environment)
    pairs = [_compare_shapes(before, _shapes(run['env'])) for run in runs]
    out = {}
    for name, results in zip(('opens', 'breaks'), zip(*pairs)):
        common = [view for key, view in results[0].items() if all(other.get(key) == view for other in results)]
        out[name] = sorted(common, key=lambda view: (STATUS_ORDER.index(view['status']), view['gap']))
    if action['type'] == 'swap' and any(s['type'] == 'color' and s['source'] == 'move' for s in creates):
        ends = (action['from'], action['to'])  # the shape was completed, not broken
        out['breaks'] = [view for view in out['breaks'] if view['gap'] not in ends]
    return {name: views[:MAX_SHAPES] for name, views in out.items()}


# --- goals ---------------------------------------------------------------------------

def _random_targets(runs, options, size, remaining):
    """The complete credit distribution of the first wave over equally likely targets."""
    outcomes = []
    for run, option in zip(runs, options):
        credit = {kind: min(run['credit'][kind], left) for kind, left in remaining.items()}
        outcomes.append({'target': list(divmod(option, size)), 'units': sum(credit.values()),
                         'goalDelta': {kind: value for kind, value in credit.items() if value},
                         **({'furtherDraw': True} if len(run['draws']) > 1 else {})})
    units = [item['units'] for item in outcomes]
    totals, hits = Counter(), Counter()
    for item in outcomes:
        totals.update(item['goalDelta'])
        hits.update(item['goalDelta'].keys())
    further = sum('furtherDraw' in item for item in outcomes)
    return {'status': 'enumerated', 'targets': len(runs),
            # A chained second propeller adds an unmeasured hit: its outcomes are minimums.
            'expectedIs': 'minimum' if further else 'average', 'outcomesWithFurtherDraw': further,
            'expected': {kind: round(totals[kind] / len(runs), 2) for kind in remaining if totals[kind]},
            'creditIn': {kind: hits[kind] for kind in remaining if hits[kind]},
            'units': [min(units), max(units)], 'winsIn': sum(run['won'] for run in runs),
            'outcomes': sorted(outcomes, key=lambda item: (-item['units'], item['target']))[:MAX_OUTCOMES],
            'omittedOutcomes': max(0, len(outcomes) - MAX_OUTCOMES)}


def _blast_only(env):
    """``{goal type: cells one blast can hit}`` for goals that matches cannot damage."""
    out = {}
    for r, c in _cells(env):
        if env.covered(r, c):
            continue
        if env.obstacles[r][c] and not env.match_damageable(r, c):
            kind = env.obstacle_kind(r, c)
        elif env.chains[r][c] and not env.obstacles[r][c]:
            kind = 'chain'
        else:
            continue
        if env.goal_targets.get(kind, 0) > env.goal_cleared.get(kind, 0):
            cells = out.setdefault(kind, set())
            # A covering overlay (grass/ivy) takes the first blast instead; a floor lies beneath the item.
            if kind == 'chain' or not env.grass[r][c] or env.floor_goal:
                cells.add(r * env.size + c)
    return out


def _ready_hit(env, cells):
    """A tap, or one swap onto an ordinary cell, whose fixed blast hits one of ``cells``."""
    for r, c in _cells(env):
        kind = env.specials[r][c]
        if not kind or kind == 'color' or env.locked(r, c):
            continue
        for i in [r * env.size + c] + sorted(env.neighbors(r * env.size + c)):
            y, x = divmod(i, env.size)
            if (y, x) != (r, c) and (env.locked(y, x) or env.specials[y][x]):
                continue
            blast = env.neighbors(i) | {i} if kind == 'propeller' else env.effect(kind, i)
            if blast & cells:
                return ({'type': 'activate', 'at': [r, c]} if (y, x) == (r, c) else
                        env.normalize_action({'type': 'swap', 'from': [r, c], 'to': [y, x]}))
    return None


def _creation_hit(env, cells):
    """One visible swap that creates a rocket or bomb whose blast reaches ``cells`` from there.

    ``creation_opportunities`` decides. It only gets the swaps that can matter: the special
    appears at a swapped cell, which must reach a target and have four tiles of the moved
    colour within distance two. Testing every swap would cost far more.
    """
    points = [divmod(i, env.size) for i in cells]

    def useful(colour, r, c):
        return (colour >= 0 and any(r == y or c == x or max(abs(r - y), abs(c - x)) <= 2 for y, x in points)
                and sum(env.match_color(y, x) == colour for y in range(max(0, r - 2), min(env.height, r + 3))
                        for x in range(max(0, c - 2), min(env.size, c + 3))) >= 4)

    swaps = []
    for r, c in _cells(env):
        for y, x in ((r, c + 1), (r + 1, c)):
            if not env.valid([y, x]) or env.locked(r, c) or env.locked(y, x):
                continue
            here, there = env.match_color(r, c), env.match_color(y, x)
            if here is None or there is None or here == there:
                continue
            if useful(here, y, x) or useful(there, r, c):
                swaps.append({'type': 'swap', 'from': [r, c], 'to': [y, x]})
    env.legal_actions = lambda: swaps
    try:
        found = creation_opportunities(env)
    finally:
        del env.legal_actions
    targets = [list(p) for p in points]
    return next((item['followupAction'] for item in found if any(p in targets for p in item['goalTargets'])), None)


def _means(env, cells, moves_after):
    """``(best visible means, example action)`` to hit a blast-only goal after the move."""
    if cells and moves_after >= 1:
        action = _ready_hit(env, cells)
        if action:
            return 'ready', action
    if cells and moves_after >= 2:
        action = _creation_hit(env, cells)
        if action:
            return 'creation', action
    if moves_after >= 1 and any('propeller' in row for row in env.specials):
        return 'chance', None
    return 'none', None


def _blast_only_goals(environment, runs):
    """For each blast-only goal the move may leave open: how often, and what could still hit it."""
    kinds, out = sorted(_blast_only(environment)), []
    for run in runs:
        run['blastOnly'] = _blast_only(run['env'])
    for kind in kinds:
        still_open = [run for run in runs if run['env'].goal_cleared[kind] < run['env'].goal_targets[kind]]
        if not still_open:
            continue
        found = [_means(run['env'], run['blastOnly'].get(kind, set()), environment.moves - 1) for run in still_open]
        out.append({'type': kind, 'openIn': len(still_open), 'of': len(runs),
                    'means': dict(Counter(name for name, _ in found)),
                    'example': next((action for _, action in found if action), None)})
    return out


# --- entry point ---------------------------------------------------------------------

def _unsupported(action, code):
    return {'contract': CONTRACT, 'action': action, 'supported': False, 'missingInput': code,
            'reason': UNSUPPORTED[code]}


def measure(environment, action, *, full=True):
    """Tactical evidence for one LEGAL action (the caller checks legality); see the module docstring.

    ``full=False`` is the cheap form used to pick candidates: one engine step, no target
    enumeration and no ``blastOnlyGoals``.
    """
    action = environment.normalize_action(action)
    if environment.curtain and not environment.curtain['open']:
        return _unsupported(action, 'hidden-curtain-cells')
    try:
        fixed = _run(environment, action)
        draws, runs, random_targets = fixed['draws'], [fixed], None
        if draws:
            runs = []
            if len(draws) == 1 and len(draws[0]) <= MAX_TARGETS and full:
                runs = [_run(environment, action, pick) for pick in range(len(draws[0]))]
    except UnknownDraw:
        return _unsupported(action, 'random-conversion')
    if runs and draws:
        remaining = {kind: target - environment.goal_cleared[kind] for kind, target in environment.goal_targets.items()
                     if target > environment.goal_cleared[kind]}
        random_targets = _random_targets(runs, draws[0], environment.size, remaining)
    elif draws:
        random_targets = {'status': 'not-enumerated', 'draws': len(draws), 'targets': len(draws[0])}
    out = {'contract': CONTRACT, 'action': action, 'supported': True, 'movesAfter': environment.moves - 1,
           'settledBoard': 'unknown' if not runs else 'per-target' if draws else 'known',
           'randomTargets': random_targets, 'uncertainty': CAVEAT}
    if not runs:  # only what the fixed part consumes is certain
        used = _special_changes(environment, [fixed])['uses']
        return {**out, 'specials': {'creates': [], 'keeps': [], 'uses': used, 'atRisk': []},
                'shapes': {'opens': [], 'breaks': []}, 'blastOnlyGoals': None}
    specials = _special_changes(environment, runs)
    return {**out, 'specials': specials, 'shapes': _shape_changes(environment, action, runs, specials['creates']),
            'blastOnlyGoals': _blast_only_goals(environment, runs) if full else None}
