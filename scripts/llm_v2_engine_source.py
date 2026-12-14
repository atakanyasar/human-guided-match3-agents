#!/usr/bin/env python3
"""Read-only engine and helper source for the Tool Author: a fixed list of bounded excerpts.

The author model runs without any tools; what it can read is exactly what ``packet`` puts
into its prompt. The list below is reviewed code and is the only place to add an excerpt.
``read`` takes ids from that list and nothing else: there is no path, pattern or line-range
argument, and nothing in a model reply is ever passed to it. Files are only opened for
reading, and no excerpt is imported or executed.
"""
import ast
from pathlib import Path
from typing import NamedTuple

BACKEND = Path(__file__).resolve().parents[1] / 'backend'
MAX_EXCERPT_CHARS = 12000
MAX_TOTAL_CHARS = 32000
NOTE = ('Read-only excerpts of the real engine and helper code, to learn the exact rules and field meanings. Your '
        'detect(context) cannot import, call or change any of it; it only gets the context.')


class Excerpt(NamedTuple):
    file: str    # fixed path below backend/
    symbol: str  # top-level function, or Class.method
    why: str


EXCERPTS = {
    'runs': Excerpt('match3.py', 'Match3.runs', 'what counts as a match'),
    'creations': Excerpt('match3.py', 'Match3.creations', 'which special a match creates, and where'),
    'effect': Excerpt('match3.py', 'Match3.effect', 'cells hit by one special'),
    'combination': Excerpt('match3.py', 'Match3.combination', 'cells hit by two swapped specials'),
    'target': Excerpt('match3.py', 'Match3.target', 'random propeller target'),
    'locked': Excerpt('match3.py', 'Match3.locked', 'cells that cannot be swapped'),
    'match_damageable': Excerpt('match3.py', 'Match3.match_damageable', 'obstacles that a match can damage'),
    'damage_obstacle': Excerpt('match3.py', 'Match3.damage_obstacle', 'layers and goal credit'),
    'step': Excerpt('match3.py', 'Match3.step', 'one move: waves, chains, covers, shields'),
    'settle': Excerpt('mechanics/gravity.py', 'settle', 'the fall and the refills'),
    'columns.damage_wave': Excerpt('mechanics/columns.py', 'damage_wave', 'one hit per grouped obstacle'),
    'orbs.accepts': Excerpt('mechanics/orbs.py', 'accepts', 'when a magic orb takes a hit'),
    'rocket_activation_options': Excerpt('agents/match3/pattern_sensors.py', 'rocket_activation_options',
                                         'activationOptions of an opportunity'),
    'post_fall.measure': Excerpt('agents/match3/post_fall.py', 'measure', 'how postFall is built'),
    'post_fall.activations': Excerpt('agents/match3/post_fall.py', '_activations', 'how a created special is fired'),
}


def _node(tree, symbol):
    body, found = tree.body, None
    for name in symbol.split('.'):
        found = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name), None)
        if found is None:
            raise ValueError(f'Engine source excerpt {symbol!r} no longer exists; update EXCERPTS.')
        body = found.body
    return found


def read(identity):
    """One excerpt by its id in ``EXCERPTS``. Any other value, such as a path, is refused."""
    if not isinstance(identity, str) or identity not in EXCERPTS:
        raise ValueError(f'Unknown engine source excerpt {identity!r}.')
    item = EXCERPTS[identity]
    text = (BACKEND / item.file).read_text(encoding='utf8')
    code = ast.get_source_segment(text, _node(ast.parse(text), item.symbol), padded=True)
    if len(code) > MAX_EXCERPT_CHARS:
        code = code[:MAX_EXCERPT_CHARS] + '\n# ... truncated'
    return {'id': identity, 'file': item.file, 'symbol': item.symbol, 'about': item.why, 'code': code}


def packet():
    """The ``ENGINE_SOURCE`` part of an author prompt: every listed excerpt, within the total limit."""
    excerpts, omitted, used = [], [], 0
    for identity in EXCERPTS:
        found = read(identity)
        if used + len(found['code']) > MAX_TOTAL_CHARS:
            omitted.append(identity)
            continue
        used += len(found['code'])
        excerpts.append(found)
    return {'note': NOTE, 'excerpts': excerpts, **({'omitted': omitted} if omitted else {})}
