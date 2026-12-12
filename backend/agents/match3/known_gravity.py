"""Opt-in setup context for turtle / grouped-column boards.

``pattern_sensors.context`` reports these boards as unsupported, and frozen
policies score from that answer, so it is left unchanged. This additive sensor
fills the same keys from the engine replay in ``visible_fall`` instead of
re-implementing the turtle, column, shielding and per-event damage rules. A move
with a random or colour-ball effect stays unsupported, with its ``missingInput``.

Like the existing context it is structural evidence only: real refills may add
matches or cascades the projection does not show.
"""
from copy import deepcopy

from .pattern_sensors import context as structural_context, creation_opportunities
from .visible_fall import replay

PROJECTION = 'engine-replay-known-gravity'  # recorded in Tool Author fixtures; keep the value


def project(environment, action):
    """Engine-replayed known-tile projection of one legal action (same keys as the setup context)."""
    source = deepcopy(environment)
    if source.normalize_action(action) not in source.legal_actions():
        raise ValueError('Expected a legal action.')
    settled = replay(source, action)
    if not settled['supported']:
        return {**settled, 'opportunities': [], 'projection': PROJECTION}
    env, fallen = settled['env'], settled['fallen']
    cells = [(r, c) for r in range(env.height) for c in range(env.size)]
    before, after = creation_opportunities(source), creation_opportunities(env)
    for item in after:
        a, b = item['followupAction']['from'], item['followupAction']['to']
        item['tileSources'] = []
        for cell in item['matchCells']:
            at = b if cell == a else a if cell == b else cell
            item['tileSources'].append({'at': cell, 'source': fallen[at[0]][at[1]]})
    return {'supported': True, 'beforeOpportunities': before, 'opportunities': after,
            'removedCells': [list(cell) for cell in sorted(settled['removed'])],
            'tileMovements': [{'from': fallen[r][c], 'to': [r, c]} for r, c in cells
                              if fallen[r][c] is not None and fallen[r][c] != [r, c]],
            'knownBoard': deepcopy(env.board), 'specials': deepcopy(env.specials),
            'knownCascadeWaves': settled['waves'], 'projection': PROJECTION,
            'uncertainty': 'Structural plan only; unknown refill matches or cascades may disrupt it.'}


def context(environment, action):
    """The normal setup context, or the engine replay where turtles/grouped columns block it."""
    base = structural_context(environment, action)
    if base.get('supported') or not (environment.has_collection_items or environment.has_grouped_columns):
        return base
    return project(environment, action)
