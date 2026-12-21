"""Exact goal credit of one move, measured by the real engine on a private copy.

Contacts, finishes and obstacle counts are not goal credit: a column scores only
when its last cell is gone, a birdhouse scores without being removed, and a
removed blocker may not be a goal at all. This sensor therefore reads the
engine's own ``goal_cleared`` counters instead of estimating them. One call is
one ``step`` without sampled refills; nothing is rolled out.

Scopes, kept apart because they are not equally certain:

``firstWave``        credit from the move's own match/blast, before gravity.
                     ``exact``, or ``at-least`` when a propeller draws its target
                     among several (only its fixed cells are counted), or
                     ``unknown`` when random conversions decide the blast.
``knownCascade``     cumulative credit after the first fall (including items that
                     reach the bottom) and the matches that visible tiles then
                     form. Always ``at-least``: refills can add matches to that
                     second wave but cannot take its matches away.
``furtherProjection`` later waves of the same projection. ``uncertain``: a refill
                     can disrupt them, so they are never proof of a claim.
"""
from copy import deepcopy

from .visible_fall import UnknownDraw, unknown_future_copy

CONTRACT = 'goal-effect-v1'
REFILL = {'code': 'unknown-refill', 'detail': 'Refill colours are unknown: total credit after refills can only be '
                                              'stated as a minimum.'}
NOTES = {
    'random-target': 'A propeller draws its target at random among several cells; only its fixed cells are counted.',
    'random-conversion': 'The light ball converts tiles to rockets with random directions, so the blast is unknown.',
    'hidden-curtain-cells': 'Cells behind the closed curtain are hidden, so nothing after the first wave is projected.',
}


class _Stop(Exception):
    """Everything knowable was measured."""


def _layers(env):
    """``{(type, row, column): layers}`` of every visible obstacle, overlay and chain."""
    # 'ivy', 'grass' or a named floor such as 'ice'. Older duck-typed boards may lack ``overlay_goal``
    # and ``floor_goal``; resolve them as the engine would (same rule as ``board_contract.overlay_goal``).
    overlay = getattr(env, 'overlay_goal', None) or (
        'ivy' if getattr(env, 'uses_ivy', False) else getattr(env, 'floor_goal', None) or 'grass')
    out = {}
    for r in range(env.height):
        for c in range(env.size):
            if env.covered(r, c):
                continue
            if env.obstacles[r][c]:
                out[env.obstacle_kind(r, c), r, c] = env.obstacles[r][c]
            if env.grass[r][c]:
                out[overlay, r, c] = env.grass[r][c]
            if env.chains[r][c]:
                out['chain', r, c] = env.chains[r][c]
    return out


def _effects(before, after, credit, active):
    """Typed changes of the first wave, with the engine's credit next to (never derived from) the cells."""
    out = {}
    for (kind, r, c), layers in sorted(before.items()):
        left = after.get((kind, r, c), 0)
        if left < layers and kind != 'magic-orb-empty':
            entry = out.setdefault(kind, {'type': kind, 'damagedCells': [], 'removedCells': []})
            entry['damagedCells' if left else 'removedCells'].append([r, c])
    for kind, value in credit.items():  # e.g. a birdhouse scores "owl" without losing a layer
        if value:
            out.setdefault(kind, {'type': kind, 'damagedCells': [], 'removedCells': []})
    return [{**entry, 'goalCredit': credit.get(kind, 0), 'activeGoal': kind in active} for kind, entry in out.items()]


def measure(environment, action):
    """Goal effect of one LEGAL action (the caller checks legality); see the module docstring."""
    env = unknown_future_copy(environment)
    start = dict(env.goal_cleared)
    active = [kind for kind, target in env.goal_targets.items() if target > start[kind]]
    before, hidden = _layers(env), bool(env.curtain and not env.curtain['open'])
    waves, notes, effects = [], [], []
    draw_target, gravity = env.target, env.gravity

    def credit():
        return {kind: env.goal_cleared[kind] - start[kind] for kind in env.goal_cleared}

    def note(code):
        if all(n['code'] != code for n in notes):
            notes.append({'code': code, 'detail': NOTES[code]})

    def known_target(excluded):
        try:
            return draw_target(excluded)
        except UnknownDraw:
            note('random-target')
            return None

    def observed_gravity():
        waves.append(credit())
        if len(waves) == 1:
            effects.extend(_effects(before, _layers(env), waves[0], active))
            if hidden:
                note('hidden-curtain-cells')
            if notes:
                raise _Stop
        gravity()

    vars(env).update(target=known_target, gravity=observed_gravity)
    env.moves = 1  # the copy ends after this move, so the engine skips its reshuffle check
    final = None
    try:
        result = env.step(action)
        if not result['ok']:
            raise ValueError(result['message'])
        final = credit()
    except UnknownDraw:
        note('random-conversion')
    except _Stop:
        pass

    def only_active(delta):
        return {kind: delta[kind] for kind in active}

    out = {'contract': CONTRACT, 'action': deepcopy(action),
           'activeGoals': [{'type': kind, 'remaining': env.goal_targets[kind] - start[kind]} for kind in active],
           'firstWave': {'certainty': 'unknown', 'goalDelta': None, 'effects': []},
           'knownCascade': {'certainty': 'unknown', 'goalDelta': None}, 'furtherProjection': None}
    if waves:
        random_target = any(n['code'] == 'random-target' for n in notes)
        out['firstWave'] = {'certainty': 'at-least' if random_target else 'exact',
                            'goalDelta': only_active(waves[0]), 'effects': effects}
        # Without a full projection the first wave itself is still a guaranteed minimum.
        guaranteed = waves[1] if len(waves) > 1 else final or waves[0]
        out['knownCascade'] = {'certainty': 'at-least', 'goalDelta': only_active(guaranteed)}
        if final and final != guaranteed:
            out['furtherProjection'] = {'certainty': 'uncertain', 'goalDelta': only_active(final), 'waves': len(waves)}
    out['uncertainty'] = notes + [dict(REFILL)]
    return out
