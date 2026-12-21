"""Hard mechanical prerequisites of strategies, checked against engine facts.

A strategy's ``applicability`` (goal types, detector signals) is a SOFT relevance
hint: any one listed signal on any candidate is enough, so a strategy about two
disco balls can be offered on a board that has none. A *prerequisite* is a HARD,
necessary mechanical condition: without it the strategy's trigger cannot hold on
this board, so offering it only adds noise to the prompt. Unmet prerequisites
keep the strategy out of the offered set; they never remove a legal action, never
change a score and never touch game rules.

Form (strategy field ``prerequisites``, optional)::

    [{"fact": "discoBalls", "min": 2},
     {"fact": "movesLeft", "min": 2},
     {"anyOf": [{"fact": "specials", "min": 1}, {"fact": "specialCreatingActions", "min": 1}]}]

Every item must hold (all-of); an ``anyOf`` item holds when one of its plain
conditions holds. A condition names one fact of ``FACTS`` and an integer ``min``
and/or ``max`` (inclusive). An explicit empty list means "none" and disables the
legacy table below for that strategy.

Only NECESSARY conditions belong here. Opportunities that are uncertain (refills,
random propeller targets, a plan that may not work) stay soft so they remain
discoverable; a fact the engine cannot measure is never a prerequisite.

Facts are measured by the engine for the current board (``engine_facts``):
board facts from the observation and action facts from the per-action evidence
rows that ``tools.collect`` already computes. When a fact is unavailable (old
evidence, a replay without rows) the condition is ``unknown`` and does NOT
exclude the strategy (fail open, so nothing is over-pruned).

Legacy memories: strategies stored before this field existed have none. Their
audited prerequisites live in ``LEGACY`` keyed by strategy id and apply only to
entries without a ``prerequisites`` field, so historical files are never rewritten.
"""
import hashlib
import json

VERSION = 1  # bump when a fact's measurement changes

# name -> (scope, description). ``board`` facts come from the observation (replayable
# from logged ``before`` states); ``action`` facts need the evidence rows.
FACTS = {
    'movesLeft': ('board', 'moves remaining before this move'),
    'specials': ('board', 'visible power-ups on the board (any kind)'),
    'discoBalls': ('board', 'visible disco (colour) balls on the board'),
    'lineRockets': ('board', 'visible line rockets on the board'),
    'propellers': ('board', 'visible propellers on the board'),
    'bombs': ('board', 'visible TNT bombs on the board'),
    'adjacentSpecialPairs': ('board', 'orthogonally adjacent pairs of visible power-ups (combinable now)'),
    'specialCreatingActions': ('action', 'legal actions whose match creates a power-up'),
    'colorBallCreatingActions': ('action', 'legal actions whose match creates a disco ball'),
    'rocketCreatingActions': ('action', 'legal actions whose match creates a line rocket'),
    'obstacleContactActions': ('action', 'legal actions with a first-wave obstacle contact or created-rocket reach'),
    'plainContactActions': ('action', 'legal plain matches (no power-up used) with a first-wave obstacle contact'),
}
BOUNDS = ('min', 'max')
MAX_CONDITIONS = 8
MAX_ANY_OF = 4

SPECIAL_KINDS = {'color': 'discoBalls', 'rocket-h': 'lineRockets', 'rocket-v': 'lineRockets',
                 'propeller': 'propellers', 'bomb': 'bombs'}

# Audited 2026-12-19 against the 12 active strategies of the Owl Stairs learning memory
# (output/llm-v2-learning/20261218T154444749838Z-owl-observation-stairs-008/memory/v001).
# Each entry is the necessary part of the strategy's own trigger; see docs/LLM_AGENT_V2.md.
_TWO_MOVES = {'fact': 'movesLeft', 'min': 2}  # a prepare-then-use plan needs this move and a later one
LEGACY = {
    'prepare_rocket_vs_immediate': [{'fact': 'rocketCreatingActions', 'min': 1}, _TWO_MOVES],
    'finish_distinct_obstacles': [],
    'combine_two_specials': [{'fact': 'specials', 'min': 1}],
    'create_disco_ball_before_weak_clear': [{'fact': 'colorBallCreatingActions', 'min': 1}, _TWO_MOVES],
    'low_signal_tiebreak': [{'fact': 'obstacleContactActions', 'max': 0}],
    'order_equal_goal_credit_matches': [{'fact': 'plainContactActions', 'min': 2}],
    'order_compatible_special_creations': [{'fact': 'specialCreatingActions', 'min': 2}, _TWO_MOVES],
    'break_credit_tie_with_ready_disco_setup': [_TWO_MOVES],
    'stage_special_for_gravity_combo': [{'fact': 'specials', 'min': 1},
                                        {'fact': 'specialCreatingActions', 'min': 1}, _TWO_MOVES],
    'clear_blocker_in_existing_disco_line': [_TWO_MOVES],
    'sequence_ready_combos_by_interference': [{'fact': 'adjacentSpecialPairs', 'min': 2}, _TWO_MOVES],
    'sequence_multiple_discos_to_preserve': [{'fact': 'discoBalls', 'min': 2}, _TWO_MOVES],
}


def _clean_condition(value, *, known_only):
    if not isinstance(value, dict) or not isinstance(value.get('fact'), str) or not value['fact'].isidentifier():
        return None
    if known_only and value['fact'] not in FACTS:
        return None
    bounds = {k: value[k] for k in BOUNDS if k in value}
    if not bounds or any(type(v) is not int or v < 0 for v in bounds.values()):
        return None
    if set(value) - {'fact', *BOUNDS}:
        return None
    if 'min' in bounds and 'max' in bounds and bounds['min'] > bounds['max']:
        return None
    return {'fact': value['fact'], **{k: bounds[k] for k in BOUNDS if k in bounds}}


def _clean_item(value, *, known_only):
    if isinstance(value, dict) and 'anyOf' in value:
        options = value['anyOf']
        if set(value) != {'anyOf'} or not isinstance(options, list) or not 2 <= len(options) <= MAX_ANY_OF:
            return None
        cleaned = [_clean_condition(o, known_only=known_only) for o in options]
        return None if None in cleaned else {'anyOf': cleaned}
    return _clean_condition(value, known_only=known_only)


def clean(value, *, known_only=False):
    """The canonical prerequisite list, or None when its form is invalid.

    Storage validation uses ``known_only=False``: a fact this version does not
    know still loads (and is ``unknown``, so it never excludes). Training uses
    ``known_only=True`` so new strategies only state facts the engine measures.
    """
    if not isinstance(value, list) or len(value) > MAX_CONDITIONS:
        return None
    cleaned = [_clean_item(v, known_only=known_only) for v in value]
    return None if None in cleaned else cleaned


def from_generator(value):
    """``(prerequisites, problem)`` from a Strategy Generator reply; never raises.

    Conditions on unknown facts or with a bad form are dropped (and named in
    ``problem``): a hard gate must rest on an engine fact, never on a guess.
    """
    if value is None:
        return None, None
    if not isinstance(value, list):
        return None, 'prerequisites must be a list.'
    kept, dropped = [], []
    for item in value[:MAX_CONDITIONS]:
        cleaned = _clean_item(item, known_only=True)
        (kept if cleaned is not None else dropped).append(cleaned if cleaned is not None else item)
    problem = (f'Dropped prerequisites without a known engine fact or valid bound: '
               f'{json.dumps(dropped, default=str)[:200]}.') if dropped else None
    return kept, problem


def effective(entry):
    """``(conditions, source)`` for a strategy: ``stored``, ``legacy`` or ``none``."""
    if 'prerequisites' in entry:
        return list(entry['prerequisites']), 'stored'
    if entry.get('id') in LEGACY:
        return list(LEGACY[entry['id']]), 'legacy'
    return [], 'none'


def refined(entry, proposed):
    """Prerequisites of a refinement of ``entry`` that proposes ``proposed`` (a cleaned list or None).

    A refinement adds a trigger or condition to a strategy that already holds on its
    earlier boards, so only a condition that BOTH the earlier rule and the new case need
    stays necessary: the earlier (stored or legacy) conditions are intersected with the
    proposed ones. Equal items are kept; plain conditions on the same fact keep the looser
    bound. ``None`` keeps the earlier prerequisites; an earlier ``none`` stays ``[]``.
    """
    if proposed is None:
        return None
    earlier, source = effective(entry)
    if source == 'none':
        return []
    plain = {c['fact']: c for c in earlier if 'fact' in c}
    out = []
    for item in proposed:
        if item in earlier:
            out.append(item)
        elif 'fact' in item and item['fact'] in plain:
            old = plain[item['fact']]
            merged = {'fact': item['fact']}
            if 'min' in item and 'min' in old:
                merged['min'] = min(item['min'], old['min'])
            if 'max' in item and 'max' in old:
                merged['max'] = max(item['max'], old['max'])
            if len(merged) > 1:
                out.append(merged)
    return out


def board_facts(observation):
    """Board facts from an engine observation (also a logged ``before`` state)."""
    specials = observation.get('specials') or []
    covered = observation.get('covered') or []

    def visible(r, c):
        return bool(specials[r][c]) and not (covered and covered[r][c])
    cells = [(r, c) for r, row in enumerate(specials) for c in range(len(row)) if visible(r, c)]
    facts = {name: 0 for name in set(SPECIAL_KINDS.values())}
    for r, c in cells:
        name = SPECIAL_KINDS.get(specials[r][c])
        if name:
            facts[name] += 1
    present = set(cells)
    facts['specials'] = len(cells)
    facts['adjacentSpecialPairs'] = sum((r + 1, c) in present for r, c in cells) + \
        sum((r, c + 1) in present for r, c in cells)
    if isinstance(observation.get('moves'), int):
        facts['movesLeft'] = observation['moves']
    return facts


def action_facts(rows):
    """Action facts from the per-action evidence rows (``tools.collect``)."""
    facts = {'specialCreatingActions': 0, 'colorBallCreatingActions': 0, 'rocketCreatingActions': 0,
             'obstacleContactActions': 0, 'plainContactActions': 0}
    for row in rows:
        f = row.get('features') or {}
        created = [c.get('type') for c in f.get('createdSpecials') or []]
        contact = (f.get('obstacleContacts') or 0) > 0
        facts['specialCreatingActions'] += bool(created)
        facts['colorBallCreatingActions'] += 'color' in created
        facts['rocketCreatingActions'] += any(str(t).startswith('rocket') for t in created)
        facts['obstacleContactActions'] += contact or (f.get('createdRocketReach') or 0) > 0
        facts['plainContactActions'] += contact and not f.get('usesSpecial') and not f.get('combinesSpecials')
    return facts


def engine_facts(observation, rows=None):
    """All measurable facts; action facts only when the rows are given."""
    facts = board_facts(observation)
    if rows is not None:
        facts.update(action_facts(rows))
    return facts


def _holds(condition, facts):
    value = facts.get(condition['fact'])
    if not isinstance(value, int):
        return None
    return ('min' not in condition or value >= condition['min']) and \
        ('max' not in condition or value <= condition['max'])


def _item_holds(item, facts):
    if 'anyOf' in item:
        results = [_holds(c, facts) for c in item['anyOf']]
        return True if True in results else None if None in results else False
    return _holds(item, facts)


def check(entry, facts):
    """``{'status': met|unmet|unknown|none, 'source', 'unmet': [...], 'unknown': [...]}``.

    ``unmet`` excludes the strategy; ``unknown`` (a fact not measured here) does not.
    """
    conditions, source = effective(entry)
    if not conditions:
        return {'status': 'none', 'source': source, 'unmet': [], 'unknown': []}
    facts = facts or {}
    unmet, unknown = [], []
    for item in conditions:
        result = _item_holds(item, facts)
        if result is False:
            unmet.append(item)
        elif result is None:
            unknown.append(item)
    status = 'unmet' if unmet else 'unknown' if unknown else 'met'
    return {'status': status, 'source': source, 'unmet': unmet, 'unknown': unknown}


def fingerprint():
    """Identity of the fact definitions and the legacy table (part of the tool fingerprint)."""
    body = json.dumps({'facts': FACTS, 'legacy': LEGACY, 'version': VERSION}, sort_keys=True)
    return 'prereq-' + hashlib.sha256(body.encode()).hexdigest()[:12]


def fact_guide():
    """Compact fact list for training prompts: ``name (scope): description``."""
    return '; '.join(f'{name}: {description}' for name, (_, description) in FACTS.items())
