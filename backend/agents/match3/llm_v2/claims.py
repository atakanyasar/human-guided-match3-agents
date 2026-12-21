"""Verification of goal claims against the engine-measured effect of the chosen move.

A decision states its goal progress as ``goalClaims`` entries::

    {"goal": "ivy", "scope": "firstWave", "relation": "exactly", "count": 2}

``scope``     ``firstWave`` | ``knownCascade`` (cumulative) | ``later`` (a later turn)
``relation``  ``exactly`` | ``atLeast`` (stated as known) | ``possible`` (stated as uncertain)

Known claims must be provable from ``Match3Features.goal_effect`` for the
SELECTED action; a ``possible`` claim is recorded as unverified, never as true.
A lexical check also finds confident plain-text statements ("clears 2 ivy"). Each
needs a VERIFIED entry for that goal: an entry that is only ``later``/``possible``
does not make a present-tense statement true (``scope-mismatch``). The check only
recognises the active goal types and direct progress verbs, so it supplements the
structured claims and does not replace them.

``goal_summary`` is the authoritative numeric statement of the move: it is built
from the engine measurement alone, never from the model's text, and is stored
next to the rationale (which explains the preference).

Combinations (v2.20). Only a swap of two specials combines them (``special_use``).
A confident present-tense statement that a move combines specials ("combines the
rocket and propeller", "fires the bomb+propeller combo") about a move whose engine
``kind`` is not ``combination`` is a ``special-use-misstated`` issue. This is checked
in the rationale and expectation (the chosen action) and in each ``strategyChecks``
evidence (the action it names). A tap or a swap with a tile fires one special alone;
specials its blast reaches are chained, not combined. Hedged, negated or future
statements, and statements that name another action, are not checked.

Claims explain a move; they do not make it legal or illegal. ``trusted_choice``
therefore keeps the selected action of a choice whose claims stay wrong, and
replaces only its explanation by engine evidence (``explanationSource``). What the
model wrote moves to ``discardedExplanation``: for review, never to be trusted.
Pure functions: no engine, model or memory access.
"""
import re

from .. import special_use

SCOPES = ('firstWave', 'knownCascade', 'later')
RELATIONS = ('exactly', 'atLeast', 'possible')
MAX_CLAIMS = 8
VALID = ('verified', 'declared-uncertain')
MODEL, ENGINE = 'model', 'engine-evidence'  # explanationSource

# Shared, neutral prompt text (gameplay prompt and both blind arms).
GOAL_TASK = (
    'GOAL EVIDENCE is measured by the game engine per active goal: `goalNow` is the exact credit of the first wave '
    '({} = none, "unknown" = random), `goalNowAtLeast` a guaranteed minimum, `goalCascadeAtLeast` the guaranteed '
    'total after visible tiles fall. Contacts and finishes are NOT goal credit.\n'
    'GOAL CLAIMS: list the goal progress you rely on in "goalClaims", one entry per goal and scope: '
    '{"goal": "<active goal type>", "scope": "firstWave|knownCascade|later", "relation": "exactly|atLeast|possible", '
    '"count": <integer>}. A minimum proves only "atLeast", never "exactly", not even for 0. Anything that needs a refill, a random target or a later turn is "possible". Let the '
    'rationale say why you prefer the move; state a goal number as fact there only if a firstWave or knownCascade '
    'claim proves it. The engine checks claims and text, and an unproven statement is rejected.'
)

# Shared, neutral prompt text: an optional request, recorded for offline training only.
MEASUREMENT_TASK = (
    'If a fact that nothing here measures would have decided the choice or broken a tie, ask for it: add "missingMeasurement": '
    '{"need": "<what to measure>", "why": "<how it would change the choice>", "actionId": <the action it is about>, '
    '"strategy": "<id, if one needs it>"}. It is saved for later; you still decide now.'
)

_ALIASES = {
    'ivy': r'(?:ivy|ivies)', 'vase': r'vases?', 'magic-orb': r'(?:magic[ -])?orbs?', 'lantern': r'lanterns?',
    'crate': r'(?:crates?|box(?:es)?)', 'owl': r'(?:owls?|birdhouses?)', 'turtle': r'turtles?', 'stone': r'stones?',
    'grass': r'grass', 'chain': r'chains?(?!\s+reaction)',
    'column': r'columns(?!\s*\d)',  # the singular is also a board coordinate
}
_NUMBERS = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten'.split())}
_NUMBER = r'(?:\d+|' + '|'.join(_NUMBERS) + ')'
_VERB = (r'(?:clear|remov|finish|break|destroy|collect|complet|releas|eliminat|earn|scor|gain)(?:e|s|es|ed|ing)?'
         r'|frees|freed|freeing')
_PASSIVE = r'(?:cleared|removed|finished|broken|destroyed|collected|completed|released|eliminated|freed)'
# Words between the verb and the goal that make the goal a location, not the object.
_GAP = r'(?:(?!(?:beside|near|next|adjacent|around|above|below|under|by|to|toward|towards|for|from|with|on|at|in|across|through|against)\b)\S+\s+)'
_HEDGE = re.compile(r"\b(?:not|no|never|without|cannot|later|next|future|could|may|might|would|should|can|if|when|once|"
                    r"after|then|until|possibl[ey]|potential(?:ly)?|prepar\w*|set(?:s|ting)?\s+up|hop(?:e|ing)|"
                    r"remain(?:s|ing)?|left)\b|n't", re.I)
_CLAUSE = re.compile(r'[.;:!?\n,]|\b(?:while|but)\b|\band\b(?!\s+' + _NUMBER + r'\b)', re.I)


def _statements(text, goal):
    """``[number or None]`` for each confident plain-text statement that ``goal`` progresses."""
    alias = _ALIASES.get(goal, re.escape(goal) + 's?')
    active = re.compile(rf'\b(?:{_VERB})\s+{_GAP}{{0,5}}?{alias}\b', re.I)
    passive = re.compile(rf'\b{alias}\s+{_GAP}{{0,2}}?{_PASSIVE}\b', re.I)
    number = re.compile(rf'\b({_NUMBER})\s+(?:[\w-]+\s+)?{alias}\b', re.I)
    out = []
    text = re.sub(r'\[[^\]]*\]|\([^)]*\)', ' ', str(text or ''))  # coordinates contain commas
    for clause in _CLAUSE.split(text):
        if _HEDGE.search(clause) or not (active.search(clause) or passive.search(clause)):
            continue
        found = number.search(clause)
        value = found.group(1).lower() if found else None
        out.append(None if value is None else _NUMBERS[value] if value in _NUMBERS else int(value))
    return out


SPECIAL_ISSUE = 'special-use-misstated'
_SPECIAL_WORD = (r'(?:specials?|power-?ups?|rockets?(?:-[hv])?|propellers?|bombs?|tnts?|disco(?:\s+balls?)?|'
                 r'(?:colou?r|light)[ -]?balls?|balls?)')
# "combines the rocket and propeller", "combining two propellers", "combines them".
_COMBINES = re.compile(r'\bcombin(?:es|ing)\b(?=.*\b' + _SPECIAL_WORD + r'\b|\s+(?:them|both|the\s+pair|the\s+two)\b)',
                       re.I)
# "fires the bomb+propeller combo", "plays this combination": the move itself doing it.
_COMBO_NOUN = re.compile(r'\b(?:combos?|combinations?)\b', re.I)
_DOES = re.compile(r'\b(?:fir(?:e|es|ing)|trigger(?:s|ing)?|play(?:s|ing)?|mak(?:e|es|ing)|spend(?:s|ing)?|'
                   r'us(?:e|es|ing)|swap(?:s|ping)?|activat(?:e|es|ing)|sets?\s+off|unleash(?:es|ing)?)\b', re.I)
# Before the term, a comparison or a relative clause: the statement is about some other move.
_ELSEWHERE = re.compile(r'\b(?:than|as|over|versus|vs|unlike|instead|rather|alternatives?|other|another|beats?|'
                        r'beating|compared|whereas|which)\b', re.I)
_ACTION_REF = re.compile(r'\b(?:action(?:s|Id)?|id)\s*#?\s*(\d+)', re.I)
_NAMED_AFTER = re.compile(r'\s*\(?\s*(?:action\s*)?#?(\d+)', re.I)  # "the combo 17", "the combo (action 21)"


def _about(clause, start, end, action_id):
    """Whether the term at ``clause[start:end]`` is said of action ``action_id``.

    The last action named before the term is its subject ("Action 8 combines ... versus
    action 5"); a number right after a noun names the action ("the combo 17"). A
    comparison or a relative clause before the term points elsewhere.
    """
    before = [int(n) for n in _ACTION_REF.findall(clause[:start])]
    named = _NAMED_AFTER.match(clause, end)
    if named:
        return int(named.group(1)) == action_id
    if before:
        return before[-1] == action_id
    return not _ELSEWHERE.search(clause[:start])


def _combination_statements(text, action_id):
    """Clauses of ``text`` that confidently state that action ``action_id`` combines specials."""
    text = re.sub(r'\[[^\]]*\]|@\s*\d+\s*,\s*\d+', ' ', str(text or ''))  # coordinates contain commas
    found = []
    for clause in _CLAUSE.split(text):
        if _HEDGE.search(clause):
            continue
        verb, noun = _COMBINES.search(clause), _COMBO_NOUN.search(clause)
        if verb and _about(clause, verb.start(), verb.start(), action_id) or \
                noun and _DOES.search(clause[:noun.start()]) and _about(clause, noun.start(), noun.end(), action_id):
            found.append(clause.strip())
    return found


def special_issues(choice, action_id, kinds):
    """``special-use-misstated`` issues of one parsed choice.

    ``kinds`` maps an action id to its ``special_use`` fact (at least ``kind`` and ``specials``);
    an action id that is missing there is not checked.
    """
    issues, expectation = [], choice.get('expectation') or {}
    texts = [('rationale', action_id, choice.get('rationale'), None),
             ('expectation', action_id, expectation.get('observable'), None)]
    texts += [('strategyChecks', c.get('actionId'), c.get('evidence'), c.get('id'))
              for c in choice.get('strategyChecks') or [] if type(c.get('actionId')) is int]
    for field, target, text, check_id in texts:
        fact = kinds.get(target)
        if not fact or fact['kind'] == special_use.COMBINATION:
            continue
        for clause in _combination_statements(text, target):
            engine = special_use.describe(fact)
            issues.append({'kind': SPECIAL_ISSUE, 'field': field, 'actionId': target,
                           **({'checkId': check_id} if check_id else {}), 'statement': clause[:200],
                           'engine': engine,
                           'detail': f'The {field} says that action {target} combines specials, but only a swap of '
                                     f'two specials combines them. {engine}'})
    return issues


def _result(claim, effect, active):
    """``(result, detail)`` of one structured claim against the measured effect."""
    if not isinstance(claim, dict) or claim.get('scope') not in SCOPES or claim.get('relation') not in RELATIONS \
            or not isinstance(claim.get('goal'), str) or type(claim.get('count')) is not int or claim['count'] < 0:
        return 'malformed', f'Needs goal, scope {SCOPES}, relation {RELATIONS} and a non-negative integer count.'
    goal, scope, relation, stated = (claim[k] for k in ('goal', 'scope', 'relation', 'count'))
    if goal not in active:
        return 'not-an-active-goal', f'{goal} earns no goal credit now; active goals: {sorted(active)}.'
    if scope == 'later':
        return ('declared-uncertain', 'A later turn cannot be verified.') if relation == 'possible' else \
            ('unprovable', 'A later turn cannot be known; use relation "possible".')
    fact = (effect or {}).get(scope) or {'certainty': 'unknown', 'goalDelta': None}
    if fact['certainty'] == 'unknown':
        return ('declared-uncertain', 'The engine result is random here.') if relation == 'possible' else \
            ('unprovable', f'The {scope} credit of this move is unknown; use relation "possible".')
    known, exact = fact['goalDelta'][goal], fact['certainty'] == 'exact'
    measured = f'The engine measures {"exactly" if exact else "at least"} {known} {goal} in {scope}.'
    if relation == 'atLeast' and stated <= known or relation == 'exactly' and exact and stated == known:
        return 'verified', measured
    if relation == 'possible' and (not exact or stated <= known):
        return 'declared-uncertain', measured
    if exact or relation == 'exactly' and stated < known:
        return 'contradicted', measured
    if relation == 'exactly':
        return 'unprovable', f'{measured} That is a minimum, not an exact total; use relation "atLeast" with {known}.'
    return 'unprovable', measured + ' More than that depends on chance.'


def goal_summary(effect, active_goals):
    """Authoritative goal numbers of one move, from the engine measurement only.

    ``{'text', 'firstWave', 'knownCascade'}``; each scope is ``{'certainty',
    'goalDelta'}`` limited to the active goals (``goalDelta`` None when unknown).
    """
    out, parts = {}, []
    for scope, label in (('firstWave', 'First wave'), ('knownCascade', 'After visible tiles fall')):
        fact = (effect or {}).get(scope) or {}
        certainty, delta = fact.get('certainty') or 'unknown', fact.get('goalDelta')
        if certainty == 'unknown' or delta is None:
            out[scope] = {'certainty': 'unknown', 'goalDelta': None}
            parts.append(f'{label}: unknown (random)')
            continue
        known = {goal: delta.get(goal, 0) for goal in sorted(active_goals)}
        out[scope] = {'certainty': certainty, 'goalDelta': known}
        earned = ', '.join(f'{count} {goal}' for goal, count in known.items() if count)
        if certainty == 'exact':
            parts.append(f'{label}: {earned or "no goal credit"}')
        else:
            parts.append(f'{label}: ' + (f'at least {earned}' if earned else 'no guaranteed goal credit'))
    return {'text': '. '.join(parts) + '.', **out}


def verify(choice, effect, active_goals, special=None, special_kinds=None):
    """Check ``goalClaims``, plain-text goal statements and combination statements of one parsed choice.

    Returns ``{'status': 'verified' | 'uncertain' | 'no-claims' | 'rejected',
    'claims', 'issues', 'goalSummary', 'evidence'}``, plus ``specialUse`` when given.
    ``rejected`` means that the explanation cannot be trusted; it says nothing about
    the legality of the action. ``goalSummary`` is the statement to display.
    ``special``: the chosen action's ``special_use`` fact (with ``chained``);
    ``special_kinds``: facts of other actions named by ``strategyChecks``. Without
    them combination statements are not checked (older callers).
    """
    raw = choice.get('goalClaims')
    raw = [] if raw is None else raw if isinstance(raw, list) else [raw]
    active, claims, issues = set(active_goals), [], []
    for claim in raw[:MAX_CLAIMS]:
        result, detail = _result(claim, effect, active)
        entry = {k: claim.get(k) for k in ('goal', 'scope', 'relation', 'count')} if isinstance(claim, dict) \
            else {'raw': str(claim)[:200]}
        claims.append({**entry, 'result': result, 'detail': detail})
        if result not in VALID:
            issues.append({'kind': result, 'claim': entry, 'detail': detail})
    if len(raw) > MAX_CLAIMS:
        issues.append({'kind': 'malformed', 'detail': f'At most {MAX_CLAIMS} goalClaims entries.'})
    expectation = choice.get('expectation') or {}
    for field, text in (('rationale', choice.get('rationale')), ('expectation', expectation.get('observable'))):
        for goal in sorted(active):
            stated = {c['count'] for c in claims if c.get('goal') == goal and c['result'] != 'malformed'}
            proven = {c['count'] for c in claims if c.get('goal') == goal and c['result'] == 'verified'}
            for number in _statements(text, goal):
                if not any(stated):  # no entry, or only entries that state zero
                    issues.append({'kind': 'missing-claim', 'goal': goal, 'detail':
                                   f'The {field} says {goal} goals progress, but goalClaims states no {goal} progress.'})
                elif not any(proven):  # only later/possible (or failed) entries: the text states them as fact
                    issues.append({'kind': 'scope-mismatch', 'goal': goal, 'detail':
                                   f'The {field} states {goal} progress as fact, but no firstWave or knownCascade claim '
                                   'proves it. Say that it is possible later, or claim only what the engine measures.'})
                elif number is not None and number not in proven:
                    issues.append({'kind': 'text-differs', 'goal': goal, 'detail':
                                   f'The {field} says {number} {goal}, but the proven claims state {sorted(proven)}.'})
    if special is not None:
        index = choice.get('actionId')
        issues += special_issues(choice, index, {**(special_kinds or {}), index: special})
    results = {c['result'] for c in claims}
    status = 'rejected' if issues else 'no-claims' if not claims else \
        'verified' if results == {'verified'} else 'uncertain'
    return {'status': status, 'claims': claims, 'issues': issues, 'goalSummary': goal_summary(effect, active),
            'evidence': effect, **({'specialUse': special} if special is not None else {})}


WITHHELD_BECAUSE = {
    'goal-claims-not-proven': 'its goal claims were not proven',
    'special-use-misstated': 'it misstated how the move uses specials',
    'goal-claims-and-special-use-not-proven': 'its goal claims were not proven and it misstated how the move uses '
                                              'specials',
}


def engine_rationale(summary, special=None, reason='goal-claims-not-proven'):
    """Deterministic replacement text: every active goal as exact, minimum or unknown.

    With ``special`` (a ``special_use`` fact) that spends a special, how it does so is added.
    """
    parts = []
    for scope, label in (('firstWave', 'First wave'), ('knownCascade', 'After visible tiles fall')):
        certainty, delta = summary[scope]['certainty'], summary[scope]['goalDelta']
        if delta is None:
            parts.append(f'{label}: unknown (random).')
            continue
        counts = ', '.join(f'{count} {goal}' for goal, count in delta.items()) or '0 goals'
        parts.append(f'{label}: exactly {counts}.' if certainty == 'exact' else
                     f'{label}: at least {counts} (a minimum; the exact total is unknown).')
    if special and (special['kind'] != special_use.NONE or special.get('chained')):
        parts.append(special_use.describe(special, special.get('chained')))
    return (f'Engine evidence only; the explanation of the model was withheld because {WITHHELD_BECAUSE[reason]}. '
            + ' '.join(parts))


def _reason(issues):
    special = any(i['kind'] == SPECIAL_ISSUE for i in issues)
    goals = any(i['kind'] != SPECIAL_ISSUE for i in issues)
    return 'goal-claims-and-special-use-not-proven' if special and goals else \
        'special-use-misstated' if special else 'goal-claims-not-proven'


def trusted_choice(choice, verification):
    """``choice`` with only an explanation that may be shown and reused.

    The selected action is never changed. With a ``rejected`` verification the
    rationale becomes ``engine_rationale``, the expectation is dropped and only the
    individually valid claims stay; the originals move to ``discardedExplanation``.
    When the only issues are combination statements in ``strategyChecks``, the
    rationale stays and only those checks' evidence is replaced by the engine fact.
    """
    if verification['status'] != 'rejected':
        return {**choice, 'explanationSource': MODEL, 'discardedExplanation': None}
    issues = verification['issues']
    special = verification.get('specialUse')
    out, discarded = dict(choice), {
        'reason': _reason(issues),
        'note': 'Written by the model and refused by the engine check. Evidence of a mistake, not a fact.',
        'issues': issues}
    in_checks = [i for i in issues if i['kind'] == SPECIAL_ISSUE and i['field'] == 'strategyChecks']
    wrong_checks = {i['checkId']: i for i in in_checks}
    if wrong_checks:
        out['strategyChecks'] = [
            {**c, 'evidence': f'Withheld by the engine check: it called action {c["actionId"]} a combination. '
                              + wrong_checks[c['id']]['engine']}
            if c.get('id') in wrong_checks else c for c in choice.get('strategyChecks') or []]
        discarded['strategyChecks'] = [c for c in choice.get('strategyChecks') or [] if c.get('id') in wrong_checks]
    if len(in_checks) == len(issues):  # the rationale, expectation and goal claims passed
        return {**out, 'explanationSource': MODEL, 'discardedExplanation': discarded}
    return {**out, 'rationale': engine_rationale(verification['goalSummary'], special, discarded['reason']),
            'expectation': None,
            'goalClaims': [{k: c[k] for k in ('goal', 'scope', 'relation', 'count')}
                           for c in verification['claims'] if c['result'] in VALID],
            'explanationSource': ENGINE,
            'discardedExplanation': {
                **discarded, 'rationale': choice.get('rationale'), 'expectation': choice.get('expectation'),
                'goalClaims': choice.get('goalClaims')}}


def withheld(record):
    """The provenance fields of a record whose explanation was replaced; ``{}`` for any other (also older) record."""
    if record.get('explanationSource') != ENGINE:
        return {}
    return {k: record.get(k) for k in ('explanationSource', 'discardedExplanation')}
