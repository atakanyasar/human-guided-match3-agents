"""Read-only checks of a strategy's MECHANICS on one board, bound by name in strategy memory.

A strategy entry may declare ``"verifier": "<id>"``. Registering a strategy never needs
one: without it (or with an id this version does not know) the strategy is offered as a
hypothesis and is labelled ``unverified`` wherever it appears. With one, every board is
checked separately: does this legal action meet the stated trigger, and does it have the
stated effect? Each result is

    supported | contradicted | conditional | unknown

with evidence (coordinates, follow-up action, the refill it depends on). A check covers
the mechanics in ``claim`` only. It says nothing about whether the strategy's preference
is right or improves play.

The checks are engine-backed sensors in ``helpers.py`` and are used unchanged by the game
prompt, the blind memory arm, the decision record and the training reviewer. Verifiers are
reviewed source code: the list below is the only place to add one. Generated code never
gets here by itself (Tool Author request -> AST gate -> human review -> promotion).
"""
from typing import Callable, NamedTuple

UNVERIFIED = 'unverified'
MAX_LISTED = 4  # actions shown with evidence per status; the other ids are still listed

# Shared, neutral prompt text (game prompt and both blind arms).
VERIFICATION_TASK = (
    'A strategy\'s `verification` checks only its mechanics, per actionId, with the game engine: `supported` follows '
    'from visible tiles, `conditional` needs the listed unknown refill, `contradicted` does not happen, `unknown` '
    'could not be determined. "unverified" means that nothing checks it: its mechanics are a guess, so never state '
    'them as fact. Neither says that the preference is right.'
)


class Verifier(NamedTuple):
    id: str
    claim: str
    trigger: str
    effect: str
    check: Callable  # (Match3Features, action) -> {status, trigger, effect, evidence, uncertainty}


VERIFIERS = {v.id: v for v in (
    Verifier('visible_gravity_disco',
             'The move makes visible tiles fall so that one legal swap next turn creates a disco ball.',
             'after the move, visible same-coloured tiles fall into a line of five with one gap',
             'a legal swap next turn puts a visible tile of that colour into the gap and makes a disco ball',
             lambda sensor, action: sensor.color_ball_setup(action)),
)}


def known(identity):
    """``identity`` if it names an available verifier, else None (safe on any model output)."""
    return identity if isinstance(identity, str) and identity in VERIFIERS else None


def catalog():
    return [{'id': v.id, 'claim': v.claim, 'trigger': v.trigger, 'effect': v.effect} for v in VERIFIERS.values()]


def check(evidence, identity, index):
    """The full check of one verifier for one legal action id."""
    return {'verifier': identity,
            **VERIFIERS[identity].check(evidence['_sensor'], evidence['rows'][index]['action'])}


def _brief(index, result):
    found = result['evidence']
    out = {'actionId': index, 'nextSwap': found.get('followupAction'), 'line': found.get('line')}
    if found.get('dependsOn'):
        out['needsRefill'] = found['dependsOn']
    return out


def board_view(evidence, identity):
    """Every legal action of one board by status, compact enough for the decision prompt."""
    results = [(index, check(evidence, identity, index)) for index in range(len(evidence['rows']))]
    out = {'checks': VERIFIERS[identity].claim}
    for status in ('supported', 'conditional'):
        hits = [(index, result) for index, result in results if result['status'] == status]
        out[status] = [_brief(index, result) for index, result in hits[:MAX_LISTED]]
        if len(hits) > MAX_LISTED:
            out[f'{status}OtherIds'] = [index for index, _ in hits[MAX_LISTED:]]
    out['contradicted'] = [index for index, result in results if result['status'] == 'contradicted']
    unknown = [(index, result) for index, result in results if result['status'] == 'unknown']
    if unknown:
        out['unknown'] = [index for index, _ in unknown]
        out['unknownBecause'] = sorted({result['trigger']['detail'] for _, result in unknown})
    return out


def strategy_view(evidence, strategy):
    """The ``verification`` field of an offered strategy: a board view, or ``unverified``."""
    identity = known(strategy.get('verifier'))
    return board_view(evidence, identity) if identity else UNVERIFIED


def priority(verification):
    """0 when the mechanics are supported on this board, 1 when conditional, else 2 (offer order only)."""
    if verification == UNVERIFIED:
        return 2
    return 0 if verification['supported'] else 1 if verification['conditional'] else 2


def for_choice(evidence, strategies, index):
    """Engine status of every cited strategy for the action that was actually chosen."""
    out = []
    for strategy in strategies:
        identity = known(strategy.get('verifier'))
        entry = {'strategy': strategy['id'], 'version': strategy['version'], 'actionId': index}
        if identity:
            out.append({**entry, **check(evidence, identity, index)})
        else:
            out.append({**entry, 'verifier': None, 'status': UNVERIFIED,
                        'reason': f'The declared verifier {strategy["verifier"]!r} is not available.'
                        if strategy.get('verifier') else 'The strategy declares no verifier; its mechanics are a '
                                                         'hypothesis.'})
    return out


def for_checks(evidence, strategies, checks):
    """The Player's ``strategyChecks``, each with ``mechanics``: the engine status of the rule's verifier for
    the action it links (``unverified`` when nothing checks the rule, None when it links no action).

    ``strategies`` maps id -> strategy entry. Like every status here it covers mechanics only: a
    ``holds`` fit on a ``contradicted`` action is a wrong link, not a wrong preference.
    """
    out = []
    for item in checks:
        identity = known((strategies.get(item['id']) or {}).get('verifier'))
        index = item.get('actionId')
        mechanics = UNVERIFIED if not identity else None if index is None else check(evidence, identity, index)['status']
        out.append({**item, 'mechanics': mechanics})
    return out


def review_view(evidence, strategies, indexes):
    """What the training reviewer sees: each verifier's result for the compared actions, and who declares it."""
    return {'verifiers': [{**item, 'actions': [{'actionId': index, 'action': evidence['rows'][index]['action'],
                                                **check(evidence, item['id'], index)}
                                               for index in dict.fromkeys(indexes)]} for item in catalog()],
            'strategies': {s['id']: known(s.get('verifier')) or UNVERIFIED for s in strategies},
            'note': 'Mechanics only. "unverified" strategies are hypotheses; no status is evidence of better play.'}
