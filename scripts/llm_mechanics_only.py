"""Mechanics-only LLM baseline for ``play_llm_v2.py --mechanics-only``.

The model gets the rules the engine applies, the rules of the items in this level,
the visible board, the goals, the moves left and the legal actions in engine scan
order. It gets no strategy memory, cases, rankings, sensor measurements, forecasts
or play advice, and it cannot request anything.

The call budget is the one of the V2 agent (``retrieval_rounds`` + 1). The baseline
has nothing to retrieve, so a further call is only made to correct an unusable
answer. No action is ever chosen for the model. Its reason is logged as written;
nothing checks it.
"""
import json
import time

from agents.match3.llm_common.model import ModelError
from agents.match3.llm_v2 import policy
from agents.match3.llm_v2 import prompt as prompt_module
from llm_v2_paired import board_grid, needed_calls

POLICY_ID = 'llm-mechanics-only-v1'

TASK = (
    'Choose one Match-3 move. The level is won when all GOALS are complete and lost when no moves are left. Do not use '
    'any tools, files, simulation or other agents. Coordinates are zero-based [row, column]; row 0 is the top.\n'
    'BOARD has one string per row and one token per cell: an integer is a tile colour, "*<type>" a power-up, '
    '"<item>:<layers>" an item that fills the cell, "x" a hole, "?" a covered cell, "." an empty cell. '
    '"+g<n>" marks ivy or grass on the cell and "+c<n>" a chain.\n'
    'ACTIONS lists every legal action in board order. The order and the ids say nothing about quality.\n'
    'Return a single JSON object and nothing else:\n'
    '{"actionId": <integer from ACTIONS>, "rationale": "<one or two sentences: why this move>"}'
)

# Descriptions of what backend/match3.py does. Facts only: no preferences and no advice.
MECHANICS = (
    'Swap two orthogonally adjacent cells. A swap is legal if it makes a match or moves a power-up. Every action costs '
    'one move.',
    'A match is 3 or more tiles of one colour in a line, or a 2x2 square of one colour. Matched tiles are cleared.',
    'Matches create power-ups: a line of 5 or more creates color (light ball); a horizontal and a vertical line that '
    'share a tile create bomb (TNT); a horizontal line of 4 creates rocket-v; a vertical line of 4 creates rocket-h; a '
    '2x2 square creates propeller. Connected matches create only the first of these that applies. It appears on a '
    'swapped cell of the match, or in the middle of a match made by falling tiles.',
    'Power-ups have no colour and are not part of matches. A power-up is fired by an activate action, by swapping it '
    'with a tile, or by the blast of another power-up.',
    'rocket-h clears its row and rocket-v its column, through all items. bomb clears the 5x5 area around it. propeller '
    'clears its 4 orthogonal neighbours and one random other cell with an item, ivy, grass or a chain (a random tile if '
    'there is none). color clears all free tiles of the colour it is swapped with, or of the most common colour when it '
    'is activated or hit by a blast.',
    'Swapping two power-ups combines them at the second cell (the lower or right one): rocket+rocket clears its row and '
    'column; rocket+bomb clears 3 rows and 3 columns; bomb+bomb clears the 9x9 area; propeller+propeller clears the '
    'neighbours and 3 random targets; propeller+rocket or propeller+bomb fires that effect at a random target; '
    'color+another power-up turns all free tiles of the most common colour into that power-up and fires them; '
    'color+color hits the whole board.',
    'A match hits items in orthogonally adjacent cells. A blast hits only the cells it covers, not their neighbours. '
    'In one wave all matches together hit an item once, and each blast that covers it hits it once; if a blast covers '
    'it, the match does not count as well.',
    'After each wave, tiles and power-ups fall straight down inside their column segment. Holes and fixed cells split '
    'a column into segments, and nothing slides diagonally. The empty top cells of every segment, also below a fixed '
    'cell, are filled with random colours from TILE_COLORS. New matches then resolve as the next wave of the same move.',
    'If no legal action is left, all tiles and power-ups are replaced by new random tiles; item progress is kept.',
)

ITEMS = {
    'crate': 'crate: fixed. An adjacent match or a blast removes one layer. Counts when the last layer is gone.',
    'stone': 'stone: fixed. Only a blast removes a layer. Counts when the last layer is gone.',
    'vase': 'vase: cannot be swapped, but falls like a tile. An adjacent match or a blast removes one layer. Counts '
            'when the last layer is gone.',
    'lantern': 'lantern: cannot be swapped, but falls like a tile and keeps its layers. An adjacent match or a blast '
               'removes one layer. Counts when the last layer is gone.',
    'birdhouse': 'birdhouse: fixed and never removed. Every hit by an adjacent match or a blast releases one owl for '
                 'the owl goal.',
    'column': 'column: a fixed vertical group of cells. However many of its cells are hit, an adjacent match or a blast '
              'removes one cell, always the top one. Counts when the whole group is gone.',
    'turtle': 'turtle: can be swapped and falls like a tile; matches and blasts do not remove it. It counts when it '
              'reaches the lowest cell of its column that is not a hole.',
    'magic-orb': 'magic-orb: a fixed 2x2 case. While its cells show 2 layers it is closed, and one adjacent match or '
                 'blast opens the whole case without collecting an orb. Then each cell holds one orb (1 layer), which a '
                 'blast or an adjacent match of its own colour collects. The colour of the orb at [row, column] is '
                 'TILE_COLORS[(row + column) mod the number of colours]. Collected cells (magic-orb-empty) stay fixed '
                 'until all 4 orbs are gone.',
    'ivy': 'ivy (+g1): the cell is fixed and its tile cannot be swapped or matched. An adjacent match or a blast '
           'removes the ivy and counts. An item under ivy is not damaged by the hit that removes the ivy.',
    'grass': 'grass (+g<n>): lies under a tile and does not block it. A match on the cell or a blast removes one layer; '
             'adjacent matches do not. Counts when the last layer is gone.',
    'cabinet': 'cabinet: a fixed 2x2 group (one obstacle); every cell shows the chalices left in it. Each match or '
               'blast takes one chalice for EVERY distinct cabinet cell it reaches: an adjacent match touching two '
               'cells takes two, a rocket crossing two cells takes two, a TNT covering all four takes four, and a '
               'separate blast counts again. Each chalice counts for the chalice goal, never more than are left. '
               'The group is removed after its last chalice.',
    'ice': 'ice (+g<n>): a floor under a tile or item. While an item covers it, it cannot be hit, and the hit that '
           'removes the item does not damage it. Afterwards each match on the cell and each separate blast on it '
           'removes one layer; adjacent matches do not. Counts when the last layer is gone.',
    'chain': 'chain (+c1): the cell is fixed and its content cannot be swapped or matched. Only a blast removes the '
             'chain, which counts; the content stays.',
    'curtain': 'curtain (?): covered cells are fixed, cannot be hit and show nothing. The curtain opens when the '
               'number of tiles in CURTAIN has been cleared.',
}


def item_rules(env, observation):
    """Rules of the items that are visible on the board or named by a goal."""
    present = {goal['type'] for goal in observation['goals']}
    present |= {kind for row in observation['obstacleTypes'] for kind in row if kind}
    if any(any(row) for row in observation['grass']):
        present.add(env.overlay_goal)  # 'ivy', 'grass' or a named floor such as 'ice'
    if any(any(row) for row in observation['chains']):
        present.add('chain')
    if observation['curtain'] and not observation['curtain']['open']:
        present.add('curtain')
    if 'owl' in present:
        present.add('birdhouse')
    if 'magic-orb-empty' in present:
        present.add('magic-orb')
    items = dict(ITEMS)
    if getattr(env, 'cabinet_hits', 'cell') == 'group':  # historical 0.15.0 replays only
        items['cabinet'] = HISTORICAL_GROUP_CABINET
    return [text for kind, text in items.items() if kind in present]


# The rule text of environment 0.15.0 (one chalice per event however many cells), kept for its replays.
HISTORICAL_GROUP_CABINET = ('cabinet: a fixed 2x2 group; every cell shows the chalices left in it. However many of its '
                            'cells are reached, one adjacent match or one blast takes one chalice, which counts for '
                            'the chalice goal. The group is removed after its last chalice.')


def payload(env, legal):
    """Everything the model is told about this state (the last JSON object of the prompt)."""
    observation = env.observe()
    body = {'MECHANICS': MECHANICS, 'ITEMS': item_rules(env, observation), 'TILE_COLORS': list(env.tile_colors),
            'GOALS': observation['goals'], 'MOVES_LEFT': observation['moves'], 'BOARD': board_grid(observation)}
    curtain = observation['curtain']
    if curtain and not curtain['open']:
        body['CURTAIN'] = {k: curtain[k] for k in ('color', 'required', 'collected')}
    return {**body, 'ACTIONS': [{'actionId': i, 'action': action} for i, action in enumerate(legal)]}


def render(body, notice=None):
    return TASK + '\n\n' + json.dumps({**body, **({'INVALID_ANSWER': notice} if notice else {})}, separators=(',', ':'))


def decide(env, *, model):
    """One validated decision in the record format of ``policy.decide`` (fields without a meaning here are empty).

    Raises ``ModelError`` or, when the budget ends without a usable answer,
    ``ValueError``; both carry ``decisionRecord``. The game is never advanced here.
    """
    started = time.monotonic()
    legal = env.legal_actions()
    if not legal:
        raise ValueError('No legal move to decide.')
    legal_ids = set(range(len(legal)))
    body = payload(env, legal)
    initial = text = render(body)
    prepare_ms = round((time.monotonic() - started) * 1000)
    budget = needed_calls(policy.load_parameters())
    calls, invalid, trace = [], [], []
    for index in range(budget):
        left = budget - 1 - index
        try:
            completion = model.decide(text)
        except ModelError as exc:
            raise policy._with_record(exc, calls, invalid, trace)
        calls.append({'round': index, 'modelMs': completion['durationMs'], 'promptBuildMs': 0,
                      'promptChars': len(text), 'rawText': completion['text'], 'costUsd': completion.get('costUsd')})
        answer = None
        try:
            answer = prompt_module._extract_json(completion['text'])
            choice = prompt_module.validate_choice(answer, legal_ids, set())
            break
        except ValueError as exc:
            error = exc if answer is not None else ValueError(f'Unparseable model output: {exc}')
            invalid.append({'round': index, 'error': str(error), 'rawText': completion['text'],
                            'correctionOffered': left > 0})
            if not left:
                raise policy._with_record(error, calls, invalid, trace)
            text = render(body, policy._invalid_answer(error, answer, legal_ids))
            trace.append({'round': index + 1, 'kind': 'invalid-answer-correction', 'error': str(error)[:300],
                          'servedActions': [], 'servedCases': []})
    model_ms = sum(c['modelMs'] for c in calls)
    total_ms = round((time.monotonic() - started) * 1000)
    costs = [c['costUsd'] for c in calls if c['costUsd'] is not None]
    return {
        'action': legal[choice['actionId']], 'actionId': choice['actionId'], 'decisionSource': 'llm',
        'rationale': choice['rationale'], 'explanationSource': 'model', 'discardedExplanation': None,
        'model': completion['model'], 'modelConfig': model.config(), 'policyId': POLICY_ID,
        'durationMs': model_ms, 'modelCalls': len(calls), 'cliDurationMs': completion.get('cliDurationMs'),
        'costUsd': sum(costs) if costs else None,
        'timing': {'toolMs': prepare_ms, 'modelMs': model_ms,
                   'loopOverheadMs': max(0, total_ms - model_ms - prepare_ms), 'totalMs': total_ms,
                   'calls': [{k: c[k] for k in ('round', 'modelMs', 'promptBuildMs', 'promptChars')} for c in calls]},
        'initialPrompt': initial, 'prompt': text, 'rawText': completion['text'],
        'rawTexts': [c['rawText'] for c in calls], 'invalidAnswers': invalid, 'retrieval': trace,
        'reachableActionCount': len(legal), 'stateFingerprint': policy.board_fingerprint(env),
        # Not part of this baseline; kept so that its logs have the same fields as V2 logs.
        'strategies': [], 'proposedStrategies': [], 'strategiesOffered': [], 'strategyVersions': {},
        'caseRefsAvailable': [], 'caseRefsFetched': [], 'actionDetailsFetched': [], 'strategyVerification': [],
        'candidateCount': 0,
        **{k: None for k in ('tag', 'shortlisted', 'rocketPlan', 'expectation', 'goalClaims', 'claimVerification',
                             'goalSummary', 'missingMeasurement', 'toolFingerprint', 'detectorFingerprint',
                             'memoryFingerprint')},
    }
