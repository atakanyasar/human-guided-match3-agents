"""Compact prompt construction and strict response parsing for the LLM agent.

The model receives a short task digest, the goal state, a bounded list of
candidate moves with tool evidence, and the applicable strategies from memory.
It must return one compact JSON object choosing a single offered candidate. The
prompt forbids tools, files, external sources and simulation: all analysis is
already done by the Python tools, and the model only selects and explains.
"""
import json

TASK = (
    "You are selecting one Match-3 move. All analysis is already done for you by "
    "read-only Python tools; do not use any tools, files, external sources, "
    "simulation or other agents. Choose exactly one move from the CANDIDATES list "
    "using only the supplied evidence. Coordinates are zero-based [row, column]; "
    "tile colours are integer indices. Prefer a move that matches one of the named "
    "STRATEGIES. Power-up reach is measured before gravity and random special "
    "targets are a single realisation, so treat large reach as evidence, not a "
    "guarantee. Keep the rationale to one or two sentences citing concrete "
    "coordinates. Return a single JSON object and nothing else:\n"
    '{"actionIndex": <integer from CANDIDATES>, "strategy": "<strategy id or '
    'other>", "rationale": "<short justification>"}'
)


def build(evidence, strategies, rules_digest):
    """Assemble the bounded prompt text. ``strategies`` come from memory.applicable."""
    from .tools import candidate_view
    board = evidence['board']
    candidates = candidate_view(evidence)
    strategy_lines = [{'id': s['id'], 'label': s['label'], 'when': s['description']} for s in strategies]
    payload = {
        'RULES': rules_digest,
        'GOALS': board['goals'],
        'BOARD': {k: board[k] for k in ('width', 'height', 'moves', 'paletteIndices',
                                        'coveredCells', 'obstacleCells', 'legalActionCount')},
        'STRATEGIES': strategy_lines,
        'CANDIDATES': candidates,
    }
    return TASK + '\n\n' + json.dumps(payload, separators=(',', ':'))


def _extract_json(raw):
    """Tolerantly pull the last balanced JSON object out of model output."""
    text = raw.strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.lower().startswith('json'):
            text = text[4:]
    best = None
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start is not None:
                best = text[start:i + 1]
    if best is None:
        raise ValueError('No JSON object found in model output.')
    return json.loads(best)


def parse(raw, candidate_indices, strategy_ids, *, max_rationale=600):
    """Validate the model's choice. Raises ValueError on any malformed output.

    The chosen index must be one of the offered candidates (and therefore legal).
    The rationale must be a non-empty bounded string. The strategy is normalised
    to a known id or 'other'; an unknown strategy never invents a memory entry.
    """
    try:
        choice = _extract_json(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f'Unparseable model output: {exc}')
    if not isinstance(choice, dict):
        raise ValueError('Model output is not a JSON object.')
    index = choice.get('actionIndex')
    if type(index) is not int or index not in candidate_indices:
        raise ValueError('actionIndex must be one of the offered candidate indices.')
    rationale = choice.get('rationale')
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError('Missing decision rationale.')
    if len(rationale) > max_rationale:
        rationale = rationale[:max_rationale].rstrip() + '…'
    strategy = choice.get('strategy')
    if not isinstance(strategy, str) or not strategy.strip():
        strategy = 'other'
    strategy = strategy.strip()
    known = strategy if strategy in strategy_ids else 'other'
    return {'actionIndex': index, 'strategy': known, 'proposedStrategy': strategy,
            'rationale': rationale.strip()}
