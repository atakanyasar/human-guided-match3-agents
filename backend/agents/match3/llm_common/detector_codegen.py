"""Version-neutral detector-authoring: prompt build and response parsing.

Used ONLY by training to ask a model to draft a new detector from a concrete
example plus training-only simulation evidence. It is never imported on any
evaluation or snapshot path. The model is asked for a pure ``detect(context)``
function and a short applicability note; its output is parsed here, then
statically screened by the AST gate and saved as a PROPOSAL by the caller.
Nothing generated here runs or is promoted automatically.
"""
import json

CONTEXT_CONTRACT = (
    "detect(context) receives one structural setup context: the dict produced by "
    "Match3Features.structural_setup_context(action). Keys you may read: 'supported' "
    "(bool), 'removedCells' (list of [row,col]), 'tileMovements', 'knownBoard' "
    "(grid of colour ints or null), 'specials', 'knownCascadeWaves', 'opportunities' "
    "and 'beforeOpportunities' (each item has 'type', 'position' [row,col], "
    "'followupAction', and may have 'goalReach'/'bestObstacleReach'). Return a list "
    "of NEW opportunity dicts, each with a string 'type' and an integer 'position' "
    "[row, column]; you may also include integer 'goalReach'/'obstacleReach' and a "
    "'followupAction'. Return an empty list when context['supported'] is false."
)

SOURCE_REQUIREMENTS = (
    "Hard requirements for the function you return:\n"
    "- Define exactly `def detect(context):` (helper `def`s are allowed).\n"
    "- Pure function of `context` only: NO imports, NO file/network/OS access, no "
    "exec/eval/getattr, no dunder attributes, no global state, no randomness.\n"
    "- Never raise; guard every lookup. Do not mutate `context`.\n"
    f"- {CONTEXT_CONTRACT}\n\n"
)

TASK = (
    "You are authoring ONE new Match-3 strategy detector for an offline training "
    "proposal. You are given a verified human example (state, the move the human "
    "chose, and their rationale) plus training-only simulation evidence sampled "
    "from that move. Capture the REUSABLE structural pattern behind the human's "
    "choice as a pure detector function.\n\n"
    + SOURCE_REQUIREMENTS +
    "Return a SINGLE JSON object and nothing else:\n"
    '{"name": "<snake_case identifier>", "description": "<one line>", '
    '"applicability": "<when this detector is relevant>", '
    '"source": "<python source defining detect(context)>"}'
)


def build_generation_prompt(example):
    """Assemble the authoring prompt from a selected example + simulation evidence."""
    payload = {
        'EXAMPLE': {
            'source': example['source'],
            'level': example.get('level'),
            'seed': example.get('seed'),
            'episode': example.get('episode'),
            'step': example.get('step'),
            'action': example['action'],
            'rationale': example.get('rationale') or '(no recorded rationale)',
        },
        'BOARD': example['board'],
        'SETUP_CONTEXT': example['setupContext'],
        'CANDIDATE_EVIDENCE': example['candidateEvidence'],
        'TRAINING_SIMULATION': example['simulation'],
    }
    return TASK + '\n\n' + json.dumps(payload, separators=(',', ':'), default=str)


def _extract_json(raw):
    text = raw.strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.lower().startswith('json'):
            text = text[4:]
    depth = 0
    start = None
    best = None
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
        raise ValueError('No JSON object found in generation output.')
    return json.loads(best)


def extract_json(raw):
    """The last top-level JSON object in a model reply (fences tolerated)."""
    return _extract_json(raw)


def parse_generation(raw):
    """Validate the model's detector proposal. Raises ValueError on bad output.

    Returns {'name','description','applicability','source'}; does NOT gate or run
    the source (the caller applies the AST gate and saves a proposal).
    """
    try:
        obj = _extract_json(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f'Unparseable generation output: {exc}')
    if not isinstance(obj, dict):
        raise ValueError('Generation output is not a JSON object.')
    name = obj.get('name')
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError('Generated "name" must be a valid Python identifier.')
    source = obj.get('source')
    if not isinstance(source, str) or 'def detect' not in source:
        raise ValueError('Generated "source" must define detect(context).')
    description = obj.get('description')
    applicability = obj.get('applicability')
    if not isinstance(description, str) or not description.strip():
        raise ValueError('Generated "description" must be a non-empty string.')
    if not isinstance(applicability, str) or not applicability.strip():
        raise ValueError('Generated "applicability" must be a non-empty string.')
    return {'name': name, 'description': description.strip(),
            'applicability': applicability.strip(), 'source': source.strip() + '\n'}
