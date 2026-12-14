#!/usr/bin/env python3
"""``toolSpec`` input rules and missing-sensor records shared by all V2 review pipelines.

Reviewers (training, learning, discovery) and the Tool Author all describe the
inputs a detector would need. This module is the single place that

* states the expected form (``TOOL_SPEC_FORMAT``, used in every prompt);
* normalizes ``inputs`` given as a list of names or as text (``normalize_tool_spec``);
* decides what the detector context provides (``map_inputs``); an unknown name is
  missing, never assumed to exist;
* turns every missing input of a run into an actionable record
  (``write_missing_sensors`` -> ``<run>/missing-sensors.json``).

It makes no model call and imports no review script.
"""
import hashlib
import json
from pathlib import Path
import re

import llm_v2_paired as paired

SPEC_FIELDS = ('inputs', 'output', 'whyToolsLack')
MIN_SPEC_CHARS = 8
MAX_SPEC_INPUTS = 16
MAX_INPUT_CHARS = 200

# What the detector context provides, keyed by context field; the patterns match
# free-text inputs (case-insensitive).
SUPPORTED_INPUTS = {
    'removedCells': r'remov|clear(?:ed|s)?\s+(?:cells?|tiles?)|cleared',
    'tileMovements': r'\bfall|\bfell|gravity|tile\s*movement|\bdrop',
    'knownBoard': r'board|colou?rs?\b|tiles?\b|grid|cells?\b|column|\brows?\b',
    'specials': r'special|rocket|bomb|tnt|power-?ups?',
    'opportunities': r'opportunit|creat|follow-?up|\bmatch',
    'knownCascadeWaves': r'cascade\s*waves?|wave\s*count',
    'postFall': r'post-?\s?fall|after\s+(?:the\s+)?(?:known\s+)?fall\b',
}
# Keys inside a context's opportunities: naming one means ``opportunities``.
NESTED_FIELDS = ('beforeOpportunities', 'followupAction', 'goalReach', 'goalTargets', 'bestObstacleReach',
                 'matchCells', 'tileSources', 'activationOptions', 'bestActivation')
# Keys inside ``postFall``, and the documented gaps it closes for the board after the known fall.
POST_FALL_FIELDS = ('movesAfter', 'goalUnits', 'firesAt')
POST_FALL_PROVIDES = ('goals-and-move-budget', 'obstacle-layers')

# Inputs the detector context does NOT provide. A spec that needs one is recorded
# as unsupported and no author call is made.
UNSUPPORTED_INPUTS = (
    ('engine-chain-activation-trace',
     r'chain(?:ed)?[\s-]*(?:activation|reaction|react|trigger)|activation\s+chain|chain\s+of\s+(?:activation|special)'
     r'|special[\s-]+chain',
     'The context projects removal/gravity and counts cascade waves; it carries no per-activation engine trace, and '
     'returns unsupported for random or colour-dependent chains. Needs engine evidence first.'),
    ('refill-colours',
     r'refill\s+colou?r|future\s+refill|refilled\s+tiles?|spawn(?:ed|s)?\s+tiles?|new\s+tiles?\s+(?:that\s+)?(?:fall|spawn)',
     'Refill colours are unknown in the structural context by design.'),
    ('random-or-colour-dependent-effects',
     r'colou?r[\s-]*balls?|disco|random\s+effect|propeller|paper\s*plane',
     'The context is unsupported for random or colour-dependent effects.'),
    ('goals-and-move-budget',
     r'moves?\s+left|remaining\s+moves|move\s+budget|turns?\s+left|goal\s+counts?|remaining\s+goals?',
     'The setup fields have no goals or moves left. After the known fall, postFall has both: name postFall instead.'),
    ('obstacle-layers',
     r'obstacle\s+layers?|layer\s+counts?|remaining\s+layers|hit\s*points',
     'The setup fields have no per-obstacle layers. After the known fall, postFall has them: name postFall instead.'),
    ('multi-move-lookahead',
     r'(?:two|2|three|3|several|multiple)\s+(?:moves|turns)\s+ahead|multi-?move|look-?ahead|sequence\s+of\s+moves',
     'One context covers one action and at most one follow-up action.'),
    ('rollout-outcomes',
     r'rollouts?|simulat|sampled\s+outcomes?|expected\s+value',
     'Rollouts are training-only and must not run inside a detector.'),
)
UNKNOWN_INPUT = 'unknown-input'

# The one description of ``toolSpec`` used by every reviewer/synthesis prompt.
TOOL_SPEC_FORMAT = (
    '"toolSpec": {"inputs": ["<exact input name>", ...], "output": "<what it returns>", "whyToolsLack": "<why no '
    'current tool measures it>"}. "inputs" is a JSON list with one name per item, not prose. Use the exact '
    'detector-context field names (' + ', '.join(sorted(SUPPORTED_INPUTS)) + '; postFall = goals, moves left, obstacle '
    'layers and specials after the known fall, and what a created rocket/TNT hits next turn). If the measurement needs anything '
    'else, list that too: by its documented not-provided id (' + ', '.join(u[0] for u in UNSUPPORTED_INPUTS)
    + ') or as a short plain description of the missing engine evidence. It is then recorded as a missing sensor. '
    'Never invent a field name: an unknown name is treated as missing, not as available'
)


def _norm(text):
    return ' '.join(re.findall(r'[a-z0-9]+', str(text or '').lower()))


def _words(text):
    """Split code-style names into words, so ``refillColours`` reads like "refill colours"."""
    return re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', str(text or '')).replace('_', ' ')


# --- toolSpec -------------------------------------------------------------------------

def normalize_tool_spec(spec):
    """One internal form for both accepted ``inputs`` forms (list of names, or text). Idempotent.

    A list becomes ``inputs`` text plus the original names in ``inputFields``, so
    the schema survives. A malformed list is never repaired: ``inputs`` becomes
    ``[]`` with the reason in ``inputsProblem``, and the spec stays invalid.
    """
    if not isinstance(spec, dict) or 'inputs' not in spec:
        return spec
    raw = spec['inputs']
    out = {k: v for k, v in spec.items() if k not in ('inputFields', 'inputsProblem')}
    if isinstance(raw, str):
        fields = spec.get('inputFields')
        if isinstance(fields, list) and fields and all(isinstance(f, str) for f in fields) \
                and ', '.join(fields) == raw:
            out['inputFields'] = list(fields)
        return out
    problem = None
    if not isinstance(raw, list):
        problem = 'inputs must be a list of names or text.'
    elif not raw:
        stated = spec.get('inputsProblem')
        problem = stated if isinstance(stated, str) and stated else 'inputs is empty.'
    elif len(raw) > MAX_SPEC_INPUTS:
        problem = f'inputs lists {len(raw)} items (at most {MAX_SPEC_INPUTS}).'
    elif any(not isinstance(i, str) or not i.strip() or len(i) > MAX_INPUT_CHARS for i in raw):
        problem = f'every inputs item must be a non-empty name of at most {MAX_INPUT_CHARS} characters.'
    if problem:
        return {**out, 'inputs': [], 'inputsProblem': problem}
    names = list(dict.fromkeys(i.strip() for i in raw))
    return {**out, 'inputs': ', '.join(names), 'inputFields': names}


def spec_problems(spec):
    """toolSpec fields that are missing or not meaningful text, after normalization."""
    spec = normalize_tool_spec(spec)
    if not isinstance(spec, dict):
        return list(SPEC_FIELDS)
    return [k for k in SPEC_FIELDS if not isinstance(spec.get(k), str) or len(spec[k].strip()) < MIN_SPEC_CHARS]


def spec_inputs(spec):
    """What ``map_inputs`` reads: the named fields when given as a list, else the text."""
    spec = normalize_tool_spec(spec) if isinstance(spec, dict) else {}
    return spec.get('inputFields') or spec.get('inputs') or ''


def spec_fingerprint(summary, tool_spec):
    """Stable fingerprint of a tool request (name excluded, so a rename is still a duplicate)."""
    tool_spec = normalize_tool_spec(tool_spec) or {}
    body = {'summary': _norm(summary), 'toolSpec': {k: _norm(tool_spec.get(k)) for k in SPEC_FIELDS}}
    return 'spec:' + hashlib.sha256(json.dumps(body, sort_keys=True).encode('utf8')).hexdigest()[:24]


# camelCase or snake_case names
_CODE_NAME = re.compile(r'\b(?:[a-z][a-z0-9]*(?:[A-Z][A-Za-z0-9]*)+|[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)\b')


def map_inputs(inputs):
    """``(supported fields, missing items)`` for a spec's inputs: a list of names or free text.

    Exact context fields are supported. Documented not-provided ids or phrases are
    missing, and so is every code-style name (or one-word list item) the context
    does not have (``unknown-input``): an invented field never counts as provided.
    """
    def field(name):
        """The context field that holds ``name``, or None for a name that does not exist."""
        return (name if name in SUPPORTED_INPUTS else 'opportunities' if name in NESTED_FIELDS
                else 'postFall' if name in POST_FALL_FIELDS else None)

    listed = isinstance(inputs, (list, tuple))
    supported, documented, unknown = set(), {}, []
    for item in ([str(i).strip() for i in inputs] if listed else [str(inputs or '')]):
        rest, invented = item, []
        exact = field(item)
        provided = POST_FALL_PROVIDES if re.search(SUPPORTED_INPUTS['postFall'], item, re.I) else ()
        for name in dict.fromkeys(_CODE_NAME.findall(item)):
            if field(name):
                supported.add(field(name))
                rest = re.sub(rf'\b{name}\b', ' ', rest)
            else:
                invented.append(name)
        is_documented = False
        for name, pattern, why in UNSUPPORTED_INPUTS:
            match = re.search(re.escape(name), item, re.I) or re.search(pattern, _words(rest), re.I)
            if match and name not in provided:
                is_documented = True
                documented.setdefault(name, {'input': name, 'matched': match.group(0).strip(), 'why': why})
        if exact:
            supported.add(exact)
            continue
        if invented:
            if not is_documented:
                unknown += invented
            continue  # words of an unavailable name must not count as a provided field
        if listed and is_documented:
            continue
        matched = {key for key, pattern in SUPPORTED_INPUTS.items() if re.search(pattern, rest, re.I)}
        if listed and (len(item.split()) < 2 or not matched) and rest == item:
            unknown.append(item)
        else:
            supported |= matched
    missing = [documented[name] for name, _, _ in UNSUPPORTED_INPUTS if name in documented]
    missing += [{'input': UNKNOWN_INPUT, 'matched': name[:160],
                 'why': 'Not a field of the detector context and not a documented missing input.'}
                for name in dict.fromkeys(unknown)]
    return sorted(supported), missing


# --- missing-sensor records -------------------------------------------------------------

MISSING_SENSORS_FILE = 'missing-sensors.json'
MISSING, OFFLINE = 'missing', 'available-offline'

# Canonical sensors: id, pattern over the stated request, status, why, next step.
# Specific engine gaps come first; the documented context gaps follow.
_ENGINE_SENSORS = (
    ('propeller-random-target', r'propeller|paper\s*plane', MISSING,
     'Match3.target() draws the propeller\'s remote cell with rng.choice, so the settled board after the move is not '
     'determined by the visible state.',
     'Add a factual sensor for the propeller\'s certain part only: its neighbour cells and the eligible target set. '
     'Do not report a chosen target or a projected board.'),
    ('light-ball-effect', r'light[\s-]*ball|colou?r[\s-]*ball|disco', MISSING,
     'A light ball depends on colour counts, and its combinations convert tiles to randomly oriented rockets.',
     'Add a sensor for the deterministic case only (light ball swapped with a normal tile: the cells of that colour); '
     'keep random conversions unsupported.'),
    ('hidden-curtain-cells', r'curtain|hidden\s+cells?', MISSING,
     'Cells behind a closed curtain are not observable.',
     'Nothing to add before the curtain opens; a tool must not depend on these cells.'),
    ('turtle-grouped-column-projection', r'turtle|grouped[\s-]*column|multi-?cell\s+column', OFFLINE,
     'structural_setup_context reports turtle/grouped-column boards as unsupported.',
     'Use Match3Features.known_gravity_context for training evidence. Feeding it to llm-v2 at play time is a separate '
     'reviewed change with a POLICY_ID increment.'),
)
_NEXT_STEPS = {
    'engine-chain-activation-trace': 'Add a read-only engine trace listing each activation in order (kind, cell, '
                                     'trigger, cells hit), tested against Match3.step, and expose it as a context field.',
    'refill-colours': 'None: refills are random by design. Reformulate the tool without refill colours.',
    'random-or-colour-dependent-effects': 'Split the request into its deterministic part (certain cells) and the '
                                          'random part, which stays unsupported.',
    'goals-and-move-budget': 'postFall gives the goals and moves left after the known fall. For another moment, add a '
                             'read-only sensor with tests.',
    'obstacle-layers': 'postFall gives obstacle types, cells and layers after the known fall. For another moment, add '
                       'a read-only sensor with tests.',
    'multi-move-lookahead': 'Reduce the tool to one action plus one follow-up, or specify a separate bounded planner.',
    'rollout-outcomes': 'None for detectors: use training-time simulation evidence instead.',
}
_UNKNOWN_STEP = ('Decide what this input means in engine terms. Then either rewrite the request with existing context '
                 'fields or specify a new read-only sensor with tests.')
_PLACEHOLDERS = ('positive-example',)  # answers about evidence, not about a sensor


def canonical_sensor(text):
    """``(id, status, why, nextStep)`` for a stated missing input."""
    text = str(text or '').strip()
    table = list(_ENGINE_SENSORS) + [(i, p, MISSING, why, _NEXT_STEPS[i]) for i, p, why in UNSUPPORTED_INPUTS]
    # The setup context's own wording for an unsupported chain or combo ("... random or color-dependent effect").
    random_id = 'random-or-colour-dependent-effects'
    if re.search(r'random or colou?r-dependent', text, re.I):
        text = random_id
    for sensor, _, status, why, step in table:
        if text.lower() == sensor:
            return sensor, status, why, step
    for sensor, pattern, status, why, step in table:
        if re.search(pattern, _words(text), re.I):
            return sensor, status, why, step
    slug = '-'.join(_norm(text).split()[:8]) or 'unnamed'
    return f'unknown:{slug}', MISSING, 'No context field, documented gap or known engine fact matches it.', _UNKNOWN_STEP


def merge_missing_sensors(requests):
    """Group ``{'input', 'matched', 'requestedBy', 'detail', 'refs'}`` requests by canonical sensor."""
    sensors = {}
    for request in requests:
        stated = request['input']
        if stated in _PLACEHOLDERS:
            continue
        subject = request.get('matched') if stated in (UNKNOWN_INPUT, 'unmapped') else stated
        sensor, status, why, step = canonical_sensor(subject)
        entry = sensors.setdefault(sensor, {'sensor': sensor, 'status': status, 'why': why, 'nextStep': step,
                                            'statedAs': [], 'requestedBy': []})
        words = str(request.get('matched') or stated)[:200]
        if words not in entry['statedAs']:
            entry['statedAs'].append(words)
        source = {'source': request['requestedBy'], 'detail': request.get('detail'),
                  'evidenceRefs': request.get('refs') or []}
        if source not in entry['requestedBy']:
            entry['requestedBy'].append(source)
    # Asked-for sensors first; contexts that merely happened to be unsupported last.
    asked = lambda s: any(r['source'] != 'unsupported-context' for r in s['requestedBy'])  # noqa: E731
    return sorted(sensors.values(), key=lambda s: (s['status'] != MISSING, not asked(s), s['sensor']))


# --- missing-measurement requests (Player, blind arms, Strategy Generator) ---------------

MEASUREMENT_KIND = 'missing-measurement'
MEASUREMENTS_FILE = 'measurement-requests.json'
MAX_MEASUREMENT_HINTS = 6


def measurement_request(request, source, *, step, ref=None):
    """One recorded ``missingMeasurement`` with who asked and where; None when there is none."""
    if not request:
        return None
    return {'source': source, 'step': step, **({'ref': ref} if ref else {}),
            **{k: request.get(k) for k in ('need', 'why', 'actionId', 'action', 'strategy', 'boardFingerprint')}}


def measurement_hints(requests):
    """Requests grouped by what they need, as optional hints for the episode Tool Author call."""
    groups = {}
    for request in requests:
        groups.setdefault(_norm(request['need']), []).append(request)
    hints = []
    for group in sorted(groups.values(), key=len, reverse=True)[:MAX_MEASUREMENT_HINTS]:
        hints.append({'candidate': f'm{len(hints) + 1:02d}', 'kind': MEASUREMENT_KIND, 'need': group[0]['need'],
                      'why': group[0]['why'],
                      'requestedAt': [{k: r[k] for k in ('source', 'step', 'ref', 'actionId', 'action', 'strategy',
                                                         'boardFingerprint') if r.get(k) is not None}
                                      for r in group[:4]]})
    return hints


def measurement_sensors(requests):
    """Missing-sensor requests for needs the detector context cannot serve (free text, read conservatively)."""
    out = []
    for request in requests:
        supported, missing = map_inputs(request['need'])
        if not missing and not supported:
            missing = [{'input': 'unmapped', 'matched': request['need'][:160]}]
        out += [{'input': item['input'], 'matched': item.get('matched'), 'requestedBy': request['source'],
                 'detail': f'missing measurement: {request["need"]}',
                 'refs': [{k: request[k] for k in ('ref', 'step', 'actionId', 'strategy') if request.get(k) is not None}]}
                for item in missing]
    return out


def _record_requests(directory):
    record = paired.read_json(directory / 'record.json') or {}
    episode = record.get('kind') == 'episode'
    by = 'episode-tool-author' if episode else 'reviewer-tool-request'
    refs = (record.get('answer') or {}).get('evidenceRefs') or (
        [] if episode else [{'candidate': record.get('candidate'), 'step': record.get('step')}])
    for item in record.get('missingInputs') or []:
        if item['input'] != 'supported-decision-context':  # its contexts are listed below with their own reason
            yield {'input': item['input'], 'matched': item.get('matched'), 'requestedBy': by,
                   'detail': f'{record.get("name")}: {record.get("outcome")}', 'refs': refs}
    contexts = paired.read_json(directory / 'contexts.json') or [
        {'id': c['id'], 'step': record.get('step'), 'context': c} for c in record.get('contexts') or []]
    blocked = {}
    for item in contexts:
        context = item.get('context') or {}
        if not context.get('supported'):
            reason = str(context.get('missingInput') or context.get('reason') or 'unsupported context')
            blocked.setdefault(reason, []).append(
                {**{k: item[k] for k in ('ref', 'step') if item.get(k) is not None}, 'contextRef': item['id']})
    for reason, where in blocked.items():
        yield {'input': reason, 'matched': None, 'requestedBy': 'unsupported-context',
               'detail': f'{record.get("name")}: context unavailable', 'refs': where}


def write_missing_sensors(run_root, *, extra=()):
    """Write ``<run>/missing-sensors.json`` from the run's Tool Author records plus ``extra`` requests."""
    run_root = Path(run_root)
    requests = list(extra)
    for path in sorted((run_root / 'tool-authoring').glob('*/record.json')):
        requests += _record_requests(path.parent)
    sensors = merge_missing_sensors(requests)
    paired.write_json(run_root / MISSING_SENSORS_FILE, {
        'createdUtc': paired.utc(), 'sensors': sensors,
        'note': 'Work items for a human: inputs that a requested tool or its evidence needed and the detector context '
                'does not have. Nothing was approximated or implemented from this list.'})
    return sensors
