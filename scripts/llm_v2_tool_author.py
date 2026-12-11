#!/usr/bin/env python3
"""Conditional Tool Author for V2 learning runs (helpers; no model call here).

When a Strategy Reviewer's ``propose-detector`` is a genuinely novel tool with a
well-formed ``toolSpec``, the learning orchestrator (``llm_v2_learn.py``, stage
``author``) asks an independently configured Tool Author model to implement it as
ONE pure ``detect(context)`` over the structural setup context, with requested
positive and near-negative fixtures. This module decides eligibility, builds the
exact evidence packet and prompt, and parses the reply:

* ``eligibility`` -- no call for duplicate, case-only/restated, missing, invalid
  or unsupported specs. The spec's ``inputs`` are matched against what the
  detector context provides (``SUPPORTED_INPUTS``) and against documented inputs
  it does NOT provide (``UNSUPPORTED_INPUTS``, e.g. an engine trace of chained
  activations). Unsupported or unmappable inputs are recorded, never fabricated.
* ``decision_contexts`` -- the real structural contexts of the reviewed move,
  the logged move and the reviewed alternatives on the replayed board.
* ``build_prompt`` / ``parse_response`` -- reuse ``detector_codegen``'s source
  requirements and ``parse_generation``; the caller applies the AST gate.

Generated source is NEVER executed or imported here or in the learning run, and
never promoted automatically. ``llm_v2_training.py --stage-authored`` is the
explicit, reviewed handoff into the normal ``--validate`` / ``--promote`` flow.
"""
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.helpers import Match3Features  # noqa: E402
from agents.match3.llm_v2 import tools  # noqa: E402
from agents.match3.llm_common import detector_codegen as codegen  # noqa: E402

AUTHOR_MODEL = 'claude-opus-5-5'
AUTHOR_EFFORT = 'medium'
AUTHOR_TIMEOUT = 300
RECORD_SCHEMA = 1
PACKET_MARKER = '\n\nTOOL_AUTHOR_PACKET\n'
SPEC_FIELDS = ('inputs', 'output', 'whyToolsLack')
MIN_SPEC_CHARS = 8
MAX_ALTERNATIVE_CONTEXTS = 2
MAX_FIXTURES = 8

# Outcomes. ``CALLED`` outcomes spent one author call; the rest spent none.
CALLED = ('authored', 'gate-rejected', 'invalid-response', 'declined-unsupported', 'author-error')
SKIPS = ('skipped-unreviewed', 'skipped-duplicate', 'skipped-not-novel', 'skipped-missing-spec',
         'skipped-invalid-spec', 'skipped-unsupported-input', 'skipped-missing-input',
         'skipped-duplicate-spec', 'skipped-unsupported-context', 'skipped-disabled', 'skipped-no-model',
         'skipped-budget')
# Records redone when an unfinished author stage is re-entered (all others are reused).
RETRY_ON_RESUME = (None, 'calling', 'author-error', 'skipped-budget', 'skipped-no-model')

# What the detector context (``Match3Features.structural_setup_context``) provides,
# keyed by context field; matched against ``toolSpec.inputs`` (case-insensitive).
SUPPORTED_INPUTS = {
    'removedCells': r'remov|clear(?:ed|s)?\s+(?:cells?|tiles?)|cleared',
    'tileMovements': r'\bfall|\bfell|gravity|tile\s*movement|\bdrop',
    'knownBoard': r'board|colou?rs?\b|tiles?\b|grid|cells?\b|column|\brows?\b',
    'specials': r'special|rocket|bomb|tnt|power-?ups?',
    'opportunities': r'opportunit|creat|follow-?up|\bmatch',
    'knownCascadeWaves': r'cascade\s*waves?|wave\s*count',
}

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
     'The detector context has no goals or moves-left fields (the decision tools add them separately).'),
    ('obstacle-layers',
     r'obstacle\s+layers?|layer\s+counts?|remaining\s+layers|hit\s*points',
     'The detector context has no per-obstacle layer counts.'),
    ('multi-move-lookahead',
     r'(?:two|2|three|3|several|multiple)\s+(?:moves|turns)\s+ahead|multi-?move|look-?ahead|sequence\s+of\s+moves',
     'One context covers one action and at most one follow-up action.'),
    ('rollout-outcomes',
     r'rollouts?|simulat|sampled\s+outcomes?|expected\s+value',
     'Rollouts are training-only and must not run inside a detector.'),
)

TASK = (
    "You are the Tool Author for an offline Match-3 learning run. A Strategy Reviewer found a capability the "
    "decision model's tools lack and specified it as TOOL_SPEC. Implement it as ONE pure detector over the "
    "structural setup context, grounded in the exact decision evidence in the packet. Do not invent inputs: if "
    "the capability needs anything the context contract does not contain (for example an engine trace of chained "
    "activations, refill colours, goals or moves left), do NOT approximate it; return only "
    '{"unsupported": "<one sentence>", "missingInputs": ["<input>", ...]}.\n\n'
    + codegen.SOURCE_REQUIREMENTS +
    "FIXTURES: return at least one POSITIVE fixture (expectCount >= 1: the capability must fire) and at least one "
    "NEAR-NEGATIVE fixture (expectCount 0: a structurally similar context in which it must NOT fire). Each fixture "
    'is {"name": "<snake_case>", "role": "positive|near-negative", "contextRef": "<id from CONTEXTS>" OR '
    '"context": {<complete context dict>}, "expectCount": <int>}. Prefer contextRef; an inline context should be a '
    "minimal edit of a provided one. Fixtures are not executed now; a human validates them later.\n\n"
    "Return a SINGLE JSON object and nothing else:\n"
    '{"name": "<the requested name>", "description": "<one line>", "applicability": "<when it is relevant>", '
    '"source": "<python source defining detect(context)>", "fixtures": [...]}'
)


def _norm(text):
    return ' '.join(re.findall(r'[a-z0-9]+', str(text or '').lower()))


def spec_fingerprint(summary, tool_spec):
    """Stable fingerprint of a tool request (name excluded, so a rename is still a duplicate)."""
    body = {'summary': _norm(summary), 'toolSpec': {k: _norm((tool_spec or {}).get(k)) for k in SPEC_FIELDS}}
    return 'spec:' + hashlib.sha256(json.dumps(body, sort_keys=True).encode('utf8')).hexdigest()[:24]


def map_inputs(text):
    """``(supported keys, unsupported items)`` the spec's inputs text refers to."""
    text = str(text or '')
    supported = sorted(key for key, pattern in SUPPORTED_INPUTS.items() if re.search(pattern, text, re.I))
    unsupported = []
    for name, pattern, why in UNSUPPORTED_INPUTS:
        match = re.search(pattern, text, re.I)
        if match:
            unsupported.append({'input': name, 'matched': match.group(0), 'why': why})
    return supported, unsupported


def eligibility(candidate, proposal, *, known_fingerprints=()):
    """Decide (without any call) whether a reviewed tool proposal may go to the Tool Author.

    Returns ``{'eligible', 'outcome', 'reason', 'checks', 'specFingerprint',
    'supportedInputs', 'missingInputs'}``; ``outcome`` is ``None`` when eligible.
    """
    checks = []

    def check(name, passed, detail):
        checks.append({'check': name, 'passed': bool(passed), 'detail': detail})
        return passed

    def out(outcome, reason, **extra):
        return {'eligible': outcome is None, 'outcome': outcome, 'reason': reason, 'checks': checks,
                'specFingerprint': extra.get('fingerprint'), 'supportedInputs': extra.get('supported', []),
                'missingInputs': extra.get('missing', [])}

    novelty = candidate.get('novelty') or {}
    if not check('validated-review', candidate.get('reviewSource') == 'model-second-stage'
                 and candidate.get('status') in ('retained-for-review', 'rejected-duplicate'),
                 f'Candidate status {candidate.get("status")!r}, review source {candidate.get("reviewSource")!r}.'):
        return out('skipped-unreviewed', 'Only a validated model review can request a tool.')
    if not check('not-duplicate', novelty.get('decision') == 'new-tool',
                 f'Novelty decision {novelty.get("decision")!r}.'):
        return out('skipped-duplicate', 'The tool proposal duplicates an existing tool, detector or retained proposal.')
    reviewer = novelty.get('reviewerDecision')
    if not check('reviewer-says-new-tool', reviewer == 'new-tool' and bool(str(novelty.get('newClaim') or '').strip()),
                 f'Reviewer novelty {reviewer!r}; new claim {"stated" if novelty.get("newClaim") else "missing"}.'):
        return out('skipped-not-novel', 'The reviewer did not state a new-tool novelty decision with a new claim '
                                        f'(stated {reviewer or "nothing"}); case-only, restated or unstated '
                                        'proposals are not authored.')
    spec = proposal.get('toolSpec')
    if not check('spec-present', isinstance(spec, dict) and spec, 'toolSpec present.' if spec else 'No toolSpec.'):
        return out('skipped-missing-spec', 'The proposal has no toolSpec (inputs, output, whyToolsLack).')
    bad = [k for k in SPEC_FIELDS if not isinstance(spec.get(k), str) or len(spec[k].strip()) < MIN_SPEC_CHARS]
    if not check('spec-well-formed', not bad, f'Fields missing, non-text or shorter than {MIN_SPEC_CHARS} chars: '
                                              f'{bad}.' if bad else 'inputs, output and whyToolsLack are text.'):
        return out('skipped-invalid-spec', f'toolSpec fields {bad} are missing or not meaningful text.')
    name = candidate.get('detector') or ''
    if not check('name-identifier', name.isidentifier(), f'Name {name!r}.'):
        return out('skipped-invalid-spec', f'Detector name {name!r} is not an identifier.')
    fingerprint = spec_fingerprint(proposal.get('summary'), spec)
    supported, unsupported = map_inputs(spec['inputs'])
    if not check('inputs-supported', not unsupported,
                 'Unsupported inputs: ' + ', '.join(f'{u["input"]} ("{u["matched"]}")' for u in unsupported)
                 if unsupported else 'No documented unsupported input requested.'):
        return out('skipped-unsupported-input', 'The spec needs inputs the detector context cannot provide: '
                   + '; '.join(f'{u["input"]}: {u["why"]}' for u in unsupported), fingerprint=fingerprint,
                   supported=supported, missing=unsupported)
    if not check('inputs-mapped', supported, f'Context fields matched: {supported}.' if supported
                 else 'toolSpec.inputs names nothing the detector context provides.'):
        return out('skipped-missing-input', 'toolSpec.inputs maps to no detector-context field; the needed input is '
                                            'unknown or missing.', fingerprint=fingerprint,
                   missing=[{'input': 'unmapped', 'matched': spec['inputs'][:160],
                             'why': 'No field of the structural setup context matches the stated inputs.'}])
    known = dict(known_fingerprints)
    if not check('spec-not-authored-before', fingerprint not in known,
                 f'Same spec already sent to the Tool Author by {known[fingerprint]}.' if fingerprint in known
                 else 'Spec fingerprint not seen in this run or its provenance chain.'):
        return out('skipped-duplicate-spec', f'An identical spec was already authored ({known[fingerprint]}).',
                   fingerprint=fingerprint, supported=supported)
    return out(None, 'Validated, novel and supported by the detector context.', fingerprint=fingerprint,
               supported=supported)


def _json_safe(value):
    return json.loads(json.dumps(value, default=str))


def decision_contexts(env, report):
    """Structural contexts on the replayed board: reviewed move, logged move, alternatives."""
    sensor = Match3Features(env)
    key = lambda a: json.dumps(a, sort_keys=True)  # noqa: E731
    wanted = []
    revealed = (report.get('reveal') or {}).get('recordedAction')
    blind = (report.get('stage1Blind') or {}).get('action')
    if revealed is not None:
        wanted.append(('decision', 'reviewed move (revealed: human-preferred or logged)', revealed))
    if blind is not None and (revealed is None or key(blind) != key(revealed)):
        label = ('the agent\'s blind memory-arm move (paired review)' if (report.get('stage1Blind') or {})
                 .get('pairedArm') else 'the agent\'s logged move')
        wanted.append(('decision' if revealed is None else 'logged', label, blind))
    alternatives = [c['action'] for c in report.get('candidates') or [] if c.get('role') == 'alternative']
    for number, action in enumerate(alternatives[:MAX_ALTERNATIVE_CONTEXTS], 1):
        wanted.append((f'alternative-{number}', 'reviewed alternative move', action))
    out = []
    for context_id, role, action in wanted:
        try:
            context = _json_safe(sensor.structural_setup_context(action))
        except ValueError as exc:
            context = {'supported': False, 'reason': f'context failed: {exc}', 'opportunities': []}
        out.append({'id': context_id, 'role': role, 'action': action, 'context': context})
    return out, _json_safe(tools.board_summary(sensor))


def build_prompt(*, name, candidate, proposal, final, decision, contexts, board, existing_tools, supported_inputs):
    """The exact Tool Author prompt: task + one JSON packet after a fixed marker."""
    novelty = candidate.get('novelty') or {}
    decision_context = next(c['context'] for c in contexts if c['id'] == 'decision')
    packet = {
        'REQUEST': {'name': name, 'candidate': candidate['id'], 'step': candidate['step'],
                    'decisionType': candidate.get('decisionType')},
        'TOOL_SPEC': {'summary': proposal.get('summary'), 'toolSpec': proposal.get('toolSpec'),
                      'newClaim': novelty.get('newClaim'), 'closestExisting': novelty.get('closestExisting'),
                      'reviewerEvidence': novelty.get('reviewerEvidence')},
        'DECISION_EVIDENCE': {'signals': decision.get('signals'), 'humanNote': decision.get('humanNote'),
                              'recordedAction': decision.get('recordedAction'),
                              'blindAction': decision.get('blindAction'),
                              'blindRationale': decision.get('blindRationale'),
                              'verdict': final.get('verdict'), 'applicability': final.get('applicability'),
                              'decisionImpact': final.get('decisionImpact'), 'exceptions': final.get('exceptions'),
                              'board': board},
        'CONTEXT_SCHEMA': {'contract': codegen.CONTEXT_CONTRACT, 'keys': sorted(decision_context),
                           'specInputsMapTo': supported_inputs,
                           'notProvided': [{'input': n, 'why': w} for n, _, w in UNSUPPORTED_INPUTS]},
        'CONTEXTS': contexts,
        'EXISTING_TOOLS': existing_tools,
        'FIXTURE_REQUEST': {'positive': '>= 1 (expectCount >= 1)', 'nearNegative': '>= 1 (expectCount 0)',
                            'contextIds': [c['id'] for c in contexts], 'max': MAX_FIXTURES},
    }
    return TASK + PACKET_MARKER + json.dumps(packet, separators=(',', ':'), default=str)


def read_packet(prompt_text):
    return json.loads(prompt_text.rsplit(PACKET_MARKER, 1)[1])


def _fixtures(raw_fixtures, contexts):
    by_id = {c['id']: c['context'] for c in contexts}
    if not isinstance(raw_fixtures, list) or not 2 <= len(raw_fixtures) <= MAX_FIXTURES:
        raise ValueError(f'"fixtures" must be a list of 2..{MAX_FIXTURES} fixtures.')
    out, names = [], set()
    for item in raw_fixtures:
        if not isinstance(item, dict):
            raise ValueError('Each fixture must be an object.')
        name, role, count = item.get('name'), item.get('role'), item.get('expectCount')
        if not isinstance(name, str) or not name.isidentifier() or name in names:
            raise ValueError(f'Fixture name {name!r} must be a unique identifier.')
        if role not in ('positive', 'near-negative'):
            raise ValueError(f'Fixture {name}: role must be positive or near-negative.')
        if type(count) is not int or (role == 'positive' and count < 1) or (role == 'near-negative' and count != 0):
            raise ValueError(f'Fixture {name}: expectCount must be >= 1 for positive and 0 for near-negative.')
        ref, inline = item.get('contextRef'), item.get('context')
        if (ref is None) == (inline is None):
            raise ValueError(f'Fixture {name}: give exactly one of contextRef or context.')
        if ref is not None and ref not in by_id:
            raise ValueError(f'Fixture {name}: unknown contextRef {ref!r}.')
        if inline is not None and (not isinstance(inline, dict) or 'supported' not in inline):
            raise ValueError(f'Fixture {name}: an inline context must be a context dict with "supported".')
        fixture = {'name': name, 'role': role, 'expectCount': count, 'contextRef': ref,
                   'context': copy.deepcopy(by_id[ref]) if ref is not None else _json_safe(inline)}
        if type(item.get('expectDistinctReach')) is int:
            fixture['expectDistinctReach'] = item['expectDistinctReach']
        names.add(name)
        out.append(fixture)
    roles = {f['role'] for f in out}
    if roles != {'positive', 'near-negative'}:
        raise ValueError('Fixtures need at least one positive and one near-negative example.')
    return out


def parse_response(raw, contexts):
    """``{'declined': ...}`` or the parsed generation + validated fixtures. Raises ValueError."""
    try:
        obj = codegen.extract_json(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f'Unparseable Tool Author output: {exc}')
    if isinstance(obj, dict) and 'unsupported' in obj and 'source' not in obj:
        missing = obj.get('missingInputs')
        return {'declined': True, 'reason': str(obj.get('unsupported'))[:600],
                'missingInputs': [str(m)[:160] for m in missing][:8] if isinstance(missing, list) else []}
    parsed = codegen.parse_generation(raw)
    parsed['fixtures'] = _fixtures(obj.get('fixtures'), contexts)
    parsed['declined'] = False
    return parsed


class FakeToolAuthor:
    """Offline stand-in: a small honest detector (new opportunities) with fixtures from the packet."""

    SOURCE = ('def detect(context):\n'
              '    if not context.get("supported"):\n'
              '        return []\n'
              '    before = [(o.get("type"), o.get("position")) for o in context.get("beforeOpportunities") or []]\n'
              '    found = []\n'
              '    for o in context.get("opportunities") or []:\n'
              '        position = o.get("position")\n'
              '        if (o.get("type"), position) in before or not isinstance(position, list) or len(position) != 2:\n'
              '            continue\n'
              '        found.append({"type": str(o.get("type")), "position": [position[0], position[1]]})\n'
              '    return found\n')

    def __init__(self, model='fake-tool-author'):
        self._model = model
        self.prompts = []

    def config(self):
        return {'adapter': 'fake', 'model': self._model, 'timeoutSeconds': 1, 'effort': AUTHOR_EFFORT}

    @staticmethod
    def _new(context):
        before = [(o.get('type'), o.get('position')) for o in context.get('beforeOpportunities') or []]
        return [o for o in context.get('opportunities') or [] if (o.get('type'), o.get('position')) not in before]

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        packet = read_packet(prompt_text)
        positive = next((c for c in packet['CONTEXTS'] if c['context'].get('supported') and self._new(c['context'])),
                        None)
        if positive is None:
            reply = {'unsupported': 'No provided context contains a positive example.',
                     'missingInputs': ['positive-example']}
        else:
            negative = dict(positive['context'], opportunities=positive['context'].get('beforeOpportunities') or [])
            reply = {'name': packet['REQUEST']['name'], 'description': 'Offline fake: new opportunities.',
                     'applicability': 'Offline pipeline check only.', 'source': self.SOURCE,
                     'fixtures': [{'name': 'positive_case', 'role': 'positive', 'contextRef': positive['id'],
                                   'expectCount': len(self._new(positive['context']))},
                                  {'name': 'no_new_opportunity', 'role': 'near-negative', 'context': negative,
                                   'expectCount': 0}]}
        return {'text': json.dumps(reply), 'model': self._model, 'durationMs': 1, 'cliDurationMs': None,
                'costUsd': None, 'raw': {}}
