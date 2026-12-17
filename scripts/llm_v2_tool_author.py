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
  requirements and ``parse_generation``; the caller applies the AST gate
  (``gated_source_fields``: the allowlist gate for model-written code).

Both prompts also carry ``ENGINE_SOURCE`` (the fixed read-only excerpts of
``llm_v2_engine_source``; a reply cannot ask for more), the ``postFall`` engine
facts in every context, and ``REUSABLE_HELPERS`` (helper functions of approved
detectors, as text to copy). The author may add its own pure helper functions.

Independently of any reviewer request, the same stage makes ONE episode-level
call per completed learning episode (``pick_episode_steps`` / ``episode_evidence``
/ ``build_episode_prompt`` / ``parse_episode_response``): bounded factual
evidence from representative steps of different decision types (move
references, compact tool evidence, observed results, real structural contexts),
the current tool catalog and context schema, plus optional reviewer hints. The
author answers a structured ``no-tool`` / ``unsupported`` or a grounded tool
with code and fixtures, which goes through the same AST gate and handoff.
Human-reason discovery (``llm_v2_discover.py``) makes the same call over its
restored human boards (``human_case_evidence``); both use ``run_episode_author``.

Generated source is NEVER executed or imported here or in the learning run, and
never promoted automatically. ``llm_v2_training.py --stage-authored`` is the
explicit, reviewed handoff into the normal ``--validate`` / ``--promote`` flow.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.helpers import Match3Features  # noqa: E402
from agents.match3.llm_v2 import activated, overlays, plugins, tools  # noqa: E402
from agents.match3.llm_common import detector_codegen as codegen, detector_gate as codegen_gate  # noqa: E402
from agents.match3.llm_common.model import ModelError  # noqa: E402
import llm_v2_engine_source as engine_source  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
# Input rules shared with the review prompts and validators (re-exported under their historical names).
from llm_v2_tool_spec import (MIN_SPEC_CHARS, SPEC_FIELDS, SUPPORTED_INPUTS, UNSUPPORTED_INPUTS,  # noqa: E402,F401
                              map_inputs, normalize_tool_spec, spec_fingerprint, spec_inputs, spec_problems)

AUTHOR_MODEL = 'claude-opus-5-5'
AUTHOR_EFFORT = 'medium'
AUTHOR_TIMEOUT = 300
RECORD_SCHEMA = 1
PACKET_MARKER = '\n\nTOOL_AUTHOR_PACKET\n'
MAX_ALTERNATIVE_CONTEXTS = 2
MAX_FIXTURES = 8
MAX_REUSABLE_HELPERS = 12

# Episode-level inference (one independent call per completed learning episode).
EPISODE_KIND = 'episode'
MAX_EPISODE_STEPS = 6
MAX_EPISODE_SHORTLIST = 4
MAX_EVIDENCE_REFS = 8
MAX_OBSERVED_CHARS = 900

# Outcomes. ``CALLED`` outcomes spent one author call; the rest spent none.
# ``no-tool`` is the episode author's structured "nothing materially missing".
CALLED = ('authored', 'gate-rejected', 'invalid-response', 'declined-unsupported', 'no-tool', 'author-error')
SKIPS = ('skipped-unreviewed', 'skipped-duplicate', 'skipped-not-novel', 'skipped-missing-spec',
         'skipped-invalid-spec', 'skipped-unsupported-input', 'skipped-missing-input',
         'skipped-duplicate-spec', 'skipped-unsupported-context', 'skipped-disabled', 'skipped-no-model',
         'skipped-budget', 'skipped-no-evidence', 'skipped-duplicate-episode')
# Records redone when an unfinished author stage is re-entered (all others are reused).
RETRY_ON_RESUME = (None, 'calling', 'author-error', 'skipped-budget', 'skipped-no-model')

PROJECTION_NOTE = (
    "Contexts with a 'projection' key come from a training-only engine replay for turtle/grouped-column boards. At "
    "play time those boards still report supported=false, so a detector may read the same keys but must not depend "
    "on 'projection'. An unsupported context may name its 'missingInput'. During play a detector runs only for "
    "actions that open a focused setup (a formation one tile short that visible gravity or the move can complete), and "
    "'opportunities' then lists those setups only; every other action gets supported=false. A measurement that must "
    "fire for other actions has to use 'postFall'; without it, it stays silent during play."
)

POST_FALL_CONTRACT = (
    "context['postFall'] holds engine-measured facts after this move's known fall. During play it is there for EVERY "
    "legal action (only a detector whose source names 'postFall' gets it), on every board, also when "
    "context['supported'] is false; it has its OWN 'supported' (false with 'missingInput' for a random target, random "
    "conversions or a closed curtain). Keys: 'movesAfter' (int), 'goals' [{'type','remaining'}] still open, 'obstacles' "
    "{type: {'goal': bool, 'cells': [[row, col, layers]]}}, 'specials' [{'type','at','from','source'}] with source "
    "'kept'|'move'|'cascade'. A rocket or bomb that this move made also has 'activations': one entry per way to fire it "
    "NEXT turn, by a tap or one legal swap: {'action','firesAt' [row,col],'certainty','goalUnits' {goal type: units}, "
    "'hits' [{'type','goal','removed','damaged'}]}. These are engine results with covers, layers and chained specials "
    "included. Unknown refills can still change the board first. A detector over postFall checks "
    "context['postFall']['supported'] and may then return findings although context['supported'] is false. Give such "
    "a finding its own 'type' (for example 'created-rocket-fire'), never the type of a setup opportunity, and at most "
    "6 findings."
)
RUNTIME_RULES = (
    "RUNTIME. detect() is called separately for each legal action, on every turn, so it and its helpers must be efficient. "
    f"Activation stops any single call after {activated.MAX_LINES:,} traced Python events (each executed line, function "
    "call and return counts, in every loop pass), and a tool that is stopped is refused. This limits the work done, not "
    "the length of the source, and it will not be raised. Stay far below it on a full board:\n"
    "- Read the facts that the engine already measured in the context; do not compute them again.\n"
    "- Build each index you need more than once (for example a set of cells or a dict by cell) ONE time, before the "
    "loops, and pass it to the helpers.\n"
    "- Inside a loop over candidates, inspect only the cells the candidate can change. Never copy or scan the whole "
    "board per candidate.\n"
    "- Give every loop a small fixed bound, test cheap conditions first, and use early exits: return, break or continue "
    "as soon as the answer is known or enough findings exist.\n"
    "Example, only for a detector that looks for matches after a swap: read the two swapped cells through a small "
    "override instead of a copied board, and check only the lines and 2x2 squares that touch either swapped cell. Other "
    "detectors need no match search; apply the same idea to their own cells.\n"
)
CODE_RULES = (
    "Extra rules for this run (a static allowlist rejects everything else):\n"
    "- The module holds only function definitions and constants with immutable literal values.\n"
    "- You are encouraged to split the logic into small, reusable, pure top-level helper functions over plain data, "
    "each with a one-line docstring. REUSABLE_HELPERS lists reviewed ones; copy what you use, since nothing can be "
    "imported.\n"
    f"- Builtins: {', '.join(sorted(codegen_gate.SAFE_BUILTINS))}. No other builtin name may be used, not even as a "
    "variable or parameter name (for example type, id, input).\n"
    f"- Methods: {', '.join(sorted(codegen_gate.SAFE_METHODS))}. No other attribute access, no str.format.\n"
    "- No classes, decorators, yield, with, raise, global, match statements or annotations other than plain builtin "
    f"types. At most {codegen_gate.MAX_AUTHORED_CHARS} characters. Every loop must be bounded.\n"
    f"- {POST_FALL_CONTRACT}\n"
    f"{RUNTIME_RULES}\n"
)

# Conditional findings for links that wait on unknown refills or later moves (checked by llm_v2_activation).
CONDITIONAL_FIELDS, UNKNOWN_BASIS = tools.CONDITIONAL_FIELDS, tools.UNKNOWN_BASIS  # the player's view reads them
CONDITIONAL_GUIDANCE = (
    "CONDITIONAL MEASUREMENT. When a link depends on what cannot be known now (refill colours, a later move), measure "
    "what is visible and state the rest as a condition instead of dropping it: the visible prerequisites (cells, "
    "shape, blocker, a follow-up move legal now) and the hypothetical missing piece (which colour at which cell would "
    "complete it). Such a finding adds 'condition' (one line), 'missing' (for example {\"colour\": 3, \"cell\": [2, "
    "4]}), 'probability' and 'probabilityBasis'. 'probability' is a number from 0 to 1 only when known mechanics or a "
    "documented assumption justify it, and 'probabilityBasis' names it, for example 1/k when ENGINE_SOURCE shows "
    "that one specified refill cell gets a colour drawn uniformly from k colours (say which cell, what k is and that "
    "cascades are ignored). Otherwise 'probability' is null and 'probabilityBasis' is \"" + UNKNOWN_BASIS + "\": a "
    "possibility of unknown chance, which is not zero. It is the chance of that one condition, never of the whole plan. "
    "Keep measured facts (read from the context or postFall, including the engine's own 'certainty') apart: never put "
    "a conditional value into a measured field such as goalReach or obstacleReach."
)

# Shared by both author prompts: a tool measures links of a plan, it does not have to prove the plan.
LINK_GUIDANCE = (
    "A strategy may be a conditional plan over several moves (opportunity, blocker, preparation, continuation, "
    "payoff). A tool may measure ONE link of it from the context, for example whether this move removes or exposes "
    "a blocker or forms the shape a later move can use, and leave the rest unmeasured. It must not need a full "
    "multi-turn proof or refill colours, and it never reads or guesses a seeded future (count 0 means not found by "
    "this detector, not impossible); unsupported is only for a link whose own visible inputs the context lacks.\n"
    + CONDITIONAL_GUIDANCE + "\n\n"
)

TASK = (
    "You are the Tool Author for an offline Match-3 learning run. A Strategy Reviewer found a capability the "
    "decision model's tools lack and specified it as TOOL_SPEC. Implement it as ONE pure detector over the "
    "structural setup context, grounded in the exact decision evidence in the packet. ENGINE_SOURCE holds read-only "
    "excerpts of the real rules; you have no file access. Do not invent inputs: if "
    "the capability needs anything the context contract does not contain (for example an engine trace of chained "
    "activations or refill colours as known facts), do NOT approximate it (a link that only waits on unknown refills "
    "is a conditional finding, below); return only "
    '{"unsupported": "<one sentence>", "missingInputs": ["<input>", ...]}.\n\n'
    + LINK_GUIDANCE + codegen.SOURCE_REQUIREMENTS + CODE_RULES +
    "FIXTURES: return at least one POSITIVE fixture (expectCount >= 1: the capability must fire) and at least one "
    "NEAR-NEGATIVE fixture (expectCount 0: a structurally similar context in which it must NOT fire). Each fixture "
    'is {"name": "<snake_case>", "role": "positive|near-negative", "contextRef": "<id from CONTEXTS>" OR '
    '"context": {<complete context dict>}, "expectCount": <int>}. Prefer contextRef; an inline context should be a '
    "minimal edit of a provided one. Fixtures are not executed now; a human validates them later.\n\n"
    "Return a SINGLE JSON object and nothing else:\n"
    '{"name": "<the requested name>", "description": "<one line>", "applicability": "<when it is relevant>", '
    '"source": "<python source defining detect(context)>", "fixtures": [...]}'
)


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
    spec = normalize_tool_spec(proposal.get('toolSpec'))
    if not check('spec-present', isinstance(spec, dict) and spec, 'toolSpec present.' if spec else 'No toolSpec.'):
        return out('skipped-missing-spec', 'The proposal has no toolSpec (inputs, output, whyToolsLack).')
    bad = spec_problems(spec)
    if not check('spec-well-formed', not bad, f'Fields missing, non-text or shorter than {MIN_SPEC_CHARS} chars: '
                                              f'{bad}.' if bad else 'inputs, output and whyToolsLack are text.'):
        return out('skipped-invalid-spec', f'toolSpec fields {bad} are missing or not meaningful text.')
    name = candidate.get('detector') or ''
    if not check('name-identifier', name.isidentifier(), f'Name {name!r}.'):
        return out('skipped-invalid-spec', f'Detector name {name!r} is not an identifier.')
    fingerprint = spec_fingerprint(proposal.get('summary'), spec)
    supported, unsupported = map_inputs(spec_inputs(spec))
    if not check('inputs-supported', not unsupported,
                 'Unsupported inputs: ' + ', '.join(f'{u["input"]} ("{u["matched"]}")' for u in unsupported)
                 if unsupported else 'No unsupported or unknown input requested.'):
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


def decision_contexts(env, report, *, also=()):
    """Structural contexts on the replayed board: reviewed move, logged move, alternatives.

    ``also``: actions that go first among the alternatives (counterfactual choices of the Player).
    """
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
    if also:
        used = {key(action) for _, _, action in wanted}
        unique = {key(action): action for action in [*also, *alternatives] if key(action) not in used}
        alternatives = list(unique.values())
    for number, action in enumerate(alternatives[:MAX_ALTERNATIVE_CONTEXTS], 1):
        wanted.append((f'alternative-{number}', 'reviewed alternative move', action))
    out = []
    for context_id, role, action in wanted:
        out.append({'id': context_id, 'role': role, 'action': action, 'context': _context(sensor, action)})
    return out, _json_safe(tools.board_summary(sensor))


def helper_functions(source):
    """Top-level helper functions of gated detector source: name, purpose (docstring line) and text."""
    return [{'name': node.name, 'purpose': (ast.get_docstring(node) or '').split('\n')[0][:200],
             'source': ast.get_source_segment(source, node)}
            for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name != 'detect']


def reusable_helpers():
    """Helpers of the approved detectors, which a human reviewed. Text to copy; nothing is imported."""
    out = []
    for entry in plugins.load_manifest()['plugins']:
        source = (plugins.APPROVED_DIR / f'{entry["module"]}.py').read_text(encoding='utf8')
        out += [{'from': entry['name'], **helper} for helper in helper_functions(source)]
    return out[:MAX_REUSABLE_HELPERS]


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
        'CONTEXT_SCHEMA': {'contract': codegen.CONTEXT_CONTRACT, 'projectionNote': PROJECTION_NOTE,
                           'keys': sorted(decision_context), 'specInputsMapTo': supported_inputs,
                           'notProvided': [{'input': n, 'why': w} for n, _, w in UNSUPPORTED_INPUTS]},
        'CONTEXTS': contexts,
        'EXISTING_TOOLS': existing_tools,
        'ENGINE_SOURCE': engine_source.packet(),
        'REUSABLE_HELPERS': reusable_helpers(),
        'FIXTURE_REQUEST': {'positive': '>= 1 (expectCount >= 1)', 'nearNegative': '>= 1 (expectCount 0)',
                            'contextIds': [c['id'] for c in contexts], 'max': MAX_FIXTURES},
    }
    return TASK + overlays.block('tool-author') + PACKET_MARKER + json.dumps(packet, separators=(',', ':'),
                                                                             default=str)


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


# --- episode-level inference -------------------------------------------------------

EPISODE_TASK = (
    "You are the independent Tool Author for an offline Match-3 learning run. You are NOT answering a reviewer's "
    "request: you receive bounded, factual evidence from ONE completed self-play or human-recorded episode "
    "(representative steps of different decision types, each with its move reference, the logged action, the "
    "compact tool evidence the decision model saw, the observed result and the real structural setup contexts of "
    "the logged move and one alternative on the replayed board), the current TOOL_CATALOG and the CONTEXT_SCHEMA. "
    "Exception: when REQUEST.episode.source is human-discovery, the evidence is a set of recorded HUMAN decisions "
    "from one or more episodes. Each step is then a separate restored board with a stable `ref` (step numbers repeat "
    "across episodes), the logged action is the human's, `humanNote` is the stated reason, `blindArms` are two blind "
    "model answers, and the outcome is not given. Never combine cells or movements of different refs. "
    "REVIEWER_HINTS, when present, are optional and may be empty or wrong; judge the evidence yourself. A hint of "
    "kind missing-measurement is a request the player, a blind arm or the Strategy Generator recorded (`need`, "
    "`why`, and `requestedAt` with step/ref, action and strategy): check whether the catalog already covers it and "
    "whether the context can compute it, and answer no-tool or unsupported when it does or cannot.\n\n"
    "Decide independently whether the decision model lacks a MATERIALLY useful, REUSABLE measurement that a pure "
    "detector over the structural setup context could compute: one that would change or clarify choices across "
    "several boards, not a restatement of an existing tool, a one-off observation or a strategy lesson. Most "
    "episodes need no new tool; saying so is a good answer. Never invent inputs. If the measurement needs anything "
    "the context does not contain (CONTEXT_SCHEMA.notProvided, e.g. an engine trace of chained activations, refill "
    "colours as known facts), answer unsupported instead of approximating it; a link that only waits on unknown "
    "refills is a conditional finding (below). ENGINE_SOURCE holds read-only excerpts of the real "
    "rules, to check what a measurement must do; you have no file access.\n\n"
    + LINK_GUIDANCE +
    "Return a SINGLE JSON object and nothing else, in exactly one of these forms:\n"
    '1. {"decision": "no-tool", "reason": "<why the catalog already covers this episode>", '
    '"consideredGaps": [{"gap": "<short>", "why": "<covered by / not material / not reusable>"}]}\n'
    '2. {"decision": "unsupported", "reason": "<one sentence>", "missingInputs": ["<input>", ...], '
    '"evidenceRefs": [{"step": <int>, "ref": "<the ref, when steps have one>", "contextRef": "<id>", '
    '"why": "<what the step shows>"}]}\n'
    '3. {"decision": "tool", "name": "<snake_case, not an existing tool>", "description": "<one line>", '
    '"applicability": "<when it is relevant>", "missingMeasurement": "<what is measured and why no catalog tool '
    'provides it>", "inputs": ["<exact CONTEXT_SCHEMA.inputs key>", ...], "evidenceRefs": [{"step": <int>, '
    '"ref": "<the ref, when steps have one>", "contextRef": "<id from CONTEXTS>", "why": "<how this step shows the gap>"}], '
    '"source": "<python source defining detect(context)>", "fixtures": [...]}\n\n'
    "For a tool: every evidenceRef must name a step and a contextRef from the packet; at least one POSITIVE fixture "
    "must use a contextRef from CONTEXTS (grounded in this episode).\n"
    + codegen.SOURCE_REQUIREMENTS + CODE_RULES +
    "FIXTURES: at least one POSITIVE fixture (expectCount >= 1) and at least one NEAR-NEGATIVE fixture (expectCount "
    '0: a structurally similar context where it must NOT fire). Each fixture is {"name": "<snake_case>", "role": '
    '"positive|near-negative", "contextRef": "<id from CONTEXTS>" OR "context": {<complete context dict>}, '
    '"expectCount": <int>}. Fixtures are not executed now; a human validates them later.'
)


def _priority(entry):
    return (bool(entry.get('measurementRequested')), bool(entry.get('humanNote')), entry.get('status') == 'training',
            float(entry.get('score') or 0), float(entry.get('informativeness') or 0), -int(entry['step']))


def _identity(step):
    """Stable identity: the ``ref`` (decisions of several episodes) or the step number (one episode)."""
    return step.get('ref') or step['step']


def pick_episode_steps(steps, *, limit=MAX_EPISODE_STEPS):
    """Bounded representative steps with diverse decision types.

    One step per decision type first (the type's strongest: human note, training
    pick, recorded signal, informativeness), then the strongest remaining steps.
    Returns ``[(entry, pickedBecause)]`` ordered by step, or in input order for
    entries with a ``ref`` (their step numbers are not comparable).
    """
    ranked = sorted(steps, key=_priority, reverse=True)
    picked, seen_types = [], set()
    for entry in ranked:
        kind = entry.get('decisionType') or 'untyped'
        if kind not in seen_types and len(picked) < limit:
            seen_types.add(kind)
            picked.append((entry, f'strongest {kind} decision'))
    chosen = {_identity(e) for e, _ in picked}
    for entry in ranked:
        if len(picked) >= limit:
            break
        if _identity(entry) not in chosen:
            chosen.add(_identity(entry))
            why = ('missing-measurement request' if entry.get('measurementRequested')
                   else 'human note' if entry.get('humanNote') else 'training case' if entry.get('status') == 'training'
                   else 'strong recorded signal')
            picked.append((entry, why))
    position = {_identity(entry): index for index, entry in enumerate(steps)}
    return sorted(picked, key=lambda item: position[item[0]['ref']] if item[0].get('ref') else item[0]['step'])


def _key(action):
    return json.dumps(action, sort_keys=True)


def _bounded(value, chars=MAX_OBSERVED_CHARS):
    """JSON-safe value; oversized dicts keep scalar fields only."""
    value = _json_safe(value)
    if len(json.dumps(value)) <= chars:
        return value
    if isinstance(value, dict):
        return {k: (v[:200] if isinstance(v, str) else v) for k, v in value.items()
                if isinstance(v, (str, int, float, bool)) or v is None}
    return str(value)[:chars]


def _context(sensor, action):
    """The context an authored detector gets for one action: setup context plus ``postFall``."""
    try:
        return _json_safe(tools.with_post_fall(sensor, action, sensor.known_gravity_context(action)))
    except ValueError as exc:
        return {'supported': False, 'reason': f'context failed: {exc}', 'opportunities': []}


def episode_evidence(log_dir, picks, *, parameters, env_factory):
    """Replay the log ONCE; factual evidence + structural contexts at the picked steps.

    ``env_factory(config)`` returns the reset engine for the log's config.
    Returns ``(steps, contexts)``; context ids are ``s<step>-logged`` and
    ``s<step>-alt`` (the first shortlisted alternative to the logged move).
    """
    log_dir = Path(log_dir)
    config = json.loads((log_dir / 'config.json').read_text(encoding='utf8'))
    env = env_factory(config)
    wanted = {entry['step']: (entry, why) for entry, why in picks}
    steps, contexts = [], []
    for path in sorted(log_dir.glob('[0-9][0-9][0-9].json')):
        if not wanted:
            break
        record = json.loads(path.read_text(encoding='utf8'))
        step = record['step']
        if json.loads(json.dumps(env.observe())) != record['before']:
            raise ValueError(f'Replayed state differs from the logged state at step {step}.')
        if step in wanted:
            entry, why = wanted.pop(step)
            sensor = Match3Features(env)
            evidence = tools.collect(env, parameters)
            ids = {_key(r['action']): i for i, r in enumerate(evidence['rows'])}
            logged_id = ids.get(_key(record['action']))
            alt_id = next((i for i in evidence['candidateOrder'] if i != logged_id), None)
            alt_role = 'first shortlisted alternative'
            requested_id = ids.get(_key(entry['requestedAction'])) if entry.get('requestedAction') else None
            if requested_id is not None and requested_id != logged_id:
                alt_id = requested_id
                alt_role = entry.get('requestedRole') or 'action named in a missing-measurement request'
            refs = []
            for suffix, action_id, role in (('logged', logged_id, 'logged move'), ('alt', alt_id, alt_role)):
                if action_id is None:
                    continue
                action = evidence['rows'][action_id]['action']
                context_id = f's{step}-{suffix}'
                contexts.append({'id': context_id, 'step': step, 'role': role, 'actionId': action_id,
                                 'action': action, 'context': _context(sensor, action)})
                refs.append(context_id)
            steps.append({
                'step': step, 'pickedBecause': why, 'decisionType': entry.get('decisionType'),
                'decisionFeatures': entry.get('decisionFeatures') or [], 'movesLeft': entry.get('movesLeft'),
                'board': _json_safe(tools.board_summary(sensor)),
                'loggedAction': record['action'], 'loggedActionId': logged_id,
                'decisionSource': record.get('decisionSource'), 'legalActions': len(evidence['rows']),
                'shortlist': _json_safe(tools.shortlist_view(evidence)[:MAX_EPISODE_SHORTLIST]),
                'observedResult': _bounded(record.get('observedResult')),
                'recordedSignals': [{'kind': s.get('kind'), 'detail': s.get('detail')}
                                    for s in entry.get('signals') or []],
                'humanNote': ({k: entry['humanNote'].get(k) for k in ('text', 'preferredAction')}
                              if entry.get('humanNote') else None),
                'contextRefs': refs})
        if not env.step(record['action']).get('ok'):
            raise ValueError(f'Logged action at step {step} cannot be replayed.')
    return steps, contexts


def case_ref(episode, step):
    """Stable reference of one recorded human decision (step numbers repeat across episodes)."""
    return f'{episode[:12]}-s{step}'


def human_case_evidence(cases):
    """Evidence steps + contexts from restored human decisions (one separate board per case).

    Each case is ``{'entry', 'why', 'env', 'evidence', 'humanAction', 'reason',
    'arms'}``; ``arms`` maps an arm to its persisted blind choice. Context ids are
    ``<ref>-logged`` (the human move) and ``<ref>-alt1..`` (distinct blind-arm
    moves, or the first shortlisted move when no arm differs from the human).
    """
    steps, contexts = [], []
    for case in cases:
        entry, env, evidence = case['entry'], case['env'], case['evidence']
        ref, sensor = entry['ref'], Match3Features(env)
        ids = {_key(env.normalize_action(r['action'])): i for i, r in enumerate(evidence['rows'])}
        human_id = ids.get(_key(env.normalize_action(case['humanAction'])))
        differing = {}
        for arm, choice in case['arms'].items():
            if choice['actionId'] != human_id:
                differing.setdefault(choice['actionId'], []).append(arm)
        wanted = [('logged', human_id, 'recorded human move')] if human_id is not None else []
        wanted += [(f'alt{n}', i, f'blind {" and ".join(arms)} arm move')
                   for n, (i, arms) in enumerate(differing.items(), 1)]
        if not differing:
            wanted += [('alt1', i, 'first shortlisted alternative')
                       for i in evidence['candidateOrder'] if i != human_id][:1]
        refs = []
        for suffix, action_id, role in wanted:
            action = evidence['rows'][action_id]['action']
            contexts.append({'id': f'{ref}-{suffix}', 'ref': ref, 'step': entry['step'], 'role': role,
                             'actionId': action_id, 'action': action, 'context': _context(sensor, action)})
            refs.append(f'{ref}-{suffix}')
        steps.append({
            'ref': ref, 'case': entry.get('case'), 'episode': entry['episode'], 'step': entry['step'],
            'level': entry.get('level'), 'pickedBecause': case['why'], 'decisionType': entry.get('decisionType'),
            'decisionFeatures': entry.get('decisionFeatures') or [], 'movesLeft': env.moves,
            'board': _json_safe(tools.board_summary(sensor)), 'loggedAction': case['humanAction'],
            'loggedActionId': human_id, 'decisionSource': 'human', 'legalActions': len(evidence['rows']),
            'shortlist': _json_safe(tools.shortlist_view(evidence)[:MAX_EPISODE_SHORTLIST]),
            'humanNote': {'text': case['reason'], 'preferredAction': case['humanAction']},
            'blindArms': {arm: {'actionId': c['actionId'], 'rationale': str(c.get('rationale') or '')[:300],
                                'matchesHuman': c['actionId'] == human_id} for arm, c in case['arms'].items()},
            'contextRefs': refs})
    return steps, contexts


def episode_fingerprint(files):
    """Stable id of one episode: the sorted step-file hashes of its log."""
    body = json.dumps(sorted((files or {}).items()), separators=(',', ':'))
    return 'episode:' + hashlib.sha256(body.encode('utf8')).hexdigest()[:24]


def build_episode_prompt(*, episode, steps, contexts, catalog, existing_tools, reviewer_hints):
    """The exact episode Tool Author prompt: task + one JSON packet after a fixed marker."""
    packet = {
        'REQUEST': {'kind': EPISODE_KIND, 'episode': episode,
                    'stepRefs': [_identity(s) for s in steps], 'contextIds': [c['id'] for c in contexts]},
        'EPISODE_EVIDENCE': steps,
        'CONTEXTS': contexts,
        'TOOL_CATALOG': catalog,
        'EXISTING_TOOLS': existing_tools,
        'CONTEXT_SCHEMA': {'contract': codegen.CONTEXT_CONTRACT, 'projectionNote': PROJECTION_NOTE,
                           'inputs': sorted(SUPPORTED_INPUTS), 'notProvided': [{'input': n, 'why': w} for n, _, w in UNSUPPORTED_INPUTS]},
        'ENGINE_SOURCE': engine_source.packet(),
        'REUSABLE_HELPERS': reusable_helpers(),
        'REVIEWER_HINTS': reviewer_hints,
        'FIXTURE_REQUEST': {'positive': '>= 1 (expectCount >= 1, contextRef from CONTEXTS)',
                            'nearNegative': '>= 1 (expectCount 0)', 'max': MAX_FIXTURES},
    }
    return episode_prompt_from_packet(packet)


def episode_prompt_from_packet(packet):
    """The episode task, the selected overlay's Tool Author notes and the packet after the fixed marker."""
    return EPISODE_TASK + overlays.block('tool-author') + PACKET_MARKER + json.dumps(packet, separators=(',', ':'),
                                                                                     default=str)


def _evidence_refs(raw, steps, contexts, *, required):
    """Validated references. Every given part (step, ref, contextRef) must name the same single step."""
    owners = {c['id']: _identity(c) for c in contexts}
    if raw is None and not required:
        return []
    if not isinstance(raw, list) or (required and not raw) or len(raw) > MAX_EVIDENCE_REFS:
        raise ValueError(f'"evidenceRefs" must be a list of 1..{MAX_EVIDENCE_REFS} references.')
    out = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f'evidenceRef {item!r} must be an object.')
        step, context_ref = item.get('step'), item.get('contextRef')
        ref = item.get('ref') if any(s.get('ref') for s in steps) else None  # one episode: steps have no ref
        if (step is None and ref is None) or (step is not None and type(step) is not int):
            raise ValueError(f'evidenceRef {item!r} must name a step from EPISODE_EVIDENCE.')
        if context_ref is not None and (not isinstance(context_ref, str) or context_ref not in owners):
            raise ValueError(f'evidenceRef contextRef {context_ref!r} is not in CONTEXTS.')
        found = [s for s in steps if (step is None or s['step'] == step) and (ref is None or _identity(s) == ref)
                 and (context_ref is None or owners[context_ref] == _identity(s))]
        if len(found) != 1:
            raise ValueError(f'evidenceRef {item!r} must name exactly one step from EPISODE_EVIDENCE; give its ref '
                             'when step numbers repeat.')
        kept = {'step': found[0]['step'], 'contextRef': context_ref, 'why': str(item.get('why') or '')[:300]}
        if found[0].get('ref'):
            kept.update(ref=found[0]['ref'], episode=found[0].get('episode'))
        out.append(kept)
    return out


def parse_episode_response(raw, steps, contexts, *, existing_names=()):
    """Validate an episode reply. Returns ``{'decision': 'no-tool'|'unsupported'|'tool', ...}``.

    Raises ValueError for anything malformed or ungrounded (invalid-response).
    """
    try:
        obj = codegen.extract_json(raw)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f'Unparseable Tool Author output: {exc}')
    if not isinstance(obj, dict):
        raise ValueError('Tool Author output is not a JSON object.')
    decision = obj.get('decision')
    reason = str(obj.get('reason') or '').strip()
    if decision == 'no-tool':
        if not reason:
            raise ValueError('A no-tool answer needs a "reason".')
        gaps = obj.get('consideredGaps') if isinstance(obj.get('consideredGaps'), list) else []
        return {'decision': 'no-tool', 'reason': reason[:600],
                'consideredGaps': [{'gap': str(g.get('gap') or '')[:200], 'why': str(g.get('why') or '')[:300]}
                                   for g in gaps if isinstance(g, dict)][:6]}
    if decision == 'unsupported':
        missing = obj.get('missingInputs')
        if not reason or not isinstance(missing, list) or not missing:
            raise ValueError('An unsupported answer needs a "reason" and non-empty "missingInputs".')
        return {'decision': 'unsupported', 'reason': reason[:600], 'missingInputs': [str(m)[:160] for m in missing][:8],
                'evidenceRefs': _evidence_refs(obj.get('evidenceRefs'), steps, contexts, required=False)}
    if decision != 'tool':
        raise ValueError('"decision" must be "no-tool", "unsupported" or "tool".')
    parsed = codegen.parse_generation(raw)
    if parsed['name'] in set(existing_names):
        raise ValueError(f'Tool name {parsed["name"]!r} duplicates an existing tool or proposal.')
    inputs = obj.get('inputs')
    if isinstance(inputs, str):  # comma-separated exact names are the same answer; anything else still fails
        inputs = [i.strip() for i in inputs.split(',')]
    if not isinstance(inputs, list) or not inputs or any(
            not isinstance(i, str) or i not in SUPPORTED_INPUTS for i in inputs):
        raise ValueError(f'"inputs" must be a non-empty subset of {sorted(SUPPORTED_INPUTS)}.')
    missing_measurement = str(obj.get('missingMeasurement') or '').strip()
    if len(missing_measurement) < MIN_SPEC_CHARS:
        raise ValueError('"missingMeasurement" must say what is measured and why no tool provides it.')
    refs = _evidence_refs(obj.get('evidenceRefs'), steps, contexts, required=True)
    fixtures = _fixtures(obj.get('fixtures'), contexts)
    if not any(f['role'] == 'positive' and f['contextRef'] for f in fixtures):
        raise ValueError('At least one positive fixture must use a contextRef from this episode.')
    if not plugins.authored_gate(parsed['source']) and plugins.reads_post_fall(parsed['source']):
        inputs = [*inputs, plugins.POST_FALL]  # recorded even when the reply did not list it
    parsed.update(decision='tool', inputs=sorted(set(inputs)), missingMeasurement=missing_measurement[:600],
                  evidenceRefs=refs, fixtures=fixtures)
    return parsed


# --- shared episode execution (learning runs and human discovery) ---------------------

def episode_directory(run_root, fingerprint):
    return Path(run_root) / 'tool-authoring' / f'episode-{fingerprint.split(":", 1)[1][:12]}'


def finish_record(directory, record, outcome, reason, **fields):
    record.update(outcome=outcome, reason=reason, finishedUtc=paired.utc(), **fields)
    paired.write_json(Path(directory) / 'record.json', record)
    return record


def handoff(record_path, name):
    """The explicit, human-run commands from a saved record to a promoted detector."""
    return {'command': f'python3 scripts/llm_v2_training.py --stage-authored {record_path} --yes',
            'then': [f'python3 scripts/llm_v2_training.py --validate {name}',
                     f'python3 scripts/llm_v2_training.py --promote {name} --weight-key <key> '
                     '--reviewer <name> --yes']}


def gated_source_fields(source):
    """``(record fields, gate reasons)`` of authored source. It is parsed, never imported or executed."""
    reasons = plugins.authored_gate(source)
    return {'source': {'file': 'generated_source.txt', 'chars': len(source)},
            'sourceFingerprint': plugins.source_fingerprint(source),
            'gate': {'passed': not reasons, 'reasons': reasons},
            'helpers': [] if reasons else [{k: h[k] for k in ('name', 'purpose')} for h in helper_functions(source)],
            'readsPostFall': not reasons and plugins.reads_post_fall(source)}, reasons


def runtime_dependency(fixtures, *, reads_post_fall=False):
    """Flag a tool whose fixtures rely on the training-only projection (``PROJECTION_NOTE``).

    ``postFall`` works on those boards during play, so a tool that reads it is not flagged;
    ``--validate`` still shows whether it fires on play-time contexts.
    """
    names = [f['name'] for f in fixtures if (f.get('context') or {}).get('projection')]
    if not names or reads_post_fall:
        return {}
    return {'runtimeDependency': {
        'sensor': 'Match3Features.known_gravity_context', 'fixtures': names,
        'note': 'llm-v2 feeds focused_setup_contexts (a filtered structural_setup_context) to its detectors, and '
                'that is unsupported on turtle/grouped-column boards. Promotion alone will not make this tool fire there; that needs a '
                'separate reviewed wiring change with a POLICY_ID increment.'}}


def run_episode_author(directory, record, *, record_path, author, steps, contexts, episode, catalog,
                       existing_tools, existing_names, hints, event):
    """ONE episode-level author call: save the prompt, call, parse, gate, save the result and the handoff.

    ``author`` is the caller's budgeted model, so the call counts in its run.
    ``record_path`` is the path shown in the handoff command. An interrupted call
    stays ``calling`` and is retried on resume. Nothing is imported, executed,
    staged or promoted here.
    """
    directory = Path(directory)

    def finish(outcome, reason, **fields):
        return finish_record(directory, record, outcome, reason, **fields)

    def elapsed():
        return round((time.monotonic() - started) * 1000)

    prompt = build_episode_prompt(episode=episode, steps=steps, contexts=contexts, catalog=catalog,
                                  existing_tools=existing_tools, reviewer_hints=hints)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'prompt.txt').write_text(prompt, encoding='utf8')
    paired.write_json(directory / 'contexts.json', contexts)
    record.update(evidence={'steps': [{**{k: s[k] for k in ('ref', 'case', 'episode') if s.get(k)},
                                       'step': s['step'], 'decisionType': s['decisionType'],
                                       'pickedBecause': s['pickedBecause'], 'contextRefs': s['contextRefs']}
                                      for s in steps],
                            'decisionTypes': sorted({s['decisionType'] or 'untyped' for s in steps}),
                            'contexts': len(contexts),
                            'supportedContexts': sum(1 for c in contexts if c['context'].get('supported'))},
                  reviewerHints={'count': len(hints), 'candidates': [h['candidate'] for h in hints]},
                  model=author.config(), prompt={'file': 'prompt.txt', 'chars': len(prompt),
                                                 'sha256': hashlib.sha256(prompt.encode('utf8')).hexdigest()},
                  outcome='calling', startedUtc=paired.utc(), modelCalled=True)
    paired.write_json(directory / 'record.json', record)  # an interrupted call is retried on resume
    event('author', f'episode {record["episodeFingerprint"]}: calling the Tool Author '
                    f'({author.config().get("model")}, {author.config().get("effort")}) on {len(steps)} steps, '
                    f'{len(hints)} reviewer hints.')
    started = time.monotonic()
    try:
        completion = author.decide(prompt)
    except ModelError as exc:
        return finish('author-error', f'Tool Author call failed: {exc}'[:600], timing={'wallMs': elapsed()})
    raw = completion.get('text') or ''
    (directory / 'raw-response.txt').write_text(raw, encoding='utf8')
    record.update(timing={'wallMs': elapsed(), 'modelDurationMs': completion.get('durationMs'),
                          'costUsd': completion.get('costUsd')}, respondingModel=completion.get('model'),
                  rawResponse={'file': 'raw-response.txt', 'chars': len(raw)})
    try:
        parsed = parse_episode_response(raw, steps, contexts, existing_names=existing_names)
    except ValueError as exc:
        return finish('invalid-response', f'Reply rejected by the parser: {exc}'[:600])
    if parsed['decision'] == 'no-tool':
        return finish('no-tool', f'The Tool Author found no materially missing measurement: {parsed["reason"]}',
                      answer={'consideredGaps': parsed['consideredGaps']})
    if parsed['decision'] == 'unsupported':
        return finish('declined-unsupported', f'The Tool Author reported missing inputs: {parsed["reason"]}',
                      missingInputs=[{'input': m, 'matched': '', 'why': 'reported by the Tool Author'}
                                     for m in parsed['missingInputs']],
                      answer={'evidenceRefs': parsed['evidenceRefs']})
    source = parsed['source']
    fields, reasons = gated_source_fields(source)
    spec = normalize_tool_spec({'inputs': parsed['inputs'], 'output': parsed['description'],
                                'whyToolsLack': parsed['missingMeasurement']})
    (directory / 'generated_source.txt').write_text(source, encoding='utf8')
    paired.write_json(directory / 'fixtures.json', parsed['fixtures'])
    record.update(name=parsed['name'], parsed={k: parsed[k] for k in ('name', 'description', 'applicability')},
                  spec={'summary': parsed['description'], 'toolSpec': spec, 'novelty': None},
                  specFingerprint=spec_fingerprint(parsed['description'], spec),
                  answer={'inputs': parsed['inputs'], 'missingMeasurement': parsed['missingMeasurement'],
                          'evidenceRefs': parsed['evidenceRefs']},
                  fixtures=[{k: f.get(k) for k in ('name', 'role', 'expectCount', 'contextRef')}
                            for f in parsed['fixtures']],
                  **fields, **runtime_dependency(parsed['fixtures'], reads_post_fall=fields['readsPostFall']))
    if reasons:
        return finish('gate-rejected', 'Generated source REJECTED by the AST gate: ' + '; '.join(reasons))
    return finish('authored', 'Gated source and fixtures saved for human review; not executed or promoted.',
                  handoff=handoff(record_path, parsed['name']))


class FakeToolAuthor:
    """Offline stand-in: a small honest detector (new opportunities) with fixtures from the packet.

    For an episode packet it answers a structured no-tool: new opportunities are
    already reported by the catalog's detectors, so nothing is materially missing.
    """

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
        if packet['REQUEST'].get('kind') == EPISODE_KIND:
            reply = {'decision': 'no-tool',
                     'reason': f'Offline fake: checked {len(packet["CONTEXTS"])} contexts over '
                               f'{len(packet["EPISODE_EVIDENCE"])} steps; the catalog already reports opportunities.',
                     'consideredGaps': [{'gap': 'new opportunities', 'why': 'covered by existing detectors'}]}
            return {'text': json.dumps(reply), 'model': self._model, 'durationMs': 1, 'cliDurationMs': None,
                    'costUsd': None, 'raw': {}}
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
