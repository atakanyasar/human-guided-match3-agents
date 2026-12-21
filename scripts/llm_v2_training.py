#!/usr/bin/env python3
"""Training workflow for the LLM strategy agent (v2).

Training is where expensive, offline investigation (rollouts, extra model calls)
is allowed; it is kept strictly separate from play/evaluation, which run the
frozen surface with no rollouts. Everything here uses v2's own files and
version-neutral shared modules only.

  --review       Core entry point. Target: --episode ID --step N (a human step,
                 or a RECORDED SELF-PLAY step when the recorded actor is the
                 agent), --game-log DIR --step N (a play_llm_v2.py log), or a
                 fresh --level/--seed state.
                 Stage 1 (paired blind arms, ``llm_v2_paired``): two fresh,
                   independent calls of the same decision model on the same
                   neutral board/actions/goals view, one WITHOUT and one WITH
                   strategy memory, both blind to the recorded move, its reason,
                   its outcome and each other; each arm is persisted under
                   output/llm-v2-training/review-<source>-<utc>/ before any
                   review call (--resume-review DIR reuses finished arms). An
                   incomplete arm stops the review; nothing is reviewed or
                   persisted. --single-blind keeps the earlier one-call agent-
                   prompt blind decision.
                 Reveal: the recorded move and rationale (labelled human or
                   agent-model; a human reason is optional) are compared with
                   both arms (the memory arm is the blind choice).
                 Training rollouts (one outcome each, refill-dependent) are run
                   for the blind choice, the recorded move and top alternatives,
                   each outcome stored WITH its own action.
                 Stage 2 (review / synthesis): applicability, decision impact,
                   exceptions and a strategy/detector proposal are derived from
                   that evidence, then ONE review call (Claude Opus 5.5 at medium
                   effort by default: --review-model/--review-effort) sees both
                   persisted arm answers, the recorded move and observed evidence,
                   names missed opportunities and assesses each arm; its validated
                   answer is used, else the evidence-derived one (labelled; in the
                   paired flow such a fallback is never persisted).
                 Persist with --action keep|link|refine|propose-strategy|
                 propose-detector|proposed (writes need --yes; append-only).

  --simulate     Sampled candidate investigation (training-only).
  --draft NAME   Stage a detector proposal template.
  --generate NAME  Author a detector proposal via the model (AST-gated, staged).
  --stage-authored RECORD --yes
                 Explicit handoff of a learning-run Tool Author result: re-gate,
                 check the fingerprint and stage it with its FIXTURES (not run).
  --validate NAME  AST-gate the WHOLE proposal file before importing it, check
                 GENERATED_SOURCE equals the executed detect() and helpers, run the
                 proposal's FIXTURES and structural invariants on real contexts
                 (the full structural ones AND those detectors get during play),
                 and write a validation record pinned to the source fingerprint.
  --promote NAME --weight-key KEY --yes
                 Reviewed promotion; requires a passing validation record for
                 the exact current source fingerprint that fired during play at
                 least once (--allow-inactive overrides the last condition).
"""
import argparse
import ast
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3, canonical_action  # noqa: E402
from agents.match3.helpers import Match3Features  # noqa: E402
from agents.match3.llm_v2 import claims, detectors as detector_surface, policy, tools, plugins  # noqa: E402
from agents.match3.llm_v2 import overlays, prerequisites, prompt as prompt_module, verifiers  # noqa: E402
from agents.match3.llm_v2 import cases as cases_module  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module  # noqa: E402
from agents.match3.llm_v2.strategies import StrategyStore, CASE_TAGS, clean_sequence, clean_tradeoff  # noqa: E402
from agents.match3.llm_common import detector_codegen as codegen  # noqa: E402  (version-neutral authoring)
from agents.match3.llm_common.model import ClaudeModel, ModelError, DEFAULT_MODEL  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
import llm_v2_states as states  # noqa: E402
import llm_v2_strategy_generator as generator  # noqa: E402
import llm_v2_tool_spec as tool_spec  # noqa: E402

PROPOSALS_DIR = ROOT / 'backend' / 'agents' / 'match3' / 'llm_v2' / 'proposals'
APPROVED_DIR = ROOT / 'backend' / 'agents' / 'match3' / 'llm_v2' / 'approved'
OUTPUT_DIR = ROOT / 'output' / 'llm-v2-training'
CENTRAL_STRATEGY = 'prepare_rocket_vs_immediate'
REVIEW_ACTIONS = ('keep', 'link', 'refine', 'propose-strategy', 'propose-detector', 'proposed')
VERDICTS = ('agent-better', 'recorded-better', 'equivalent', 'uncertain')

TEMPLATE = '''"""PROPOSED v2 detector: __NAME__ (staged, NOT used at evaluation)."""

NAME = "__NAME__"
DESCRIPTION = __DESCRIPTION__
APPLICABILITY = __APPLICABILITY__
FIXTURES = []

GENERATED_SOURCE = \'\'\'def detect(context):
    if not context.get("supported"):
        return []
    found = []
    return found
\'\'\'


def detect(context):
    if not context.get("supported"):
        return []
    found = []
    return found
'''


def _now(fmt='%Y%m%dT%H%M%SZ'):
    return datetime.now(timezone.utc).strftime(fmt)


class FakeDecisionModel:
    """Deterministic offline stand-in for both stages.

    Decision prompts: on the first round (budget left, nothing retrieved) it
    requests details for its first two actions and the first offered case, then
    picks its first action citing offered strategies. On the agent prompt it orders
    the actions by finishes, contacts and cleared tiles; on the arm prompt by id.
    Review prompts: it echoes the evidence-derived analysis it was given.
    """

    def __init__(self, model='fake-v2', retrieve=True):
        self._model = model
        self.retrieve = retrieve
        self.calls = 0

    def config(self):
        return {'adapter': 'fake', 'model': self._model, 'timeoutSeconds': 1, 'effort': 'low'}

    def _reply(self, text):
        return {'text': text, 'model': self._model, 'durationMs': 1, 'cliDurationMs': None,
                'costUsd': None, 'raw': {}}

    def decide(self, prompt_text):
        self.calls += 1
        payload = prompt_module.read_payload(prompt_text)
        if 'REVIEW' in payload:
            derived = payload['REVIEW']['derived']
            reply = {'verdict': derived['verdict'], 'applicability': derived['applicabilityText'],
                     'decisionImpact': derived['decisionImpactText'], 'exceptions': derived['exceptions'],
                     'proposal': derived['proposal']}
            if 'paired' in payload['REVIEW']:  # paired synthesis: assess both arms, claim nothing
                reply.update(arms={'no-memory': {'assessment': 'uncertain', 'explanation': 'Offline fake.'},
                                   'memory': {'assessment': 'uncertain', 'explanation': 'Offline fake.',
                                              'memoryEffect': 'unclear'}},
                             missedOpportunities=[])
            return self._reply(json.dumps(reply))
        # Agent prompt (STRATEGIES) or the shared neutral arm prompt (STRATEGY_MEMORY).
        memory = payload.get('STRATEGIES', payload.get('STRATEGY_MEMORY')) or []
        actions = payload['ACTIONS']
        if 'STRATEGIES' in payload:  # the prompt ranks nothing, so the fake compares the facts itself
            actions = sorted(actions, key=lambda a: (-a.get('finishes', 0), -a.get('contacts', 0), -a['cleared'],
                                                     a['actionId']))
        ids = [a['actionId'] for a in actions]
        offered = [r['id'] for s in memory for r in s.get('caseRefs', [])]
        if self.retrieve and payload['RETRIEVAL']['remainingRounds'] > 0 and 'RETRIEVED' not in payload:
            return self._reply(json.dumps({'request': {'actions': ids[:2], 'cases': offered[:1]}}))
        strategies = [s['id'] for s in memory][:2]
        return self._reply(json.dumps({
            'actionId': ids[0], 'strategies': strategies,
            'rationale': 'Offline fake: first action by its own order.',
            'expectation': {'observable': 'see rocketPlan', 'conditions': 'refill keeps the run'}}))


# --- gated proposal loading ----------------------------------------------------

def _require_identifier(name):
    if not isinstance(name, str) or not name.isidentifier():
        raise SystemExit('Proposal name must be a valid Python identifier.')


def _proposal_path(name):
    _require_identifier(name)
    return PROPOSALS_DIR / f'{name}_proposal.py'


def _generated_source(tree):
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'GENERATED_SOURCE'
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            return node.value.value
    return None


def _bound_names(node):
    """Names a top-level statement defines (an assignment can also bind through ``:=``)."""
    if isinstance(node, ast.FunctionDef):
        return {node.name}
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _checked_source(text):
    """``GENERATED_SOURCE`` of a proposal file's text; raises SystemExit unless that is the code that would run.

    The whole file must pass ``ast_gate``, and the generated text the stricter
    ``authored_gate``. Every function in the file, and every statement that binds a
    name the generated text defines (``detect``, helpers, constants), must be
    structurally identical to the generated one, so a helper cannot differ between
    the validated module and the frozen text. Nothing is imported here.
    """
    reasons = plugins.ast_gate(text)
    if reasons:
        raise SystemExit('Proposal file fails the AST gate (not imported): ' + '; '.join(reasons))
    tree = ast.parse(text)
    generated = _generated_source(tree)
    if generated is None:
        raise SystemExit('Proposal must define GENERATED_SOURCE as a string literal.')
    reasons = plugins.authored_gate(generated)
    if reasons:
        raise SystemExit('GENERATED_SOURCE fails the AST gate: ' + '; '.join(reasons))
    for node in tree.body:
        plain = (isinstance(node, ast.FunctionDef)
                 or isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets)
                 or isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
        if not plain:
            raise SystemExit(f'Proposal file has a top-level {type(node).__name__}; only functions and plain '
                             'assignments are allowed (not imported).')
    frozen = [n for n in ast.parse(generated).body if not isinstance(n, ast.Expr)]
    names = set().union(*(_bound_names(n) for n in frozen))
    executed = [n for n in tree.body if isinstance(n, ast.FunctionDef) or names & _bound_names(n)]
    if [ast.dump(n) for n in executed] != [ast.dump(n) for n in frozen]:
        raise SystemExit('The module-level detect(), a helper or a constant differs from GENERATED_SOURCE; refusing '
                         'to run it.')
    return generated


def gated_proposal(name):
    """Read and gate the WHOLE proposal file (``_checked_source``) BEFORE importing it.

    Returns ``(module, generated_source)``.
    """
    path = _proposal_path(name)
    if not path.exists():
        raise SystemExit(f'No staged proposal named {name!r} at {path}.')
    generated = _checked_source(path.read_text(encoding='utf8'))
    module = importlib.import_module(f'agents.match3.llm_v2.proposals.{name}_proposal')
    if not callable(getattr(module, 'detect', None)):
        raise SystemExit('Proposal must expose a callable detect(context).')
    return module, generated


def draft(name, *, description=None, applicability=None):
    target = _proposal_path(name)
    if target.exists():
        raise SystemExit(f'Proposal already staged: {target}.')
    content = (TEMPLATE.replace('__NAME__', name)
               .replace('__DESCRIPTION__', repr(description or f'Staged detector {name}; detect() not yet implemented.'))
               .replace('__APPLICABILITY__', repr(applicability or 'Not yet specified by a reviewer.')))
    target.write_text(content, encoding='utf8')
    print(f'Drafted proposal: {target}\nNext: implement detect() + FIXTURES, then --validate {name}')
    return target


# --- validation ------------------------------------------------------------------

def _sample_contexts(limit=400, *, post_fall=False):
    """``(level, structural context, play-time context)`` of real legal actions.

    The play-time context is the one ``tools.collect`` gives detectors: most
    actions have none, and a supported one lists focused opportunities only.
    ``post_fall`` adds the ``postFall`` facts to both, as play does for a detector that reads them.
    """
    samples = []
    for level in ('pilot', 'royal-kingdom-69', 'royal-kingdom-48', 'royal-kingdom-64'):
        for seed in range(3):
            env = Match3(level)
            env.reset(f'training-sample:{level}:{seed}')
            for sample in _action_contexts(env, level, post_fall=post_fall):
                samples.append(sample)
                if len(samples) >= limit:
                    return samples
    return samples


def _action_contexts(env, label, *, post_fall=False):
    """``(label, structural context, play-time context)`` of every legal action on one board."""
    sensor = Match3Features(env)
    focused = tools.runtime_contexts(sensor)
    for action in sensor.legal_actions():
        pair = sensor.structural_setup_context(action), tools.runtime_context(focused, action)
        if post_fall:
            pair = tuple(tools.with_post_fall(sensor, action, context) for context in pair)
        yield (label, *pair)


def _shape_errors(result):
    if not isinstance(result, list):
        return ['detect() must return a list of opportunity dicts.']
    errors = []
    for item in result:
        position = item.get('position') if isinstance(item, dict) else None
        if not isinstance(item, dict) or 'type' not in item:
            errors.append('opportunity needs a "type"')
        elif (not isinstance(position, (list, tuple)) or len(position) != 2
              or any(type(v) is not int for v in position)):
            errors.append('"position" must be two integer coordinates')
    return errors


def _invariant_errors(context, item):
    """Structural invariants for rocket-preparation opportunities (when keys exist)."""
    errors = []
    board = context.get('knownBoard') or []
    height, width = len(board), len(board[0]) if board else 0
    r, c = item['position']
    if board and not (0 <= r < height and 0 <= c < width):
        errors.append('position out of bounds')
    before = {(o.get('type'), tuple(o.get('position') or ())) for o in context.get('beforeOpportunities', [])}
    if (item.get('type'), (r, c)) in before:
        errors.append('reported a pre-existing opportunity as new')
    if 'fallenInto' in item and item.get('clearingEnablesFall') and not item['fallenInto']:
        errors.append('clearingEnablesFall without any fallen cell')
    follow = item.get('followupAction')
    if isinstance(follow, dict) and follow.get('type') == 'swap':
        a, b = follow.get('from'), follow.get('to')
        if board and not all(0 <= p[0] < height and 0 <= p[1] < width for p in (a, b)):
            errors.append('follow-up swap out of bounds')
        elif abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            errors.append('follow-up swap cells are not adjacent')
    if 'obstacleIdentities' in item:
        if item.get('obstacleReach') != len(set(item['obstacleIdentities'])):
            errors.append('obstacleReach must equal the distinct identity count')
        cells = item.get('obstacleCellReach')
        if type(cells) is int and item.get('obstacleReach', 0) > cells:
            errors.append('distinct reach exceeds cell reach')
    return errors


def _validation_path(name):
    return PROPOSALS_DIR / f'{name}_validation.json'


def _check_contexts(detect, samples):
    """Run ``detect`` on ``(level, context)`` samples: counts and violations of shape, purity or invariants."""
    out = {'contexts': 0, 'supported': 0, 'opportunities': 0, 'opportunitiesByLevel': {}, 'violations': []}
    for level, context in samples:
        out['contexts'] += 1
        out['supported'] += detector_surface.runs_on(context)
        snapshot = json.dumps(context, sort_keys=True, default=str)
        try:
            result = detect(context)
        except Exception as exc:  # noqa: BLE001
            out['violations'].append({'level': level, 'error': f'raised {exc!r}'})
            continue
        if json.dumps(context, sort_keys=True, default=str) != snapshot:
            out['violations'].append({'level': level, 'error': 'mutated its input context'})
        errors = _shape_errors(result)
        if not errors:
            for item in result:
                errors += _invariant_errors(context, item)
        if errors:
            out['violations'].append({'level': level, 'error': sorted(set(errors))})
        count = len(result) if isinstance(result, list) else 0
        out['opportunities'] += count
        out['opportunitiesByLevel'][level] = out['opportunitiesByLevel'].get(level, 0) + count
    return out


def _check_fixtures(detect, fixtures):
    """Run every fixture on its own copy; passed means no error, valid shape and the exact expected count."""
    out = []
    for fixture in fixtures:
        snapshot = json.dumps(fixture['context'], sort_keys=True)
        try:
            result = detect(json.loads(snapshot))
            error = None
        except Exception as exc:  # noqa: BLE001
            result, error = [], repr(exc)
        ok = error is None and not _shape_errors(result) and len(result) == fixture['expectCount']
        if ok and result and 'expectDistinctReach' in fixture:
            ok = result[0].get('obstacleReach') == fixture['expectDistinctReach']
        out.append({'name': fixture['name'], 'passed': bool(ok),
                    'reported': len(result) if isinstance(result, list) else None, 'error': error})
    return out


def _check_all_contexts(detect, contexts):
    """``(samples, runtimeSamples)`` of ``_check_contexts`` over ``_sample_contexts``-style triples."""
    samples = _check_contexts(detect, [(level, structural) for level, structural, _ in contexts])
    # During play detect() is called on these contexts only (``detectors.runs_on``).
    runtime = _check_contexts(lambda context: detect(context) if detector_surface.runs_on(context) else [],
                              [(level, played) for level, _, played in contexts])
    return samples, runtime


def validate(name, *, sample_limit=400, write=True):
    module, generated = gated_proposal(name)
    detect = module.detect
    fingerprint = plugins.source_fingerprint(generated)
    fixtures = _check_fixtures(detect, getattr(module, 'FIXTURES', []) or [])
    contexts = _sample_contexts(sample_limit, post_fall=plugins.reads_post_fall(generated))
    samples, runtime = _check_all_contexts(detect, contexts)
    violations = samples['violations'] + runtime['violations']
    passed = all(f['passed'] for f in fixtures) and not violations and bool(fixtures)
    record = {'name': name, 'sourceFingerprint': fingerprint, 'passed': passed,
              'gate': [], 'fixtures': fixtures,
              'samples': {**samples, 'violations': samples['violations'][:20]},
              'runtimeSamples': {**runtime, 'violations': runtime['violations'][:20], 'toolsVersion': tools.TOOLS_VERSION},
              'validatedUtc': _now(),
              'note': 'Fixtures + structural invariants on real contexts. runtimeSamples uses the contexts detectors '
                      'get during play. Promotion requires passed=true for this exact sourceFingerprint and at least '
                      'one play-time opportunity (or --allow-inactive).'}
    if not fixtures:
        record['note'] += ' No FIXTURES defined: validation cannot pass.'
    if write:
        _validation_path(name).write_text(json.dumps(record, indent=2) + '\n', encoding='utf8')
    print(f'Validated {name}: passed={passed} | fixtures '
          f'{sum(f["passed"] for f in fixtures)}/{len(fixtures)} | {samples["contexts"]} contexts '
          f'({samples["supported"]} supported), {samples["opportunities"]} opportunities | during play: '
          f'{runtime["supported"]} supported, {runtime["opportunities"]} opportunities | {len(violations)} violations '
          f'| {fingerprint}')
    if not runtime['opportunities']:
        print('WARNING: this detector never fired on a sampled play-time context; promoting it would change nothing '
              'on these boards.')
    if passed:
        print(f'Promote with --promote {name} --weight-key <key> --yes after reviewing the source.')
    return record


def promote(name, args):
    if not args.yes:
        raise SystemExit('Promotion is reviewed. Re-run with --yes to confirm you reviewed the source.')
    if not args.weight_key:
        raise SystemExit('Promotion requires --weight-key naming an existing parameters.json weight.')
    if args.weight_key not in policy.load_parameters()['weights']:
        raise SystemExit(f'Unknown --weight-key {args.weight_key!r}. Add it to llm_v2/parameters.json first.')
    module, generated = gated_proposal(name)
    fingerprint = plugins.source_fingerprint(generated)
    path = _validation_path(name)
    record = json.loads(path.read_text(encoding='utf8')) if path.exists() else None
    if not record or not record.get('passed') or record.get('sourceFingerprint') != fingerprint:
        raise SystemExit(f'No passing validation record for the current source ({fingerprint}). '
                         f'Run --validate {name} first.')
    runtime = record.get('runtimeSamples')
    if runtime is None:
        raise SystemExit(f'The validation record of {name} has no play-time samples (older format). '
                         f'Run --validate {name} again.')
    inactive = not runtime['opportunities']
    if inactive and not getattr(args, 'allow_inactive', False):
        raise SystemExit(f'{name} never fired on the {runtime["supported"]} supported play-time contexts sampled, so it '
                         'would probably add nothing during play. Review its inputs, or use --allow-inactive.')
    manifest = plugins.load_manifest()
    if any(entry.get('name') == name for entry in manifest['plugins']):
        raise SystemExit(f'{name} is already in the approved manifest.')
    APPROVED_DIR.mkdir(parents=True, exist_ok=True)
    approved_path = APPROVED_DIR / f'{name}.py'
    frozen = generated if generated.endswith('\n') else generated + '\n'
    if approved_path.exists() and approved_path.read_text(encoding='utf8') != frozen:
        raise SystemExit(f'Approved module already exists and differs: {approved_path}. '
                         'Review and remove the stale file before promoting.')
    approved_path.write_text(frozen, encoding='utf8')
    entry = {'name': name, 'module': name, 'weightKey': args.weight_key,
             'sourceFingerprint': plugins.source_fingerprint(frozen),
             'applicability': getattr(module, 'APPLICABILITY', ''),
             'description': getattr(module, 'DESCRIPTION', ''),
             'provenance': getattr(module, 'PROVENANCE', {}),
             'validation': {'validatedUtc': record['validatedUtc'],
                            'fixtures': f"{sum(f['passed'] for f in record['fixtures'])}/{len(record['fixtures'])}",
                            'contexts': record['samples']['contexts'],
                            'opportunities': record['samples']['opportunities'],
                            'runtimeSupported': runtime['supported'],
                            'runtimeOpportunities': runtime['opportunities'],
                            **({'allowedInactive': True} if inactive else {})},
             'reviewedBy': args.reviewer or 'unspecified reviewer',
             'promotedUtc': _now()}
    manifest['plugins'].append(entry)
    plugins.save_manifest(manifest)
    try:
        plugins.approved_specs()
    except Exception:
        manifest['plugins'] = [e for e in manifest['plugins'] if e['name'] != name]
        plugins.save_manifest(manifest)
        approved_path.unlink(missing_ok=True)
        raise
    print(f'Promoted {name}: frozen at {approved_path} ({entry["sourceFingerprint"]}, '
          f'weightKey {args.weight_key!r}).')
    return entry


# --- simulation / generation (training-only) -------------------------------------

def _rollouts(env, action, samples):
    """Training-only sampled transitions for ONE action; each is one outcome."""
    sensor = Match3Features(env)
    before = sensor.observation()
    out = []
    for sample_id in range(samples):
        after = sensor.rationale_transition(action, sample_id=sample_id).observation()
        out.append({'sample': sample_id,
                    'goalsClearedDelta': sum(g['cleared'] for g in after['goals'])
                    - sum(g['cleared'] for g in before['goals']),
                    'movesLeft': after['moves'], 'refillDependent': True})
    return out


def _simulate_report(env, level, seed, decisions, samples, only_action=None):
    evidence = tools.collect(env, policy.load_parameters())
    before = Match3Features(env).observation()
    report = {'level': level, 'seed': seed, 'simulation': 'training-only',
              'note': 'Deep sampled transitions; never used in play/evaluation. One sample is one outcome.',
              'activeGoals': [g['type'] for g in before['goals'] if g['cleared'] < g['target']],
              'candidates': []}
    if only_action is not None:
        indices = [i for i, row in enumerate(evidence['rows'])
                   if canonical_action(row['action']) == canonical_action(only_action)]
    else:
        indices = list(evidence['candidateOrder'][:decisions])
    for index in indices:
        row = evidence['rows'][index]
        report['candidates'].append({'actionId': index, 'action': row['action'],
                                     'evidenceScore': round(row['score'], 4), 'rocketPlan': row['rocketPlan'],
                                     'samples': _rollouts(env, row['action'], samples)})
    return report


def simulate(level, seed, decisions, samples):
    env = Match3(level)
    env.reset(seed)
    report = _simulate_report(env, level, seed, decisions, samples)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f'simulate-{level}-{_now()}.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report, indent=2))
    print('Wrote', path)


def generate(name, args, model=None):
    target_path = _proposal_path(name)
    if target_path.exists():
        raise SystemExit(f'Proposal already staged: {target_path}. Remove it before regenerating.')
    target = states.select(args)
    env = target.env
    action = target.recorded
    if action is None:
        evidence = tools.collect(env, policy.load_parameters())
        if not evidence['candidateOrder']:
            raise SystemExit('No legal candidate move in the selected state.')
        action = evidence['rows'][evidence['candidateOrder'][0]]['action']
    sensor = Match3Features(env)
    example = {
        'source': target.meta['source'], 'level': target.meta.get('level'), 'seed': target.meta.get('seed'),
        'episode': target.meta.get('episode'), 'step': target.meta.get('step'), 'action': action,
        'rationale': (target.recorded_rationale or {}).get('text'),
        'board': tools.board_summary(sensor),
        'setupContext': sensor.structural_setup_context(action),
        'simulation': _simulate_report(env, target.meta.get('level'), target.meta.get('seed'), 0,
                                       args.samples, only_action=action),
    }
    prompt = codegen.build_generation_prompt(example)
    model = model or ClaudeModel(model=args.model, timeout=args.timeout, effort=args.effort)
    completion = model.decide(prompt)
    parsed = codegen.parse_generation(completion['text'])
    source = parsed['source']
    gate_reasons = plugins.authored_gate(source)  # the gate that --validate applies to GENERATED_SOURCE
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fingerprint = plugins.source_fingerprint(source)
    sidecar = OUTPUT_DIR / f'generate-{name}-{_now()}.json'
    sidecar.write_text(json.dumps({'name': name, 'parsedName': parsed['name'], 'example': example,
                                   'prompt': prompt, 'rawResponse': completion['text'],
                                   'model': completion['model'], 'sourceFingerprint': fingerprint,
                                   'gateReasons': gate_reasons}, indent=2, default=str) + '\n', encoding='utf8')
    if gate_reasons:
        raise SystemExit('Generated source REJECTED by the AST gate; nothing staged. Reasons: '
                         + '; '.join(gate_reasons) + f'\nFull record: {sidecar}')
    target_path.write_text(_proposal_body(name, parsed, source), encoding='utf8')
    print(f'Staged generated proposal: {target_path}\nSource fingerprint: {fingerprint}\nRecord: {sidecar}')
    print(f'NOT executed. Add FIXTURES, then --validate {name}, then --promote {name} --weight-key <key> --yes.')


def _proposal_body(name, parsed, source, *, fixtures=(), provenance=None):
    """Text of a staged, model-generated proposal file (``--generate`` / ``--stage-authored``)."""
    return (f'"""PROPOSED v2 detector: {name} (model-generated, staged, NOT used at evaluation)."""\n\n'
            f'NAME = {parsed["name"]!r}\nDESCRIPTION = {parsed["description"]!r}\n'
            f'APPLICABILITY = {parsed["applicability"]!r}\nFIXTURES = {list(fixtures)!r}\n'
            + (f'PROVENANCE = {provenance!r}\n' if provenance is not None else '')
            + f'GENERATED_SOURCE = {source!r}\n\n'
            f'# --- generated detect(context); runs only after the whole file passes the gate ---\n{source}')


def stage_authored(record_path, *, yes=False, name=None):
    """Explicit, reviewed handoff of a learning-run Tool Author result into ``proposals/``.

    Re-reads the run record, requires outcome ``authored``, re-applies the AST
    gate and checks the saved source against the recorded fingerprint, then
    writes ``<name>_proposal.py`` with the authored FIXTURES and PROVENANCE.
    Nothing is imported or executed; ``--validate`` and ``--promote`` follow as usual.
    """
    record_path = Path(record_path)
    if not record_path.is_file() or record_path.name != 'record.json':
        raise SystemExit(f'No Tool Author record at {record_path}.')
    directory = record_path.parent
    record = json.loads(record_path.read_text(encoding='utf8'))
    if record.get('outcome') != 'authored':
        raise SystemExit(f'Record outcome is {record.get("outcome")!r}; only "authored" records can be staged.')
    name = name or record['name']
    target = _proposal_path(name)
    if target.exists():
        raise SystemExit(f'Proposal already staged: {target}.')
    source = (directory / record['source']['file']).read_text(encoding='utf8')
    reasons = plugins.authored_gate(source)
    if reasons:
        raise SystemExit('Authored source fails the AST gate: ' + '; '.join(reasons))
    fingerprint = plugins.source_fingerprint(source)
    if fingerprint != record.get('sourceFingerprint'):
        raise SystemExit(f'Authored source changed since the run ({fingerprint} != {record.get("sourceFingerprint")}).')
    fixtures = [{k: f[k] for k in ('name', 'context', 'expectCount', 'expectDistinctReach', 'role') if k in f}
                for f in json.loads((directory / 'fixtures.json').read_text(encoding='utf8'))]
    if not fixtures or any(not isinstance(f.get('context'), dict) or type(f.get('expectCount')) is not int
                           for f in fixtures):
        raise SystemExit('Authored fixtures are missing or malformed.')
    provenance = {'source': 'llm-v2-learning tool author', 'run': record.get('run'),
                  'kind': record.get('kind', 'candidate'), 'episodeFingerprint': record.get('episodeFingerprint'),
                  'evidenceRefs': (record.get('answer') or {}).get('evidenceRefs'),
                  'candidate': record.get('candidate'), 'step': record.get('step'), 'record': str(record_path),
                  'specFingerprint': record.get('specFingerprint'), 'sourceFingerprint': fingerprint,
                  'model': (record.get('model') or {}).get('model'), 'effort': (record.get('model') or {}).get('effort'),
                  'toolSpec': (record.get('spec') or {}).get('toolSpec'),
                  'helpers': [n.name for n in ast.parse(source).body
                              if isinstance(n, ast.FunctionDef) and n.name != 'detect'],
                  'runtimeDependency': record.get('runtimeDependency')}
    body = _proposal_body(name, record['parsed'], source, fixtures=fixtures, provenance=provenance)
    _checked_source(body)  # the check --validate repeats; a failure stages nothing
    if not yes:
        print(f'Would stage {target} ({fingerprint}, {len(fixtures)} fixtures). Review the source, then re-run '
              'with --yes.')
        return None
    target.write_text(body, encoding='utf8')
    print(f'Staged authored proposal: {target}\nSource fingerprint: {fingerprint}\nNOT executed. Next: '
          f'--validate {name}, then --promote {name} --weight-key <key> --reviewer <name> --yes.')
    if record.get('runtimeDependency'):
        print(f'RUNTIME DEPENDENCY: {record["runtimeDependency"]["note"]}')
    return target


# --- evidence-derived review analysis --------------------------------------------

def _route(row):
    plan = row['rocketPlan']
    if row['tag'] == 'combine':
        return 'combine'
    if plan['createsRocketNow']:
        return 'immediate'
    if plan['preparesRocket']:
        return 'prepare'
    return 'other'


def rule_route(evidence):
    """What the central strategy's rule prefers on this board, in distinct targets."""
    moves = evidence['board']['movesLeft']
    best_now = evidence['bestImmediateRocketReach']
    best_prep = max((r['rocketPlan']['preparedRocketReach'] for r in evidence['rows']
                     if r['rocketPlan']['preparesRocket']), default=0)
    if best_prep > best_now and moves >= 2:
        return 'prepare', best_now, best_prep
    if best_now > 0:
        return 'immediate', best_now, best_prep
    return None, best_now, best_prep


_SIGNALS = ('createdRocketReach', 'newOpportunities', 'obstacleFinishes', 'combinesSpecials',
            'hasColorBall', 'createsColorBall', 'obstacleContacts')


def _firing_signals(row):
    present = set()
    for result in row['detectors'].values():
        for signal, value in result.get('signals', {}).items():
            if value and signal in _SIGNALS:
                present.add(signal)
    return sorted(present)


def _mean_delta(rolls):
    return round(sum(r['goalsClearedDelta'] for r in rolls) / len(rolls), 3) if rolls else None


def _compact_row(row):
    plan = row['rocketPlan']
    imm = row['detectors']['immediate_effect']['signals']
    return {'action': row['action'], 'tag': row['tag'], 'route': _route(row),
            'contacts': imm['obstacleContacts'], 'finishes': imm['obstacleFinishes'],
            'immediateRocketReach': plan['immediateRocketReach'], 'preparedRocketReach': plan['preparedRocketReach'],
            'prepareVsImmediate': plan.get('prepareVsImmediate'), 'fallEnabled': plan.get('fallEnabled'),
            'repositionable': plan['immediateRepositionable'] or plan['preparationRepositionable'],
            'needsCombination': plan['needsCombination']}


def derive_analysis(evidence, agent_row, recorded_row, outcomes, blind, target, strategy_store):
    """Applicability, decision impact, exceptions, verdict and a proposal, all
    derived from the state's evidence and training rollouts (no placeholders)."""
    reference = recorded_row or agent_row
    route_pref, best_now, best_prep = rule_route(evidence)
    agent_route = _route(agent_row)
    recorded_route = _route(recorded_row) if recorded_row else None
    reference_route = _route(reference)
    match = recorded_row is not None and recorded_row is agent_row
    key = lambda row: json.dumps(canonical_action(row['action']), sort_keys=True)  # noqa: E731
    agent_mean = _mean_delta(outcomes.get(key(agent_row), {}).get('rollouts'))
    recorded_mean = _mean_delta(outcomes.get(key(recorded_row), {}).get('rollouts')) if recorded_row else None
    alt_best = max(((_mean_delta(o['rollouts']), o['action']) for o in outcomes.values()),
                   key=lambda x: (x[0] if x[0] is not None else -1), default=(None, None))
    moves = evidence['board']['movesLeft']
    active = evidence['board']['activeGoals']
    rocket_family = route_pref is not None or reference_route in ('immediate', 'prepare')

    signals = set(_firing_signals(reference))
    if rocket_family:
        signals |= {'createdRocketReach', 'newOpportunities'}  # the central strategy's own signals
    applicability = {'goalTypes': sorted(active), 'signals': sorted(signals)}
    applicability_text = (
        f"Active goals {sorted(active)} with {moves} moves left; reference move is a {reference_route} "
        f"move ({reference['tag']}); best immediate rocket reaches {best_now} and best preparation "
        f"{best_prep} distinct obstacles." + (f" The central rule prefers '{route_pref}'." if route_pref else
                                              " No rocket route is available, so the central rule does not apply."))

    follows = {'agent': agent_route == route_pref if route_pref else None,
               'recorded': (recorded_route == route_pref) if (route_pref and recorded_row) else None}
    if recorded_row is None:
        impact = (f"No recorded move; the blind agent chose a {agent_route} move citing "
                  f"{blind['strategies'] or 'no strategy'}.")
    elif match:
        impact = (f"Blind choice matched the recorded move ({agent_route}); cited "
                  f"{blind['strategies'] or 'no strategy'}; fetched cases {blind['caseRefsFetched'] or 'none'}.")
    else:
        impact = (f"Blind agent chose {agent_route} ({agent_row['tag']}) but the recorded move was "
                  f"{recorded_route} ({recorded_row['tag']}). Distinct reach agent now/prep "
                  f"{agent_row['rocketPlan']['immediateRocketReach']}/{agent_row['rocketPlan']['preparedRocketReach']} vs "
                  f"recorded {recorded_row['rocketPlan']['immediateRocketReach']}/"
                  f"{recorded_row['rocketPlan']['preparedRocketReach']}.")
    if recorded_mean is not None and agent_mean is not None and not match:
        impact += (f" Training rollouts (single refill-dependent outcomes): recorded {recorded_mean} vs "
                   f"agent {agent_mean} goal units.")

    exceptions = []
    plan = reference['rocketPlan']
    if plan['preparesRocket']:
        exceptions.append('The prepared rocket depends on unknown refill; one rollout is one outcome.')
    if moves < 2:
        exceptions.append('Fewer than two moves left: a preparation has no payoff turn.')
    if route_pref and best_now == best_prep and best_now > 0:
        exceptions.append('Equal distinct reach: the immediate rocket wins the tie.')
    if plan['preparesRocket'] and not plan['preparationRepositionable']:
        exceptions.append('The prepared rocket cannot be shifted by one legal swap before firing.')
    if plan['needsCombination']:
        exceptions.append('The value relies on a power-up combination, not a lone rocket.')
    if alt_best[0] is not None and recorded_mean is not None and alt_best[0] > recorded_mean \
            and canonical_action(alt_best[1]) != canonical_action(reference['action']):
        exceptions.append(f'In training rollouts {alt_best[1]} cleared more ({alt_best[0]} vs {recorded_mean}); '
                          'single outcomes, not a probability.')
    if not exceptions:
        exceptions.append("No exception observed in this state's evidence.")

    if recorded_row is None or match:
        verdict = 'equivalent' if match else 'uncertain'
    elif recorded_mean is None or agent_mean is None or recorded_mean == agent_mean:
        verdict = 'uncertain'
    else:
        verdict = 'recorded-better' if recorded_mean > agent_mean else 'agent-better'

    existing = {s['id'] for s in strategy_store.strategies()}
    if rocket_family and CENTRAL_STRATEGY in existing:
        consistent = follows['recorded'] if recorded_row else follows['agent']
        rollouts_disagree = (verdict == 'agent-better' and follows['recorded']) or \
                            (verdict == 'recorded-better' and follows['recorded'] is False)
        if consistent is None or rollouts_disagree:
            tag = 'uncertain'  # the rule does not decide this board, or rollouts contradict it
        else:
            tag = 'supporting' if consistent else 'counterexample'
        proposal = {'kind': 'link', 'strategy': CENTRAL_STRATEGY, 'tag': tag,
                    'summary': f"Reference {reference_route} move vs rule '{route_pref}': {tag}."}
    elif (recorded_row is not None and not match and recorded_row['tag'] == 'move'
          and verdict == 'recorded-better'):
        proposal = {'kind': 'propose-detector', 'name': f'gap_{recorded_row["tag"]}_{"_".join(active) or "goal"}',
                    'summary': 'The recorded move fired no detector yet out-performed the blind choice in '
                               'training rollouts; an evidence gap may exist.'}
    else:
        applicable = [s['id'] for s in strategy_store.applicable(evidence)]
        if applicable:
            proposal = {'kind': 'link', 'strategy': applicable[0], 'tag': 'uncertain',
                        'summary': f'Associate with applicable strategy {applicable[0]} pending more cases.'}
        else:
            slug = f'{reference["tag"]}_{"_".join(active) or "goal"}'.replace('-', '_')
            proposal = {'kind': 'propose-strategy', 'strategy': slug,
                        'summary': f'{reference["tag"]} moves when goals {sorted(active)} are active '
                                   'and no stored strategy applies.'}
    return {'ruleRoute': route_pref, 'bestImmediateRocketReach': best_now, 'bestPreparedRocketReach': best_prep,
            'agentRoute': agent_route, 'recordedRoute': recorded_route, 'followsRule': follows,
            'agentMeanGoalDelta': agent_mean, 'recordedMeanGoalDelta': recorded_mean,
            'applicability': applicability, 'applicabilityText': applicability_text,
            'decisionImpactText': impact, 'exceptions': exceptions, 'verdict': verdict, 'proposal': proposal}


REVIEW_TASK = (
    "You are reviewing ONE Match-3 training case. Use only the REVIEW packet; do not "
    "use tools, files or simulation. The blind decision was made before the recorded "
    "move was revealed. Rollouts are single refill-dependent outcomes, not "
    "probabilities. `derived` is an evidence-derived draft: confirm or correct it. "
    "Return one JSON object and nothing else: "
    '{"verdict": "agent-better|recorded-better|equivalent|uncertain", '
    '"applicability": "<when this decision generalises>", '
    '"decisionImpact": "<what the strategy/evidence changed about the choice>", '
    '"exceptions": ["<when it would not hold>", ...], '
    '"proposal": {"kind": "keep|link|refine|propose-strategy|propose-detector", '
    '"strategy": "<id, for link/refine/propose-strategy>", '
    '"tag": "supporting|counterexample|uncertain", "summary": "<one sentence>"}}'
)

# Synthesis-only addition (shared guidance + where training reviews record the grounding).
REVIEW_GROUNDING = (
    paired.EXPLORATION_GUIDANCE + '\n'
    'For refine, propose-strategy or propose-detector, add to the proposal "grounding": {"overlookedAction": '
    '<actionId or action exactly as given in the packet>, "evidence": "<packet values showing it was better>", '
    '"trigger": "<when the lesson applies>", "nearNegative": "<similar board where it must not apply>"}.\n'
    'A propose-detector also needs "name": "<snake_case identifier>" and ' + tool_spec.TOOL_SPEC_FORMAT + '.\n'
    + generator.GENERATOR_TASK
)
GROUNDING_TEXT = ('evidence', 'trigger', 'nearNegative')


def _validate_review(choice, strategy_ids):
    if not isinstance(choice, dict):
        raise ValueError('Review is not a JSON object.')
    out = {}
    if choice.get('verdict') not in VERDICTS:
        raise ValueError('Review verdict is invalid.')
    out['verdict'] = choice['verdict']
    for key in ('applicability', 'decisionImpact'):
        value = choice.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Review {key} must be a non-empty string.')
        out[key] = value.strip()[:600]
    exceptions = choice.get('exceptions')
    if isinstance(exceptions, str):
        exceptions = [exceptions]
    if not isinstance(exceptions, list) or not all(isinstance(e, str) and e.strip() for e in exceptions):
        raise ValueError('Review exceptions must be a list of strings.')
    out['exceptions'] = [e.strip()[:300] for e in exceptions][:6]
    proposal = choice.get('proposal')
    if not isinstance(proposal, dict) or proposal.get('kind') not in REVIEW_ACTIONS[:-1]:
        raise ValueError('Review proposal kind is invalid.')
    kind = proposal['kind']
    if kind in ('link', 'refine') and proposal.get('strategy') not in strategy_ids:
        raise ValueError('Review proposal must name an existing strategy for link/refine.')
    if kind in ('link', 'refine') and proposal.get('tag') not in CASE_TAGS:
        raise ValueError('Review proposal needs a valid case-ref tag.')
    if kind == 'propose-strategy' and (not isinstance(proposal.get('strategy'), str)
                                       or not proposal['strategy'].isidentifier()
                                       or proposal['strategy'] in strategy_ids):
        raise ValueError('A proposed strategy needs a new identifier.')
    revised = proposal.get('revisedSummary')
    if revised is not None and (kind not in ('refine', 'propose-strategy') or not isinstance(revised, str)
                                or not revised.strip() or len(revised) > 600):
        raise ValueError('revisedSummary must be a non-empty string (<= 600 chars) for refine/propose-strategy.')
    out['proposal'] = {k: proposal[k] for k in ('kind', 'strategy', 'tag', 'summary', 'name', 'revisedSummary')
                       if k in proposal}
    # Optional structured novelty decision / tool specification (learning runs).
    # Kept only when well-formed; the learning orchestrator re-checks them.
    # ``toolSpec.inputs`` may be a list of names or text; both become one form with the names kept.
    for key in ('novelty', 'toolSpec'):
        value = proposal.get(key)
        inputs = {}
        if key == 'toolSpec' and isinstance(value, dict):
            value = tool_spec.normalize_tool_spec(value)
            inputs = {k: value[k] for k in ('inputs', 'inputFields', 'inputsProblem') if k in value}
            if 'inputFields' not in inputs and isinstance(inputs.get('inputs'), str):
                inputs['inputs'] = inputs['inputs'][:600]
            value = {k: v for k, v in value.items() if k not in inputs}
        if key == 'novelty' and isinstance(value, dict):  # an optional field left null must not drop the decision
            value = {k: v for k, v in value.items() if v is not None}
        if isinstance(value, dict) and all(isinstance(v, (str, list)) for v in value.values()):
            out['proposal'][key] = {**inputs, **{
                str(k)[:40]: (v[:600] if isinstance(v, str) else [str(i)[:200] for i in v][:8])
                for k, v in list(value.items())[:8]}}
    # Optional human trade-off (what the human gave up, and for what); stored only for human cases (stage_edit).
    tradeoff = clean_tradeoff(proposal.get('tradeoff'))
    if tradeoff:
        out['proposal']['tradeoff'] = tradeoff
    # Optional grounding (overlooked alternative, trigger, near-negative); older replies omit it.
    grounding = proposal.get('grounding')
    if isinstance(grounding, dict):
        action = grounding.get('overlookedAction')
        kept = {k: grounding[k].strip()[:400] for k in GROUNDING_TEXT
                if isinstance(grounding.get(k), str) and grounding[k].strip()}
        if (type(action) is int or isinstance(action, (dict, str))) and action not in ('', {}):
            kept['overlookedAction'] = action if not isinstance(action, str) else action[:200]
        if kept:
            out['proposal']['grounding'] = kept
    # Optional Strategy Generator part; replies without it (or with a malformed one) keep their old meaning.
    generated = generator.parse(choice.get(generator.KEY))
    if generated:
        out[generator.KEY] = generated
        generator.apply_to_proposal(out['proposal'], generated)
    return out


def review_notes():
    """Reviewer and Strategy Generator notes of the prompt overlay the entry point selected ('' without one)."""
    return overlays.block('reviewer') + overlays.block('strategy-generator')


def second_stage(model, packet, strategy_ids, extra_task=None, validator=None):
    """One review model call over the revealed evidence packet.

    ``validator(choice)`` (paired reviews) validates the extra part of the
    answer; its result is kept under ``review['paired']``.
    """
    task = REVIEW_TASK + '\n' + REVIEW_GROUNDING + ('\n' + extra_task if extra_task else '') + review_notes()
    text = task + '\n\n' + json.dumps({'REVIEW': packet}, separators=(',', ':'), default=str)
    completion = None
    try:
        completion = model.decide(text)
        choice = prompt_module._extract_json(completion['text'])
        review = _validate_review(choice, strategy_ids)
        if validator is not None:
            review['paired'] = validator(choice)
        return {'ok': True, 'review': review, 'model': completion['model'],
                'modelConfig': model.config(), 'durationMs': completion['durationMs'],
                'costUsd': completion.get('costUsd'), 'rawText': completion['text'], 'prompt': text}
    except (ModelError, ValueError, json.JSONDecodeError) as exc:
        failed = {'ok': False, 'error': str(exc), 'prompt': text, 'modelConfig': model.config(),
                  'errorKind': 'model-error' if isinstance(exc, ModelError) else 'invalid-output'}
        if completion is not None:
            failed.update(rawText=completion.get('text'), durationMs=completion.get('durationMs'),
                          costUsd=completion.get('costUsd'))
        return failed


# --- the core review entry point ----------------------------------------------

def _mechanical_expectation(env, action):
    """What the engine will visibly do (structural), kept separate from utility."""
    context = Match3Features(env).structural_setup_context(action)
    if not context.get('supported'):
        return {'supported': False, 'reason': context.get('reason'),
                'note': 'Mechanical projection unsupported for this action.'}
    return {
        'supported': True,
        'removedCells': context.get('removedCells', [])[:8],
        'tileMovements': context.get('tileMovements', [])[:8],
        'newRocketOpportunities': [
            {'type': o.get('type'), 'position': o.get('position'), 'bestObstacleReach': o.get('bestObstacleReach')}
            for o in context.get('opportunities', []) if str(o.get('type', '')).startswith('rocket')][:4],
        'note': 'Mechanical: visible removal/gravity only. Refill colours are unknown.',
    }


def _target_identity(target):
    return {'source': target.meta.get('source'), 'episode': target.meta.get('episode'),
            'log': target.meta.get('log'), 'step': target.meta.get('step'), 'level': target.meta.get('level'),
            'seed': target.meta.get('seed'), 'boardFingerprint': policy.board_fingerprint(target.env),
            'recordedAction': target.recorded}


def _recorded_inputs(target):
    """(blinding texts, observed evidence) for the recorded move of a target."""
    logged = decision = None
    meta = target.meta
    if meta.get('log') is not None and meta.get('step') is not None:
        path = Path(meta['log']) / f'{meta["step"]:03d}.json'
        logged = json.loads(path.read_text(encoding='utf8')) if path.is_file() else None
    elif meta.get('episode'):
        try:
            decision = states.read_episode(meta['episode'])['decisions'][meta['step']]
        except (ValueError, OSError, KeyError, IndexError, TypeError):
            decision = None  # the restored target's own rationale is still checked
    observed = None
    if logged and logged.get('observedResult') is not None:
        observed = {'loggedAction': logged.get('action'), 'observedResult': logged['observedResult'],
                    'note': 'The single observed outcome of the logged move in its game (refill as it happened).'}
    return paired.recorded_texts(target, logged=logged, decision=decision), observed


def paired_arms_for_target(target, directory, *, decision_model, strategy_store, case_store, texts,
                           retry_invalid=False, event=None):
    """Run (or reuse) both blind arms for one target; each persisted in ``directory``."""
    ctx = paired.case_context(target, texts=texts, identifiers=[target.meta.get('episode')])
    paths = {arm: Path(directory) / f'arm-{arm}.json' for arm in paired.ARMS}
    arms = paired.run_arms(paths, ctx, decision_model, strategy_store, case_store, retry_invalid=retry_invalid,
                           case_label=target.meta.get('source'), event=event)
    return arms, ctx, paths


def review(args, model=None, review_model=None):
    try:
        target = states.select(args)
    except ValueError as exc:
        raise SystemExit(str(exc))
    model = model or (FakeDecisionModel() if args.fake else ClaudeModel(model=args.model,
                      timeout=args.timeout, effort=args.effort))
    case_store, strategy_store = cases_module.CaseStore.load(), StrategyStore.load()
    explicit_reviewer = getattr(args, 'review_model', None)
    if review_model is None and explicit_reviewer and not args.fake:
        review_model = ClaudeModel(model=explicit_reviewer, timeout=getattr(args, 'review_timeout', None) or 300,
                                   effort=getattr(args, 'review_effort', None) or paired.REVIEW_EFFORT)
    if getattr(args, 'single_blind', False):
        return _single_blind_review(args, target, model, review_model, case_store, strategy_store)
    if review_model is None:
        review_model = model if args.fake else ClaudeModel(
            model=paired.REVIEW_MODEL, timeout=getattr(args, 'review_timeout', None) or 300,
            effort=getattr(args, 'review_effort', None) or paired.REVIEW_EFFORT)
    resume = getattr(args, 'resume_review', None)
    directory = Path(resume) if resume else OUTPUT_DIR / f'review-{target.meta["source"]}-{_now("%Y%m%dT%H%M%S%fZ")}'
    identity = _target_identity(target)
    saved = paired.read_json(directory / 'case.json')
    if resume and (saved is None or json.loads(json.dumps(saved['target'], default=str))
                   != json.loads(json.dumps(identity, default=str))):
        raise SystemExit(f'{directory} is not a paired review of this target; refusing to resume on it.')
    if saved is None:
        paired.write_json(directory / 'case.json', {'createdUtc': paired.utc(), 'target': identity,
                                                    'memory': 'baseline', 'decisionModel': model.config(),
                                                    'reviewModel': review_model.config()})
    texts, observed = _recorded_inputs(target)
    limit = getattr(args, 'max_decision_calls', None)
    decider = paired.LimitedModel(model, limit if limit is not None
                                  else len(paired.ARMS) * paired.needed_calls(policy.load_parameters()))
    arms, ctx, paths = paired_arms_for_target(target, directory, decision_model=decider,
                                              strategy_store=strategy_store, case_store=case_store, texts=texts,
                                              retry_invalid=getattr(args, 'retry_invalid', False),
                                              event=lambda kind, message: print(f'[{kind}] {message}'))
    state = paired.arms_state(arms)
    if state != 'complete':
        raise SystemExit(f'Paired arms incomplete ({paired.arms_problem(arms)}); nothing was reviewed or '
                         f'persisted. Arms are saved in {directory}; resume with --resume-review {directory}'
                         + (' --retry-invalid' if state == 'incomplete' else ''))
    report = review_target(target, review_model=review_model, rollouts=args.rollouts,
                           alternatives=args.alternatives, model_review=not args.no_model_review,
                           case_store=case_store, strategy_store=strategy_store, paired_arms=arms, paired_ctx=ctx,
                           extra_packet={'observedEvidence': observed} if observed else None)
    report['paired']['records'] = {arm: str(path) for arm, path in paths.items()}
    final, derived, proposed_case = report['final'], report['derived'], report['proposedCase']
    if report['stage2Review'].get('ok'):
        report['applied'] = _apply_review_action(args, proposed_case, final, derived, case_store, strategy_store)
    else:
        report['applied'] = {'action': args.action, 'written': False, 'suggested': final['proposal'],
                             'note': 'Paired review incomplete (no validated synthesis); nothing persisted.'}
    log_path = paired.write_json(directory / 'report.json', report)
    report['logPath'] = str(log_path)
    arm_text = ' | '.join(f'{arm} {report["paired"]["arms"][arm]["action"]}' for arm in paired.ARMS)
    print(f'Paired review ({report["mode"]}): {arm_text} vs recorded {target.recorded} | verdict '
          f'{final["verdict"]} ({proposed_case["reviewSource"]}) | proposal {final["proposal"]}')
    print(f'Proposed case id: {proposed_case["id"]} | applied: {report["applied"]}')
    print('Wrote', log_path)
    return report


def _single_blind_review(args, target, model, review_model, case_store, strategy_store):
    """The earlier one-call review (agent prompt blind decision); kept behind --single-blind."""
    report = review_target(target, model=model, review_model=review_model, rollouts=args.rollouts,
                           alternatives=args.alternatives, model_review=not args.no_model_review,
                           case_store=case_store, strategy_store=strategy_store)
    final, derived, proposed_case = report['final'], report['derived'], report['proposedCase']
    report['applied'] = _apply_review_action(args, proposed_case, final, derived, case_store, strategy_store)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_DIR / f'review-{target.meta["source"]}-{_now("%Y%m%dT%H%M%S%fZ")}.json'
    log_path.write_text(json.dumps(report, indent=2, default=str) + '\n', encoding='utf8')
    report['logPath'] = str(log_path)
    print(f'Review ({report["mode"]}): {report["stage1Blind"]["action"]} vs recorded {target.recorded} | '
          f'verdict {final["verdict"]} ({proposed_case["reviewSource"]}) | proposal {final["proposal"]}')
    print(f'Proposed case id: {proposed_case["id"]} | applied: {report["applied"]}')
    print('Wrote', log_path)
    return report


def review_target(target, *, model=None, review_model=None, blind=None, rollouts=2, alternatives=2,
                  model_review=True, case_store=None, strategy_store=None, memory=None,
                  extra_packet=None, extra_task=None, paired_arms=None, paired_ctx=None):
    """Blind decision, reveal, rollouts and second-stage review of ONE restored
    target. Persists NOTHING; returns the full report (incl. ``final``).

    ``blind`` may supply an already-made decision record that was blind to the
    revealed move (e.g. the agent's own logged self-play decision), in which case
    no stage-1 model call is made. ``memory`` selects the strategy/case memory
    used for the blind decision and the review packet (default: shipped
    baseline). ``extra_packet`` adds keys to the REVIEW packet and
    ``extra_task`` appends instructions to the review task text.

    ``paired_arms`` (``{arm: persisted record}``, both ``answered``) with their
    ``paired_ctx`` (``llm_v2_paired.case_context``) make this the paired
    synthesis: the memory arm is the blind decision, both answers and the
    shared neutral board/actions go to the reviewer under ``paired``, and the
    answer must also assess each arm and list missed opportunities.
    """
    env, recorded, meta = target.env, target.recorded, target.meta
    parameters = policy.load_parameters()
    if case_store is None or strategy_store is None:
        strategy_store, case_store = memory_module.load(memory)
    observed_before = json.dumps(env.observe(), sort_keys=True)

    if paired_arms is not None:
        if paired.arms_state(paired_arms) != 'complete' or paired_ctx is None:
            raise ValueError('A paired review needs both arms answered and persisted first.')
        blind = paired.blind_from_arm(paired_arms['memory'], env)

    # STAGE 1 — blind decision (recorded move, rationale, outcome and this
    # state's own cases are not visible to the model).
    if blind is None:
        blind = policy.decide(env, parameters, model=model, model_config=model.config(), record=False,
                              blind=True, episode=meta.get('episode'), step=meta.get('step'), memory=memory)
    review_model = review_model or model
    if json.dumps(env.observe(), sort_keys=True) != observed_before:
        raise SystemExit('Internal error: the blind decision changed the reviewed state.')

    # REVEAL + compare, with training rollouts keyed by their OWN action.
    evidence = tools.collect(env, parameters)
    by_key = {json.dumps(canonical_action(r['action']), sort_keys=True): r for r in evidence['rows']}
    key = lambda action: json.dumps(canonical_action(action), sort_keys=True)  # noqa: E731
    agent_row = by_key[key(blind['action'])]
    recorded_row = by_key[key(recorded)] if recorded is not None else None
    no_memory_row = by_key[key(paired_arms['no-memory']['choice']['action'])] if paired_arms else None
    candidates = [agent_row] + ([recorded_row] if recorded_row is not None and recorded_row is not agent_row else [])
    if no_memory_row is not None and all(no_memory_row is not c for c in candidates):
        candidates.append(no_memory_row)
    for index in evidence['candidateOrder']:
        if len(candidates) >= 2 + alternatives + (1 if no_memory_row is not None else 0):
            break
        if all(evidence['rows'][index] is not c for c in candidates):
            candidates.append(evidence['rows'][index])
    outcomes = {key(row['action']): {'action': row['action'], 'role': (
        'blind-agent' if row is agent_row else 'recorded' if row is recorded_row
        else 'blind-no-memory' if row is no_memory_row else 'alternative'),
        'evidence': _compact_row(row), 'rollouts': _rollouts(env, row['action'], rollouts)}
        for row in candidates}
    if recorded_row is agent_row and recorded_row is not None:
        outcomes[key(agent_row['action'])]['role'] = 'blind-agent+recorded'
    if paired_arms:
        for arm, row in (('memory', agent_row), ('no-memory', no_memory_row)):
            outcomes[key(row['action'])].setdefault('pairedArms', []).append(arm)

    derived = derive_analysis(evidence, agent_row, recorded_row, outcomes, blind, target, strategy_store)
    related = case_store.for_state(blind['boardFingerprint'], episode=meta.get('episode'), step=meta.get('step'))
    consulted = case_store.list_refs(sorted({c['id'] for c in related} | set(blind['caseRefsAvailable'])))

    # STAGE 2 — model review of the revealed packet (validated; else derived).
    strategy_ids = {s['id'] for s in strategy_store.strategies()}
    compared = [index for index, row in enumerate(evidence['rows']) if any(row is c for c in candidates)]
    packet = {
        'blindDecision': {'action': blind['action'], 'route': derived['agentRoute'],
                          'rationale': blind['rationale'], 'strategies': blind['strategies'],
                          'caseRefsFetched': blind['caseRefsFetched'], **claims.withheld(blind)},
        'revealed': {'recordedAction': recorded, 'recordedRationale': target.recorded_rationale,
                     'source': meta['source']},
        'board': {k: evidence['board'][k] for k in ('activeGoals', 'movesLeft', 'goals')},
        'candidates': list(outcomes.values()),
        'relatedCases': consulted,
        'strategies': [{'id': s['id'], 'version': s['version'], 'summary': s['summary'],
                        **({'rule': s['rule']} if s.get('rule') else {})}
                       for s in strategy_store.strategies()],
        'derived': {k: derived[k] for k in ('verdict', 'applicabilityText', 'decisionImpactText',
                                            'exceptions', 'proposal', 'ruleRoute')},
        'verifierChecks': verifiers.review_view(evidence, strategy_store.strategies(), compared),
    }
    packet.update(extra_packet or {})
    validator = None
    if paired_arms:
        packet['paired'] = paired.review_section(paired_arms, paired_ctx, recorded, strategy_store)
        extra_task = (extra_task + '\n' if extra_task else '') + paired.PAIRED_REVIEW_TASK
        legal_ids = set(range(len(evidence['rows'])))
        validator = lambda choice: paired.validate_review_part(choice, legal_ids)  # noqa: E731
    stage2 = second_stage(review_model, packet, strategy_ids, extra_task=extra_task, validator=validator) \
        if model_review else {'ok': False, 'error': 'model review disabled (--no-model-review)'}
    final = stage2['review'] if stage2['ok'] else {
        'verdict': derived['verdict'], 'applicability': derived['applicabilityText'],
        'decisionImpact': derived['decisionImpactText'], 'exceptions': derived['exceptions'],
        'proposal': derived['proposal']}
    generator.link(final, evidence, env)

    case_action = recorded if recorded is not None else blind['action']
    case_outcome = outcomes[key(case_action)]
    reference_row = recorded_row or agent_row
    if final['proposal'].get('verifier'):  # does the named check hold for the very move the strategy came from?
        index = next(i for i, row in enumerate(evidence['rows']) if row is reference_row)
        final['proposal']['verifierAtCase'] = verifiers.check(evidence, final['proposal']['verifier'], index)
    proposed_case = {
        'provenance': {'source': meta['source'], 'episode': meta.get('episode'), 'step': meta.get('step'),
                       'log': meta.get('log'), 'actor': meta.get('actor'), 'level': meta.get('level'),
                       'seed': meta.get('seed'), 'version': meta.get('version'),
                       'stateFingerprint': blind['boardFingerprint'],
                       'reviewedUtc': _now(), 'policyId': policy.POLICY_ID},
        'state': {'summary': f"{len(evidence['rows'])} legal actions; active goals "
                  f"{evidence['board']['activeGoals']}; moves left {evidence['board']['movesLeft']}.",
                  'activeGoals': evidence['board']['activeGoals'], 'movesLeft': evidence['board']['movesLeft']},
        'action': case_action,
        'rationale': {'original': (target.recorded_rationale or {}).get('text'),
                      'originalAuthor': (target.recorded_rationale or {}).get('author'),
                      # Engine evidence that replaced a refused explanation is not a reason. The refused
                      # text itself stays in the review report: cases can be shown to the agent later.
                      'inferred': blind['rationale'] if not claims.withheld(blind)
                      and (recorded is None or recorded_row is agent_row) else None,
                      'blindAgent': {'action': blind['action'], 'rationale': blind['rationale'],
                                     'strategies': blind['strategies'],
                                     **({'explanationSource': claims.ENGINE} if claims.withheld(blind) else {})}},
        'alternatives': [dict(o) for k, o in outcomes.items() if k != key(case_action)],
        'expectation': {
            'observable': (blind.get('expectation') or {}).get('observable') if recorded is None else None,
            'conditions': (blind.get('expectation') or {}).get('conditions') if recorded is None else None,
            'mechanical': _mechanical_expectation(env, case_action),
            'utility': reference_row['rocketPlan'],
        },
        'outcome': {'action': case_action, 'rollouts': case_outcome['rollouts'],
                    'meanGoalsClearedDelta': _mean_delta(case_outcome['rollouts']),
                    'refillDependent': True, 'rolloutsInterpreted': len(case_outcome['rollouts']),
                    'note': 'Training rollouts of THIS action; each is one outcome, not a probability.'},
        'applicability': final['applicability'],
        'applicabilityConditions': derived['applicability'],
        'decisionImpact': final['decisionImpact'],
        'exceptions': final['exceptions'],
        'verdict': final['verdict'],
        'reviewSource': 'model-second-stage' if stage2['ok'] else 'evidence-derived',
        'strategyVersionsAtReview': {s['id']: s['version'] for s in strategy_store.strategies()},
        'relatedCases': [c['id'] for c in related],
        'label': 'hypothesis',
    }
    proposed_case['id'] = cases_module.make_id(proposed_case)

    report = {
        'mode': meta['source'],
        'provenance': proposed_case['provenance'],
        'originalRules': {'directionalSwaps': env.directional_swaps, 'legalActionCount': len(evidence['rows'])},
        'stage1Blind': {'action': blind['action'], 'rationale': blind['rationale'],
                        'strategies': blind['strategies'], 'expectation': blind['expectation'],
                        'decisionSource': blind['decisionSource'], 'excludedCaseIds': blind['excludedCaseIds'],
                        'caseRefsAvailable': blind['caseRefsAvailable'], 'caseRefsFetched': blind['caseRefsFetched'],
                        'actionDetailsFetched': blind['actionDetailsFetched'], 'timing': blind['timing'],
                        **claims.withheld(blind)},
        'reveal': {'recordedAction': recorded, 'recordedRationale': target.recorded_rationale,
                   'agentMatchesRecorded': recorded_row is agent_row if recorded_row else None},
        'candidates': list(outcomes.values()),
        'derived': derived,
        'stage2Review': {k: v for k, v in stage2.items() if k != 'prompt'},
        'stage2Prompt': stage2.get('prompt'),
        'separation': {'originalRationale': proposed_case['rationale']['original'],
                       'agentRationale': blind['rationale'],
                       'mechanicalExpectation': proposed_case['expectation']['mechanical'],
                       'decisionUtility': proposed_case['expectation']['utility']},
        'relatedCasesConsulted': consulted,
        'proposedCase': proposed_case,
        'proposal': final['proposal'],
        'final': final,
        'availableActions': list(REVIEW_ACTIONS),
    }
    if paired_arms:
        report['stage1Blind']['pairedArm'] = 'memory'
        report['paired'] = {'arms': {arm: paired.arm_summary(record, recorded)
                                     for arm, record in paired_arms.items()},
                            'comparison': packet['paired']['comparison'],
                            'review': final.get('paired'),
                            'note': 'Two fresh, independent blind calls (same model, neutral prompt); only '
                                    'strategy memory differed. Both were persisted before this review.'}
    return report


def stage_edit(action, proposed_case, final, derived, case_store, strategy_store, *, strategy, tag,
               label='hypothesis', name=None, rationale=None, date=None):
    """Apply one reviewed edit to the given IN-MEMORY stores (no file writes).

    ``link`` adds a tagged case ref; ``refine`` merges applicability (and uses a
    validated ``revisedSummary`` if the review supplied one); ``propose-strategy``
    appends a new version-1 strategy; ``keep`` only stores the case. Both store the
    Strategy Generator's structured ``rule`` and ``verifier`` when the proposal
    carries them, and the provenance (human or self-play) of the reviewed case. A
    new strategy with a verifier gets no applicability filter from its one case:
    the verifier tests its trigger on every board. A human case's ``tradeoff``
    (opportunity, actual competing gain, judgement) is stored on link, refine and
    new strategies and survives later refines; a refine keeps only the prerequisites
    that the earlier rule and the new case share. Each strategy
    change is a new version retaining the full previous version. Raises
    ``ValueError`` on conflicts or unresolved case refs.
    """
    stored, case_id = case_store.append_or_get(dict(proposed_case, label=label))
    result = {'action': action, 'caseStored': stored, 'caseId': case_id}
    date = date or _now('%Y-%m-%d')
    proposal = final['proposal']
    origin = generator.provenance(proposed_case)
    # A refined strategy keeps its text unless the review replaced it; the rule must match that text.
    own_text = action != 'refine' or proposal.get('revisedSummary')
    rule = proposal.get('rule') if own_text else None
    verifier = verifiers.known(proposal.get('verifier')) if own_text else None
    sequence = clean_sequence(proposal.get('sequence')) if own_text and rule else None  # provisional plan order
    # Hard prerequisites travel with the rule text they belong to; only known engine facts are stored.
    hard = prerequisites.clean(proposal.get('prerequisites'), known_only=True) if own_text and rule else None
    if action == 'refine' and hard is not None:  # a refinement widens the trigger: keep only shared conditions
        hard = prerequisites.refined(strategy_store.get(strategy), hard)
    # A human trade-off (what the player gave up, and for what) is evidence like a case ref: kept on every edit.
    tradeoff = clean_tradeoff(proposal.get('tradeoff')) if origin.get('origin') == 'human' else None
    tradeoffs = [{**tradeoff, 'caseId': case_id,
                  'provenance': {k: origin[k] for k in ('source', 'episode', 'step', 'level', 'log') if k in origin}}] \
        if tradeoff else []
    if verifier and proposal.get('verifierAtCase'):
        origin['mechanicsAtCase'] = {'verifier': verifier, 'status': proposal['verifierAtCase']['status']}
    rationale = rationale or f'{action}: reviewed case {case_id} ({final["verdict"]}). {final["decisionImpact"]}'
    if action == 'link':
        strategy_store.revise(strategy, rationale=rationale[:600], date=date,
                              add_case_refs=[{'id': case_id, 'tag': tag}], add_tradeoffs=tradeoffs)
    elif action == 'refine':
        current = strategy_store.get(strategy)['applicability']
        merged = {'goalTypes': sorted(set(current.get('goalTypes', [])) | set(derived['applicability']['goalTypes'])),
                  'signals': sorted(set(current.get('signals', [])) | set(derived['applicability']['signals']))}
        strategy_store.revise(strategy, rationale=rationale[:600], date=date, applicability=merged,
                              summary=proposal.get('revisedSummary'), rule=rule, verifier=verifier, provenance=origin,
                              sequence=sequence, prerequisites=hard,
                              expected_benefit=rule['benefit'] if rule else None,
                              add_case_refs=[{'id': case_id, 'tag': tag}], add_tradeoffs=tradeoffs)
    elif action == 'propose-strategy':
        summary = proposal.get('revisedSummary') or proposal.get('summary') or final['applicability']
        benefit = rule['benefit'] if rule else final['decisionImpact'][:300]
        applicability = {'goalTypes': [], 'signals': []} if verifier else derived['applicability']
        entry = {'id': strategy, 'version': 1,
                 'name': name or proposal.get('strategyName') or strategy.replace('_', ' '),
                 'summary': summary, **({'rule': rule} if rule else {}),
                 **({'sequence': sequence} if sequence else {}),
                 **({'prerequisites': hard} if hard is not None else {}),
                 **({'verifier': verifier} if verifier else {}), 'applicability': applicability,
                 'expectedBenefit': benefit, 'detectorRef': None, 'provenance': origin,
                 'caseRefs': [{'id': case_id, 'tag': 'supporting', 'addedInVersion': 1}],
                 **({'tradeoffs': tradeoffs} if tradeoffs else {}),
                 'changeLog': [{'version': 1, 'date': date, 'rationale': rationale[:600],
                                'applicability': applicability,
                                'expectedBenefit': benefit, 'detectorRef': None}]}
        if not strategy_store.append(entry):
            raise ValueError(f'Strategy {strategy} already exists.')
    elif action != 'keep':
        raise ValueError(f'Unknown edit action {action!r}.')
    missing = strategy_store.missing_case_refs(case_store)
    if missing:
        raise ValueError(f'Unresolved strategy case refs {missing}.')
    if action != 'keep':
        result['strategy'] = strategy
        result['strategyVersion'] = strategy_store.get(strategy)['version']
        result['tag'] = tag if action in ('link', 'refine') else 'supporting'
    return result


def _apply_review_action(args, proposed_case, final, derived, case_store, strategy_store):
    """keep | link | refine | propose-strategy | propose-detector | proposed. Writes need --yes."""
    action = args.action
    proposal = final['proposal']
    if action == 'proposed':
        action = proposal['kind']
    if not action:
        return {'action': None, 'written': False, 'suggested': proposal,
                'note': 'Dry run: nothing persisted. Use --action proposed --yes to apply the suggestion.'}
    if action == 'propose-detector':
        name = args.name or proposal.get('name') or 'review_gap_detector'
        if not args.yes:
            return {'action': action, 'written': False, 'note': f'Would draft detector proposal {name!r}.'}
        draft(name, description=proposal.get('summary') or final['decisionImpact'],
              applicability=final['applicability'])
        return {'action': action, 'written': True, 'detector': name,
                'note': 'Drafted; implement detect() + FIXTURES, validate, then promote (reviewed).'}
    strategy = args.strategy or proposal.get('strategy')
    tag = args.tag or proposal.get('tag') or 'uncertain'
    if action in ('link', 'refine') and strategy_store.get(strategy or '') is None:
        raise SystemExit(f'--action {action} needs an existing --strategy (got {strategy!r}).')
    if action == 'propose-strategy':
        strategy = args.strategy_id or strategy
        if not strategy or not strategy.isidentifier() or strategy_store.get(strategy) is not None:
            raise SystemExit('--action propose-strategy needs a new identifier (--strategy-id).')
    if not args.yes:
        return {'action': action, 'written': False, 'strategy': strategy, 'tag': tag,
                'proposedCaseId': proposed_case['id'], 'note': 'Would persist (append-only). Re-run with --yes.'}
    try:
        result = stage_edit(action, proposed_case, final, derived, case_store, strategy_store,
                            strategy=strategy, tag=tag, label=args.label, name=args.name,
                            rationale=args.rationale)
    except ValueError as exc:
        raise SystemExit(f'Refusing to save: {exc}')
    result['written'] = True
    case_store.save()
    if action != 'keep':
        strategy_store.save()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--review', action='store_true', help='Blind decision, reveal, second-stage review.')
    group.add_argument('--simulate', action='store_true', help='Sampled candidate investigation (training-only).')
    group.add_argument('--draft', metavar='NAME', help='Stage a detector proposal template.')
    group.add_argument('--generate', metavar='NAME', help='Author a detector proposal via the model.')
    group.add_argument('--stage-authored', metavar='RECORD',
                       help='Stage a learning-run Tool Author record (tool-authoring/<id>/record.json); needs --yes.')
    group.add_argument('--validate', metavar='NAME', help='Gate, fixture-test and invariant-check a proposal.')
    group.add_argument('--promote', metavar='NAME', help='Reviewed promotion into the approved manifest.')
    parser.add_argument('--episode', help='Episode id (human or recorded self-play step).')
    parser.add_argument('--game-log', help='play_llm_v2.py log directory (self-play log).')
    parser.add_argument('--step', type=int, help='Decision step within --episode / --game-log.')
    parser.add_argument('--self-play', action='store_true', help='Review a fresh --level/--seed state.')
    parser.add_argument('--action', choices=REVIEW_ACTIONS, help='What to persist (writes need --yes).')
    parser.add_argument('--strategy', help='Strategy id for link/refine (default: the proposal).')
    parser.add_argument('--strategy-id', help='New strategy id for propose-strategy.')
    parser.add_argument('--tag', choices=('supporting', 'counterexample', 'uncertain'),
                        help='Case-ref tag (default: the proposal).')
    parser.add_argument('--label', default='hypothesis', choices=('verified', 'hypothesis'))
    parser.add_argument('--name', help='Detector name / strategy display name.')
    parser.add_argument('--rationale', help='Change rationale recorded in the strategy change log.')
    parser.add_argument('--rollouts', type=int, default=2, help='Training rollouts per candidate (default 2).')
    parser.add_argument('--alternatives', type=int, default=2, help='Extra evidence alternatives (default 2).')
    parser.add_argument('--no-model-review', action='store_true', help='Skip the second model call.')
    parser.add_argument('--review-model', help=f'Review/synthesis model (paired default {paired.REVIEW_MODEL}; '
                                               '--single-blind default: --model).')
    parser.add_argument('--review-effort', default=paired.REVIEW_EFFORT,
                        choices=('low', 'medium', 'high', 'xhigh', 'max'))
    parser.add_argument('--review-timeout', type=int, default=300, help='Review CLI timeout (seconds).')
    parser.add_argument('--max-decision-calls', type=int,
                        help='Blind-arm decision call budget (default 2 arms x calls per decision).')
    parser.add_argument('--resume-review', metavar='DIR',
                        help='Resume a paired review directory: answered arms are reused, failed ones retried.')
    parser.add_argument('--retry-invalid', action='store_true', help='With --resume-review, retry invalid arms.')
    parser.add_argument('--single-blind', action='store_true',
                        help='Earlier one-call review (agent-prompt blind decision) instead of paired arms.')
    parser.add_argument('--fake', action='store_true', help='Use the offline deterministic model (no CLI).')
    parser.add_argument('--weight-key', help='parameters.json weight key for --promote.')
    parser.add_argument('--allow-inactive', action='store_true',
                        help='Promote a detector that never fired on the sampled play-time contexts.')
    parser.add_argument('--reviewer', help='Reviewer name recorded on promotion.')
    parser.add_argument('--yes', action='store_true', help='Confirm a reviewed write.')
    parser.add_argument('--model', default=DEFAULT_MODEL, help=f'Claude model (default {DEFAULT_MODEL}).')
    parser.add_argument('--effort', default='low', choices=('low', 'medium', 'high', 'xhigh', 'max'))
    parser.add_argument('--timeout', type=int, default=120, help='CLI timeout (seconds).')
    parser.add_argument('--level', default='royal-kingdom-48')
    parser.add_argument('--seed', default='llm-v2-train-001')
    parser.add_argument('--decisions', type=int, default=4, help='Candidates for --simulate.')
    parser.add_argument('--samples', type=int, default=3, help='Transition samples per candidate.')
    args = parser.parse_args()
    if args.review:
        if args.rollouts < 1 or args.alternatives < 0 or (args.max_decision_calls is not None
                                                          and args.max_decision_calls < 0):
            parser.error('--rollouts must be positive and --alternatives/--max-decision-calls non-negative.')
        if args.single_blind and (args.resume_review or args.retry_invalid):
            parser.error('--resume-review/--retry-invalid apply to the paired review only.')
        review(args)
    elif args.draft:
        draft(args.draft)
    elif args.generate:
        if args.samples < 1:
            parser.error('--samples must be positive.')
        generate(args.generate, args)
    elif args.stage_authored:
        stage_authored(args.stage_authored, yes=args.yes, name=args.name)
    elif args.validate:
        if not validate(args.validate)['passed']:
            sys.exit(1)
    elif args.promote:
        promote(args.promote, args)
    else:
        if min(args.decisions, args.samples) < 1:
            parser.error('--decisions and --samples must be positive.')
        simulate(args.level, args.seed, args.decisions, args.samples)


if __name__ == '__main__':
    main()
