#!/usr/bin/env python3
"""Training workflow for the LLM strategy agent (v1).

Training is where expensive, offline investigation is allowed. Every operation is
kept strictly separate from evaluation; evaluation always runs the frozen set.

  --simulate     Sample full transitions for the bounded candidate moves of one
                 state so a human (or the model, during --generate) can
                 investigate an important move. Uses
                 ``Match3Features.rationale_transition``, which advances a private
                 deep copy with independent RNG. DEEP SIMULATION, TRAINING-ONLY;
                 evaluation never calls it.

  --draft NAME   Stage an empty detector proposal template under
                 ``llm_v1/proposals/`` for hand authoring.

  --generate NAME
                 Send a selected state/action/rationale plus training-only
                 simulation evidence to Claude, receive a pure ``detect(context)``
                 source and an applicability note, screen it with the AST gate
                 and SAVE it as a proposal. The source is NOT executed, validated
                 or promoted by this step. Select the state with --episode/--step
                 (verified reconstruction of a recorded human example) or with
                 --level/--seed (the top-evidence candidate of a fresh state).

  --validate NAME
                 Import a staged proposal and run its ``detect(context)`` against
                 real ``structural_setup_context`` samples. Checks it is
                 pure-shaped, never raises and needs only the context dict.
                 Validation gates promotion; it does not promote.

  --promote NAME Explicit, reviewed promotion (requires --yes and --weight-key).
                 Re-runs the AST gate and validation, then freezes the detector
                 source into ``llm_v1/approved/`` and records it (with its source
                 fingerprint) in ``approved_manifest.json``. Only manifest-listed
                 modules load at evaluation; raw proposals never do.

Proposals are never imported by ``detectors.py`` and never affect a decision.
"""
import argparse
from datetime import datetime, timezone
import importlib
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from match3 import Match3, canonical_action  # noqa: E402
from agents.match3.helpers import Match3Features  # noqa: E402
from agents.match3.llm_v1 import policy, tools, codegen, plugins  # noqa: E402
from agents.match3.llm_v1.model import CodexModel, DEFAULT_CODEX_MODEL as DEFAULT_MODEL  # noqa: E402

PROPOSALS_DIR = ROOT / 'backend' / 'agents' / 'match3' / 'llm_v1' / 'proposals'
APPROVED_DIR = ROOT / 'backend' / 'agents' / 'match3' / 'llm_v1' / 'approved'
OUTPUT_DIR = ROOT / 'output' / 'llm-training'

TEMPLATE = '''"""PROPOSED detector: __NAME__ (staged, NOT used at evaluation).

Fill ``detect`` with a pure function of the structural setup ``context`` only.
No imports, no filesystem/engine access, no dunder tricks (the AST gate rejects
them). Return a list of opportunity dicts, each with a string ``type`` and an
integer ``position`` ``[row, column]``. Validate with
``scripts/llm_training.py --validate __NAME__`` and promote with
``--promote __NAME__ --weight-key <key> --yes`` only after review.
"""

NAME = "__NAME__"
DESCRIPTION = "TODO: describe the actionable opportunity this detector exposes."
APPLICABILITY = "TODO: when is this detector relevant?"


def detect(context):
    """context: output of Match3Features.structural_setup_context(action)."""
    if not context.get("supported"):
        return []
    found = []
    # Example shape (replace with real logic):
    # for item in context.get("opportunities", []):
    #     found.append({"type": item["type"], "position": list(item["position"]),
    #                   "followupAction": item["followupAction"]})
    return found
'''


def _proposal_module(name):
    return importlib.import_module(f'agents.match3.llm_v1.proposals.{name}_proposal')


def _require_identifier(name):
    if not name.isidentifier():
        raise SystemExit('Proposal name must be a valid Python identifier.')


def draft(name, body_path=None):
    _require_identifier(name)
    target = PROPOSALS_DIR / f'{name}_proposal.py'
    if target.exists():
        raise SystemExit(f'Proposal already staged: {target}. Edit or validate it instead.')
    content = TEMPLATE.replace('__NAME__', name)
    if body_path:
        # A hand- or model-suggested body may be dropped in for review. It is only
        # written to staging and still requires validation and reviewed promotion.
        content += '\n\n# --- suggested body (unreviewed) ---\n'
        content += Path(body_path).read_text(encoding='utf8')
    target.write_text(content, encoding='utf8')
    print(f'Drafted proposal: {target}')
    print('Next: implement detect(), then --validate', name)


def _sample_contexts(limit=40):
    """Collect real structural_setup_context dicts across levels/seeds."""
    samples = []
    for level in ('royal-kingdom-48', 'pilot', 'royal-kingdom-69'):
        env = Match3(level)
        env.reset(f'training-sample:{level}')
        sensor = Match3Features(env)
        for action in sensor.legal_actions():
            samples.append(sensor.structural_setup_context(action))
            if len(samples) >= limit:
                return samples
    return samples


def _check_detect_purity(name, detect):
    """Run a detect(context) against real samples; raise SystemExit on any issue."""
    contexts = _sample_contexts()
    checked = 0
    for context in contexts:
        snapshot = json.dumps(context, sort_keys=True, default=str)
        try:
            result = detect(context)
        except Exception as exc:  # noqa: BLE001 - validation surfaces any failure
            raise SystemExit(f'detect() raised on a sample context: {exc!r}')
        if json.dumps(context, sort_keys=True, default=str) != snapshot:
            raise SystemExit('detect() mutated its input context; it must be pure.')
        if not isinstance(result, list):
            raise SystemExit('detect() must return a list of opportunity dicts.')
        for item in result:
            if not isinstance(item, dict) or 'type' not in item or 'position' not in item:
                raise SystemExit('Each opportunity needs a "type" and a "position".')
            position = item['position']
            if (not isinstance(position, (list, tuple)) or len(position) != 2
                    or any(type(v) is not int for v in position)):
                raise SystemExit('"position" must be two integer coordinates [row, column].')
        checked += 1
    return checked


def validate(name):
    try:
        module = _proposal_module(name)
    except ModuleNotFoundError:
        raise SystemExit(f'No staged proposal named {name!r}. Run --draft/--generate {name} first.')
    detect = getattr(module, 'detect', None)
    if not callable(detect):
        raise SystemExit('Proposal must expose a callable detect(context).')
    source = _proposal_source(module, detect)
    gate_reasons = plugins.ast_gate(source)
    if gate_reasons:
        raise SystemExit('Proposal fails the AST gate (static lint, not a sandbox): '
                         + '; '.join(gate_reasons))
    checked = _check_detect_purity(name, detect)
    print(f'Validated {name}: AST gate clean; ran purely on {checked} sample contexts.')
    print('Promote with --promote', name, '--weight-key <key> --yes (reviewed).')


def _proposal_source(module, detect):
    """The exact detector source to gate/freeze: GENERATED_SOURCE or detect()'s."""
    source = getattr(module, 'GENERATED_SOURCE', None)
    if isinstance(source, str) and source.strip():
        return source
    return inspect.getsource(detect)


def simulate(level, seed, decisions, samples):
    """Investigate candidate moves of one state via sampled full transitions.

    TRAINING-ONLY. Reports goal/status deltas per candidate over independent
    samples so the setup-vs-outcome gap is visible before authoring a detector.
    """
    env = Match3(level)
    env.reset(seed)
    report = _simulate_report(env, level, seed, decisions, samples)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path = OUTPUT_DIR / f'simulate-{level}-{stamp}.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report, indent=2))
    print('Wrote', path)


def _simulate_report(env, level, seed, decisions, samples, only_action=None):
    """Shared sampled-transition evidence (training-only) for simulate/generate."""
    sensor = Match3Features(env)
    evidence = tools.collect(env, policy.load_parameters())
    before = sensor.observation()
    active = [g for g in before['goals'] if g['cleared'] < g['target']]
    report = {'level': level, 'seed': seed, 'simulation': 'training-only',
              'note': 'Deep sampled transitions; never used at evaluation.',
              'activeGoals': [g['type'] for g in active], 'candidates': []}
    if only_action is not None:
        indices = [i for i, row in enumerate(evidence['rows'])
                   if canonical_action(row['action']) == canonical_action(only_action)]
    else:
        indices = list(evidence['candidateOrder'][:decisions])
    for index in indices:
        action = evidence['rows'][index]['action']
        outcomes = []
        for sample_id in range(samples):
            after = sensor.rationale_transition(action, sample_id=sample_id).observation()
            cleared = sum(g['cleared'] for g in after['goals']) - sum(g['cleared'] for g in before['goals'])
            outcomes.append({'sample': sample_id, 'goalsClearedDelta': cleared,
                             'movesLeft': after['moves']})
        report['candidates'].append({'actionIndex': index, 'action': action,
                                      'evidenceScore': round(evidence['rows'][index]['score'], 4),
                                      'samples': outcomes})
    return report


# --- state selection for --generate -------------------------------------------

def _read_episode(identity):
    from human_review import read_episode
    return read_episode(identity)


def _select_example(args):
    """Return (env, legal_action, rationale, meta) for the generation example."""
    parameters = policy.load_parameters()
    if args.episode is not None:
        if args.step is None:
            raise SystemExit('--episode requires --step.')
        from episode_state import restore
        episode = _read_episode(args.episode)
        decisions = episode.get('decisions', [])
        if not isinstance(args.step, int) or not 0 <= args.step < len(decisions):
            raise SystemExit('--step is out of range for this episode.')
        env = restore(episode, args.step, _read_episode)  # verified reconstruction
        env.directional_swaps = False
        decision = decisions[args.step]
        recorded = canonical_action(decision['action'])
        legal = _match_legal(env, recorded)
        if legal is None:
            raise SystemExit('Recorded human action is not legal in the reconstructed state.')
        meta = {'source': 'human-episode', 'episode': args.episode, 'step': args.step,
                'level': episode['environment'].get('levelId'), 'seed': episode.get('seed')}
        return env, legal, decision.get('rationale'), meta
    # Fresh state: author from the top-evidence candidate (no human rationale).
    env = Match3(args.level)
    env.reset(args.seed)
    evidence = tools.collect(env, parameters)
    order = evidence['candidateOrder']
    if not order:
        raise SystemExit('No legal candidate move in the selected state.')
    action = evidence['rows'][order[0]]['action']
    meta = {'source': 'level-seed', 'level': args.level, 'seed': args.seed}
    return env, action, None, meta


def _match_legal(env, canonical):
    sensor = Match3Features(env)
    for action in sensor.legal_actions():
        if canonical_action(action) == canonical:
            return action
    return None


def _example_payload(env, action, rationale, meta, samples):
    sensor = Match3Features(env)
    evidence = tools.collect(env, policy.load_parameters())
    chosen = next((row for row in evidence['rows']
                   if canonical_action(row['action']) == canonical_action(action)), None)
    candidate_evidence = {name: result.get('signals', {})
                          for name, result in chosen['detectors'].items()} if chosen else {}
    level = meta.get('level') or getattr(env, 'level_id', None)
    seed = meta.get('seed') or getattr(env, 'seed', None)
    simulation = _simulate_report(env, level, seed, 0, samples, only_action=action)
    return {
        'source': meta['source'], 'level': level, 'seed': seed,
        'episode': meta.get('episode'), 'step': meta.get('step'),
        'action': action, 'rationale': rationale,
        'board': tools.board_summary(sensor),
        'setupContext': sensor.structural_setup_context(action),
        'candidateEvidence': candidate_evidence,
        'simulation': simulation,
    }


def generate(name, args, model=None):
    _require_identifier(name)
    target = PROPOSALS_DIR / f'{name}_proposal.py'
    if target.exists():
        raise SystemExit(f'Proposal already staged: {target}. Remove it before regenerating.')
    env, action, rationale, meta = _select_example(args)
    example = _example_payload(env, action, rationale, meta, args.samples)
    prompt = codegen.build_generation_prompt(example)
    model = model or CodexModel(model=args.model, timeout=args.timeout, effort=args.effort)
    print(f'Generating detector {name!r} via {args.model} (effort={args.effort})...', flush=True)
    completion = model.decide(prompt)
    parsed = codegen.parse_generation(completion['text'])
    source = parsed['source']
    # AST gate runs BEFORE any validation or save decision.
    gate_reasons = plugins.ast_gate(source)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    fingerprint = plugins.source_fingerprint(source)
    record = {'name': name, 'parsedName': parsed['name'], 'example': example,
              'prompt': prompt, 'rawResponse': completion['text'],
              'model': completion['model'], 'modelConfig': model.config(),
              'sourceFingerprint': fingerprint, 'gateReasons': gate_reasons,
              'generatedUtc': stamp}
    sidecar = OUTPUT_DIR / f'generate-{name}-{stamp}.json'
    sidecar.write_text(json.dumps(record, indent=2, default=str) + '\n', encoding='utf8')
    if gate_reasons:
        raise SystemExit('Generated source REJECTED by the AST gate (static lint, '
                         'not a sandbox); nothing staged. Reasons: '
                         + '; '.join(gate_reasons) + f'\nFull record: {sidecar}')
    _write_generated_proposal(target, name, parsed, meta, action, rationale,
                              fingerprint, completion['model'])
    print(f'Staged generated proposal: {target}')
    print(f'Source fingerprint: {fingerprint}')
    print(f'Generation record: {sidecar}')
    print('NOT executed or promoted. Next: --validate', name,
          '(runs it), then --promote', name, '--weight-key <key> --yes.')


def _write_generated_proposal(target, name, parsed, meta, action, rationale,
                              fingerprint, model_name):
    provenance = {'generatedBy': model_name, 'example': meta, 'action': action,
                  'rationale': rationale, 'parsedName': parsed['name']}
    header = (
        f'"""PROPOSED detector: {name} (model-generated, staged, NOT used at evaluation).\n\n'
        f'Generated from a {meta["source"]} example by {model_name}. It passed the\n'
        f'static AST gate at generation time but has NOT been executed, validated or\n'
        f'promoted. Run --validate {name}, then --promote {name} --weight-key <key>\n'
        f'--yes after review. GENERATED_SOURCE is the exact text frozen on promotion.\n'
        f'"""\n'
    )
    body = (
        f'NAME = {parsed["name"]!r}\n'
        f'DESCRIPTION = {parsed["description"]!r}\n'
        f'APPLICABILITY = {parsed["applicability"]!r}\n'
        f'SOURCE_FINGERPRINT = {fingerprint!r}\n'
        f'PROVENANCE = {provenance!r}\n'
        f'GENERATED_SOURCE = {parsed["source"]!r}\n\n'
        f'# --- generated detect(context); executed only by --validate ---\n'
        f'{parsed["source"]}'
    )
    target.write_text(header + '\n' + body, encoding='utf8')


def promote(name, args):
    if not args.yes:
        raise SystemExit('Promotion is a reviewed step. Re-run with --yes to confirm '
                         'you have reviewed the detector source.')
    if not args.weight_key:
        raise SystemExit('Promotion requires --weight-key naming an existing '
                         'parameters.json weight for this detector.')
    weights = policy.load_parameters()['weights']
    if args.weight_key not in weights:
        raise SystemExit(f'Unknown --weight-key {args.weight_key!r}. Add it to '
                         'llm_v1/parameters.json first, then promote.')
    try:
        module = _proposal_module(name)
    except ModuleNotFoundError:
        raise SystemExit(f'No staged proposal named {name!r}.')
    detect = getattr(module, 'detect', None)
    if not callable(detect):
        raise SystemExit('Proposal must expose a callable detect(context).')
    source = _proposal_source(module, detect)
    gate_reasons = plugins.ast_gate(source)
    if gate_reasons:
        raise SystemExit('Refusing to promote: AST gate failed: ' + '; '.join(gate_reasons))
    # Validation must pass before promotion.
    _check_detect_purity(name, detect)
    manifest = plugins.load_manifest()
    if any(entry.get('name') == name for entry in manifest['plugins']):
        raise SystemExit(f'{name} is already in the approved manifest.')
    APPROVED_DIR.mkdir(parents=True, exist_ok=True)
    approved_path = APPROVED_DIR / f'{name}.py'
    if approved_path.exists():
        raise SystemExit(f'Approved module already exists: {approved_path}.')
    approved_path.write_text(source if source.endswith('\n') else source + '\n', encoding='utf8')
    fingerprint = plugins.source_fingerprint(approved_path.read_text(encoding='utf8'))
    entry = {
        'name': name, 'module': name, 'weightKey': args.weight_key,
        'sourceFingerprint': fingerprint,
        'applicability': getattr(module, 'APPLICABILITY', ''),
        'description': getattr(module, 'DESCRIPTION', ''),
        'provenance': getattr(module, 'PROVENANCE', {}),
        'promotedUtc': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),
    }
    manifest['plugins'].append(entry)
    # Verify the whole approved surface loads (fingerprint + gate + import) before saving.
    plugins.save_manifest(manifest)
    try:
        plugins.approved_specs()
    except Exception:
        plugins.save_manifest({'schemaVersion': 1, 'note': manifest.get('note', ''),
                               'plugins': [e for e in manifest['plugins'] if e['name'] != name]})
        approved_path.unlink(missing_ok=True)
        raise
    print(f'Promoted {name}: frozen at {approved_path}')
    print(f'Manifest entry added with source fingerprint {fingerprint} and weightKey '
          f'{args.weight_key!r}.')
    print('Evaluation now loads this approved module (frozen); proposals still never load.')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--draft', metavar='NAME', help='Stage an empty detector proposal template.')
    group.add_argument('--generate', metavar='NAME', help='Author a detector proposal via Claude.')
    group.add_argument('--validate', metavar='NAME', help='Validate a staged proposal.')
    group.add_argument('--promote', metavar='NAME', help='Reviewed promotion into the approved manifest.')
    group.add_argument('--simulate', action='store_true', help='Sampled candidate investigation (training-only).')
    parser.add_argument('--body', help='Optional suggested detect() body file for --draft (staged, unreviewed).')
    parser.add_argument('--episode', help='Episode id for --generate (verified human example).')
    parser.add_argument('--step', type=int, help='Decision step within --episode.')
    parser.add_argument('--weight-key', help='parameters.json weight key for --promote.')
    parser.add_argument('--yes', action='store_true', help='Confirm a reviewed --promote.')
    parser.add_argument('--model', default=DEFAULT_MODEL, help=f'Codex model for --generate (default {DEFAULT_MODEL}).')
    parser.add_argument('--effort', default='high', choices=('low', 'medium', 'high', 'xhigh', 'max'),
                        help='Reasoning effort for --generate (default high; authoring is training-only).')
    parser.add_argument('--timeout', type=int, default=120, help='CLI timeout for --generate (seconds).')
    parser.add_argument('--level', default='royal-kingdom-48')
    parser.add_argument('--seed', default='training-sim-001')
    parser.add_argument('--decisions', type=int, default=4, help='Candidates to investigate for --simulate.')
    parser.add_argument('--samples', type=int, default=3, help='Transition samples per candidate.')
    args = parser.parse_args()
    if args.draft:
        draft(args.draft, args.body)
    elif args.generate:
        if args.samples < 1:
            parser.error('--samples must be positive.')
        generate(args.generate, args)
    elif args.validate:
        validate(args.validate)
    elif args.promote:
        promote(args.promote, args)
    else:
        if min(args.decisions, args.samples) < 1:
            parser.error('--decisions and --samples must be positive.')
        simulate(args.level, args.seed, args.decisions, args.samples)


if __name__ == '__main__':
    main()
