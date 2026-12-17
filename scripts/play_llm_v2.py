#!/usr/bin/env python3
"""Play / log the tool-assisted LLM strategy agent (v2) through the Claude CLI.

Each decision is produced by ``llm_v2.policy.decide``: it runs the read-only
tools, builds the COMPACT prompt (named conditional strategies with case-ref
one-liners, the same facts for every legal action in scan order), lets the model
request full action evidence / case bodies for at most ``retrieval_rounds`` bounded rounds (one CLI call per round, then a final
decision call), validates that the chosen move is a legal action (any legal id)
and returns a full record. No rollouts are run. The
runtime model cannot edit the filesystem or use any tool (empty allowlist + no
MCP; see ``llm_common/model.py``).

Per decision it logs: board state, strategies offered, case refs available, the
exact prompt, the raw response, the cited strategies, the rationale, the optional
observable expectation, the goal claims with their engine verification (including
rejected attempts) and the engine-built ``goalSummary`` (the numbers to trust),
``explanationSource`` (``engine-evidence`` when a legal move was played although
its goal claims stayed unproven; the refused text is in ``discardedExplanation``),
the engine status of every cited strategy's mechanics (``strategyVerification``;
``unverified`` when nothing checks them), an
optional ``missingMeasurement`` request (recorded only; learning runs hand it to
the Tool Author), the chosen legal action, the rocket plan, and — after the
move is applied — the single observed outcome (marked refill-dependent). It
labels the decision source (model ``llm`` vs. ``evidence-fallback``) and reports
latency BOTH for the model call and for the whole decision INCLUDING tool
processing (mean, p95, max; ~5 s/move target). The agent reassesses every turn
because the board changes. These are agent logs; human records live elsewhere.

Use ``--fake`` to exercise the pipeline offline with a deterministic model.
``--memory`` selects the strategy/case memory (default: the shipped baseline;
or a learned version / learning run from ``llm_v2_learn.py``); the resolved
memory and its fingerprints are recorded in ``config.json``. A learning run may also
own automatically activated tools (``llm_v2/activated.py``): they are loaded once,
before the first move, and recorded as ``activeTools`` in the config and every step.

``--mechanics-only`` plays a baseline instead of the V2 agent: same model, engine,
call budget and log format, but the prompt holds only the game rules, the visible
board and the legal actions (``llm_mechanics_only.py``). Fields without a meaning
for it are empty. Its logs go to ``output/llm-mechanics-only-games/``.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'backend'))

from match3 import Match3  # noqa: E402
from agents.match3.llm_v2 import activated, policy  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel, ModelError, DEFAULT_MODEL  # noqa: E402

OUTPUT_ROOT = ROOT / 'output' / 'llm-v2-games'
MECHANICS_OUTPUT_ROOT = ROOT / 'output' / 'llm-mechanics-only-games'


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, round((pct / 100) * (len(ordered) - 1))))
    return ordered[rank]


def _summarise(values):
    return {'count': len(values), 'averageMs': round(sum(values) / len(values)) if values else None,
            'p95Ms': _percentile(values, 95), 'maxMs': max(values) if values else None,
            'perDecisionMs': values}


def run_game(model, *, level, seed, max_decisions, move_limit=None, memory=None, output=None,
             model_name=None, mechanics_only=False):
    """Play up to ``max_decisions`` decisions and write the standard game log.

    ``memory`` selects the strategy/case memory (``None`` = shipped baseline, or a
    learned memory version / learning-run directory). ``mechanics_only`` plays the
    baseline that gets no memory at all. Returns ``(output, summary)``.
    ``summary.json`` is written last, so its presence marks a completed log.
    """
    if mechanics_only:
        if memory is not None:
            raise ValueError('The mechanics-only baseline uses no memory.')
        if str(ROOT / 'scripts') not in sys.path:
            sys.path.insert(0, str(ROOT / 'scripts'))
        import llm_mechanics_only as baseline
    policy_id = baseline.POLICY_ID if mechanics_only else policy.POLICY_ID
    env = Match3(level)
    env.reset(seed)
    if move_limit is not None:
        env.moves = move_limit
    memory_info = None if mechanics_only else memory_module.describe(memory)
    # Loaded once: the whole game uses the tools that were active when it started.
    active_tools = activated.EMPTY if mechanics_only else activated.load(memory)
    output = Path(output) if output is not None else \
        (MECHANICS_OUTPUT_ROOT if mechanics_only else OUTPUT_ROOT) / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    config = {'adapter': model.config(), 'policyId': policy_id, 'seed': seed,
              'level': level, 'moveLimit': move_limit, 'environment': env.metadata,
              'memory': memory_info, 'startedUtc': datetime.now(timezone.utc).isoformat(),
              **({'activeTools': active_tools.describe()} if active_tools else {})}
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(output, flush=True)

    model_timings, tool_timings, total_timings = [], [], []
    stopped = None
    for step in range(max_decisions):
        if env.status != 'playing':
            break
        prefix = output / str(step).zfill(3)
        before = env.observe()
        wall_start = time.monotonic()
        try:
            decision = baseline.decide(env, model=model) if mechanics_only else \
                policy.decide(env, model=model, memory=memory, active_tools=active_tools)  # reassesses the board
        except ModelError as exc:
            stopped = {'reason': 'model-error', 'recoverable': True, 'message': str(exc), 'step': step,
                       **getattr(exc, 'decisionRecord', {})}
            print(f'STOP (recoverable model error) at step {step}: {exc}', file=sys.stderr, flush=True)
            break
        except (ValueError, KeyError) as exc:
            stopped = {'reason': 'invalid-decision', 'recoverable': True, 'message': str(exc), 'step': step,
                       **getattr(exc, 'decisionRecord', {})}  # raw answers and why each was refused
            print(f'STOP (invalid model decision) at step {step}: {exc}', file=sys.stderr, flush=True)
            break
        total_ms = round((time.monotonic() - wall_start) * 1000)
        tool_ms = decision['timing']['toolMs']  # evidence collection only
        other_ms = max(0, total_ms - decision['durationMs'] - tool_ms)

        applied = env.step(decision['action'])
        if not applied.get('ok'):
            stopped = {'reason': 'engine-rejected', 'recoverable': False,
                       'message': 'Engine rejected a validated legal action.', 'step': step}
            print(f'STOP: engine rejected action at step {step}.', file=sys.stderr, flush=True)
            break
        outcome = policy.summarize_outcome(before, env.observe(), decision['expectation'],
                                           action=decision['action'])
        model_timings.append(decision['durationMs'])
        tool_timings.append(tool_ms)
        total_timings.append(total_ms)
        record = {
            'step': step, 'before': before,
            'decisionSource': decision['decisionSource'], 'tag': decision['tag'],
            'shortlisted': decision['shortlisted'], 'reachableActionCount': decision['reachableActionCount'],
            'strategiesOffered': decision['strategiesOffered'],
            'strategiesCited': decision['strategies'], 'proposedStrategies': decision['proposedStrategies'],
            'strategyVersions': decision['strategyVersions'],
            'caseRefsAvailable': decision['caseRefsAvailable'],
            'caseRefsFetched': decision['caseRefsFetched'],
            'actionDetailsFetched': decision['actionDetailsFetched'],
            'retrieval': decision['retrieval'], 'modelCalls': decision['modelCalls'],
            'initialPrompt': decision['initialPrompt'], 'prompt': decision['prompt'],
            'rawResponse': decision['rawText'], 'rawResponses': decision['rawTexts'],
            'invalidAnswers': decision['invalidAnswers'],
            'rationale': decision['rationale'], 'expectation': decision['expectation'],
            'explanationSource': decision['explanationSource'],
            'discardedExplanation': decision['discardedExplanation'],
            'goalClaims': decision['goalClaims'], 'claimVerification': decision['claimVerification'],
            'strategyVerification': decision['strategyVerification'],
            'goalSummary': decision['goalSummary'], 'missingMeasurement': decision['missingMeasurement'],
            'rocketPlan': decision['rocketPlan'], 'action': decision['action'],
            'model': decision['model'], 'modelConfig': decision['modelConfig'],
            'modelDurationMs': decision['durationMs'], 'toolProcessingMs': tool_ms,
            'otherProcessingMs': other_ms, 'timing': decision['timing'],
            'totalDecisionMs': total_ms, 'cliDurationMs': decision['cliDurationMs'],
            'costUsd': decision['costUsd'], 'candidateCount': decision['candidateCount'],
            'toolFingerprint': decision['toolFingerprint'], 'detectorFingerprint': decision['detectorFingerprint'],
            'memoryFingerprint': decision['memoryFingerprint'], 'stateFingerprint': decision['stateFingerprint'],
            'observedResult': outcome, 'after': env.observe(),
            **({'activeTools': decision['activeTools']} if decision.get('activeTools') else {}),
        }
        prefix.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n')
        print(f"step {step}: {decision['action']} | source={decision['decisionSource']} | tag={decision['tag']} "
              f"| strategies={decision['strategies']} | explanation={decision['explanationSource']} | {decision['model']} x{decision['modelCalls']} "
              f"| model {decision['durationMs']}ms + tools {tool_ms}ms + other {other_ms}ms = {total_ms}ms | goals+{outcome['goalsClearedDelta']} | status={env.status}",
              flush=True)

    summary = {
        'status': env.status, 'decisionsMade': len(total_timings), 'stopped': stopped,
        'model': model_name or model.config().get('model'), 'modelConfig': model.config(),
        'policyId': policy_id, 'seed': seed, 'level': level,
        'memory': memory_info and memory_info['memory'],
        'memoryFingerprint': memory_info and memory_info['strategyFingerprint'] + ':' + memory_info['caseFingerprint'],
        'modelLatencyMs': _summarise(model_timings), 'toolLatencyMs': _summarise(tool_timings),
        'totalLatencyMs': _summarise(total_timings),
        'latencyNote': 'totalLatencyMs includes tool processing (tools + prompt build + one CLI call). ~5s/move target.',
        'observation': env.observe(),
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'modelLatencyMs': summary['modelLatencyMs'], 'totalLatencyMs': summary['totalLatencyMs']},
                     indent=2), flush=True)
    print('status:', env.status, '| decisions:', len(total_timings), '| log:', output, flush=True)
    return output, summary


def main(model=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--level', default='royal-kingdom-48')
    parser.add_argument('--seed', default='llm-v2-001')
    parser.add_argument('--model', default=DEFAULT_MODEL, help=f'Claude CLI model (default {DEFAULT_MODEL}).')
    parser.add_argument('--max-decisions', type=int, default=1,
                        help='Number of CLI decisions to make (default 1: a smoke decision).')
    parser.add_argument('--move-limit', type=int, default=None, help='Override the level move budget.')
    parser.add_argument('--timeout', type=int, default=90, help='Per-decision CLI timeout (seconds).')
    parser.add_argument('--memory', default=None,
                        help='Strategy/case memory: "baseline" (default, shipped files), a learned memory '
                             'version directory, or a learning-run directory (uses its active version).')
    parser.add_argument('--mechanics-only', action='store_true',
                        help='Baseline: the same model sees only the game rules, the board and the legal actions '
                             '(no strategies, memory, rankings or measurements).')
    parser.add_argument('--fake', action='store_true', help='Use the offline deterministic model (no CLI).')
    args = parser.parse_args()
    if args.mechanics_only and args.memory is not None:
        parser.error('--mechanics-only uses no memory; remove --memory.')
    if min(args.max_decisions, args.timeout) < 1:
        parser.error('--max-decisions and --timeout must be positive.')
    if args.move_limit is not None and args.move_limit < 1:
        parser.error('--move-limit must be positive.')
    try:
        memory_module.resolve(args.memory)
        activated.load(args.memory)  # a changed tool source is refused before anything is written
    except ValueError as exc:
        parser.error(str(exc))

    if model is None:
        if args.fake:
            from llm_v2_training import FakeDecisionModel
            model = FakeDecisionModel(retrieve=not args.mechanics_only)
        else:
            model = ClaudeModel(model=args.model, timeout=args.timeout)

    _, summary = run_game(model, level=args.level, seed=args.seed, max_decisions=args.max_decisions,
                          move_limit=args.move_limit, memory=args.memory, model_name=args.model,
                          mechanics_only=args.mechanics_only)
    stopped = summary['stopped']
    if stopped and not stopped['recoverable']:
        sys.exit(1)


if __name__ == '__main__':
    main()
