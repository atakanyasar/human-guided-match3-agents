#!/usr/bin/env python3
"""Play / log the tool-assisted LLM strategy agent (v1) through the Codex CLI.

Each decision is produced by ``llm_v1.policy.decide``: it runs the read-only
tools, builds a compact prompt, calls the authenticated Codex CLI exactly once,
validates that the chosen move is a legal offered candidate and returns a full,
inspectable record. The runtime model is prevented from editing the filesystem
or using any tool (empty tool allowlist + no MCP; see ``llm_v1/model.py``).

This runner logs, per decision: board state, tool evidence (bounded candidate
view), the exact prompt, the raw model response, the named strategy and concise
rationale, the chosen legal action, timings and provenance. It separates the
LLM decision from the deterministic evidence fallback (``decisionSource``) and
reports latency BOTH for the model call alone and for the whole decision
INCLUDING tool processing (tools + prompt build + model). A recoverable model
error stops the run cleanly; the game is never advanced on a bad decision.

Defaults target fast evaluation (Haiku). Opus is authorised for development but
do not launch large batches with it silently. These are agent logs; human
demonstration records live elsewhere and are never written here.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from match3 import Match3  # noqa: E402
from agents.match3.llm_v1 import policy, tools  # noqa: E402
from agents.match3.llm_v1.model import CodexModel, ModelError, DEFAULT_CODEX_MODEL as DEFAULT_MODEL  # noqa: E402

OUTPUT_ROOT = ROOT / 'output' / 'llm-v1-games'


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, round((pct / 100) * (len(ordered) - 1))))
    return ordered[rank]


def _summarise(values):
    return {
        'count': len(values),
        'averageMs': round(sum(values) / len(values)) if values else None,
        'p95Ms': _percentile(values, 95),
        'maxMs': max(values) if values else None,
        'perDecisionMs': values,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--level', default='royal-kingdom-48')
    parser.add_argument('--seed', default='llm-v1-001')
    parser.add_argument('--model', default=DEFAULT_MODEL,
                        help=f'Codex CLI model (default {DEFAULT_MODEL}).')
    parser.add_argument('--max-decisions', type=int, default=1,
                        help='Number of CLI decisions to make (default 1: a smoke decision).')
    parser.add_argument('--move-limit', type=int, default=None,
                        help='Override the level move budget (optional).')
    parser.add_argument('--timeout', type=int, default=90, help='Per-decision CLI timeout (seconds).')
    args = parser.parse_args()
    if min(args.max_decisions, args.timeout) < 1:
        parser.error('--max-decisions and --timeout must be positive.')

    env = Match3(args.level)
    env.reset(args.seed)
    if args.move_limit is not None:
        if args.move_limit < 1:
            parser.error('--move-limit must be positive.')
        env.moves = args.move_limit

    model = CodexModel(model=args.model, timeout=args.timeout)
    output = OUTPUT_ROOT / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True)
    config = {'adapter': model.config(), 'policyId': policy.POLICY_ID, 'seed': args.seed,
              'level': args.level, 'environment': env.metadata,
              'startedUtc': datetime.now(timezone.utc).isoformat()}
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    print(output, flush=True)

    model_timings, total_timings = [], []
    stopped = None
    for step in range(args.max_decisions):
        if env.status != 'playing':
            break
        prefix = output / str(step).zfill(3)
        # Tool evidence captured for the log (not timed; the decide() call below
        # runs the tools again and that run IS included in the reported latency).
        built = policy.build_prompt(env, model_config=model.config())
        evidence_view = tools.candidate_view(built['evidence'])
        wall_start = time.monotonic()
        try:
            decision = policy.decide(env, model=model)
        except ModelError as exc:
            stopped = {'reason': 'model-error', 'recoverable': True, 'message': str(exc), 'step': step}
            print(f'STOP (recoverable model error) at step {step}: {exc}', file=sys.stderr, flush=True)
            break
        except (ValueError, KeyError) as exc:
            stopped = {'reason': 'invalid-decision', 'recoverable': True, 'message': str(exc), 'step': step}
            print(f'STOP (invalid model decision) at step {step}: {exc}', file=sys.stderr, flush=True)
            break
        # Total latency INCLUDING tool processing: wall clock around decide(),
        # which runs tools + prompt build + the single CLI call.
        total_ms = round((time.monotonic() - wall_start) * 1000)
        tool_ms = max(0, total_ms - decision['durationMs'])

        before = env.observe()
        applied = env.step(decision['action'])
        if not applied.get('ok'):
            stopped = {'reason': 'engine-rejected', 'recoverable': False,
                       'message': 'Engine rejected a validated legal action.', 'step': step}
            print(f'STOP: engine rejected action at step {step}.', file=sys.stderr, flush=True)
            break
        model_timings.append(decision['durationMs'])
        total_timings.append(total_ms)
        record = {
            'step': step,
            'before': before,
            'decisionSource': decision['decisionSource'],
            'toolEvidence': evidence_view,
            'applicableStrategies': [s['id'] for s in built['strategies']],
            'prompt': decision['prompt'],
            'rawResponse': decision['rawText'],
            'strategy': decision['strategy'],
            'proposedStrategy': decision['proposedStrategy'],
            'rationale': decision['rationale'],
            'action': decision['action'],
            'model': decision['model'],
            'modelConfig': decision['modelConfig'],
            'modelDurationMs': decision['durationMs'],
            'toolProcessingMs': tool_ms,
            'totalDecisionMs': total_ms,
            'cliDurationMs': decision['cliDurationMs'],
            'costUsd': decision['costUsd'],
            'candidateCount': decision['candidateCount'],
            'toolFingerprint': decision['toolFingerprint'],
            'detectorFingerprint': decision['detectorFingerprint'],
            'memoryFingerprint': decision['memoryFingerprint'],
            'stateFingerprint': decision['stateFingerprint'],
            'after': env.observe(),
        }
        prefix.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n')
        print(f"step {step}: {decision['action']} | source={decision['decisionSource']} | "
              f"strategy={decision['strategy']} | {decision['model']} | model {decision['durationMs']}ms "
              f"+ tools {tool_ms}ms = {total_ms}ms total | status={env.status}", flush=True)

    summary = {
        'status': env.status,
        'decisionsMade': len(total_timings),
        'stopped': stopped,
        'model': args.model,
        'modelConfig': model.config(),
        'modelLatencyMs': _summarise(model_timings),
        'totalLatencyMs': _summarise(total_timings),
        'latencyNote': 'totalLatencyMs includes tool processing (tools + prompt build + one CLI call).',
        'observation': env.observe(),
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'modelLatencyMs': summary['modelLatencyMs'],
                      'totalLatencyMs': summary['totalLatencyMs']}, indent=2), flush=True)
    print('status:', env.status, '| decisions:', len(total_timings), '| log:', output, flush=True)
    if stopped and not stopped['recoverable']:
        sys.exit(1)


if __name__ == '__main__':
    main()
