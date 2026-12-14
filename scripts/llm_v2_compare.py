#!/usr/bin/env python3
"""Matched held-out comparison for the LLM strategy agent (v2).

Three incremental arms run on the SAME decisions with the SAME model, the SAME
facts for every legal action in scan order and the SAME bounded retrieval budget;
every legal action is reachable in every arm. The internal candidate order only
selects what the report counts; no arm sees it:

  tools_memory    Existing tools only: no strategy summaries / case refs and no
                  approved ``fall_enabled_rocket`` evidence.
  plus_strategy   + versioned strategy summaries and on-demand case retrieval.
  plus_detector   + the APPROVED ``fall_enabled_rocket`` detector evidence. Only
                  the manifest-approved, fingerprint-verified detector is used; a
                  staged proposal is never imported. Without an approved detector
                  this arm is reported as unavailable instead of being faked.

Per decision and arm it records the chosen action, whether it was a TRUE model
decision (``llm``) or an evidence fallback after a model/parse failure, the
retrieval trace, and timing split into evidence collection, model calls and
loop overhead. Comparisons against the recorded action and against the
``tools_memory`` arm count ONLY decisions where both sides are true model
decisions; fallbacks are counted separately. Each arm's differences from the
base are isolated: what its INPUT added (strategies, case refs, detector
evidence on the internal shortlist and on the chosen action) and whether its CHOICE
changed. No rollouts or transition sampling are run.

Targets: ``--episode ID --steps ...`` (human or recorded self-play steps),
``--game-log DIR --steps ...`` (play_llm_v2.py logs) or fresh ``--level/--seed``
states. Offline (``--fake``, the default without ``--model``) a deterministic
arm-aware model exercises the whole pipeline.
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
sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import canonical_action  # noqa: E402
from agents.match3.llm_v2 import policy, tools, detectors, prompt as prompt_module  # noqa: E402
from agents.match3.llm_v2.cases import CaseStore  # noqa: E402
from agents.match3.llm_v2.strategies import StrategyStore  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel, ModelError, DEFAULT_MODEL  # noqa: E402
import llm_v2_states as states  # noqa: E402

OUTPUT_DIR = ROOT / 'output' / 'llm-v2-comparisons'
ARMS = ('tools_memory', 'plus_strategy', 'plus_detector')
FALL = 'fall_enabled_rocket'


class ArmAwareFakeModel:
    """Deterministic offline model that reflects only what each arm can see.

    Without strategies it takes the strongest immediate rocket (else the first
    legal action). With strategies it first REQUESTS details for the first
    preparation moves in scan order, and picks a prepared rocket only when its
    approved fall-enabled evidence is visible and its distinct reach strictly
    beats the best immediate rocket (ties go to the immediate rocket)."""

    model = 'fake-compare-v2'

    def config(self):
        return {'adapter': 'fake', 'model': self.model, 'timeoutSeconds': 1, 'effort': 'low'}

    def _reply(self, value):
        return {'text': json.dumps(value), 'model': self.model, 'durationMs': 1,
                'cliDurationMs': None, 'costUsd': None, 'raw': {}}

    def decide(self, prompt_text):
        p = prompt_module.read_payload(prompt_text)
        actions, strategies = p['ACTIONS'], p.get('STRATEGIES', [])
        prep_ids = [s['actionId'] for s in actions if 'prep' in s.get('rocket', {})]
        budget = p['RETRIEVAL']
        if strategies and prep_ids and 'RETRIEVED' not in p and budget['remainingRounds'] > 0:
            return self._reply({'request': {'actions': prep_ids[:budget['maxItemsPerRound']], 'cases': []}})
        details = p.get('RETRIEVED', {}).get('actions', [])
        best_now = max((a.get('rocket', {}).get('now', 0) for a in actions), default=0)
        action_id = self._pick(actions,details, bool(strategies), best_now)
        return self._reply({'actionId': action_id, 'strategies': [s['id'] for s in strategies][:2],
                            'rationale': 'Offline arm-aware fake decision.',
                            'expectation': {'observable': 'rocket reach as planned',
                                            'conditions': 'refill keeps the run'}})

    @staticmethod
    def _pick(actions, details, strategies_present, best_immediate):
        fall = [d for d in details if d.get('fallEnabledRocket')]
        if strategies_present and fall:
            top = max(fall, key=lambda d: d['rocketPlan']['preparedRocketReach'])
            if top['rocketPlan']['preparedRocketReach'] > best_immediate:
                return top['actionId']
        now = [s for s in actions if s.get('rocket', {}).get('now')]
        if now:
            return max(now, key=lambda s: s['rocket']['now'])['actionId']
        if strategies_present:
            return max(actions, key=lambda s: s.get('contacts', 0))['actionId']
        return actions[0]['actionId']


def detector_sets():
    """(base, with_detector) from the APPROVED surface only; with_detector is
    None when the fall-enabled detector has not been promoted."""
    base = tuple(d for d in detectors.DETECTORS if d.id != FALL)
    approved = any(d.id == FALL for d in detectors.DETECTORS)
    return base, (detectors.DETECTORS if approved else None)


def _timed_collect(env, parameters, detector_set):
    started = time.monotonic()
    evidence = tools.collect(env, parameters, detector_set=detector_set)
    return evidence, round((time.monotonic() - started) * 1000)


def _detector_correct(evidence):
    """Structural correctness of every fired fall opportunity (fall invariant,
    adjacent in-bounds follow-up, distinct reach equal to its identity count)."""
    width, height = evidence['board']['width'], evidence['board']['height']
    fired = correct = 0
    for row in evidence['rows']:
        for opp in row['detectors'].get(FALL, {}).get('opportunities', []):
            fired += 1
            follow = opp.get('followupAction') or {}
            ok = bool(opp.get('clearingEnablesFall') and opp.get('fallenInto'))
            if follow.get('type') == 'swap':
                a, b = follow['from'], follow['to']
                ok = ok and all(0 <= p[0] < height and 0 <= p[1] < width for p in (a, b)) \
                    and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
            ok = ok and opp.get('obstacleReach') == len(set(opp.get('obstacleIdentities') or []))
            correct += bool(ok)
    return {'fired': fired, 'correct': correct}


def _decide_arm(arm, evidence, strategy_store, case_store, parameters, model, collect_ms):
    if arm == 'tools_memory':
        summaries, offered = [], []
    else:
        summaries, offered = policy.strategy_context(evidence, strategy_store, case_store, parameters)
    strategy_ids = {s['id'] for s in strategy_store.strategies()}
    started = time.monotonic()
    try:
        loop = policy.run_decision(evidence, summaries, offered, case_store, strategy_ids, parameters, model)
        choice = loop['choice']
        result = {'decisionSource': 'llm', 'error': None, 'actionId': choice['actionId'],
                  'strategies': choice['strategies'], 'rationale': choice['rationale'],
                  'explanationSource': choice['explanationSource'],
                  'discardedExplanation': choice['discardedExplanation'],
                  'claimVerification': loop['claimVerification'], 'invalidAnswers': loop['invalidAnswers'],
                  'modelCalls': len(loop['calls']), 'modelMs': loop['modelMs'],
                  'caseRefsFetched': loop['caseRefsFetched'], 'actionDetailsFetched': loop['actionDetailsFetched']}
    except (ModelError, ValueError, KeyError) as exc:
        best = max(range(len(evidence['rows'])), key=lambda i: evidence['rows'][i]['score'])
        result = {'decisionSource': 'evidence-fallback', 'error': f'{type(exc).__name__}: {exc}',
                  'actionId': best, 'strategies': [], 'rationale': None, 'modelCalls': None,
                  'explanationSource': None, 'discardedExplanation': None, 'claimVerification': None,
                  'invalidAnswers': getattr(exc, 'decisionRecord', {}).get('invalidAnswers', []),
                  'modelMs': None, 'caseRefsFetched': [], 'actionDetailsFetched': []}
    loop_ms = round((time.monotonic() - started) * 1000)
    result.update({
        'arm': arm, 'action': evidence['rows'][result['actionId']]['action'],
        'strategiesOffered': [s['id'] for s in summaries], 'caseRefsOffered': offered,
        'timing': {'collectMs': collect_ms, 'modelMs': result['modelMs'], 'loopMs': loop_ms,
                   'overheadMs': max(0, loop_ms - (result['modelMs'] or 0)),
                   'totalMs': collect_ms + loop_ms},
        'reachabilityOk': len(tools.all_actions_view(evidence)) == len(evidence['_legalActions']),
    })
    return result


def _key(action):
    return json.dumps(canonical_action(action), sort_keys=True)


def _input_diff(arm, result, evidence, base_evidence):
    """What this arm's input added relative to tools_memory, incl. on its choice."""
    chosen = result['actionId']
    plan, base_plan = evidence['rows'][chosen]['rocketPlan'], base_evidence['rows'][chosen]['rocketPlan']
    shortlist = evidence['candidateOrder']
    return {
        'strategiesAdded': result['strategiesOffered'],
        'caseRefsAdded': result['caseRefsOffered'],
        'detectorEvidenceOnShortlist': sum(bool(evidence['rows'][i]['detectors'].get(FALL, {}).get('opportunities'))
                                           for i in shortlist),
        'chosenActionEvidenceChanged': sorted(k for k in plan if plan.get(k) != base_plan.get(k)),
    }


def _percentile(values, pct):
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return None
    return ordered[max(0, min(len(ordered) - 1, round((pct / 100) * (len(ordered) - 1))))]


def _summ(values):
    values = [v for v in values if v is not None]
    return {'count': len(values), 'averageMs': round(sum(values) / len(values)) if values else None,
            'p95Ms': _percentile(values, 95), 'maxMs': max(values) if values else None}


def _targets(args):
    if args.episode or args.game_log:
        steps = args.steps if args.steps else list(range(args.count))
        out = []
        for step in steps:
            ns = argparse.Namespace(episode=args.episode, game_log=args.game_log, step=step,
                                    level=args.level, seed=args.seed)
            out.append(states.select(ns))
        return out
    return [states.fresh(args.level, f'{args.seed}-{i}') for i in range(args.count)]


def run(args, model_factory=None):
    use_fake = args.fake or not args.model
    model_factory = model_factory or (ArmAwareFakeModel if use_fake else
                                      (lambda: ClaudeModel(model=args.model, timeout=args.timeout)))
    parameters = policy.load_parameters()
    strategy_store, case_store = StrategyStore.load(), CaseStore.load()
    base_set, detector_set = detector_sets()
    arms = ARMS if detector_set is not None else ARMS[:2]
    targets = _targets(args)

    per_decision = []
    stats = {arm: {'llm': 0, 'fallback': 0, 'matchesRecorded': 0, 'recordedComparable': 0,
                   'changedVsBase': 0, 'comparableVsBase': 0, 'corrections': 0, 'regressions': 0,
                   'collect': [], 'model': [], 'overhead': [], 'total': [], 'calls': []} for arm in arms}
    reach_failures = 0
    for target in targets:
        base_evidence, base_ms = _timed_collect(target.env, parameters, base_set)
        evidences = {'tools_memory': base_evidence, 'plus_strategy': base_evidence}
        ms = {'tools_memory': base_ms, 'plus_strategy': base_ms}
        if 'plus_detector' in arms:
            evidences['plus_detector'], ms['plus_detector'] = _timed_collect(target.env, parameters, detector_set)
            evidences['plus_detector']['candidateOrder'] = list(base_evidence['candidateOrder'])  # same access
        results = {arm: _decide_arm(arm, evidences[arm], strategy_store, case_store, parameters,
                                    model_factory(), ms[arm]) for arm in arms}
        recorded = target.recorded
        base = results['tools_memory']
        entry = {'provenance': target.meta, 'recordedAction': recorded,
                 'recordedRationaleAuthor': (target.recorded_rationale or {}).get('author'),
                 'bestImmediateRocketReach': base_evidence['bestImmediateRocketReach'], 'arms': {}}
        if 'plus_detector' in arms:
            entry['detectorStructuralCorrectness'] = _detector_correct(evidences['plus_detector'])
        for arm in arms:
            r = results[arm]
            s = stats[arm]
            reach_failures += 0 if r['reachabilityOk'] else 1
            is_llm = r['decisionSource'] == 'llm'
            s['llm' if is_llm else 'fallback'] += 1
            for name, value in (('collect', r['timing']['collectMs']), ('model', r['timing']['modelMs']),
                                ('overhead', r['timing']['overheadMs']), ('total', r['timing']['totalMs']),
                                ('calls', r['modelCalls'])):
                s[name].append(value)
            row = {k: r[k] for k in ('action', 'decisionSource', 'error', 'strategies', 'rationale',
                                     'explanationSource', 'discardedExplanation', 'strategiesOffered', 'caseRefsOffered', 'caseRefsFetched',
                                     'actionDetailsFetched', 'modelCalls', 'timing', 'reachabilityOk')}
            matches = recorded is not None and _key(r['action']) == _key(recorded)
            if recorded is not None and is_llm:
                s['recordedComparable'] += 1
                s['matchesRecorded'] += int(matches)
            row['matchesRecorded'] = matches if recorded is not None else None
            if arm != 'tools_memory':
                comparable = is_llm and base['decisionSource'] == 'llm'
                changed = _key(r['action']) != _key(base['action'])
                row['vsBase'] = {'comparable': comparable, 'choiceChanged': changed if comparable else None,
                                 'inputDiff': _input_diff(arm, r, evidences[arm], base_evidence)}
                if comparable:
                    s['comparableVsBase'] += 1
                    s['changedVsBase'] += int(changed)
                    if recorded is not None:
                        base_match = _key(base['action']) == _key(recorded)
                        s['corrections'] += int(matches and not base_match)
                        s['regressions'] += int(base_match and not matches)
            entry['arms'][arm] = row
        per_decision.append(entry)

    summary = {arm: {'trueModelDecisions': stats[arm]['llm'], 'fallbacks': stats[arm]['fallback'],
                     'matchesRecorded': stats[arm]['matchesRecorded'],
                     'recordedComparable': stats[arm]['recordedComparable'],
                     'changedVsBase': stats[arm]['changedVsBase'] if arm != 'tools_memory' else None,
                     'comparableVsBase': stats[arm]['comparableVsBase'] if arm != 'tools_memory' else None,
                     'corrections': stats[arm]['corrections'] if arm != 'tools_memory' else None,
                     'regressions': stats[arm]['regressions'] if arm != 'tools_memory' else None,
                     'latency': {'collect': _summ(stats[arm]['collect']), 'model': _summ(stats[arm]['model']),
                                 'overhead': _summ(stats[arm]['overhead']), 'total': _summ(stats[arm]['total'])},
                     'modelCallsPerDecision': _summ(stats[arm]['calls'])} for arm in arms}
    report = {
        'generatedUtc': datetime.now(timezone.utc).isoformat(),
        'model': ArmAwareFakeModel.model if use_fake else args.model, 'offlineFake': use_fake,
        'policyId': policy.POLICY_ID, 'parameterHash': policy.parameter_hash(parameters),
        'toolFingerprint': tools.fingerprint(), 'detectorFingerprint': detectors.fingerprint(),
        'strategyStoreFingerprint': strategy_store.fingerprint(), 'caseStoreFingerprint': case_store.fingerprint(),
        'strategyVersions': {s['id']: s['version'] for s in strategy_store.strategies()},
        'arms': list(arms),
        'unavailableArms': [] if 'plus_detector' in arms else [
            {'arm': 'plus_detector', 'reason': 'fall_enabled_rocket is not in the approved v2 manifest.'}],
        'decisionCount': len(targets), 'reachabilityFailures': reach_failures,
        'retrievalBudget': {k: parameters['thresholds'][k] for k in ('retrieval_rounds', 'retrieval_items')},
        'comparisonRule': 'Recorded agreement, corrections and regressions count only true model decisions '
                          '(both arms llm); evidence fallbacks are reported separately.',
        'rationaleMode': args.rationale_mode,
        'deferred': 'Matched-budget self-play vs human actions vs actions+rationales, adaptive recall, '
                    'exploration and RL are not implemented; provenance fields allow a later split.',
        'summary': summary,
        'perDecision': per_decision,
    }
    if not args.no_write:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f'compare-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}.json'
        path.write_text(json.dumps(report, indent=2, default=str) + '\n', encoding='utf8')
        report['path'] = str(path)
    print(f'Decisions: {len(targets)} | arms: {list(arms)} | reachability failures: {reach_failures}')
    for arm in arms:
        s = summary[arm]
        print(f"  {arm}: llm {s['trueModelDecisions']} / fallback {s['fallbacks']} | changed vs base "
              f"{s['changedVsBase']} of {s['comparableVsBase']} | total {s['latency']['total']}")
    if report.get('path'):
        print('Wrote', report['path'])
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--episode', help='Episode id (human or recorded self-play steps).')
    parser.add_argument('--game-log', help='play_llm_v2.py log directory.')
    parser.add_argument('--steps', type=int, nargs='*', help='Decision steps within --episode/--game-log.')
    parser.add_argument('--level', default='royal-kingdom-48')
    parser.add_argument('--seed', default='llm-v2-cmp')
    parser.add_argument('--count', type=int, default=4, help='Number of states when --steps is omitted.')
    parser.add_argument('--model', default=None,
                        help=f'Claude model, e.g. {DEFAULT_MODEL} (omit for the offline fake).')
    parser.add_argument('--fake', action='store_true', help='Force the offline arm-aware fake model.')
    parser.add_argument('--rationale-mode', default='none', choices=('none', 'human', 'human-plus-rationale'),
                        help='Recorded for a future matched-budget experiment; not applied.')
    parser.add_argument('--timeout', type=int, default=90)
    parser.add_argument('--no-write', action='store_true', help='Do not write a report file.')
    return parser.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
