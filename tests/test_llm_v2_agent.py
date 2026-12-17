"""Tests for the LLM strategy agent (v2).

No real CLI is called: scripted/fake models stand in. Covered: cheap read-only
evaluation, compact context + bounded on-demand retrieval, provenance attached
to the played action, blind exclusion, case/strategy versioning, distinct
obstacle identities on both rocket routes, the gated fall-enabled detector
lifecycle, the comparison harness (true model vs fallback), the two-stage
training review (human, recorded self-play, self-play log, fresh), the server
commit path and V1 independence (including transitive imports).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3, canonical_action
from agents.match3.helpers import Match3Features
from agents.match3.registry import create_agent, agent_options, IMPLEMENTATIONS
from agents.match3.llm_v2 import policy, tools, detectors, plugins, prompt as prompt_module
from agents.match3.llm_v2.cases import CaseStore, content_fingerprint, make_id
from agents.match3.llm_v2.strategies import StrategyStore
from agents.match3.llm_common import decision_memo as decision_cache
from agents.match3.llm_common.detectors import Detector, _plugin_detect, _value_plugin
from agents.match3.llm_common.model import ModelError
from agents.match3.goal_targets import obstacle_identity
from agents.match3.pattern_sensors import rocket_activation_options
import llm_v2_training as training
import llm_v2_compare as compare
import llm_v2_states as states


def fresh_env(level='royal-kingdom-48', seed='llm-v2-test-001'):
    env = Match3(level)
    env.reset(seed)
    return env


class ScriptedModel:
    """Returns scripted completions in order (last one repeats) and records prompts."""

    def __init__(self, *texts, model='fake-v2'):
        self._texts = list(texts)
        self._model = model
        self.prompts = []

    @property
    def calls(self):
        return len(self.prompts)

    def config(self):
        return {'adapter': 'fake', 'model': self._model, 'timeoutSeconds': 1, 'effort': 'low'}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        text = self._texts[min(len(self.prompts) - 1, len(self._texts) - 1)]
        return {'text': text, 'model': self._model, 'durationMs': 5, 'cliDurationMs': 4,
                'costUsd': 0.0, 'raw': {}}


class FailingModel(ScriptedModel):
    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        raise ModelError('offline failure')


def decision_text(action_id, strategies=('prepare_rocket_vs_immediate',)):
    return json.dumps({'actionId': action_id, 'strategies': list(strategies),
                       'rationale': 'Immediate rocket over stones at [8,5].',
                       'expectation': {'observable': 'rocket clears the lane', 'conditions': 'none'}})


def gated_fall():
    module, _ = training.gated_proposal('fall_enabled_rocket')
    return module


def detector_set_with_fall():
    """Active surface plus the GATED reviewed proposal when not yet promoted."""
    if any(d.id == 'fall_enabled_rocket' for d in detectors.DETECTORS):
        return detectors.DETECTORS
    return detectors.DETECTORS + (Detector('fall_enabled_rocket', _plugin_detect(gated_fall().detect),
                                           _value_plugin, 'fall_rocket'),)


def find_fall_state(limit=60):
    detector_set = detector_set_with_fall()
    for level in ('royal-kingdom-48', 'pilot', 'royal-kingdom-69'):
        for i in range(limit):
            env = fresh_env(level, f'fall-scan-{i}')
            evidence = tools.collect(env, policy.load_parameters(), detector_set=detector_set)
            for index, row in enumerate(evidence['rows']):
                if row['detectors'].get('fall_enabled_rocket', {}).get('opportunities'):
                    return env, evidence, index
    return None, None, None


def review_args(**overrides):
    values = dict(self_play=True, episode=None, game_log=None, step=None, level='royal-kingdom-48',
                  seed='llm-v2-review-001', action=None, strategy=None, strategy_id=None, tag=None,
                  label='hypothesis', name=None, rationale=None, rollouts=1, alternatives=1,
                  no_model_review=False, fake=True, yes=False, model='fake', effort='low', timeout=10,
                  reviewer=None)
    values.update(overrides)
    return argparse.Namespace(**values)


class RegistryExposesV2(unittest.TestCase):
    def test_v2_is_selectable(self):
        self.assertIn('llm-v2', IMPLEMENTATIONS)
        self.assertIn('llm-v2', {a['id'] for a in agent_options()})
        result = create_agent('llm-v2')(fresh_env())
        self.assertEqual(result['selectionId'], 'llm-v2')
        self.assertEqual(result['id'], policy.POLICY_ID)


class EvaluationIsCheapAndReadOnly(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()

    def test_snapshot_never_calls_model_and_is_read_only(self):
        env = fresh_env()
        before, rng = env.observe(), env.rng.getstate()
        result = policy.recommend_llm_v2(env)
        self.assertEqual(before, env.observe())
        self.assertEqual(rng, env.rng.getstate())
        self.assertTrue(result['llmDecisionPending'])
        self.assertEqual(result['decisionSource'], 'evidence-fallback')
        self.assertIn(result['preferredAction'], env.legal_actions())
        self.assertEqual(result['ranking'][0]['action'], result['preferredAction'])

    def test_every_legal_action_is_reachable_and_snapshot_deterministic(self):
        env = fresh_env()
        result = policy.recommend_llm_v2(env)
        self.assertEqual(result['reachableActionCount'], len(env.legal_actions()))
        view = tools.all_actions_view(tools.collect(env, policy.load_parameters()))
        self.assertEqual(sorted(a['actionId'] for a in view), list(range(len(env.legal_actions()))))
        self.assertEqual(policy.recommend_llm_v2(env), policy.recommend_llm_v2(env))

    def test_decide_and_recommend_do_not_sample_transitions(self):
        env = fresh_env()
        evidence = tools.collect(env, policy.load_parameters())
        with patch.object(Match3Features, 'rationale_transition',
                          side_effect=AssertionError('no rollouts at play/evaluation')):
            policy.decide(env, model=ScriptedModel(decision_text(evidence['candidateOrder'][0])))
            policy.recommend_llm_v2(env)


class CompactContextAndRetrieval(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()
        self.env = fresh_env()
        self.evidence = tools.collect(self.env, policy.load_parameters())

    def test_initial_prompt_is_compact(self):
        built = policy.build_prompt(self.env)
        payload = prompt_module.read_payload(built['prompt'])
        self.assertEqual(len(payload['ACTIONS']), len(self.env.legal_actions()))
        for key in ('fallEnabledRocket', 'rocketActivations', 'immediateCells', 'RETRIEVED'):
            self.assertNotIn(key, built['prompt'])
        for row in payload['ACTIONS']:
            self.assertFalse({'score', 'shortlisted'} & set(row))
        for strategy in payload['STRATEGIES']:
            for ref in strategy['caseRefs']:
                self.assertEqual(set(ref), {'id', 'tag', 'source', 'summary'})

    def test_model_retrieves_actions_and_offered_cases_then_decides(self):
        parameters = policy.load_parameters()
        parameters['thresholds']['candidate_limit'] = 1
        built = policy.build_prompt(self.env, parameters)
        offered = built['caseRefIds']
        evidence = built['evidence']
        non_short = next(i for i in range(len(evidence['rows'])) if i not in evidence['candidateOrder'])
        request = json.dumps({'request': {'actions': [non_short, 99999],
                                          'cases': offered[:1] + ['not-offered-case']}})
        model = ScriptedModel(request, decision_text(non_short))
        decision = policy.decide(self.env, parameters, model=model)
        self.assertEqual(model.calls, 2)
        self.assertEqual(decision['modelCalls'], 2)
        self.assertEqual(decision['actionDetailsFetched'], [non_short])
        self.assertEqual(decision['caseRefsFetched'], offered[:1])
        self.assertFalse(decision['shortlisted'])
        retrieved = prompt_module.read_payload(model.prompts[1])['RETRIEVED']
        self.assertEqual(retrieved['actions'][0]['actionId'], non_short)
        self.assertIn('rocketPlan', retrieved['actions'][0])
        self.assertIn(99999, retrieved['unavailable']['actions'])
        self.assertIn('not-offered-case', retrieved['unavailable']['cases'])
        self.assertEqual(prompt_module.read_payload(model.prompts[1])['RETRIEVAL']['remainingRounds'], 0)
        self.assertEqual(len(decision['timing']['calls']), 2)

    def test_retrieval_budget_is_enforced(self):
        request = json.dumps({'request': {'actions': [0]}})
        with self.assertRaises(ValueError):
            policy.decide(self.env, model=ScriptedModel(request))

    def test_invalid_outputs_rejected_without_advancing(self):
        before = self.env.observe()
        for text in ('no json here', json.dumps({'actionId': 99999, 'rationale': 'x'}),
                     json.dumps({'actionId': 0, 'rationale': '   '})):
            with self.assertRaises(ValueError):
                policy.decide(self.env, model=ScriptedModel(text))
        self.assertEqual(before, self.env.observe())

    def test_unknown_strategy_kept_as_proposed(self):
        text = json.dumps({'actionId': 0, 'strategies': ['made_up', 'prepare_rocket_vs_immediate'],
                           'rationale': 'because'})
        decision = policy.decide(self.env, model=ScriptedModel(text))
        self.assertEqual(decision['strategies'], ['prepare_rocket_vs_immediate'])
        self.assertIn('made_up', decision['proposedStrategies'])


class ProvenanceStaysWithPlayedAction(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()

    def test_llm_choice_is_first_ranked_with_its_own_evidence(self):
        env = fresh_env()
        evidence = tools.collect(env, policy.load_parameters())
        last = max(range(len(evidence['rows'])), key=lambda i: -evidence['rows'][i]['score'])
        model = ScriptedModel(decision_text(last))
        decision = policy.decide(env, model=model)
        surfaced = policy.recommend_llm_v2(env, model_config=model.config())
        self.assertEqual(surfaced['decisionSource'], 'llm')
        self.assertEqual(surfaced['preferredAction'], decision['action'])
        self.assertEqual(surfaced['ranking'][0]['action'], decision['action'])
        self.assertTrue(surfaced['ranking'][0]['llmChoice'])
        self.assertEqual(surfaced['ranking'][0]['score'], evidence['rows'][last]['score'])

    def test_recommendation_for_unmemoised_decision_with_other_config(self):
        env = fresh_env()
        decision = policy.decide(env, model=ScriptedModel(decision_text(0), model='other-model'), record=False)
        result = policy.recommendation_for_decision(env, decision)
        self.assertEqual(result['decisionSource'], 'llm')
        self.assertEqual(result['ranking'][0]['action'], decision['action'])
        self.assertEqual(result['llmDecision']['model'], 'other-model')

    def test_server_commit_saves_llm_provenance(self):
        import server
        with TemporaryDirectory() as directory, patch.object(server, 'DATA', Path(directory)), \
                patch.object(server.reasons, 'options', return_value=[]), patch.object(server.reasons, 'add'):
            session = server.Session(Match3('royal-kingdom-48'), 'llm-v2-commit', create_agent('llm-v2'))
            decision = policy.decide(session.environment, model=ScriptedModel(decision_text(1), model='m-x'),
                                     record=False)
            result = server.commit_llm_v2_decision(session, decision, 0)
            self.assertTrue(result['ok'])
            saved = session.episode['decisions'][0]
            self.assertEqual(saved['actor'], 'agent')
            self.assertEqual(saved['context']['decisionSource'], 'llm')
            self.assertEqual(saved['context']['rationale'], decision['rationale'])
            self.assertEqual(saved['agentConfig']['decisionSource'], 'llm')
            self.assertEqual(saved['agentConfig']['llmDecision']['model'], 'm-x')
            stale = server.commit_llm_v2_decision(session, decision, 0)
            self.assertFalse(stale['ok'])  # expectedStep guard


class BlindExclusion(unittest.TestCase):
    def test_this_boards_own_case_is_excluded_only_when_blind(self):
        env = fresh_env()
        board_fp = policy.board_fingerprint(env)
        case_store = CaseStore.load()
        stored, case_id = case_store.append_or_get({
            'provenance': {'source': 'human-episode', 'episode': 'e' * 32, 'step': 3,
                           'stateFingerprint': board_fp},
            'state': {'summary': 'this board'}, 'action': env.legal_actions()[0],
            'rationale': {'original': 'human reason'}, 'label': 'hypothesis'})
        self.assertTrue(stored)
        strategy_store = StrategyStore.load()
        strategy_store.revise('prepare_rocket_vs_immediate', rationale='test', date='2026-12-11',
                              applicability={},  # applies to every board, so the ref is offerable
                              add_case_refs=[{'id': case_id, 'tag': 'supporting'}])
        with patch.object(policy, '_stores', return_value=(strategy_store, case_store)):
            seen = policy.build_prompt(env, blind=False)['caseRefIds']
            blind = policy.build_prompt(env, blind=True)
            by_step = policy.build_prompt(fresh_env(seed='other'), blind=True, episode='e' * 32, step=3)
        self.assertIn(case_id, seen)
        self.assertNotIn(case_id, blind['caseRefIds'])
        self.assertIn(case_id, blind['excludedCaseIds'])
        self.assertIn(case_id, by_step['excludedCaseIds'])

    def test_board_fingerprint_ignores_store_and_model_config(self):
        env = fresh_env()
        self.assertEqual(policy.board_fingerprint(env), policy.board_fingerprint(fresh_env()))
        self.assertNotEqual(policy.board_fingerprint(env), policy.board_fingerprint(fresh_env(seed='x')))


class CaseAndStrategyStores(unittest.TestCase):
    def test_append_dedupes_refuses_rewrite_and_returns_existing_id(self):
        store = CaseStore.load()
        case = {'id': 'x_case', 'provenance': {'source': 'self-play', 'stateFingerprint': 'fp1'},
                'state': {}, 'action': {'type': 'activate', 'at': [0, 0]},
                'rationale': {'original': None, 'inferred': 'test'}, 'label': 'hypothesis'}
        self.assertTrue(store.append(dict(case)))
        self.assertFalse(store.append(dict(case)))
        with self.assertRaises(ValueError):
            store.append(dict(case, state={'changed': True}))
        stored, identity = store.append_or_get(dict(case, id='another_id', state={'later': 1}))
        self.assertFalse(stored)
        self.assertEqual(identity, 'x_case')

    def test_make_id_deterministic_and_fetch_bounded(self):
        case = {'provenance': {'source': 'self-play', 'stateFingerprint': 'fp'},
                'action': {'type': 'activate', 'at': [0, 0]}, 'rationale': {'original': None}}
        self.assertEqual(make_id(case), make_id(case))
        self.assertEqual(len(content_fingerprint(case)), 16)
        store = CaseStore.load()
        self.assertEqual(store.fetch(['seed-prepare-rocket-support'])[0]['id'], 'seed-prepare-rocket-support')
        self.assertEqual(len(store.fetch([c['id'] for c in store.cases()], limit=1)), 1)

    def test_revision_retains_full_prior_version_and_case_refs(self):
        store = StrategyStore.load()
        before = store.get('prepare_rocket_vs_immediate')
        updated = store.revise('prepare_rocket_vs_immediate', rationale='tighten', date='2026-12-11',
                               summary='new summary', add_case_refs=[{'id': 'new-case', 'tag': 'uncertain'}])
        self.assertEqual(updated['version'], before['version'] + 1)
        self.assertEqual(updated['previousVersions'][-1]['summary'], before['summary'])
        self.assertEqual(store.version('prepare_rocket_vs_immediate', before['version'])['summary'],
                         before['summary'])
        self.assertEqual(updated['caseRefs'][-1]['addedInVersion'], updated['version'])
        self.assertIn(('prepare_rocket_vs_immediate', 'new-case'), store.missing_case_refs(CaseStore.load()))
        with self.assertRaises(ValueError):
            store.revise('prepare_rocket_vs_immediate', rationale='dup', date='2026-12-11',
                         add_case_refs=[{'id': 'new-case', 'tag': 'supporting'}])
        with self.assertRaises(ValueError):
            store.revise('nope', rationale='x', date='2026-12-11')

    def test_shipped_strategy_refs_resolve(self):
        self.assertEqual(StrategyStore.load().missing_case_refs(CaseStore.load()), [])


class DistinctObstacleIdentities(unittest.TestCase):
    def test_activation_options_report_identities(self):
        env = fresh_env('royal-kingdom-64', 'identities')
        columns = [(r, c) for r in range(env.height) for c in range(env.size)
                   if env.valid([r, c]) and env.obstacle_kind(r, c) == 'column']
        self.assertTrue(columns)
        ids = {obstacle_identity(env, r, c) for r, c in columns}
        self.assertLess(len(ids), len(columns))  # several cells share one column identity
        # Expose a playable cell above a column so a vertical rocket can
        # actually intersect several cells belonging to the same obstacle.
        top_row, column = min(columns)
        env.damage_obstacle(top_row, column)
        grouped_somewhere = False
        for r in range(env.height):
            for c in range(env.size):
                if not env.valid([r, c]) or env.locked(r, c):
                    continue
                for kind in ('rocket-h', 'rocket-v'):
                    for option in rocket_activation_options(env, kind, [r, c]):
                        identities = option['obstacleIdentities']
                        self.assertEqual(len(identities), len(set(identities)))
                        self.assertLessEqual(len(identities), option['obstacleReach'])
                        grouped_somewhere |= len(identities) < option['obstacleReach']
        self.assertTrue(grouped_somewhere, 'a rocket through a multi-cell column counts it once')

    def test_both_routes_use_the_same_unit(self):
        for level in ('royal-kingdom-48', 'royal-kingdom-64'):
            evidence = tools.collect(fresh_env(level, 'units'), policy.load_parameters())
            for row in evidence['rows']:
                plan = row['rocketPlan']
                self.assertEqual(plan['targetUnit'], 'distinct-obstacle')
                self.assertEqual(plan['immediateRocketReach'], len(plan['immediateTargets']))
                self.assertEqual(plan['preparedRocketReach'], len(plan['preparedTargets']))
                self.assertEqual(plan['bestImmediateRocketReach'], evidence['bestImmediateRocketReach'])
                if plan['preparesRocket']:
                    self.assertIn(plan['prepareVsImmediate'], ('preparation-dominates', 'immediate-matches-or-beats',
                                                               'no-payoff-turn-left'))


class FallEnabledRocketDetector(unittest.TestCase):
    def test_fixtures(self):
        module = gated_fall()
        for fixture in module.FIXTURES:
            out = module.detect(fixture['context'])
            self.assertEqual(len(out), fixture['expectCount'], fixture['name'])
            if 'expectDistinctReach' in fixture:
                self.assertEqual(out[0]['obstacleReach'], fixture['expectDistinctReach'])
                self.assertGreater(out[0]['obstacleCellReach'], out[0]['obstacleReach'])
                self.assertTrue(out[0]['repositionable'])
                self.assertTrue(out[0]['refillDependent'])

    def test_validation_passes_on_fixtures_and_real_contexts(self):
        record = training.validate('fall_enabled_rocket', sample_limit=60, write=False)
        self.assertTrue(record['passed'], record)
        self.assertEqual(record['samples']['violations'], [])
        self.assertTrue(record['sourceFingerprint'].startswith('sha256:'))

    def test_gate_runs_before_import(self):
        name = 'gateprobe_tmp'
        path = training.PROPOSALS_DIR / f'{name}_proposal.py'
        path.write_text('import os\nraise RuntimeError("executed")\nGENERATED_SOURCE = "def detect(c):\\n'
                        '    return []\\n"\ndef detect(c):\n    return []\n', encoding='utf8')
        try:
            with self.assertRaises(SystemExit):
                training.gated_proposal(name)
            self.assertNotIn(f'agents.match3.llm_v2.proposals.{name}_proposal', sys.modules)
            path.write_text('GENERATED_SOURCE = "def detect(c):\\n    return []\\n"\n'
                            'def detect(c):\n    return [{"type": "rocket-h", "position": [0, 0]}]\n',
                            encoding='utf8')
            with self.assertRaises(SystemExit):  # executed detect differs from frozen text
                training.gated_proposal(name)
        finally:
            path.unlink(missing_ok=True)

    def test_promotion_requires_matching_validation_record(self):
        original_manifest = plugins.load_manifest()
        args = argparse.Namespace(yes=True, weight_key='fall_rocket', reviewer='test')
        with TemporaryDirectory() as directory, \
                patch.object(training, '_validation_path', return_value=Path(directory) / 'none.json'):
            with self.assertRaises(SystemExit):
                training.promote('fall_enabled_rocket', args)
            stale = Path(directory) / 'stale.json'
            stale.write_text(json.dumps({'passed': True, 'sourceFingerprint': 'sha256:old'}), encoding='utf8')
            with patch.object(training, '_validation_path', return_value=stale), self.assertRaises(SystemExit):
                training.promote('fall_enabled_rocket', args)
        self.assertEqual(plugins.load_manifest(), original_manifest)

    def test_approved_manifest_rejects_drift(self):
        original = plugins.MANIFEST_PATH.read_text(encoding='utf8')
        path = plugins.APPROVED_DIR / 'fall_enabled_rocket.py'
        created = not path.exists()
        _, source = training.gated_proposal('fall_enabled_rocket')
        try:
            if created:
                path.write_text(source, encoding='utf8')
            fp = plugins.source_fingerprint(path.read_text(encoding='utf8'))
            entry = {'name': 'fall_enabled_rocket', 'module': 'fall_enabled_rocket', 'weightKey': 'fall_rocket'}
            plugins.save_manifest({'schemaVersion': 1, 'plugins': [dict(entry, sourceFingerprint=fp)]})
            self.assertEqual(plugins.approved_specs()[0]['weight_key'], 'fall_rocket')
            plugins.save_manifest({'schemaVersion': 1, 'plugins': [dict(entry, sourceFingerprint='sha256:x')]})
            with self.assertRaises(ValueError):
                plugins.approved_specs()
        finally:
            plugins.MANIFEST_PATH.write_text(original, encoding='utf8')
            if created:
                path.unlink(missing_ok=True)

    def test_detector_evidence_reaches_the_model_on_request(self):
        env, evidence, index = find_fall_state()
        if env is None:
            self.skipTest('No fall-enabled state in the scanned seeds.')
        compact = tools.all_actions_view(evidence)[index]
        self.assertIn('prep', compact['rocket'])
        details, _ = tools.action_details(evidence, [index], limit=4)
        self.assertTrue(details[0]['fallEnabledRocket'])
        self.assertTrue(details[0]['rocketPlan']['fallEnabled'])
        self.assertEqual(details[0]['rocketPlan']['preparationSource'], 'fall_enabled_rocket')


class PrepareVsImmediateTieBreak(unittest.TestCase):
    def test_equal_reach_goes_to_the_immediate_rocket(self):
        short = [{'actionId': 0, 'contacts': 0, 'rocket': {'prep': 4}},
                 {'actionId': 1, 'contacts': 1, 'rocket': {'now': 4}}]
        details = [{'actionId': 0, 'fallEnabledRocket': [{'obstacleReach': 4}],
                    'rocketPlan': {'preparedRocketReach': 4}}]
        pick = compare.ArmAwareFakeModel._pick
        self.assertEqual(pick(short, details, True, 4), 1)
        details[0]['rocketPlan']['preparedRocketReach'] = 5
        self.assertEqual(pick(short, details, True, 4), 0)
        self.assertEqual(pick(short, details, False, 4), 1)  # no strategy guidance


class ComparisonHarness(unittest.TestCase):
    def _args(self, **kw):
        return compare.parse_args(['--fake', '--count', '2', '--no-write'] + kw.get('extra', []))

    def test_arms_true_decisions_timing_and_input_diff(self):
        report = compare.run(self._args())
        promoted = any(d.id == 'fall_enabled_rocket' for d in detectors.DETECTORS)
        self.assertEqual('plus_detector' in report['arms'], promoted)
        self.assertEqual(bool(report['unavailableArms']), not promoted)
        self.assertEqual(report['reachabilityFailures'], 0)
        for arm in report['arms']:
            self.assertEqual(report['summary'][arm]['trueModelDecisions'], 2)
            self.assertEqual(report['summary'][arm]['fallbacks'], 0)
        for entry in report['perDecision']:
            self.assertEqual(entry['arms']['tools_memory']['strategiesOffered'], [])
            strategy_arm = entry['arms']['plus_strategy']
            self.assertTrue(strategy_arm['vsBase']['comparable'])
            self.assertEqual(strategy_arm['vsBase']['inputDiff']['chosenActionEvidenceChanged'], [])
            self.assertIsNotNone(strategy_arm['timing']['collectMs'])

    def test_fallbacks_are_not_counted_as_model_decisions(self):
        report = compare.run(self._args(), model_factory=FailingModel)
        for arm in report['arms']:
            self.assertEqual(report['summary'][arm]['trueModelDecisions'], 0)
            self.assertEqual(report['summary'][arm]['fallbacks'], 2)
            if arm != 'tools_memory':
                self.assertEqual(report['summary'][arm]['comparableVsBase'], 0)
                self.assertEqual(report['summary'][arm]['corrections'], 0)
        self.assertEqual(report['perDecision'][0]['arms']['plus_strategy']['decisionSource'], 'evidence-fallback')


class TrainingReview(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()

    def _no_placeholders(self, value):
        self.assertNotIn('TODO', json.dumps(value, default=str))

    def test_fresh_self_play_review_is_two_stage_and_complete(self):
        report = training.review(review_args(), model=training.FakeDecisionModel())
        self.assertEqual(report['mode'], 'fresh-self-play')
        self.assertTrue(report['stage2Review']['ok'])
        case = report['proposedCase']
        self._no_placeholders(case)
        for key in ('applicability', 'decisionImpact', 'exceptions', 'verdict'):
            self.assertTrue(case[key])
        self.assertEqual(case['reviewSource'], 'model-second-stage')
        self.assertEqual(canonical_action(case['outcome']['action']), canonical_action(case['action']))
        self.assertTrue(report['stage1Blind']['actionDetailsFetched'])  # fake retrieved on round 1
        self.assertFalse(report['applied']['written'])
        self.assertIn(report['proposal']['kind'], training.REVIEW_ACTIONS)

    def test_recorded_move_differs_outcomes_stay_with_their_actions(self):
        env = fresh_env()
        evidence = tools.collect(env, policy.load_parameters())
        # The paired review's blind choice is the memory arm; on the neutral prompt (no shortlist)
        # the offline fake takes the first listed legal action.
        blind_choice = evidence['rows'][0]['action']
        recorded = next(a for a in env.legal_actions() if canonical_action(a) != canonical_action(blind_choice))
        target = states.Target(env, recorded, {'text': 'Human reason.', 'author': 'human'},
                               {'source': 'human-episode', 'actor': 'human', 'episode': 'f' * 32, 'step': 0,
                                'level': 'royal-kingdom-48', 'seed': 'llm-v2-test-001', 'version': '0'})
        with patch.object(states, 'select', return_value=target):
            report = training.review(review_args(), model=training.FakeDecisionModel(retrieve=False))
        case = report['proposedCase']
        self.assertEqual(canonical_action(case['action']), canonical_action(recorded))
        self.assertEqual(canonical_action(case['outcome']['action']), canonical_action(recorded))
        self.assertEqual(case['rationale']['original'], 'Human reason.')
        self.assertEqual(case['rationale']['originalAuthor'], 'human')
        self.assertIsNone(case['rationale']['inferred'])
        blind_alt = [a for a in case['alternatives'] if a['role'] == 'blind-agent']
        self.assertEqual(len(blind_alt), 1)
        self.assertEqual(canonical_action(blind_alt[0]['action']), canonical_action(blind_choice))
        self.assertFalse(report['reveal']['agentMatchesRecorded'])
        self._no_placeholders(case)

    def test_second_stage_failure_falls_back_to_evidence_derived(self):
        bad_reviewer = ScriptedModel('{"verdict": "great"}')
        report = training.review(review_args(), model=training.FakeDecisionModel(), review_model=bad_reviewer)
        self.assertFalse(report['stage2Review']['ok'])
        self.assertEqual(report['proposedCase']['reviewSource'], 'evidence-derived')
        self.assertEqual(report['proposedCase']['verdict'], report['derived']['verdict'])

    def test_apply_link_stores_case_and_versioned_ref(self):
        report = training.review(review_args(), model=training.FakeDecisionModel(retrieve=False))
        case_store, strategy_store = CaseStore.load(), StrategyStore.load()
        case_store.save = strategy_store.save = lambda *a, **k: None  # never write repo data in tests
        final = {'proposal': {'kind': 'link', 'strategy': 'prepare_rocket_vs_immediate', 'tag': 'uncertain'},
                 'verdict': 'uncertain', 'decisionImpact': 'impact', 'applicability': 'when'}
        args = review_args(action='proposed', yes=True)
        applied = training._apply_review_action(args, report['proposedCase'], final, report['derived'],
                                                case_store, strategy_store)
        self.assertTrue(applied['caseStored'])
        strategy = strategy_store.get('prepare_rocket_vs_immediate')
        self.assertEqual(strategy['version'], applied['strategyVersion'])
        self.assertEqual(strategy['caseRefs'][-1]['id'], applied['caseId'])
        self.assertEqual(strategy_store.missing_case_refs(case_store), [])
        self.assertEqual(len(strategy['previousVersions']), strategy['version'] - 1)

    def test_game_log_replay_and_tamper_detection(self):
        env = fresh_env(seed='log-seed')
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text(json.dumps({'level': 'royal-kingdom-48', 'seed': 'log-seed',
                                                          'moveLimit': None}))
            for step in range(2):
                action = policy.recommend_llm_v2(env)['preferredAction']
                record = {'step': step, 'before': env.observe(), 'action': action,
                          'rationale': f'model reason {step}', 'decisionSource': 'llm', 'model': 'm'}
                (root / f'{step:03d}.json').write_text(json.dumps(record))
                env.step(action)
            target = states.from_game_log(root, 1)
            self.assertEqual(target.meta['source'], 'self-play-log')
            self.assertEqual(target.recorded_rationale['author'], 'agent-model')
            self.assertEqual(canonical_action(target.recorded), canonical_action(record['action']))
            tampered = json.loads((root / '001.json').read_text())
            tampered['before']['moves'] += 5
            (root / '001.json').write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                states.from_game_log(root, 1)

    def test_recorded_self_play_episode_step(self):
        import episode_state
        env = fresh_env()
        action = env.legal_actions()[0]
        episode = {'environment': {'levelId': 'royal-kingdom-48', 'version': env.metadata['version']},
                   'seed': 'llm-v2-test-001',
                   'decisions': [{'action': action, 'actor': 'agent',
                                  'context': {'initiatedBy': 'llm-v2-decide', 'rationale': 'model said so',
                                              'model': 'm'}}]}
        with patch.object(states, 'read_episode', return_value=episode), \
                patch.object(episode_state, 'restore', return_value=env):
            target = states.from_episode('a' * 32, 0)
        self.assertEqual(target.meta['source'], 'recorded-self-play')
        self.assertEqual(target.recorded_rationale, {'text': 'model said so', 'author': 'agent-model',
                                                     'initiatedBy': 'llm-v2-decide', 'model': 'm'})


class OutcomeSummary(unittest.TestCase):
    def test_single_move_is_one_outcome_attached_to_its_action(self):
        env = fresh_env()
        before = env.observe()
        action = policy.recommend_llm_v2(env)['preferredAction']
        env.step(action)
        outcome = policy.summarize_outcome(before, env.observe(), None, action=action)
        self.assertEqual(outcome['rolloutsInterpreted'], 1)
        self.assertEqual(outcome['action'], action)
        self.assertEqual(outcome['movesSpent'], 1)
        self.assertTrue(outcome['refillDependent'])


class IndependenceFromV1(unittest.TestCase):
    def test_v2_surfaces_do_not_import_other_agent_versions_transitively(self):
        code = ('import sys; sys.path[:0] = [{root!r}, {backend!r}, {scripts!r}]\n'
                'import agents.match3.llm_v2.policy, llm_v2_training, llm_v2_compare, play_llm_v2, llm_v2_learn, '
                'llm_v2_discover\n'
                'bad = sorted(m for m in sys.modules if m.startswith(("agents.match3.llm_v1", '
                '"agents.match3.human_", "agents.match3.registry", "human_review", "llm_training", '
                '"play_llm", "play_tool_llm")) and m != "play_llm_v2")\n'
                'print(";".join(bad))').format(root=str(ROOT), backend=str(ROOT / 'backend'),
                                               scripts=str(ROOT / 'scripts'))
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), '')


if __name__ == '__main__':
    unittest.main()
