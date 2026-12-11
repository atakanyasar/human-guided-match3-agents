"""Tests for the LLM strategy agent (v1).

These exercise the agent WITHOUT calling the real Claude CLI. A fake model (and a
fake CLI subprocess runner) stand in for the network so we can assert:

  * malformed / illegal model output is rejected and never advances the game;
  * the chosen action must be a legal offered candidate;
  * the tools and the evaluation path are strictly read-only;
  * evaluation (snapshot path) never calls the model and never simulates;
  * the explicit decision is cached and surfaced deterministically;
  * strategy memory is append-only with provenance;
  * the Claude CLI adapter is read-only and reports errors recoverably.
"""
import json
import sys
import types
import unittest

from match3 import Match3
from agents.match3.helpers import Match3Features
from agents.match3.llm_v1 import (policy, tools, detectors, decision_cache, plugins,
                                  codegen, prompt as prompt_module)
from agents.match3.llm_v1.memory import StrategyMemory
from agents.match3.llm_v1.model import ClaudeModel, ModelError, DEFAULT_EFFORT


def fresh_env(level='royal-kingdom-48', seed='llm-test-001'):
    env = Match3(level)
    env.reset(seed)
    return env


class FakeModel:
    """Stands in for ClaudeModel: returns a scripted completion, counts calls."""

    def __init__(self, text, model='fake-model'):
        self._text = text
        self._model = model
        self.calls = 0

    def config(self):
        return {'adapter': 'fake', 'model': self._model, 'timeoutSeconds': 1}

    def decide(self, prompt_text):
        self.calls += 1
        return {'text': self._text, 'model': self._model, 'durationMs': 7,
                'cliDurationMs': 5, 'costUsd': 0.0, 'raw': {}}


class ExplodingModel:
    """A model that must never be called on the evaluation path."""

    def config(self):
        return {'adapter': 'fake', 'model': 'never', 'timeoutSeconds': 1}

    def decide(self, prompt_text):  # pragma: no cover - asserted not to run
        raise AssertionError('Evaluation path must not call the model.')


def valid_payload(env):
    """Return a well-formed model response choosing the first offered candidate."""
    evidence = tools.collect(env, policy.load_parameters())
    index = evidence['candidateOrder'][0]
    return json.dumps({'actionIndex': index, 'strategy': 'other',
                       'rationale': 'Clears obstacles at [8,5].'}), index, evidence


class EvaluationIsCheapAndReadOnly(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()

    def test_snapshot_path_never_calls_model_and_is_read_only(self):
        env = fresh_env()
        before, rng = env.observe(), env.rng.getstate()
        result = policy.recommend_llm_v1(env)
        # Read-only: the real game and its RNG are untouched.
        self.assertEqual(before, env.observe())
        self.assertEqual(rng, env.rng.getstate())
        # No model call happened: the decision is a transparent evidence fallback.
        self.assertTrue(result['llmDecisionPending'])
        self.assertEqual(result['decisionSource'], 'evidence-fallback')
        self.assertIn(result['preferredAction'], env.legal_actions())

    def test_snapshot_is_deterministic(self):
        env = fresh_env()
        self.assertEqual(policy.recommend_llm_v1(env), policy.recommend_llm_v1(env))

    def test_build_prompt_does_not_advance_game_or_call_model(self):
        env = fresh_env()
        before = env.observe()
        built = policy.build_prompt(env)
        self.assertIn('CANDIDATES', built['prompt'])
        self.assertEqual(before, env.observe())

    def test_tools_collect_is_read_only(self):
        env = fresh_env()
        before, rng = env.observe(), env.rng.getstate()
        tools.collect(env, policy.load_parameters())
        self.assertEqual(before, env.observe())
        self.assertEqual(rng, env.rng.getstate())

    def test_candidate_list_is_bounded(self):
        env = fresh_env()
        evidence = tools.collect(env, policy.load_parameters())
        limit = policy.load_parameters()['thresholds']['candidate_limit']
        self.assertLessEqual(len(evidence['candidateOrder']), limit)
        self.assertEqual(len(set(evidence['candidateOrder'])), len(evidence['candidateOrder']))

    def test_candidate_view_leaks_no_scores(self):
        env = fresh_env()
        view = tools.candidate_view(tools.collect(env, policy.load_parameters()))
        for row in view:
            self.assertNotIn('score', row)
            self.assertIn('actionIndex', row)
            self.assertIn('uncertainty', row)


class DecisionValidation(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()

    def test_valid_decision_is_recorded_and_surfaced(self):
        env = fresh_env()
        text, index, _ = valid_payload(env)
        model = FakeModel(text)
        decision = policy.decide(env, model=model)
        self.assertEqual(model.calls, 1)
        self.assertIn(decision['action'], env.legal_actions())
        # The snapshot path now surfaces the cached model decision, no new call.
        surfaced = policy.recommend_llm_v1(env, model_config=model.config())
        self.assertFalse(surfaced['llmDecisionPending'])
        self.assertEqual(surfaced['decisionSource'], 'llm')
        self.assertEqual(surfaced['preferredAction'], decision['action'])

    def test_decision_source_distinguishes_llm_from_fallback(self):
        env = fresh_env()
        # Before any model call the snapshot is an explicit heuristic fallback.
        pre = policy.recommend_llm_v1(env)
        self.assertEqual(pre['decisionSource'], 'evidence-fallback')
        self.assertTrue(pre['llmDecisionPending'])
        # The explicit decision is tagged as an LLM decision, not a fallback.
        text, _, _ = valid_payload(env)
        decision = policy.decide(env, model=FakeModel(text))
        self.assertEqual(decision['decisionSource'], 'llm')

    def test_illegal_or_unoffered_index_is_rejected(self):
        env = fresh_env()
        # An index outside the offered candidate set must fail.
        bad = json.dumps({'actionIndex': 999, 'strategy': 'other', 'rationale': 'x'})
        with self.assertRaises(ValueError):
            policy.decide(env, model=FakeModel(bad))

    def test_unparseable_output_is_rejected(self):
        env = fresh_env()
        with self.assertRaises(ValueError):
            policy.decide(env, model=FakeModel('I think you should swap somewhere.'))

    def test_missing_rationale_is_rejected(self):
        env = fresh_env()
        _, index, _ = valid_payload(env)
        bad = json.dumps({'actionIndex': index, 'strategy': 'other', 'rationale': '   '})
        with self.assertRaises(ValueError):
            policy.decide(env, model=FakeModel(bad))

    def test_rejected_decision_does_not_advance_game(self):
        env = fresh_env()
        before = env.observe()
        with self.assertRaises(ValueError):
            policy.decide(env, model=FakeModel('nonsense'))
        self.assertEqual(before, env.observe())

    def test_unknown_strategy_is_normalised_not_invented(self):
        env = fresh_env()
        _, index, _ = valid_payload(env)
        text = json.dumps({'actionIndex': index, 'strategy': 'make_up_a_strategy',
                           'rationale': 'because'})
        decision = policy.decide(env, model=FakeModel(text))
        self.assertEqual(decision['strategy'], 'other')
        self.assertEqual(decision['proposedStrategy'], 'make_up_a_strategy')

    def test_parse_accepts_fenced_json(self):
        choice = prompt_module.parse('```json\n{"actionIndex": 2, "rationale": "ok"}\n```',
                                     {2}, {'other'})
        self.assertEqual(choice['actionIndex'], 2)
        self.assertEqual(choice['strategy'], 'other')


class NoSimulationAtEvaluation(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()

    def test_decide_does_not_sample_transitions(self):
        # Evaluation/decision must not call the sampling transition API.
        env = fresh_env()
        calls = {'n': 0}
        original = Match3Features.rationale_transition

        def spy(self, action, sample_id=0):
            calls['n'] += 1
            return original(self, action, sample_id)

        Match3Features.rationale_transition = spy
        try:
            text, _, _ = valid_payload(env)
            policy.decide(env, model=FakeModel(text))
            policy.recommend_llm_v1(env)
        finally:
            Match3Features.rationale_transition = original
        self.assertEqual(calls['n'], 0)

    def test_evaluation_path_never_calls_model(self):
        env = fresh_env()
        # ExplodingModel.decide raises if evaluation ever calls the model.
        result = policy.recommend_llm_v1(env, model_config=ExplodingModel().config())
        self.assertTrue(result['llmDecisionPending'])


class DecisionCacheKeying(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()

    def test_different_states_do_not_share_a_decision(self):
        env = fresh_env(seed='cache-a')
        other = fresh_env(seed='cache-b')
        text, _, _ = valid_payload(env)
        policy.decide(env, model=FakeModel(text))
        # A different board is a deliberate cache miss.
        surfaced = policy.recommend_llm_v1(other)
        self.assertTrue(surfaced['llmDecisionPending'])


class StrategyMemoryContract(unittest.TestCase):
    def test_seed_loads_and_labels_are_valid(self):
        memory = StrategyMemory.load()
        labels = {s['label'] for s in memory.strategies()}
        self.assertTrue(labels <= {'verified', 'hypothesis'})
        self.assertTrue(any(s['label'] == 'verified' for s in memory.strategies()))

    def test_append_is_deduplicated_and_refuses_rewrite(self):
        memory = StrategyMemory.load()
        entry = {'id': 'x_new', 'name': 'n', 'description': 'd', 'label': 'hypothesis',
                 'provenance': ['test'], 'applicability': {}}
        self.assertTrue(memory.append(entry))
        self.assertFalse(memory.append(entry))  # identical duplicate is a no-op
        conflict = dict(entry, description='changed')
        with self.assertRaises(ValueError):
            memory.append(conflict)

    def test_applicable_filters_by_goals_and_signals(self):
        env = fresh_env()
        evidence = tools.collect(env, policy.load_parameters())
        memory = StrategyMemory.load()
        applicable = memory.applicable(evidence)
        self.assertTrue(applicable)
        self.assertTrue(all('id' in s for s in applicable))


class ClaudeCliAdapterIsReadOnly(unittest.TestCase):
    def _runner(self, returncode=0, stdout=None, stderr=''):
        payload = stdout if stdout is not None else json.dumps(
            {'subtype': 'success', 'is_error': False, 'result': 'ok', 'duration_ms': 3,
             'total_cost_usd': 0.0, 'modelUsage': {'claude-haiku-4-5-20251001': {}}})
        return lambda prompt: types.SimpleNamespace(returncode=returncode, stdout=payload, stderr=stderr)

    def test_command_disables_all_tools_with_empty_allowlist_and_mcp(self):
        # The adapter must disable the ENTIRE tool surface via an empty allowlist
        # (--tools '') plus --strict-mcp-config, not merely a denylist of names.
        command = ClaudeModel(model='claude-haiku-4-5-20251001')._build_command()
        self.assertIn('--strict-mcp-config', command)
        self.assertIn('--tools', command)
        self.assertEqual(command[command.index('--tools') + 1], '',
                         'tool allowlist must be empty')
        self.assertNotIn('--disallowedTools', command)
        self.assertNotIn('--allowedTools', command)
        # And a well-formed run still returns the text result.
        self.assertEqual(ClaudeModel(runner=self._runner()).decide('hi')['text'], 'ok')

    def test_reports_configured_model_not_first_ancillary_model(self):
        # modelUsage lists an ancillary helper first; the report must still name
        # the configured model, not whatever appears first in modelUsage.
        payload = json.dumps({'subtype': 'success', 'is_error': False, 'result': 'ok',
                              'modelUsage': {'claude-ancillary-helper': {}, 'claude-opus-4-8': {}}})
        model = ClaudeModel(model='claude-opus-4-8', runner=self._runner(stdout=payload))
        self.assertEqual(model.decide('hi')['model'], 'claude-opus-4-8')

    def test_reports_configured_model_when_usage_absent(self):
        payload = json.dumps({'subtype': 'success', 'is_error': False, 'result': 'ok'})
        model = ClaudeModel(model='claude-opus-4-8', runner=self._runner(stdout=payload))
        self.assertEqual(model.decide('hi')['model'], 'claude-opus-4-8')

    def test_nonzero_exit_is_recoverable_model_error(self):
        model = ClaudeModel(runner=self._runner(returncode=2, stderr='boom'))
        with self.assertRaises(ModelError):
            model.decide('hi')

    def test_permission_denial_is_blocked(self):
        payload = json.dumps({'subtype': 'success', 'is_error': False, 'result': 'ok',
                              'permission_denials': [{'tool': 'Bash'}]})
        model = ClaudeModel(runner=self._runner(stdout=payload))
        with self.assertRaises(ModelError):
            model.decide('hi')

    def test_non_json_output_is_recoverable(self):
        model = ClaudeModel(runner=self._runner(stdout='not json'))
        with self.assertRaises(ModelError):
            model.decide('hi')

    def test_empty_result_is_recoverable(self):
        payload = json.dumps({'subtype': 'success', 'is_error': False, 'result': '   '})
        model = ClaudeModel(runner=self._runner(stdout=payload))
        with self.assertRaises(ModelError):
            model.decide('hi')


class DetectorSurfaceIsFrozen(unittest.TestCase):
    def test_every_detector_weight_key_exists_in_parameters(self):
        weights = policy.load_parameters()['weights']
        for detector in detectors.DETECTORS:
            self.assertIn(detector.weight_key, weights)

    def test_fingerprints_are_stable(self):
        self.assertEqual(tools.fingerprint(), tools.fingerprint())
        self.assertEqual(detectors.fingerprint(), detectors.fingerprint())


class EvaluationSelectsLowEffortWithCliFlag(unittest.TestCase):
    def test_default_effort_is_low_and_uses_an_actual_cli_flag(self):
        # Low effort must be requested through the CLI's own --effort flag, not
        # merely in the prompt text.
        model = ClaudeModel()
        self.assertEqual(model.effort, DEFAULT_EFFORT)
        self.assertEqual(model.effort, 'low')
        command = model._build_command()
        self.assertIn('--effort', command)
        self.assertEqual(command[command.index('--effort') + 1], 'low')
        self.assertEqual(model.config()['effort'], 'low')

    def test_effort_is_configurable_and_validated(self):
        self.assertEqual(ClaudeModel(effort='high')._build_command()[
            ClaudeModel(effort='high')._build_command().index('--effort') + 1], 'high')
        with self.assertRaises(ValueError):
            ClaudeModel(effort='turbo')


class AstGateRejectsUnsafeDetectors(unittest.TestCase):
    def test_rejects_imports_external_access_and_dangerous_constructs(self):
        for bad in (
            'import os\ndef detect(c):\n    return []',
            'from os import path\ndef detect(c):\n    return []',
            'def detect(c):\n    return c.__class__',
            'def detect(c):\n    return eval("1")',
            'def detect(c):\n    return open("/etc/passwd").read()',
            'def detect(c):\n    return __import__("os")',
            'def detect(c):\n    return getattr(c, "x")',
        ):
            self.assertTrue(plugins.ast_gate(bad), f'should reject: {bad!r}')

    def test_accepts_a_pure_local_detector(self):
        source = ('def detect(context):\n'
                  '    if not context.get("supported"):\n'
                  '        return []\n'
                  '    return [o for o in context.get("opportunities", [])]\n')
        self.assertEqual(plugins.ast_gate(source), [])

    def test_fingerprint_is_stable_and_sensitive(self):
        source = 'def detect(context):\n    return []\n'
        self.assertEqual(plugins.source_fingerprint(source), plugins.source_fingerprint(source))
        self.assertNotEqual(plugins.source_fingerprint(source),
                            plugins.source_fingerprint(source + '# changed\n'))
        self.assertTrue(plugins.source_fingerprint(source).startswith('sha256:'))


class ApprovedManifestIsFrozenAndFingerprinted(unittest.TestCase):
    MODULE = '_unittest_plugin'

    def tearDown(self):
        sys.modules.pop(f'{plugins.APPROVED_PACKAGE}.{self.MODULE}', None)

    def test_default_surface_is_the_frozen_six_with_no_plugins(self):
        self.assertEqual([d.id for d in detectors.DETECTORS],
                         ['immediate_effect', 'obstacle_finish', 'power_up_creation',
                          'color_ball', 'combination', 'preparation'])
        self.assertEqual(plugins.approved_specs(), [])

    def test_manifest_module_loads_and_fingerprint_drift_is_rejected(self):
        path = plugins.APPROVED_DIR / f'{self.MODULE}.py'
        original = plugins.MANIFEST_PATH.read_text(encoding='utf8')
        source = ('NAME = "_unittest_plugin"\n\n'
                  'def detect(context):\n    return []\n')
        try:
            path.write_text(source, encoding='utf8')
            fingerprint = plugins.source_fingerprint(path.read_text(encoding='utf8'))
            plugins.save_manifest({'schemaVersion': 1, 'plugins': [
                {'name': self.MODULE, 'module': self.MODULE,
                 'weightKey': 'preparation', 'sourceFingerprint': fingerprint}]})
            specs = plugins.approved_specs()
            self.assertEqual(len(specs), 1)
            self.assertEqual(specs[0]['name'], self.MODULE)
            self.assertTrue(callable(specs[0]['detect']))
            # Any byte change to the frozen source is rejected at load.
            path.write_text(source + '# drift\n', encoding='utf8')
            with self.assertRaises(ValueError):
                plugins.approved_specs()
        finally:
            plugins.MANIFEST_PATH.write_text(original, encoding='utf8')
            path.unlink(missing_ok=True)

    def test_manifest_module_failing_the_gate_is_rejected_at_load(self):
        path = plugins.APPROVED_DIR / f'{self.MODULE}.py'
        original = plugins.MANIFEST_PATH.read_text(encoding='utf8')
        source = 'import os\n\ndef detect(context):\n    return []\n'
        try:
            path.write_text(source, encoding='utf8')
            fingerprint = plugins.source_fingerprint(path.read_text(encoding='utf8'))
            plugins.save_manifest({'schemaVersion': 1, 'plugins': [
                {'name': self.MODULE, 'module': self.MODULE,
                 'weightKey': 'preparation', 'sourceFingerprint': fingerprint}]})
            with self.assertRaises(ValueError):
                plugins.approved_specs()
        finally:
            plugins.MANIFEST_PATH.write_text(original, encoding='utf8')
            path.unlink(missing_ok=True)


class DetectorGenerationParsing(unittest.TestCase):
    def test_parse_accepts_a_well_formed_proposal(self):
        raw = json.dumps({'name': 'setup_echo', 'description': 'Echo setups.',
                          'applicability': 'Color setup clearable.',
                          'source': 'def detect(context):\n    return []'})
        out = codegen.parse_generation(raw)
        self.assertEqual(out['name'], 'setup_echo')
        self.assertIn('def detect', out['source'])
        self.assertEqual(plugins.ast_gate(out['source']), [])

    def test_parse_rejects_bad_name_missing_source_and_non_json(self):
        with self.assertRaises(ValueError):
            codegen.parse_generation(json.dumps({'name': 'not an id', 'description': 'd',
                                                 'applicability': 'a', 'source': 'def detect(c):\n    return []'}))
        with self.assertRaises(ValueError):
            codegen.parse_generation(json.dumps({'name': 'ok', 'description': 'd',
                                                 'applicability': 'a', 'source': 'x = 1'}))
        with self.assertRaises(ValueError):
            codegen.parse_generation('no json object here')

    def test_build_prompt_carries_example_and_context_contract(self):
        example = {'source': 'level-seed', 'level': 'l', 'seed': 's', 'action': {},
                   'rationale': None, 'board': {}, 'setupContext': {},
                   'candidateEvidence': {}, 'simulation': {}}
        text = codegen.build_generation_prompt(example)
        self.assertIn('detect(context)', text)
        self.assertIn('SETUP_CONTEXT', text)
        self.assertIn('TRAINING_SIMULATION', text)


if __name__ == '__main__':
    unittest.main()
