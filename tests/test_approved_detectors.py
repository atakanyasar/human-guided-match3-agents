"""Approved detectors: failure isolation, play-equivalent validation and bounded evidence. No model is called."""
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

from agents.match3.llm_common.detectors import Detector, _plugin_detect, _value_plugin
from agents.match3.llm_v2 import detectors, plugins, policy, prompt as prompt_module, tools
from agents.match3.llm_v1 import detectors as v1_detectors, policy as v1_policy
from agents.match3.registry import create_agent
from match3 import Match3
import llm_v2_training as training


def fresh_env(level='royal-kingdom-48', seed='approved-detectors'):
    env = Match3(level)
    env.reset(seed)
    return env


class FailureIsolation(unittest.TestCase):
    def test_broken_plugin_disables_only_its_agent(self):
        for module, agent_id in ((detectors, 'llm-v2'), (v1_detectors, 'llm-v1')):
            other = 'llm-v1' if agent_id == 'llm-v2' else 'llm-v2'
            with self.subTest(agent=agent_id), patch.object(module, 'LOAD_ERROR', RuntimeError('broken plugin')):
                with self.assertRaisesRegex(ValueError, f'{agent_id} is disabled.*broken plugin'):
                    create_agent(agent_id)(fresh_env('pilot'))
                with self.assertRaises(ValueError):
                    module.fingerprint()
                self.assertIsNotNone(create_agent('greedy')(fresh_env('pilot'))['preferredAction'])
                self.assertIsNotNone(create_agent(other)(fresh_env('pilot'))['preferredAction'])

    def test_import_survives_a_broken_manifest(self):
        code = ('import sys; sys.path.insert(0, sys.argv[1])\n'
                'import importlib\n'
                'for v in ("llm_v1", "llm_v2"):\n'
                '    p = importlib.import_module(f"agents.match3.{v}.plugins")\n'
                '    def broken(): raise RuntimeError("drift")\n'
                '    p.approved_specs = broken\n'
                'import agents.match3.registry as r\n'
                'from agents.match3.llm_v1 import detectors as a\n'
                'from agents.match3.llm_v2 import detectors as b\n'
                'assert a.LOAD_ERROR and b.LOAD_ERROR\n'
                'r.create_agent("greedy")\n')
        done = subprocess.run([sys.executable, '-c', code, str(ROOT / 'backend')], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


class GenericEvidence(unittest.TestCase):
    def evidence(self, detect, env=None):
        extra = Detector('probe', _plugin_detect(detect), _value_plugin, 'fall_rocket')
        return tools.collect(env or fresh_env(), policy.load_parameters(),
                             detector_set=detectors.DETECTORS + (extra,))

    def fired(self, detect):
        """The first sampled board and action on which the probe gets a play-time context."""
        for level in ('royal-kingdom-48', 'pilot', 'royal-kingdom-69'):
            for number in range(20):
                evidence = self.evidence(detect, fresh_env(level, f'probe-{number}'))
                for index, row in enumerate(evidence['rows']):
                    if row['detectors']['probe'].get('opportunities'):
                        return evidence, index
        return self.fail('no sampled board offers a play-time context')

    def test_every_approved_detector_reaches_the_model_within_bounds(self):
        long = {'type': 'rocket-h', 'position': [0, 0], 'obstacleReach': 1, 'cells': [[r, c] for r in range(9)
                                                                                      for c in range(40)]}
        evidence, index = self.fired(lambda context: [dict(long) for _ in range(9)])
        self.assertIn('probe', tools.all_actions_view(evidence)[index]['detectorFindings'])
        self.assertIn('probe', tools.detector_glossary(evidence)['DETECTORS'])
        [view] = tools.action_detail(evidence, index)['approvedDetectors']
        self.assertEqual(view['id'], 'probe')
        self.assertLessEqual(len(view['opportunities']), tools.MAX_DETECTOR_OPPORTUNITIES)
        for item in view['opportunities']:
            self.assertLessEqual(len(json.dumps(item)), tools.MAX_OPPORTUNITY_CHARS)
            self.assertTrue(item['truncated'])
            self.assertEqual(item['position'], [0, 0])

    def test_silent_detector_adds_nothing(self):
        evidence = self.evidence(lambda context: [])
        self.assertEqual(tools.detector_glossary(evidence), {})
        self.assertFalse(any('detectorFindings' in item for item in tools.all_actions_view(evidence)))
        self.assertNotIn('approvedDetectors', tools.action_detail(evidence, 0))

    def test_shipped_detectors_leave_the_prompt_format_unchanged(self):
        payload = prompt_module.read_payload(policy.build_prompt(fresh_env())['prompt'])
        generic = {d.id for d in detectors.DETECTORS} - detectors.FROZEN_IDS - set(tools.DEDICATED_DETECTORS)
        if not generic:
            self.assertNotIn('DETECTORS', payload)


class PlayEquivalentValidation(unittest.TestCase):
    def test_runtime_samples_are_the_contexts_of_play(self):
        received = []

        def detect(context):
            received.append(context)
            return []
        probe = Detector('probe', _plugin_detect(detect), _value_plugin, 'fall_rocket')
        count = 0
        for level in ('pilot', 'royal-kingdom-69'):  # the first boards that validation samples
            for seed in range(3):
                env = fresh_env(level, f'training-sample:{level}:{seed}')
                tools.collect(env, policy.load_parameters(), detector_set=detectors.DETECTORS + (probe,))
                count += len(env.legal_actions())
        sampled = [played for _, _, played in training._sample_contexts(count) if played['supported']]
        self.assertEqual(received, sampled)

    def test_validation_records_play_time_activity(self):
        record = training.validate('fall_enabled_rocket', sample_limit=60, write=False)
        runtime = record['runtimeSamples']
        self.assertEqual(runtime['contexts'], record['samples']['contexts'])
        self.assertEqual(runtime['toolsVersion'], tools.TOOLS_VERSION)

    def test_promotion_refuses_inactive_and_old_records(self):
        _, source = training.gated_proposal('fall_enabled_rocket')
        record = {'passed': True, 'sourceFingerprint': plugins.source_fingerprint(source)}
        before = plugins.MANIFEST_PATH.read_bytes()
        args = argparse.Namespace(yes=True, weight_key='fall_rocket', reviewer='test', allow_inactive=False)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'record.json'
            with patch.object(training, '_validation_path', return_value=path):
                path.write_text(json.dumps(record))
                with self.assertRaisesRegex(SystemExit, 'older format'):
                    training.promote('fall_enabled_rocket', args)
                path.write_text(json.dumps({**record, 'runtimeSamples': {'supported': 5, 'opportunities': 0}}))
                with self.assertRaisesRegex(SystemExit, 'never fired'):
                    training.promote('fall_enabled_rocket', args)
        self.assertEqual(plugins.MANIFEST_PATH.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
