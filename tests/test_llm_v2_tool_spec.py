"""toolSpec input forms and missing-sensor records (offline; no model call)."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

import llm_v2_discover as discover
import llm_v2_paired as paired
import llm_v2_tool_author as tool_author
import llm_v2_tool_spec as tool_spec
import llm_v2_training as training

# The input lists the live discovery run rejected (cases h01 and h06).
H01 = ['knownBoard', 'removedCells', 'tileMovements', 'knownCascadeWaves', 'specials']
H06 = ['knownBoard', 'knownCascadeWaves', 'removedCells', 'tileMovements', 'specials', 'opportunities']


def spec(inputs):
    return {'inputs': inputs, 'output': 'One opportunity per special formed by falling tiles.',
            'whyToolsLack': 'Detectors report swaps only, not matches formed by gravity.'}


def review(inputs):
    return {'verdict': 'recorded-better', 'applicability': 'Falling lines.', 'decisionImpact': 'Changes the pick.',
            'exceptions': ['refill'],
            'proposal': {'kind': 'propose-detector', 'name': 'fall_formed_special_line', 'strategy': 'fall_line',
                         'summary': 'Flag specials formed by falling tiles.', 'toolSpec': spec(inputs)}}


class InputForms(unittest.TestCase):
    def test_list_and_text_agree_and_keep_the_schema(self):
        for names in (H01, H06):
            listed = training._validate_review(review(names), set())['proposal']['toolSpec']
            text = training._validate_review(review(', '.join(names)), set())['proposal']['toolSpec']
            self.assertEqual(listed['inputFields'], names)
            self.assertEqual(listed['inputs'], text['inputs'])
            self.assertEqual(tool_spec.normalize_tool_spec(listed), listed, 'idempotent')
            self.assertEqual(tool_spec.spec_problems(listed), [])
            for form in (listed, text):
                self.assertEqual(tool_spec.map_inputs(tool_spec.spec_inputs(form)), (sorted(names), []))
            self.assertEqual(tool_spec.spec_fingerprint('x', listed), tool_spec.spec_fingerprint('x', text))

    def test_malformed_lists_stay_invalid(self):
        for bad in ([], [1, 2], ['knownBoard', ''], ['knownBoard', None], {'a': 'b'}, ['knownBoard'] * 17):
            kept = training._validate_review(review(bad), set())['proposal']['toolSpec']
            self.assertEqual(kept['inputs'], [])
            self.assertTrue(kept['inputsProblem'])
            self.assertEqual(tool_spec.spec_problems(kept), ['inputs'])
            self.assertEqual(tool_spec.normalize_tool_spec(kept), kept)
        claimed = tool_spec.normalize_tool_spec({**spec('knownBoard colours'), 'inputFields': ['removedCells']})
        self.assertNotIn('inputFields', claimed, 'a field list that does not match the text is dropped')

    def test_fabricated_names_are_missing_in_both_forms(self):
        for inputs in (['knownBoard', 'comboPotential'], 'knownBoard and comboPotential'):
            supported, missing = tool_spec.map_inputs(inputs)
            self.assertEqual(supported, ['knownBoard'])
            self.assertEqual([(m['input'], m['matched']) for m in missing], [('unknown-input', 'comboPotential')])
        for inputs in (['refillColours'], 'refillColours', ['refill-colours']):
            supported, missing = tool_spec.map_inputs(inputs)
            self.assertEqual((supported, [m['input'] for m in missing]), ([], ['refill-colours']))
        self.assertEqual(tool_spec.map_inputs(['board'])[1][0]['input'], 'unknown-input', 'names must be exact')
        self.assertEqual(tool_spec.map_inputs(['goalReach']), (['opportunities'], []))

    def test_author_eligibility_uses_the_same_rules(self):
        candidate = {'id': 'c01', 'step': 1, 'detector': 'fall_formed_special_line', 'status': 'retained-for-review',
                     'reviewSource': 'model-second-stage',
                     'novelty': {'decision': 'new-tool', 'reviewerDecision': 'new-tool', 'newClaim': 'Fall lines.'}}
        good = tool_author.eligibility(candidate, review(H01)['proposal'])
        self.assertTrue(good['eligible'], good['reason'])
        self.assertEqual(good['supportedInputs'], sorted(H01))
        invented = tool_author.eligibility(candidate, review(H01 + ['comboPotential'])['proposal'])
        self.assertEqual(invented['outcome'], 'skipped-unsupported-input')
        self.assertEqual(invented['missingInputs'][0]['matched'], 'comboPotential')

    def test_discovery_accepts_the_live_answers(self):
        base = {'arms': {'no-memory': {'captured': 'no', 'explanation': 'x'},
                         'memory': {'captured': 'no', 'explanation': 'x', 'memoryEffect': 'none'}},
                'humanReasonAdds': 'Falling tiles form a line.',
                'observedFacts': [{'fact': 'f', 'source': 'ACTIONS', 'coordinates': [[0, 0]]}], 'inferences': [],
                'recommendation': 'request-tool',
                'rule': {'when': 'w', 'prefer': 'p', 'coordinates': [[0, 0]], 'boundary': 'b',
                         'alternative': {'actionId': 1, 'whyNot': 'n'}}}

        def check(inputs):
            return discover.validate_synthesis({**base, **review(inputs)}, height=11, width=9, legal_ids={0, 1},
                                               human_id=0, strategy_ids=set())
        for names in (H01, H06):
            self.assertEqual(check(names)['proposal']['toolSpec']['inputFields'], names)
        with self.assertRaisesRegex(ValueError, 'at most 16'):
            check(['knownBoard'] * 17)

    def test_prompts_state_the_list_form(self):
        for prompt in (training.REVIEW_GROUNDING, discover.SYNTHESIS_TASK):
            self.assertIn(tool_spec.TOOL_SPEC_FORMAT, prompt)
        self.assertNotIn('toolSpec', paired.NEUTRAL_TASK)

    def test_episode_author_inputs_stay_strict(self):
        steps = [{'step': 1, 'ref': 'aaa-s1', 'episode': 'a'}, {'step': 1, 'ref': 'bbb-s1', 'episode': 'b'}]
        contexts = [{'id': f'{s["ref"]}-logged', 'ref': s['ref'], 'step': 1, 'context': {'supported': True}}
                    for s in steps]

        def reply(**changes):
            return json.dumps({
                'decision': 'tool', 'name': 'fall_probe', 'description': 'd', 'applicability': 'a',
                'missingMeasurement': 'Lines formed by falling tiles.', 'inputs': ['knownBoard'],
                'evidenceRefs': [{'step': 1, 'ref': 'bbb-s1', 'contextRef': 'bbb-s1-logged', 'why': 'w'}],
                'source': 'def detect(context):\n    return []\n',
                'fixtures': [{'name': 'p', 'role': 'positive', 'contextRef': 'bbb-s1-logged', 'expectCount': 1},
                             {'name': 'n', 'role': 'near-negative', 'context': {'supported': False},
                              'expectCount': 0}], **changes})
        parsed = tool_author.parse_episode_response(reply(inputs='removedCells, knownBoard'), steps, contexts)
        self.assertEqual(parsed['inputs'], ['knownBoard', 'removedCells'])
        self.assertEqual(parsed['evidenceRefs'][0]['episode'], 'b')
        for bad in ({'inputs': 'the board'}, {'inputs': ['comboPotential']},
                    {'evidenceRefs': [{'step': 1, 'why': 'ambiguous across episodes'}]},
                    {'evidenceRefs': [{'step': 1, 'ref': 'aaa-s1', 'contextRef': 'bbb-s1-logged'}]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tool_author.parse_episode_response(reply(**bad), steps, contexts)


class MissingSensors(unittest.TestCase):
    def test_author_decline_and_contexts_become_actionable_records(self):
        with TemporaryDirectory() as root:
            directory = Path(root) / 'tool-authoring' / 'episode-abc'
            refs = [{'step': 1, 'ref': 'aaa-s1', 'contextRef': 'aaa-s1-logged', 'why': 'w'}]
            paired.write_json(directory / 'record.json', {
                'kind': 'episode', 'name': 'episode', 'outcome': 'declined-unsupported',
                'answer': {'evidenceRefs': refs},
                'missingInputs': [{'input': i, 'matched': '', 'why': ''} for i in (
                    'turtle-and-grouped-column gravity projection (knownBoard, tileMovements)',
                    'engine-chain-activation-trace', 'combo potential score')]})
            paired.write_json(directory / 'contexts.json', [
                {'id': 'aaa-s1-logged', 'ref': 'aaa-s1', 'step': 1,
                 'context': {'supported': False, 'missingInput': 'propeller-random-target', 'reason': 'x'}},
                {'id': 'aaa-s1-alt1', 'ref': 'aaa-s1', 'step': 1, 'context': {'supported': True}}])
            sensors = tool_spec.write_missing_sensors(root, extra=[
                {'input': 'unknown-input', 'matched': 'comboPotential', 'requestedBy': 'synthesis-tool-request'}])
            by_id = {s['sensor']: s for s in sensors}
            self.assertEqual(set(by_id), {'engine-chain-activation-trace', 'propeller-random-target',
                                          'turtle-grouped-column-projection', 'unknown:combo-potential-score',
                                          'unknown:combopotential'})
            self.assertEqual(by_id['turtle-grouped-column-projection']['status'], 'available-offline')
            self.assertEqual(by_id['engine-chain-activation-trace']['requestedBy'][0]['evidenceRefs'], refs)
            self.assertEqual(by_id['propeller-random-target']['requestedBy'][0]['source'], 'unsupported-context')
            self.assertTrue(all(s['why'] and s['nextStep'] for s in sensors))
            saved = json.loads((Path(root) / tool_spec.MISSING_SENSORS_FILE).read_text())
            self.assertEqual(saved['sensors'], sensors)


if __name__ == '__main__':
    unittest.main()
