"""Offline tests for the human-reason discovery experiment (scripts/llm_v2_discover.py).

No CLI model is called. A real schema-v2 episode is recorded into a temporary
directory and restored through the verified episode restoration. Covered:
reproducible diverse selection, blinding of both arms (no human action marker,
reason, outcome or episode id), the shared neutral prompt and hint-free views,
memory isolation (same-decision/episode cases and linked strategies excluded,
no other-arm output), persistence of both answers before the synthesis reveal,
leak/failure/budget behaviour, resume without repeating finished calls, and that
nothing is adopted or staged.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3, canonical_action
from recording import compact_observation
from agents.match3.llm_v2 import policy, tools
from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_v2.cases import CaseStore
from agents.match3.llm_v2.strategies import StrategyStore
from agents.match3.llm_common.model import ModelError
import llm_v2_discover as discover
import llm_v2_learn as learn
import llm_v2_states as states

EPISODE = 'd' * 32
LEVEL, SEED = 'royal-kingdom-48', 'discovery-test-001'
REASON_0 = 'Make a rocket beside the lantern column so it fires down the whole lane.'
REASON_1 = 'Set up a combo of two specials for next turn instead of a small clear.'
REJECT_NOTE = 'The other swap only clears three plain tiles.'
SELECTED = 'Keeps the board open for later.'
BASELINE_FILES = [ROOT / 'backend/agents/match3/llm_v2/strategies.json',
                  ROOT / 'backend/agents/match3/llm_v2/cases.json']
PROPOSALS = ROOT / 'backend/agents/match3/llm_v2/proposals'


def _hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in BASELINE_FILES}


def _proposal_files():
    return sorted(p.name for p in PROPOSALS.iterdir() if p.name != '__pycache__')


def record_episode(directory):
    """A real schema-v2 episode: 2 reasoned human moves, an agent move and a quick move."""
    env = Match3(LEVEL)
    env.reset(SEED)
    metadata = deepcopy(env.metadata)
    saved_states = [{'id': 's0', 'observation': compact_observation(env.observe())}]
    decisions = []
    specs = [{'rationale': REASON_0, 'rejected': True},
             {'rationale': SELECTED + '\n' + REASON_1, 'selected': True},
             {'actor': 'agent'}, {'actor': 'human-quick'}]
    for index, spec in enumerate(specs):
        legal = env.legal_actions()
        action = legal[index % len(legal)]
        decision = {'beforeStateId': f's{index}', 'afterStateId': f's{index + 1}', 'action': action,
                    'actor': spec.get('actor', 'human')}
        if spec.get('rationale'):
            decision['rationale'] = spec['rationale']
            decision['rationaleInput'] = {
                'selectedReasons': [{'id': 'x', 'text': SELECTED, 'source': 'custom'}] if spec.get('selected') else [],
                'freeText': spec['rationale'].split('\n')[-1], 'mode': 'mixed' if spec.get('selected') else 'free-text'}
            decision['rejectedAlternatives'] = ([{'action': legal[(index + 1) % len(legal)],
                                                  'reasons': [], 'note': REJECT_NOTE}] if spec.get('rejected') else [])
        assert env.step(action)['ok']
        saved_states.append({'id': f's{index + 1}', 'observation': compact_observation(env.observe())})
        decisions.append(decision)
    episode = {'schemaVersion': 2, 'episodeId': EPISODE, 'environment': metadata, 'seed': SEED,
               'initialStateId': 's0', 'states': saved_states, 'decisions': decisions}
    (Path(directory) / f'{EPISODE}.json').write_text(json.dumps(episode))
    return episode


class ArmModel:
    """Scripted decision model: picks the first action; every call gets a unique rationale token."""

    def __init__(self, fail_on=()):
        self.prompts = []
        self.fail_on = set(fail_on)

    def config(self):
        return {'adapter': 'fake', 'model': 'fake-haiku', 'timeoutSeconds': 1, 'effort': 'low'}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        if len(self.prompts) in self.fail_on:
            raise ModelError('offline transport failure')
        payload = prompt_module.read_payload(prompt_text)
        memory = payload.get('STRATEGY_MEMORY') or []
        text = json.dumps({'actionId': payload['ACTIONS'][0]['actionId'],
                           'strategies': [s['id'] for s in memory][:1],
                           'rationale': f'ARMTOKEN{len(self.prompts)} lane at [0,0].',
                           'expectation': {'observable': 'contacts', 'conditions': 'none'}})
        return {'text': text, 'model': 'fake-haiku', 'durationMs': 1, 'cliDurationMs': None, 'costUsd': None,
                'raw': {}}


class SynthesisModel(discover.FakeDiscoveryModel):
    """Fake synthesis that asserts both arm answers are on disk before the reveal."""

    def __init__(self, runs_root, reply=None):
        super().__init__('fake-opus')
        self.runs_root = Path(runs_root)
        self.reply = reply
        self.seen_on_disk = []

    def decide(self, prompt_text):
        payload = prompt_module.read_payload(prompt_text)['SYNTHESIS']
        case = payload['CASE']['id']
        files = {p.name: json.loads(p.read_text())['status']
                 for p in self.runs_root.glob(f'*/cases/{case}/arm-*.json')}
        self.seen_on_disk.append(files)
        if self.reply is not None:
            self.prompts.append(prompt_text)
            return self._reply(self.reply)
        return super().decide(prompt_text)


class DiscoveryBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = TemporaryDirectory()
        cls.episode = record_episode(cls.data.name)
        target = states.from_episode(EPISODE, 0, root=cls.data.name)
        cls.board0 = policy.board_fingerprint(target.env)

    @classmethod
    def tearDownClass(cls):
        cls.data.cleanup()

    def setUp(self):
        self.runs = TemporaryDirectory()
        patcher = patch.object(discover, 'DISCOVERY_ROOT', Path(self.runs.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runs.cleanup)
        self.baseline = _hashes()
        self.proposals_before = _proposal_files()

    def tearDown(self):
        self.assertEqual(_hashes(), self.baseline, 'shipped memory must never change')
        self.assertEqual(_proposal_files(), self.proposals_before, 'nothing may be staged as a detector')

    def argv(self, *extra):
        return ['--episodes-dir', self.data.name, '--seed', 's1', *extra]

    def run_dir(self):
        return next(p for p in Path(self.runs.name).iterdir() if (p / 'run.json').is_file())

    def read(self, *parts):
        return json.loads(self.run_dir().joinpath(*parts).read_text())

    def human_texts(self):
        return [REASON_0, REASON_1, REJECT_NOTE, SELECTED, EPISODE]


class SelectionTests(DiscoveryBase):
    def test_pool_reason_types_and_reproducible_diverse_order(self):
        pool = discover.scan_pool(self.data.name)
        self.assertEqual([(e['episode'], e['step']) for e in pool], [(EPISODE, 0), (EPISODE, 1)],
                         'agent and quick moves without a reason are not human-reason cases')
        self.assertEqual(pool[0]['reasonType'], 'special-creation')
        self.assertEqual(pool[1]['reasonType'], 'combination')
        self.assertNotIn(REASON_0, json.dumps(pool), 'the pool stores only a hash of the reason')
        first = discover.diverse_order(pool, 'seed-a')
        self.assertEqual(first, discover.diverse_order(pool, 'seed-a'))
        self.assertEqual({e['reasonType'] for e in first[:2]}, {'special-creation', 'combination'})

    def test_explicit_case_must_be_a_reasoned_human_decision(self):
        with self.assertRaises(learn.RunError):
            discover.main(self.argv('--case', f'{EPISODE}:2'),
                          models={'decision': ArmModel(), 'synthesis': SynthesisModel(self.runs.name)})

    def test_bad_case_spec_is_a_usage_error(self):
        with self.assertRaises(SystemExit):
            discover.main(self.argv('--case', 'nope'), models={})


class NeutralViews(unittest.TestCase):
    def test_hint_keys_are_removed_from_every_view(self):
        env = Match3(LEVEL)
        env.reset(SEED)
        evidence = tools.collect(env, policy.load_parameters())
        details, _ = discover.neutral_details(evidence, list(range(len(evidence['rows']))), limit=99)
        text = json.dumps([details, discover.factual_actions(evidence)])
        for key in discover.HINT_KEYS:
            self.assertNotIn(f'"{key}"', text)
        self.assertEqual(len(discover.factual_actions(evidence)), len(env.legal_actions()))
        self.assertNotIn('Prefer creating now', discover.NEUTRAL_TASK)
        self.assertEqual(len(discover.board_grid(env.observe())), env.observe()['height'])


class EndToEnd(DiscoveryBase):
    def test_two_blind_arms_persisted_before_synthesis(self):
        arm, synth = ArmModel(), SynthesisModel(self.runs.name)
        run = discover.main(self.argv('--max-cases', '2'), models={'decision': arm, 'synthesis': synth})
        self.assertEqual(run.data['status'], 'done')
        self.assertEqual(len(arm.prompts), 4, 'two fresh calls per case')
        self.assertEqual(len(synth.prompts), 2, 'one synthesis per case')
        for files in synth.seen_on_disk:
            self.assertEqual(files, {'arm-no-memory.json': 'answered', 'arm-memory.json': 'answered'})
        selection = self.read('selection.json')
        self.assertEqual(sorted(selection['reasonTypesCovered']), ['combination', 'special-creation'])
        for entry in selection['cases']:
            arms = {a: self.read('cases', entry['id'], f'arm-{a}.json') for a in discover.ARMS}
            self.assertEqual(arms['no-memory']['modelConfig'], arms['memory']['modelConfig'], 'same model')
            payloads = {}
            for name, record in arms.items():
                prompt = record['initialPrompt']
                self.assertTrue(prompt.startswith(discover.NEUTRAL_TASK), 'shared neutral task text')
                for text in self.human_texts():
                    self.assertNotIn(text, prompt, f'{name} arm saw human text')
                for marker in ('human', 'recorded', 'shortlisted', 'considerFinishNow', 'prepareVsImmediate'):
                    self.assertNotIn(marker, prompt.lower() if marker == 'human' else prompt)
                payloads[name] = prompt_module.read_payload(prompt)
            self.assertEqual(payloads['no-memory'].pop('STRATEGY_MEMORY'), [])
            payloads['memory'].pop('STRATEGY_MEMORY')
            self.assertEqual(payloads['no-memory'], payloads['memory'], 'arms differ only in STRATEGY_MEMORY')
            synthesis = self.read('cases', entry['id'], 'synthesis.json')
            self.assertEqual(synthesis['status'], 'synthesized')
            self.assertEqual(synthesis['armRecordSha256']['no-memory'], learn._sha(
                self.run_dir() / 'cases' / entry['id'] / 'arm-no-memory.json'), 'arm answers are not rewritten')
            self.assertIn(arms['memory']['choice']['rationale'], synthesis['prompt'])
        joined = '\n'.join(synth.prompts)
        self.assertIn(REASON_0, joined, 'the synthesis reveals the original reason')
        self.assertIn(REJECT_NOTE, joined)
        report = (self.run_dir() / 'report.md').read_text()
        self.assertIn('| matches human |', report)
        self.assertIn('Boundary (near-negative)', report)
        candidates = self.read('candidates.json')['candidates']
        self.assertTrue(candidates and all(c['adopted'] is False for c in candidates))
        summary = self.read('comparison.json')['summary']
        self.assertTrue(summary['memoryUnchanged'])
        self.assertEqual(summary['adopted'], 0)

    def test_resume_after_failure_does_not_repeat_finished_calls(self):
        failing = ArmModel(fail_on={2})
        synth = SynthesisModel(self.runs.name)
        with self.assertRaises(learn.RunError):
            discover.main(self.argv('--case', f'{EPISODE}:0'), models={'decision': failing, 'synthesis': synth})
        self.assertEqual(self.read('cases', 'h01', 'arm-memory.json')['status'], 'model-error')
        self.assertEqual(synth.prompts, [], 'no reveal before both answers exist')
        self.assertTrue((self.run_dir() / 'report.md').exists(), 'partial results stay reviewable')
        answered = learn._sha(self.run_dir() / 'cases' / 'h01' / 'arm-no-memory.json')
        arm = ArmModel()
        discover.main(['--resume', str(self.run_dir())], models={'decision': arm, 'synthesis': synth})
        self.assertEqual(len(arm.prompts), 1, 'only the failed arm is called again')
        self.assertEqual(len(synth.prompts), 1)
        self.assertEqual(learn._sha(self.run_dir() / 'cases' / 'h01' / 'arm-no-memory.json'), answered)
        again = ArmModel()
        discover.main(['--resume', str(self.run_dir())], models={'decision': again, 'synthesis': synth})
        self.assertEqual((len(again.prompts), len(synth.prompts)), (0, 1), 'a finished run makes no call')

    def test_budget_exhaustion_skips_without_calling(self):
        arm, synth = ArmModel(), SynthesisModel(self.runs.name)
        with self.assertRaises(learn.RunError):
            discover.main(self.argv('--case', f'{EPISODE}:0', '--max-decision-calls', '2'),
                          models={'decision': arm, 'synthesis': synth})
        self.assertEqual(len(arm.prompts), 1)
        self.assertEqual(self.read('cases', 'h01', 'arm-memory.json')['status'], 'skipped-budget')
        self.assertEqual(synth.prompts, [])
        discover.main(['--resume', str(self.run_dir()), '--max-decision-calls', '4'],
                      models={'decision': arm, 'synthesis': synth})
        self.assertEqual((len(arm.prompts), len(synth.prompts)), (2, 1))

    def test_invalid_synthesis_is_kept_and_only_retried_on_request(self):
        arm = ArmModel()
        bad = SynthesisModel(self.runs.name, reply={'arms': {}, 'recommendation': 'propose-rule'})
        discover.main(self.argv('--case', f'{EPISODE}:0'), models={'decision': arm, 'synthesis': bad})
        record = self.read('cases', 'h01', 'synthesis.json')
        self.assertEqual(record['status'], 'invalid-output')
        self.assertTrue(record['rawText'])
        self.assertEqual(self.read('candidates.json')['candidates'], [])
        discover.main(['--resume', str(self.run_dir())], models={'decision': arm, 'synthesis': bad})
        self.assertEqual(len(bad.prompts), 1, 'a completed (invalid) call is not repeated by default')
        good = SynthesisModel(self.runs.name)
        discover.main(['--resume', str(self.run_dir()), '--retry-invalid', '--max-synthesis-calls', '2'],
                      models={'decision': arm, 'synthesis': good})
        self.assertEqual(len(good.prompts), 1)
        self.assertEqual(len(arm.prompts), 2, 'arms are reused on retry')
        self.assertEqual(self.read('cases', 'h01', 'synthesis.json')['status'], 'synthesized')


def _strategy(identity, summary, refs=()):
    return {'id': identity, 'version': 1, 'name': identity, 'summary': summary, 'applicability': {},
            'expectedBenefit': 'test', 'caseRefs': [{'id': r, 'tag': 'supporting'} for r in refs],
            'changeLog': [{'version': 1, 'date': '2026-12-11', 'rationale': 'test'}]}


def _case(identity, *, episode, step, board, original):
    return {'id': identity, 'label': 'hypothesis',
            'provenance': {'source': 'human-episode', 'episode': episode, 'step': step, 'stateFingerprint': board},
            'state': {'summary': f'test state {identity}'}, 'action': {'type': 'swap', 'from': [0, 0], 'to': [0, 1]},
            'rationale': {'original': original}}


class MemoryIsolation(DiscoveryBase):
    def memory_dir(self, *, leak=False):
        root = Path(self.runs.name) / 'memory-under-test'
        root.mkdir()
        strategies, cases = StrategyStore.load(), CaseStore.load()
        cases.append(_case('case-this-decision', episode=EPISODE, step=0, board=self.board0, original=REASON_0))
        cases.append(_case('case-same-episode', episode=EPISODE, step=1, board=None, original='later board'))
        cases.append(_case('case-other', episode='e' * 32, step=3, board=None, original='OTHERCASE lesson'))
        strategies.append(_strategy('linked_lesson', 'Lesson learned from this very decision.',
                                    ['case-this-decision']))
        strategies.append(_strategy('universal_lesson', ('Keep lanes open. ' + REASON_0) if leak else
                                    'Keep lanes open near obstacles.', ['case-same-episode', 'case-other']))
        strategies.save(root / 'strategies.json')
        cases.save(root / 'cases.json')
        return root

    def test_memory_arm_excludes_this_decision_and_sees_no_other_arm_output(self):
        memory = self.memory_dir()
        arm, synth = ArmModel(), SynthesisModel(self.runs.name)
        discover.main(self.argv('--case', f'{EPISODE}:0', '--memory', str(memory)),
                      models={'decision': arm, 'synthesis': synth})
        no_memory = self.read('cases', 'h01', 'arm-no-memory.json')
        with_memory = self.read('cases', 'h01', 'arm-memory.json')
        self.assertEqual(no_memory['strategiesOffered'], [])
        for name in ('universal_lesson', 'linked_lesson', 'case-other', 'Keep lanes open'):
            self.assertNotIn(name, arm.prompts[0], 'no-memory arm sees no memory')
        self.assertIn('universal_lesson@v1', with_memory['strategiesOffered'])
        self.assertNotIn('linked_lesson', arm.prompts[1])
        self.assertEqual(with_memory['isolation']['excludedStrategies'], ['linked_lesson'])
        self.assertEqual(with_memory['isolation']['excludedCaseIds'], ['case-same-episode', 'case-this-decision'])
        self.assertNotIn('case-same-episode', arm.prompts[1])
        self.assertIn('case-other', with_memory['caseRefsOffered'])
        self.assertIn('ARMTOKEN1', no_memory['choice']['rationale'])
        self.assertNotIn('ARMTOKEN1', arm.prompts[1], 'the memory arm never sees the other arm')
        self.assertNotIn(REASON_0, arm.prompts[1])
        self.assertEqual(self.read('cases', 'h01', 'synthesis.json')['status'], 'synthesized')

    def test_human_text_in_memory_blocks_the_arm_before_any_call(self):
        memory = self.memory_dir(leak=True)
        arm, synth = ArmModel(), SynthesisModel(self.runs.name)
        run = discover.main(self.argv('--case', f'{EPISODE}:0', '--memory', str(memory)),
                            models={'decision': arm, 'synthesis': synth})
        record = self.read('cases', 'h01', 'arm-memory.json')
        self.assertEqual(record['status'], 'blinding-failed')
        self.assertIn('rationale text appears in the prompt', record['blindingProblems'])
        self.assertEqual(len(arm.prompts), 1, 'only the clean no-memory arm was called')
        self.assertEqual(synth.prompts, [], 'no synthesis without two blind answers')
        self.assertEqual(run.data['status'], 'done')
        self.assertIn('blinding', (self.run_dir() / 'report.md').read_text())


class SynthesisValidation(unittest.TestCase):
    def valid(self):
        return {'arms': {'no-memory': {'captured': 'no', 'explanation': 'Picked a clear.'},
                         'memory': {'captured': 'partial', 'explanation': 'Cited the lane rule.',
                                    'memoryEffect': 'helped'}},
                'humanReasonAdds': 'The lane geometry at column 4.',
                'observedFacts': [{'fact': 'rocketNow 3', 'source': 'ACTIONS[2]', 'coordinates': [[1, 4]]}],
                'inferences': [{'claim': 'The human values lanes.', 'basis': 'reason text'}],
                'recommendation': 'propose-rule',
                'rule': {'when': 'a lane of obstacles', 'prefer': 'vertical rocket', 'coordinates': [[1, 4]],
                         'alternative': {'actionId': 1, 'whyNot': 'clears tiles only'},
                         'boundary': 'lane already cleared'},
                'verdict': 'recorded-better', 'applicability': 'Lanes.', 'decisionImpact': 'Changes the pick.',
                'exceptions': ['refill'],
                'proposal': {'kind': 'propose-strategy', 'strategy': 'lane_rocket', 'tag': 'supporting',
                             'summary': 'Prefer lane rockets.', 'revisedSummary': 'Prefer lane rockets.'}}

    def check(self, choice):
        return discover.validate_synthesis(choice, height=9, width=9, legal_ids={0, 1, 2}, human_id=2,
                                           strategy_ids={'prepare_rocket_vs_immediate'})

    def test_valid_and_invalid_answers(self):
        self.assertEqual(self.check(self.valid())['recommendation'], 'propose-rule')
        broken = []
        mismatch = self.valid()
        mismatch['recommendation'] = 'request-tool'
        broken.append(mismatch)
        same = self.valid()
        same['rule']['alternative']['actionId'] = 2
        broken.append(same)
        outside = self.valid()
        outside['rule']['coordinates'] = [[9, 0]]
        broken.append(outside)
        no_boundary = self.valid()
        no_boundary['rule']['boundary'] = ''
        broken.append(no_boundary)
        no_facts = self.valid()
        no_facts['observedFacts'] = []
        broken.append(no_facts)
        tool = self.valid()
        tool['recommendation'] = 'request-tool'
        tool['proposal'] = {'kind': 'propose-detector', 'name': 'lane_tool', 'summary': 'x'}
        broken.append(tool)
        for choice in broken:
            with self.assertRaises(ValueError):
                self.check(choice)


if __name__ == '__main__':
    unittest.main()
