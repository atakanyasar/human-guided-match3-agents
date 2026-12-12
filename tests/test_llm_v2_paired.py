"""Offline tests for paired blind review as the normal V2 learning/training workflow.

No CLI model is called. Scripted arm models answer the shared neutral prompt and
scripted reviewers stand in for Opus. Covered: a plain self-play learning run (no
human notes) runs two fresh blind arms per training case, persists both before
the single synthesis call and records both choices/reasons for Learning History;
the arms differ only in STRATEGY_MEMORY and never see the logged move's
rationale, expectation or outcome, nor each other; the memory arm excludes cases
of this decision and of this game log and strategies linked to this decision;
incomplete arms never reach synthesis or adoption; an arm transport error is
resumed without repeating the answered arm; ``llm_v2_training.py --review``
follows the same paired flow; runs created before paired review stay readable
and keep their logged-decision review.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import canonical_action
from agents.match3.llm_v2 import policy
from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_v2.cases import CaseStore
from agents.match3.llm_v2.strategies import StrategyStore
from agents.match3.llm_common.model import ModelError
import learning_history
import llm_v2_learn as learn
import llm_v2_paired as paired
import llm_v2_states as states
import llm_v2_training as training
from test_llm_v2_learning import LINK, LearningRunBase, ScriptedReviewer


class ArmModel:
    """Scripted blind-arm model: a unique rationale token per call; the memory arm picks the last action."""

    def __init__(self, fail_on=(), invalid=False):
        self.prompts = []
        self.fail_on = set(fail_on)
        self.invalid = invalid

    def config(self):
        return {'adapter': 'fake', 'model': 'fake-haiku', 'timeoutSeconds': 1, 'effort': 'low'}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        number = len(self.prompts)
        if number in self.fail_on:
            raise ModelError('offline transport failure')
        if self.invalid:
            text = 'no decision here'
        else:
            payload = prompt_module.read_payload(prompt_text)
            memory = payload.get('STRATEGY_MEMORY') or []
            actions = payload['ACTIONS']
            text = json.dumps({'actionId': (actions[-1] if memory else actions[0])['actionId'],
                               'strategies': [s['id'] for s in memory][:1],
                               'rationale': f'ARMTOKEN{number} chose by measured contacts at [0,0].',
                               'expectation': {'observable': 'contacts', 'conditions': 'none'}})
        return {'text': text, 'model': 'fake-haiku', 'durationMs': 1, 'cliDurationMs': None, 'costUsd': None,
                'raw': {}}


class OrderedReviewer(ScriptedReviewer):
    """Scripted Opus reviewer that checks both arm answers are already on disk when it is called."""

    def __init__(self, runs_root, *proposals):
        super().__init__(*proposals)
        self.runs_root = Path(runs_root)
        self.persisted_before = []

    def decide(self, prompt_text):
        packet = prompt_module.read_payload(prompt_text)['REVIEW']
        on_disk = {json.loads(p.read_text()).get('choice', {}).get('rationale')
                   for p in self.runs_root.glob('*/reviews/arms/step-*/arm-*.json')
                   if json.loads(p.read_text())['status'] == 'answered'}
        self.persisted_before.append(all(packet['paired']['arms'][a]['rationale'] in on_disk
                                         for a in paired.ARMS) if 'paired' in packet else None)
        return super().decide(prompt_text)


def models(arm_model, reviewer):
    return {'decision': training.FakeDecisionModel(model='fake-haiku'), 'arms': arm_model, 'review': reviewer,
            'validation': training.FakeDecisionModel(model='fake-haiku')}


def _strategy(identity, summary, refs=()):
    return {'id': identity, 'version': 1, 'name': identity, 'summary': summary, 'applicability': {},
            'expectedBenefit': 'test', 'caseRefs': [{'id': r, 'tag': 'supporting'} for r in refs],
            'changeLog': [{'version': 1, 'date': '2026-12-11', 'rationale': 'test'}]}


def _case(identity, provenance):
    return {'id': identity, 'label': 'hypothesis', 'provenance': provenance,
            'state': {'summary': f'test state {identity}'}, 'action': {'type': 'swap', 'from': [0, 0], 'to': [0, 1]},
            'rationale': {'original': f'lesson {identity}'}}


class PlainSelfPlayLearning(LearningRunBase):
    def plain_argv(self, *extra):
        return ['--game-log', str(self.log), '--fake', '--max-cases', '2', '--held-out', '1', '--rollouts', '1',
                '--alternatives', '0', '--no-behavioral-validation', *extra]

    def test_plain_self_play_runs_two_blind_arms_then_one_synthesis(self):
        arms_model, reviewer = ArmModel(), OrderedReviewer(self.runs.name, LINK)
        run = learn.main(self.plain_argv(), models=models(arms_model, reviewer))
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual(run.data['settings']['reviewMode'], 'paired')
        self.assertEqual(run.data['settings']['humanNotes'], {}, 'no human annotation is needed')
        training_steps = self.read(run, 'selection.json')['training']
        self.assertTrue(training_steps)
        self.assertEqual(len(arms_model.prompts), 2 * len(training_steps), 'two fresh calls per case')
        self.assertEqual(run.data['budgets']['arms']['used'], len(arms_model.prompts))
        self.assertEqual(len(reviewer.prompts), len(training_steps), 'one synthesis per case')
        self.assertEqual(reviewer.persisted_before, [True] * len(training_steps), 'arms persisted before review')
        self.assertEqual({c['role'] for c in run.data['calls'] if c['pool'] == 'arms'}, {'blind-arm'})

        for index, step in enumerate(training_steps):
            logged = json.loads((self.log / f'{step:03d}.json').read_text())
            arms = {a: json.loads(p.read_text()) for a, p in learn.arm_paths(run, step).items()}
            self.assertEqual({a: r['status'] for a, r in arms.items()}, {'no-memory': 'answered', 'memory': 'answered'})
            self.assertEqual(arms['no-memory']['modelConfig'], arms['memory']['modelConfig'], 'same model')
            payloads = {}
            for name, record in arms.items():
                prompt = record['initialPrompt']
                self.assertTrue(prompt.startswith(paired.NEUTRAL_TASK), 'shared neutral task text')
                self.assertNotIn('EXPLORATION', record['finalPrompt'], 'reviewer guidance is synthesis-only')
                for text in (logged['rationale'], logged['expectation']['observable'],
                             logged['expectation']['conditions']):
                    self.assertNotIn(text, record['finalPrompt'], f'{name} arm saw the logged move text')
                self.assertNotIn('observedResult', record['finalPrompt'])
                payloads[name] = prompt_module.read_payload(prompt)
            self.assertEqual(payloads['no-memory'].pop('STRATEGY_MEMORY'), [])
            payloads['memory'].pop('STRATEGY_MEMORY')
            self.assertEqual(payloads['no-memory'], payloads['memory'], 'arms differ only in STRATEGY_MEMORY')
            other = arms['no-memory']['choice']['rationale'].split()[0]
            self.assertNotIn(other, arms['memory']['finalPrompt'], 'the memory arm never sees the other arm')

            review = json.loads(learn.review_path(run, step).read_text())
            self.assertEqual((review['status'], review['reviewMode']), ('reviewed', 'paired'))
            self.assertIsNone(review['humanNote'])
            self.assertEqual(review['paired']['state'], 'complete')
            self.assertEqual(review['paired']['review']['arms']['memory']['memoryEffect'], 'helped')
            report = review['report']
            self.assertEqual(canonical_action(report['reveal']['recordedAction']), canonical_action(logged['action']))
            self.assertEqual(report['stage1Blind']['action'], arms['memory']['choice']['action'])
            self.assertEqual(report['stage1Blind']['pairedArm'], 'memory')
            packet = prompt_module.read_payload(reviewer.prompts[index])['REVIEW']
            self.assertEqual(packet['paired']['arms']['no-memory']['rationale'],
                             arms['no-memory']['choice']['rationale'])
            self.assertEqual(packet['observedEvidence']['observedResult'], logged['observedResult'])
            self.assertEqual(packet['revealed']['recordedRationale']['author'], 'agent-model')
            self.assertIn('PAIRED BLIND ARMS', reviewer.prompts[index])
            self.assertIn('NOVELTY', reviewer.prompts[index], 'learning novelty rules still apply')
            self.assertIn(paired.EXPLORATION_GUIDANCE, reviewer.prompts[index], 'synthesis gets the guidance')

        candidates = self.read(run, 'candidates.json')['candidates']
        self.assertTrue(all(c['reviewSource'] == 'model-second-stage' for c in candidates))
        detail = learning_history.read_run(run.root.name, root=Path(self.runs.name))
        shown = detail['reviews'][0]
        self.assertEqual(shown['reviewMode'], 'paired')
        for arm in paired.ARMS:
            self.assertTrue(shown['paired']['arms'][arm]['rationale'].startswith('ARMTOKEN'))
            self.assertIsNotNone(shown['paired']['arms'][arm]['action'])
        self.assertEqual(shown['paired']['review']['missedOpportunities'][0]['missedBy'], ['no-memory'])

    def test_budgets_count_the_arm_calls(self):
        rounds = int(policy.load_parameters()['thresholds']['retrieval_rounds'])
        settings = learn.settings_from_args(learn.build_parser().parse_args(['--play', '--max-cases', '3']))
        self.assertEqual(settings['budgets']['arms'], 2 * 3 * (1 + rounds))
        self.assertEqual(settings['budgets']['review'], 3)
        self.assertEqual(settings['models']['review'], {'model': 'claude-opus-5-5', 'effort': 'medium',
                                                        'timeoutSeconds': 300})
        self.assertEqual(settings['models']['arms'], settings['models']['decision'], 'arms use one decision model')
        path = learn.create_series(learn.build_parser().parse_args(['--play', '--rounds', '2', '--max-cases', '3']))
        series = json.loads(path.read_text())
        self.assertIn('arms', series['settings']['perRoundBudgets'])
        self.assertEqual(series['settings']['maxSeriesCalls'], 2 * sum(series['settings']['perRoundBudgets'].values()))

    def test_incomplete_arms_never_reach_synthesis_or_adoption(self):
        for argv, arm_model, status in ((self.plain_argv(), ArmModel(invalid=True), 'invalid-output'),
                                        (self.plain_argv('--max-arm-calls', '0'), ArmModel(), 'skipped-budget')):
            reviewer = ScriptedReviewer(LINK)
            run = learn.main(argv, models=models(arm_model, reviewer))
            self.assertEqual(run.data['status'], 'completed')
            self.assertEqual(reviewer.prompts, [], 'no synthesis without two persisted answers')
            for step in self.read(run, 'selection.json')['training']:
                review = json.loads(learn.review_path(run, step).read_text())
                self.assertEqual((review['status'], review['reviewSource']), ('unresolved', 'paired-incomplete'))
                self.assertNotIn('report', review)
                self.assertIn(status, review['paired']['problem'])
            candidates = self.read(run, 'candidates.json')['candidates']
            self.assertTrue(candidates and all(c['status'] == 'unresolved' for c in candidates))
            self.assertEqual(run.data['activation']['outcome'], 'no-change')
            self.assertEqual(run.data['activeMemory'], 'v000')
            detail = learning_history.read_run(run.root.name, root=Path(self.runs.name))
            self.assertEqual(detail['reviews'][0]['paired']['state'], 'incomplete')

    def test_arm_transport_error_resumes_without_repeating_the_answered_arm(self):
        failing, reviewer = ArmModel(fail_on={2}), ScriptedReviewer(LINK)
        with self.assertRaises(learn.RunError):
            learn.main(self.plain_argv('--max-cases', '1'), models=models(failing, reviewer))
        run_dir = next(Path(self.runs.name).iterdir())
        run = learn.Run(run_dir)
        [step] = self.read(run, 'selection.json')['training']
        paths = learn.arm_paths(run, step)
        self.assertEqual(json.loads(paths['no-memory'].read_text())['status'], 'answered')
        self.assertEqual(json.loads(paths['memory'].read_text())['status'], 'model-error')
        self.assertEqual(json.loads(learn.review_path(run, step).read_text())['status'], 'error')
        self.assertEqual(reviewer.prompts, [], 'no reveal before both answers exist')
        answered = learn._sha(paths['no-memory'])
        again = ArmModel()
        resumed = learn.main(['--resume', str(run_dir)], models=models(again, reviewer))
        self.assertEqual(resumed.data['status'], 'completed')
        self.assertEqual(len(again.prompts), 1, 'only the failed arm is called again')
        self.assertEqual(learn._sha(paths['no-memory']), answered)
        self.assertEqual(len(reviewer.prompts), 1)

    def test_runs_created_before_paired_review_keep_the_logged_blind_review(self):
        original = learn.settings_from_args

        def legacy(args):
            settings = original(args)
            settings.pop('reviewMode')
            settings['models'].pop('arms')
            settings['budgets'].pop('arms')
            return settings

        arms_model = ArmModel()
        with patch.object(learn, 'settings_from_args', side_effect=legacy):
            run = learn.main(self.plain_argv('--max-cases', '1'), models=models(arms_model, ScriptedReviewer(LINK)))
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual(arms_model.prompts, [])
        [step] = self.read(run, 'selection.json')['training']
        review = json.loads(learn.review_path(run, step).read_text())
        self.assertEqual(review['reviewMode'], 'logged-blind')
        self.assertNotIn('paired', review['report'])
        shown = learning_history.read_run(run.root.name, root=Path(self.runs.name))['reviews'][0]
        self.assertIsNone(shown['paired'])
        self.assertEqual(shown['blindAction'], review['report']['stage1Blind']['action'])
        old = dict(review)
        old.pop('reviewMode')
        self.assertEqual(learning_history._review_summary(old)['reviewMode'], 'logged-blind')


class SelfPlayMemoryIsolation(LearningRunBase):
    def stores(self, *, leak_text=None):
        target = states.from_game_log(self.log, 1)
        board = policy.board_fingerprint(target.env)
        strategies, cases = StrategyStore.load(), CaseStore.load()
        log = str(self.log)
        for identity, provenance in (
                ('case-this-step', {'source': 'self-play-log', 'log': log, 'step': 1}),
                ('case-same-log', {'source': 'self-play-log', 'log': log, 'step': 3}),
                ('case-same-board', {'source': 'human-episode', 'episode': 'e' * 32, 'step': 0,
                                     'stateFingerprint': board}),
                ('case-other', {'source': 'self-play-log', 'log': '/elsewhere/game', 'step': 1})):
            cases.append(_case(identity, provenance))
        strategies.append(_strategy('linked_lesson', 'Lesson learned from this very decision.', ['case-same-board']))
        strategies.append(_strategy('universal_lesson', ('Keep lanes open. ' + leak_text) if leak_text else
                                    'Keep lanes open near obstacles.', ['case-same-log', 'case-other']))
        return target, strategies, cases

    def run_arms(self, target, strategies, cases, model, directory):
        logged = json.loads((self.log / '001.json').read_text())
        ctx = paired.case_context(target, texts=paired.recorded_texts(target, logged=logged))
        paths = {arm: Path(directory) / f'arm-{arm}.json' for arm in paired.ARMS}
        return paired.run_arms(paths, ctx, paired.LimitedModel(model, 10), strategies, cases)

    def test_memory_arm_excludes_this_decision_and_this_log(self):
        target, strategies, cases = self.stores()
        model = ArmModel()
        with TemporaryDirectory() as directory:
            arms = self.run_arms(target, strategies, cases, model, directory)
        self.assertEqual(paired.arms_state(arms), 'complete')
        isolation = arms['memory']['isolation']
        self.assertEqual(isolation['excludedCaseIds'], ['case-same-board', 'case-same-log', 'case-this-step'])
        self.assertEqual(isolation['excludedStrategies'], ['linked_lesson'])
        self.assertIn('universal_lesson@v1', arms['memory']['strategiesOffered'])
        self.assertIn('case-other', arms['memory']['caseRefsOffered'])
        self.assertEqual(arms['no-memory']['strategiesOffered'], [])
        no_memory_prompt, memory_prompt = model.prompts
        for name in ('universal_lesson', 'linked_lesson', 'case-other', 'Keep lanes open'):
            self.assertNotIn(name, no_memory_prompt, 'no-memory arm sees no memory')
        for name in ('linked_lesson', 'case-same-log', 'case-this-step', 'case-same-board', 'ARMTOKEN1'):
            self.assertNotIn(name, memory_prompt)

    def test_logged_rationale_in_memory_blocks_the_arm_before_any_call(self):
        logged = json.loads((self.log / '001.json').read_text())
        target, strategies, cases = self.stores(leak_text=logged['rationale'])
        model = ArmModel()
        with TemporaryDirectory() as directory:
            arms = self.run_arms(target, strategies, cases, model, directory)
        self.assertEqual(arms['memory']['status'], 'blinding-failed')
        self.assertIn('recordedRationale text appears in the prompt', arms['memory']['blindingProblems'])
        self.assertEqual(len(model.prompts), 1, 'only the clean no-memory arm was called')
        self.assertEqual(paired.arms_state(arms), 'incomplete')


class RecordingReviewer(training.FakeDecisionModel):
    def __init__(self):
        super().__init__(model='fake-opus')
        self.prompts = []

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        return super().decide(prompt_text)


class TrainingReviewIsPaired(LearningRunBase):
    def args(self, **overrides):
        values = dict(self_play=False, episode=None, game_log=str(self.log), step=1, level='royal-kingdom-48',
                      seed='x', action=None, strategy=None, strategy_id=None, tag=None, label='hypothesis',
                      name=None, rationale=None, rollouts=1, alternatives=0, no_model_review=False, fake=True,
                      yes=False, model='fake', effort='low', timeout=10, reviewer=None)
        values.update(overrides)
        return argparse.Namespace(**values)

    def setUp(self):
        super().setUp()
        self.out = TemporaryDirectory()
        patcher = patch.object(training, 'OUTPUT_DIR', Path(self.out.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.out.cleanup)

    def test_review_runs_paired_arms_and_resumes(self):
        arms_model, reviewer = ArmModel(), RecordingReviewer()
        report = training.review(self.args(), model=arms_model, review_model=reviewer)
        directory = Path(report['logPath']).parent
        self.assertEqual(sorted(p.name for p in directory.iterdir()),
                         ['arm-memory.json', 'arm-no-memory.json', 'case.json', 'report.json'])
        self.assertEqual(len(arms_model.prompts), 2)
        self.assertEqual(len(reviewer.prompts), 1)
        packet = prompt_module.read_payload(reviewer.prompts[0])['REVIEW']
        for arm in paired.ARMS:
            self.assertEqual(packet['paired']['arms'][arm]['rationale'], report['paired']['arms'][arm]['rationale'])
        self.assertIn('observedResult', packet['observedEvidence'])
        self.assertEqual(report['stage1Blind']['pairedArm'], 'memory')
        self.assertTrue(report['stage2Review']['ok'])
        rolled = {arm for c in report['candidates'] for arm in c.get('pairedArms', [])}
        self.assertEqual(rolled, set(paired.ARMS), 'both arm moves get training rollouts')
        self.assertFalse(report['applied']['written'])

        again = ArmModel()
        resumed = training.review(self.args(resume_review=str(directory)), model=again, review_model=reviewer)
        self.assertEqual(again.prompts, [], 'answered arms are reused')
        self.assertEqual(resumed['paired']['arms']['memory']['rationale'], report['paired']['arms']['memory']['rationale'])
        with self.assertRaises(SystemExit):
            training.review(self.args(step=2, resume_review=str(directory)), model=again, review_model=reviewer)

    def test_incomplete_arms_stop_before_review_and_persist_nothing(self):
        reviewer = RecordingReviewer()
        with self.assertRaises(SystemExit) as raised:
            training.review(self.args(action='proposed', yes=True), model=ArmModel(invalid=True),
                            review_model=reviewer)
        self.assertIn('resume-review', str(raised.exception))
        self.assertEqual(reviewer.prompts, [])
        [directory] = list(Path(self.out.name).iterdir())
        self.assertFalse((directory / 'report.json').exists())
        self.assertEqual(json.loads((directory / 'arm-memory.json').read_text())['status'], 'invalid-output')


class ReviewerExplorationGuidance(unittest.TestCase):
    """Synthesis-only guidance: broader search directions, grounded proposals, unchanged JSON contract."""

    BASE = {'verdict': 'uncertain', 'applicability': 'Disco boards.', 'decisionImpact': 'None.', 'exceptions': []}

    def test_guidance_is_shared_by_synthesis_prompts_and_absent_from_blind_arms(self):
        guidance = paired.EXPLORATION_GUIDANCE
        for direction in ('disco', 'gravity', 'refill', 'combo', 'blockers', 'layers', 'goal urgency',
                          'NEAR-NEGATIVE', 'TRIGGER', 'no change'):
            self.assertIn(direction, guidance)
        self.assertIn('not conclusions', guidance)
        self.assertIn(guidance, training.REVIEW_GROUNDING)
        import llm_v2_discover as discover
        self.assertIn(guidance, discover.SYNTHESIS_TASK)
        self.assertNotIn('EXPLORATION', paired.NEUTRAL_TASK)
        self.assertNotIn('EXPLORATION', paired.PAIRED_REVIEW_TASK)

    def test_second_stage_prompt_carries_guidance_before_extra_tasks(self):
        seen = []

        class Echo:
            def config(self):
                return {'model': 'echo'}

            def decide(self, text):
                seen.append(text)
                raise ModelError('offline')

        training.second_stage(Echo(), {'derived': {}}, ['s1'], extra_task='EXTRA-TASK')
        self.assertLess(seen[0].index(paired.EXPLORATION_GUIDANCE), seen[0].index('EXTRA-TASK'))
        self.assertTrue(seen[0].startswith(training.REVIEW_TASK))

    def test_grounding_is_optional_and_kept_when_well_formed(self):
        old = dict(self.BASE, proposal={'kind': 'refine', 'strategy': 's1', 'tag': 'supporting', 'summary': 'x'})
        self.assertNotIn('grounding', training._validate_review(old, ['s1'])['proposal'])  # older replies stay valid
        grounded = dict(self.BASE, proposal=dict(old['proposal'], grounding={
            'overlookedAction': 7, 'evidence': 'contacts 3 vs 1 at [4,2]', 'trigger': 'disco pair separated by one '
            'blocker', 'nearNegative': 'blocker is an undamageable cell', 'extra': 'dropped'}))
        kept = training._validate_review(grounded, ['s1'])['proposal']['grounding']
        self.assertEqual(kept, {'overlookedAction': 7, 'evidence': 'contacts 3 vs 1 at [4,2]',
                                'trigger': 'disco pair separated by one blocker',
                                'nearNegative': 'blocker is an undamageable cell'})
        junk = dict(self.BASE, proposal=dict(old['proposal'], grounding={'overlookedAction': True, 'trigger': 5}))
        self.assertNotIn('grounding', training._validate_review(junk, ['s1'])['proposal'])


class ImportGraph(unittest.TestCase):
    def test_shared_module_imports_no_review_script(self):
        text = (ROOT / 'scripts' / 'llm_v2_paired.py').read_text()
        for name in ('llm_v2_learn', 'llm_v2_training', 'llm_v2_discover', 'llm_v2_tool_author'):
            self.assertNotIn(f'import {name}', text)


if __name__ == '__main__':
    unittest.main()
