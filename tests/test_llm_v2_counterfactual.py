"""Offline tests for counterfactual choices in learning runs (scripts/llm_v2_counterfactual.py).

No CLI model is called and runs write only to temporary directories. Scripted models answer
the decision prompts; the second and third choice on a board must not see earlier reasons.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / 'scripts', ROOT / 'tests'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import memory as memory_module, policy
from agents.match3.llm_v2 import prompt as prompt_module
import learning_history
import llm_v2_counterfactual as counterfactual
import llm_v2_learn as learn
import llm_v2_paired as paired
import llm_v2_states as states
import llm_v2_tool_author as tool_author
from test_llm_v2_learning import LINK, LearningRunBase, ScriptedReviewer
from test_llm_v2_paired import ArmModel, models


class ComparingReviewer(ScriptedReviewer):
    """Adds one comparison per alternative when the packet has the counterfactual section."""

    def decide(self, prompt_text):
        completion = super().decide(prompt_text)
        section = prompt_module.read_payload(prompt_text)['REVIEW'].get('counterfactual')
        if section:
            reply = json.loads(completion['text'])
            reply['counterfactual'] = {'comparisons': [
                {'actionId': a['actionId'], 'relation': 'distinct', 'mechanism': 'Keeps the special.',
                 'opportunityCost': 'Gives up one direct contact.'} for a in section['alternatives']]}
            completion['text'] = json.dumps(reply)
        return completion


class FixedModel(ArmModel):
    """Returns the given replies in order and then repeats the last one."""

    def __init__(self, *replies):
        super().__init__()
        self.replies = replies

    def remaining(self):
        return 99

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        reply = self.replies[min(len(self.prompts), len(self.replies)) - 1]
        return {'text': json.dumps(reply), 'model': 'fake', 'durationMs': 1, 'cliDurationMs': None, 'costUsd': None,
                'raw': {}}


def choice(index):
    return {'actionId': index, 'strategies': [], 'rationale': 'The facts are tied here.'}


class CounterfactualRun(LearningRunBase):
    def plain_argv(self, *extra):
        return ['--game-log', str(self.log), '--fake', '--max-cases', '2', '--held-out', '1', '--rollouts', '1',
                '--alternatives', '0', '--no-behavioral-validation', *extra]

    def chain_argv(self, *extra):
        return self.plain_argv('--counterfactual', '--counterfactual-boards', '1', *extra)

    def test_chain_blocks_earlier_moves_and_reaches_the_reviewer(self):
        arm_model, reviewer = ArmModel(), ComparingReviewer(LINK)
        run = learn.main(self.chain_argv(), models=models(arm_model, reviewer))
        self.assertEqual(run.data['status'], 'completed')
        selection = self.read(run, 'selection.json')
        [step] = selection['counterfactual']['steps']
        self.assertIn(step, selection['training'])
        self.assertNotIn(step, selection['heldOut'])

        directory = run.path('counterfactual', f'step-{step:03d}')
        lineage = json.loads((directory / 'lineage.json').read_text())
        self.assertEqual((lineage['state'], len(lineage['alternatives'])), ('complete', 2))
        first, second = lineage['alternatives']
        logged_id = lineage['logged']['actionId']
        self.assertEqual(first['blockedActionIds'], [logged_id])
        self.assertEqual(second['blockedActionIds'], sorted([logged_id, first['actionId']]))
        self.assertEqual(len({logged_id, first['actionId'], second['actionId']}), 3)

        arm = json.loads(learn.arm_paths(run, step)['memory'].read_text())
        every = {a['actionId']: a['action'] for a in prompt_module.read_payload(arm['initialPrompt'])['ACTIONS']}
        logged = json.loads((self.log / f'{step:03d}.json').read_text())
        earlier = [logged['rationale'], arm['choice']['rationale'],
                   json.loads(learn.arm_paths(run, step)['no-memory'].read_text())['choice']['rationale']]
        board = next(e for e in selection['steps'] if e['step'] == step)['boardFingerprint']
        for item in (first, second):
            record = json.loads((directory / item['record']).read_text())
            self.assertEqual(record['boardFingerprint'], board)
            payload = prompt_module.read_payload(record['initialPrompt'])
            blocked = item['blockedActionIds']
            self.assertEqual({a['actionId']: a['action'] for a in payload['ACTIONS']},
                             {i: a for i, a in every.items() if i not in blocked}, 'ids keep their numbers')
            self.assertEqual([a['actionId'] for a in payload['UNAVAILABLE']['actions']], blocked)
            for text in earlier:
                self.assertNotIn(text, record['finalPrompt'])
            self.assertNotIn('observedResult', record['finalPrompt'])
            earlier.append(record['choice']['rationale'])

        pool = run.data['budgets']['counterfactual']
        self.assertEqual(pool['used'], 2)
        self.assertEqual(pool['limit'], 2 * paired.needed_calls(policy.load_parameters()))
        self.assertEqual({c['role'] for c in run.data['calls'] if c['pool'] == 'counterfactual'}, {'counterfactual'})
        self.assertEqual(run.data['budgets']['review']['used'], len(selection['training']), 'no extra review call')

        sections = [prompt_module.read_payload(p)['REVIEW'].get('counterfactual') for p in reviewer.prompts]
        [section] = [s for s in sections if s]
        self.assertEqual([a['rationale'] for a in section['alternatives']], [first['rationale'], second['rationale']])
        self.assertEqual([f['actionId'] for f in section['engineFacts']],
                         [logged_id, first['actionId'], second['actionId']])
        self.assertEqual([counterfactual.REVIEW_TASK in p for p in reviewer.prompts], [bool(s) for s in sections])

        review = json.loads(learn.review_path(run, step).read_text())
        self.assertEqual([c['actionId'] for c in review['counterfactual']['review']['comparisons']],
                         [first['actionId'], second['actionId']])
        candidates = self.read(run, 'candidates.json')['candidates']
        linked = [c for c in candidates if 'counterfactual' in c]
        self.assertEqual([c['step'] for c in linked], [step])
        self.assertEqual(linked[0]['counterfactual']['alternativeActionIds'], [first['actionId'], second['actionId']])
        self.assertIn('counterfactualComparisons', next(h for h in learn._reviewer_hints(candidates) if h['step'] == step))
        shown = learning_history.read_run(run.root.name, root=Path(self.runs.name))['reviews']
        self.assertEqual([bool(r['counterfactual']) for r in shown].count(True), 1)

    def test_default_run_has_no_trace_of_it(self):
        arm_model, reviewer = ArmModel(), ComparingReviewer(LINK)
        run = learn.main(self.plain_argv(), models=models(arm_model, reviewer))
        selection = self.read(run, 'selection.json')
        self.assertEqual(len(arm_model.prompts), 2 * len(selection['training']))
        self.assertNotIn('counterfactual', run.data['settings'])
        self.assertNotIn('counterfactual', run.data['budgets'])
        self.assertNotIn('counterfactual', selection)
        self.assertFalse(run.path('counterfactual').exists())
        self.assertNotIn('UNAVAILABLE', ''.join(arm_model.prompts))
        self.assertNotIn('COUNTERFACTUAL', ''.join(reviewer.prompts))
        for step in selection['training']:
            self.assertNotIn('counterfactual', json.loads(learn.review_path(run, step).read_text()))

    def test_resume_repeats_only_the_failed_choice(self):
        reviewer = ComparingReviewer(LINK)
        with self.assertRaises(learn.RunError):  # calls: two arms, alternative 1, alternative 2
            learn.main(self.chain_argv('--max-cases', '1'), models=models(ArmModel(fail_on={4}), reviewer))
        self.assertEqual(reviewer.prompts, [], 'the review waits for the chain')
        run_dir = next(Path(self.runs.name).iterdir())
        [saved] = run_dir.glob('counterfactual/step-*/alternative-1.json')
        before = saved.read_bytes()
        with self.assertRaises(SystemExit):
            learn.main(['--resume', str(run_dir), '--counterfactual'])
        again = ArmModel()
        run = learn.main(['--resume', str(run_dir)], models=models(again, reviewer))
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual(len(again.prompts), 1)
        self.assertEqual(saved.read_bytes(), before)
        self.assertEqual(run.data['budgets']['counterfactual']['used'], 3)
        self.assertEqual(json.loads((saved.parent / 'lineage.json').read_text())['state'], 'complete')

    def test_without_budget_the_normal_review_still_runs(self):
        reviewer = ComparingReviewer(LINK)
        run = learn.main(self.chain_argv('--max-counterfactual-calls', '0'), models=models(ArmModel(), reviewer))
        [step] = self.read(run, 'selection.json')['counterfactual']['steps']
        review = json.loads(learn.review_path(run, step).read_text())
        self.assertEqual((review['status'], review['counterfactual']['state']), ('reviewed', 'partial'))
        self.assertIn('skipped-budget', review['counterfactual']['stopped'])
        self.assertEqual(run.data['budgets']['counterfactual']['used'], 0)
        self.assertNotIn('COUNTERFACTUAL', ''.join(reviewer.prompts))


class BlockedActions(LearningRunBase):
    def setUp(self):
        super().setUp()
        self.target = states.from_game_log(self.log, 0)
        self.ctx = paired.case_context(self.target, texts=[])
        self.directory = Path(self.runs.name) / 'arms'

    def run_blocked(self, model, blocked=(0, 2), name='a', **options):
        return paired.run_arm(self.directory / f'{name}.json', 'memory',
                              paired.restricted_context(self.ctx, blocked, **options), model, *memory_module.load(None))

    def test_a_blocked_answer_is_refused(self):
        corrected = FixedModel(choice(2), choice(1))
        record = self.run_blocked(corrected)
        self.assertEqual((record['status'], record['choice']['actionId']), ('answered', 1))
        notice = prompt_module.read_payload(corrected.prompts[1])['RETRIEVED']['invalidAnswer']
        self.assertEqual(notice['givenActionId'], 2)
        self.assertFalse({0, 2} & set(notice['legalActionIds']))
        stubborn = self.run_blocked(FixedModel(choice(0)), name='b')
        self.assertEqual(stubborn['status'], 'invalid-output')
        self.assertNotIn('choice', stubborn)

    def test_details_of_a_blocked_action_are_not_served(self):
        model = FixedModel({'request': {'actions': [2, 1]}}, choice(1))
        record = self.run_blocked(model)
        self.assertEqual(record['actionDetailsFetched'], [1])
        self.assertEqual(record['retrieval'][0]['unavailable']['actions'], [2])

    def test_an_earlier_reason_in_the_prompt_stops_the_call(self):
        model = FixedModel(choice(1))
        shown = self.ctx['base']['BOARD']['grid'][0]  # stands for a reason that got into the prompt
        record = self.run_blocked(model, texts=[('alternativeRationale', shown)])
        self.assertEqual((record['status'], model.prompts), ('blinding-failed', []))

    def test_restriction_leaves_the_shared_context_unchanged(self):
        before = json.dumps(self.ctx['base'], sort_keys=True, default=str)
        base = {**self.ctx['base'], 'TACTICS': {'legend': 'L', 'moves': [{'actionId': 0}], 'omitted': [2, 3],
                                                'omittedNote': 'N'}}
        out = paired.restricted_context({**self.ctx, 'base': base}, [2, 0])['base']
        self.assertEqual(out['TACTICS'], {'omitted': [3], 'omittedNote': 'N'})
        self.assertEqual(out['BOARD']['legalActionCount'], self.ctx['base']['BOARD']['legalActionCount'] - 2)
        self.assertEqual(json.dumps(self.ctx['base'], sort_keys=True, default=str), before)
        [strategy] = paired._available_strategies([{'id': 's', 'verification': {
            'checks': 'c', 'supported': [{'actionId': 0}, {'actionId': 1}], 'contradicted': [2, 3]}}], [0, 2])
        self.assertEqual(strategy['verification'],
                         {'checks': 'c', 'supported': [{'actionId': 1}], 'contradicted': [3]})

    def test_a_saved_answer_of_another_chain_is_never_reused(self):
        logged = {'action': self.ctx['evidence']['rows'][0]['action']}
        path = self.directory / 'alternative-1.json'
        paired.write_json(path, {'status': 'answered', 'blockedActionIds': [5], 'boardFingerprint': 'x',
                                 'choice': {'actionId': 1}})
        with self.assertRaisesRegex(ValueError, 'never overwritten'):
            counterfactual.explore(self.directory, self.ctx, FixedModel(choice(1)), *memory_module.load(None),
                                   logged=logged, alternatives=2)

    def test_tool_author_gets_the_context_of_a_counterfactual_choice(self):
        rows = self.ctx['evidence']['rows']
        report = {'reveal': {'recordedAction': rows[0]['action']}, 'candidates': [
            {'role': 'alternative', 'action': rows[1]['action']}, {'role': 'alternative', 'action': rows[2]['action']}]}
        contexts, _ = tool_author.decision_contexts(self.target.env, report, also=[rows[0]['action'], rows[3]['action']])
        self.assertEqual([c['action'] for c in contexts], [rows[0]['action'], rows[3]['action'], rows[1]['action']])


class Pieces(unittest.TestCase):
    def test_boards_are_informative_and_diverse(self):
        rows = [{'step': s, 'decisionType': kind, 'score': score, 'informativeness': 0}
                for s, kind, score in ((1, 'setup', 5), (2, 'setup', 4), (3, 'finish', 1))]
        self.assertEqual(counterfactual.choose_boards(rows, 2)['steps'], [1, 3])
        self.assertEqual(counterfactual.choose_boards(rows, 3)['steps'], [1, 3, 2])

    def test_a_malformed_comparison_is_recorded_not_raised(self):
        lineage = {'alternatives': [{'status': 'answered', 'actionId': 4}]}
        good = {'actionId': 4, 'relation': 'same', 'mechanism': 'm', 'opportunityCost': 'c'}
        self.assertEqual(counterfactual.parse_review(json.dumps({'counterfactual': {'comparisons': [good]}}), lineage),
                         {'comparisons': [good]})
        for reply in ({}, {'counterfactual': []}, {'counterfactual': {'comparisons': [{**good, 'actionId': 9}]}},
                      {'counterfactual': {'comparisons': [{'actionId': 4, 'relation': 'same'}]}}):
            with self.subTest(reply):
                self.assertIn('problem', counterfactual.parse_review(json.dumps(reply), lineage))

    def test_exploration_leaves_series_calls_for_the_reviews(self):
        with TemporaryDirectory() as directory:
            run = learn.Run.create(Path(directory) / 'run', {'budgets': {'counterfactual': 12}})
            run.data['callCap'] = {'limit': 20, 'used': 10}
            self.assertEqual(learn.BudgetedModel(None, run, 'counterfactual', 'x').remaining(), 10)
            self.assertEqual(learn.BudgetedModel(None, run, 'counterfactual', 'x', reserve=8).remaining(), 2)

    def test_settings_and_limits(self):
        parse = learn.build_parser().parse_args
        settings = learn.settings_from_args(parse(['--play', '--counterfactual']))
        self.assertEqual(settings['counterfactual'], {'alternatives': 2, 'maxBoards': 2})
        self.assertEqual(settings['budgets']['counterfactual'], 4 * paired.needed_calls(policy.load_parameters()))
        for extra in (('--counterfactual-alternatives', '3'), ('--counterfactual-boards', '7'),
                      ('--max-counterfactual-calls', '-1')):
            with self.subTest(extra), self.assertRaises(SystemExit):
                learn.main(['--play', '--fake', '--counterfactual', *extra])


if __name__ == '__main__':
    unittest.main()
