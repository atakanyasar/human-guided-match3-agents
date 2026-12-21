"""Experimental advisor flow (llm-strategy-v2.22) and its opt-in evaluation runner.

Offline: scripted models only, no live or paid call, no game rule touched, no historical file
read or written (the runner works in temporary directories with a patched restore).
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from match3 import Match3  # noqa: E402
from agents.match3.llm_common.model import ModelError  # noqa: E402
from agents.match3.llm_v2 import advisors, policy, tools  # noqa: E402
from agents.match3.llm_v2 import prompt as prompt_module  # noqa: E402
from agents.match3.llm_v2.cases import CaseStore  # noqa: E402
import llm_v2_advisor_eval as runner  # noqa: E402
import llm_v2_states as states  # noqa: E402

LEVEL, SEED = 'royal-kingdom-48', 'llm-v2-test-001'
EPISODE = 'b' * 32
HUMAN_WORDS = 'I keep the pair for later and open the left column with this swap first.'


class Scripted:
    """Scripted completions in order (the last repeats); records prompts; may fail on chosen calls."""

    def __init__(self, *texts, name='fake-v222', fail_on=()):
        self.texts, self.name, self.fail_on, self.prompts = list(texts), name, set(fail_on), []

    def config(self):
        return {'adapter': 'fake', 'model': self.name, 'timeoutSeconds': 1, 'effort': 'high'}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        if len(self.prompts) in self.fail_on:
            raise ModelError('offline failure')
        text = self.texts[min(len(self.prompts) - 1, len(self.texts) - 1)]
        return {'text': text, 'model': self.name, 'durationMs': 3, 'cliDurationMs': 2, 'costUsd': 0.01, 'raw': {}}


def advice(*ids, extra=()):
    return json.dumps({'candidates': [{'actionId': i, 'reasoning': f'Facts about action {i}.',
                                       'uncertainty': 'Refills unknown.'} for i in ids] + list(extra),
                       'uncertainties': 'Refill colours.'})


def player(action_id, considered=()):
    return json.dumps({'strategyChecks': [], 'actionId': action_id, 'strategies': [],
                       'rationale': 'The moves are tied on the shown facts; I pick this one.', 'goalClaims': [],
                       'consideredActions': [{'actionId': i, 'reason': 'competitive'} for i in considered]})


def env():
    game = Match3(LEVEL)
    game.reset(SEED)
    return game


class Setup(unittest.TestCase):
    def setUp(self):
        self.parameters = policy.load_parameters()
        self.evidence = tools.collect(env(), self.parameters)
        self.n = len(self.evidence['rows'])
        # The fixed level and seed give a deterministic board with four legal moves (ids 0-3);
        # every test below uses only those ids, plus 999 as a deliberately illegal one.
        self.assertGreaterEqual(self.n, 4)

    def case(self, models, **kwargs):
        return advisors.decide_case(self.evidence, [], [], CaseStore([]), set(), self.parameters, models, **kwargs)


class DefaultsUnchanged(unittest.TestCase):
    def test_default_player_and_prompt_stay_v221(self):
        self.assertEqual(policy.POLICY_ID, 'llm-strategy-v2.21')
        self.assertEqual(advisors.POLICY_ID, 'llm-strategy-v2.22')
        self.assertEqual(advisors.BASE_POLICY_ID, policy.POLICY_ID)
        self.assertNotIn('ADVICE', prompt_module.TASK)
        self.assertNotIn('consideredActions', prompt_module.TASK)

    def test_prompts_do_not_rank(self):
        for text in (advisors.PLAYER_TASK, advisors.ADVISOR_COMMON, advisors.ADVISOR_OUTPUT, advisors.ADVICE_LEGEND,
                     *advisors.ROLE_TEXT.values()):
            self.assertNotIn('best action', text.lower())
            self.assertNotIn('strongest', text.lower())
        self.assertIn('ANY actionId', advisors.PLAYER_TASK)
        self.assertIn('not better because it is guaranteed', advisors.PLAYER_TASK)
        self.assertIn('not zero', advisors.PLAYER_TASK)


class ParseAdvice(unittest.TestCase):
    def test_illegal_duplicate_and_surplus_ids_are_dropped(self):
        raw = {'candidates': [{'actionId': 3, 'reasoning': 'a'}, {'actionId': 99, 'reasoning': 'b'},
                              {'actionId': '4', 'reasoning': 'c'}, {'actionId': 3, 'reasoning': 'd'},
                              {'actionId': 5, 'reasoning': ''}] +
               [{'actionId': i, 'reasoning': 'x'} for i in range(6, 12)], 'strategies': ['known', 'other']}
        parsed = advisors.parse_advice(raw, set(range(20)), {'known'})
        self.assertEqual([c['actionId'] for c in parsed['candidates']], [3, 6, 7, 8, 9])
        reasons = {(d['actionId'], d['reason']) for d in parsed['dropped']}
        self.assertIn((99, 'not a legal action id'), reasons)
        self.assertIn(('4', 'not a legal action id'), reasons)
        self.assertIn((3, 'duplicate'), reasons)
        self.assertIn((5, 'no reasoning'), reasons)
        self.assertIn((10, 'more than 5 candidates'), reasons)
        self.assertEqual(parsed['strategies'], ['known'])

    def test_no_usable_candidate_raises(self):
        for raw in ([], {'candidates': []}, {'candidates': [{'actionId': 50, 'reasoning': 'x'}]}, {'x': 1}):
            with self.assertRaises(ValueError):
                advisors.parse_advice(raw, set(range(10)))


class Prompts(Setup):
    def test_advisors_see_every_action_and_only_long_term_sees_memory(self):
        strategies = [{'id': 's1', 'summary': 'rule'}]
        short = prompt_module.read_payload(advisors.advisor_prompt('shortTerm', self.evidence, strategies))
        long = prompt_module.read_payload(advisors.advisor_prompt('longTerm', self.evidence, strategies))
        for body in (short, long):
            self.assertEqual([a['actionId'] for a in body['ACTIONS']], list(range(self.n)))
            self.assertNotIn('RETRIEVAL', body)
            for entry in body['ACTIONS']:
                self.assertFalse({'score', 'evidenceRank', 'contributions', 'shortlisted'} & set(entry))
        self.assertNotIn('STRATEGIES', short)
        self.assertEqual(long['STRATEGIES'], strategies)
        self.assertIn('SHORT TERM', advisors.advisor_prompt('shortTerm', self.evidence, []))
        self.assertIn('LONG TERM', advisors.advisor_prompt('longTerm', self.evidence, []))

    def test_player_sees_both_sets_in_action_order_with_measurements(self):
        result = self.case({'shortTerm': Scripted(advice(3, 1)), 'longTerm': Scripted(advice(2, 0)),
                            'player': Scripted(player(0, [0, 3]))})
        body = prompt_module.read_payload(result['playerInitialPrompt'])
        self.assertTrue(result['playerInitialPrompt'].startswith(advisors.PLAYER_TASK))
        self.assertEqual([c['actionId'] for c in body['ADVICE']['shortTerm']['candidates']], [1, 3])
        self.assertEqual([c['actionId'] for c in body['ADVICE']['longTerm']['candidates']], [0, 2])
        self.assertTrue(all('measured' in c for c in body['ADVICE']['shortTerm']['candidates']))
        self.assertEqual(len(body['ACTIONS']), self.n)
        self.assertEqual(list(body).index('ADVICE') + 1, list(body).index('RETRIEVAL'))
        self.assertEqual(result['chosenFrom'], 'longTerm')
        both = self.case({'shortTerm': Scripted(advice(3, 1)), 'longTerm': Scripted(advice(1)),
                          'player': Scripted(player(1))})
        self.assertEqual(both['chosenFrom'], 'both')


class Flow(Setup):
    def test_player_may_choose_outside_advice_and_bad_advisor_is_unavailable(self):
        long = Scripted('not json', '{"candidates": [{"actionId": 999, "reasoning": "x"}]}')
        result = self.case({'shortTerm': Scripted(advice(2, extra=[{'actionId': 999, 'reasoning': 'y'}])),
                            'longTerm': long, 'player': Scripted(player(3, [3, 999, 2]))})
        self.assertEqual(len(long.prompts), advisors.ADVISOR_CALLS)
        self.assertIn('INVALID_ANSWER', long.prompts[1])
        self.assertEqual(result['advisors']['longTerm']['status'], 'invalid-output')
        self.assertEqual(result['advice']['longTerm'], {'unavailable': True})
        self.assertEqual(result['advisors']['shortTerm']['dropped'], [{'actionId': 999, 'reason': 'not a legal action id'}])
        self.assertEqual(result['player']['choice']['actionId'], 3)
        self.assertEqual(result['chosenFrom'], 'neither')
        self.assertEqual([c['actionId'] for c in result['player']['consideredActions']], [3, 2])

    def test_advisor_model_error_is_raised_and_finished_parts_are_reused(self):
        short = Scripted(advice(1))
        with self.assertRaises(ModelError) as caught:
            self.case({'shortTerm': short, 'longTerm': Scripted(fail_on={1}), 'player': Scripted(player(1))})
        finished = caught.exception.advisors
        self.assertEqual(finished['shortTerm']['status'], 'answered')
        self.assertEqual(finished['longTerm']['status'], 'model-error')
        again_short = Scripted(advice(3))
        result = self.case({'shortTerm': again_short, 'longTerm': Scripted(advice(2)), 'player': Scripted(player(2))},
                           previous=finished)
        self.assertEqual(again_short.prompts, [], 'a finished advisor answer is reused')
        self.assertTrue(result['advisors']['shortTerm']['reused'])
        self.assertEqual(result['chosenFrom'], 'longTerm')

    def test_illegal_player_choice_is_refused_never_repaired(self):
        with self.assertRaises(ValueError) as caught:
            self.case({'shortTerm': Scripted(advice(1)), 'longTerm': Scripted(advice(2)),
                       'player': Scripted(player(999))})
        self.assertIn('shortTerm', caught.exception.advisors)

    def test_fact_check_flags_text_only(self):
        goal = sorted(self.evidence['board']['activeGoals'])[0]
        plain = next(i for i, r in enumerate(self.evidence['rows']) if r['specialUse']['kind'] == 'none')
        flagged = advisors.fact_check(self.evidence, plain, f'It clears 57 {goal}. It combines the two rockets.')
        self.assertEqual({i['kind'] for i in flagged}, {'goal-statement-unproven', 'special-use-misstated'})
        self.assertEqual(advisors.fact_check(self.evidence, plain, f'It could clear 57 {goal} later if refills help.'),
                         [], 'an uncertain plan is not a factual error')


def store_strategy(identity, refs=(), **fields):
    return {'id': identity, 'version': 1, 'name': identity, 'summary': f'Rule {identity}.', 'applicability': {},
            'expectedBenefit': 'test', 'caseRefs': [{'id': r, 'tag': 'supporting'} for r in refs],
            'changeLog': [{'version': 1, 'date': '2026-12-21', 'rationale': 'test'}],
            'provenance': {'origin': 'human', 'reason': 'stated', 'source': 'human-episode',
                           'episode': 'c' * 32, 'step': 2, 'stateFingerprint': 'board:other'}, **fields}


def store_case(identity, original, episode='c' * 32):
    return {'id': identity, 'label': 'hypothesis',
            'provenance': {'source': 'human-episode', 'episode': episode, 'step': 2, 'stateFingerprint': 'board:other'},
            'state': {'summary': 's'}, 'action': {'type': 'swap', 'from': [0, 0], 'to': [0, 1]},
            'rationale': {'original': original, 'originalAuthor': 'human'}}


class SameText(unittest.TestCase):
    """h046: another decision in memory has the same human words; it is left out for this decision only."""

    def test_same_words_from_another_decision_are_excluded_and_the_prompt_is_blind(self):
        from types import SimpleNamespace
        from agents.match3.llm_v2.strategies import StrategyStore
        import llm_v2_paired as paired
        game = env()
        parameters = policy.load_parameters()
        evidence = tools.collect(game, parameters)
        ctx = SimpleNamespace(parameters=parameters, case_store=CaseStore([
            store_case('other-decision', HUMAN_WORDS), store_case('unrelated', 'Open the right side for the rocket.')]),
            strategy_store=StrategyStore([store_strategy('combo_rule', refs=['other-decision', 'unrelated']),
                                          store_strategy('quoting_rule', summary=f'Players say: {HUMAN_WORDS}')]))
        target = states.Target(game, game.legal_actions()[0], None,
                               {'source': 'human-episode', 'episode': EPISODE, 'step': 0})
        texts = [('rationale', HUMAN_WORDS)]
        plain = paired.arm_inputs('memory', evidence, game, target.meta, ctx.strategy_store, ctx.case_store, parameters)
        self.assertTrue(runner.prompt_problems(advisors.advisor_prompt('longTerm', evidence, plain['strategies']),
                                               texts, [EPISODE]), 'the fixture reproduces the leak')
        inputs = runner.blind_inputs(evidence, target, ctx, texts)
        self.assertEqual(inputs['isolation']['excludedSameTextCaseIds'], ['other-decision'])
        self.assertEqual(inputs['isolation']['excludedSameTextStrategies'], ['quoting_rule'])
        self.assertEqual(inputs['strategyIds'], {'combo_rule'})
        self.assertEqual(inputs['offered'], ['unrelated'])
        for role in advisors.ROLES:
            self.assertEqual(runner.prompt_problems(advisors.advisor_prompt(role, evidence, inputs['strategies']),
                                                    texts, [EPISODE]), [])

    def test_nothing_changes_without_same_text(self):
        from types import SimpleNamespace
        from agents.match3.llm_v2.strategies import StrategyStore
        game = env()
        parameters = policy.load_parameters()
        evidence = tools.collect(game, parameters)
        ctx = SimpleNamespace(parameters=parameters, case_store=CaseStore([store_case('unrelated', 'Other words.')]),
                              strategy_store=StrategyStore([store_strategy('combo_rule', refs=['unrelated'])]))
        target = states.Target(game, None, None, {'source': 'human-episode', 'episode': EPISODE, 'step': 0})
        inputs = runner.blind_inputs(evidence, target, ctx, [('rationale', HUMAN_WORDS)])
        self.assertNotIn('excludedSameTextCaseIds', inputs['isolation'])
        self.assertEqual(inputs['offered'], ['unrelated'])


class ConsideredMetrics(unittest.TestCase):
    def test_comparable_metric_counts_strategy_check_links_and_strict_does_not(self):
        record = {'player': {'choice': {'actionId': 1, 'strategyChecks': [
                      {'id': 'r', 'fit': 'holds', 'actionId': 7, 'alternativeId': 1},
                      {'id': 's', 'fit': 'absent', 'actionId': None, 'alternativeId': None}]},
                             'consideredActions': [{'actionId': 2, 'reason': 'x'}]},
                  'advisors': {'shortTerm': {'candidates': [{'actionId': 9}]}, 'longTerm': {}}}
        linked = runner.score(record, {'strong': False}, 7)
        self.assertEqual((linked['considered'], linked['consideredStrict'], linked['selected']), (True, False, False))
        self.assertEqual(linked['strategyCheckIds'], [1, 7])
        advised = runner.score(record, {}, 9)
        self.assertEqual((advised['considered'], advised['consideredStrict'], advised['consideredAny']),
                         (False, False, True))
        self.assertTrue(runner.score(record, {}, 2)['consideredStrict'])

    def test_strict_metric_is_recomputed_for_earlier_rounds(self):
        earlier = [{'case': 'h001', 'status': 'answered', 'humanId': 5, 'candidateIds': [1, 2],
                    'choice': {'actionId': 3}, 'considered': True, 'selected': False},
                   {'case': 'h002', 'status': 'answered', 'humanId': 2, 'candidateIds': [1, 2],
                    'choice': {'actionId': 3}, 'considered': True, 'selected': False},
                   {'case': 'h003', 'status': 'answered', 'considered': False, 'selected': False}]
        found = runner.metrics(earlier, {'h001'})
        self.assertEqual((found['considered'], found['consideredStrict'], found['consideredStrictUnknown']), (2, 1, 1))


class Runner(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        game = env()
        self.board = policy.board_fingerprint(game)
        self.legal = game.legal_actions()
        self.human_id = 3
        self.manifest = self.root / 'manifest.json'
        cases = [{'id': 'h001', 'episode': EPISODE, 'step': 0, 'level': LEVEL, 'strong': True,
                  'boardFingerprint': self.board},
                 {'id': 'h002', 'episode': EPISODE, 'step': 1, 'level': LEVEL, 'strong': False,
                  'boardFingerprint': self.board}]
        self.manifest.write_text(json.dumps({'cases': cases}))
        self.previous = self.root / 'previous'
        (self.previous / 'round-00').mkdir(parents=True)
        (self.previous / 'progress.json').write_text(json.dumps({'best': {'round': 0, 'memory': 'baseline'}}))
        for case_id, selected in (('h001', False), ('h002', True)):
            (self.previous / 'round-00' / f'{case_id}.json').write_text(json.dumps(
                {'case': case_id, 'status': 'answered', 'selected': selected, 'considered': True}))
        self.out = self.root / 'out'
        self.words = HUMAN_WORDS

    def tearDown(self):
        self.tmp.cleanup()

    def restore(self, entry):
        game = env()
        target = states.Target(game, self.legal[self.human_id], {'text': self.words, 'author': 'human'},
                               {'source': 'human-episode', 'episode': entry['episode'], 'step': entry['step']})
        return target, {'actor': 'human', 'action': self.legal[self.human_id], 'rationale': self.words}

    def run_main(self, models, *extra):
        with mock.patch.object(runner, 'restore', self.restore):
            return runner.main(['--manifest', str(self.manifest), '--progress', str(self.previous / 'progress.json'),
                                '--out', str(self.out), *extra], models=models)

    def models(self, player_text, **player_kwargs):
        return {'shortTerm': Scripted(advice(self.human_id, 1)), 'longTerm': Scripted(advice(2)),
                'player': Scripted(player_text, **player_kwargs)}

    def test_run_scores_logs_and_compares_without_leaking_the_human_move(self):
        models = self.models(player(self.human_id, [self.human_id, 2]))
        self.assertEqual(self.run_main(models), 0)
        record = json.loads((self.out / 'cases' / 'h001.json').read_text())
        self.assertEqual(record['status'], 'answered')
        self.assertEqual(record['humanId'], self.human_id)
        self.assertTrue(record['selected'] and record['considered'] and record['advisorProposed']['shortTerm'])
        self.assertFalse(record['advisorProposed']['longTerm'])
        self.assertEqual(record['policyId'], 'llm-strategy-v2.22')
        for model in models.values():
            for text in model.prompts:
                self.assertNotIn(EPISODE, text)
                self.assertNotIn(self.words, text)
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual({k: summary['metrics'][k] for k in ('answered', 'considered', 'consideredStrict', 'selected',
                                                              'strongSelected', 'strongTotal')},
                         {'answered': 2, 'considered': 2, 'consideredStrict': 2, 'selected': 2, 'strongSelected': 1,
                          'strongTotal': 1})
        change = summary['previous']['round-00']['change']
        self.assertTrue(summary['previous']['round-00']['best'])
        self.assertEqual((change['selectedGained'], change['selectedLost']), (['h001'], []))
        self.assertIn('v2.22 h001 strong True considered True strict True selected True',
                      (self.out / 'run.log').read_text())
        self.assertTrue((self.out / 'report.md').is_file())

    def test_resume_retries_model_errors_and_reuses_advisors(self):
        first = self.models(player(1), fail_on={1, 2, 3, 4, 5, 6})
        self.run_main(first, '--case', 'h001')
        record = json.loads((self.out / 'cases' / 'h001.json').read_text())
        self.assertEqual(record['status'], 'model-error')
        self.assertEqual(record['advisors']['shortTerm']['status'], 'answered')
        second = self.models(player(1))
        self.assertEqual(self.run_main(second, '--case', 'h001'), 0)
        self.assertEqual([len(second[r].prompts) for r in advisors.ROLES], [0, 0])
        record = json.loads((self.out / 'cases' / 'h001.json').read_text())
        self.assertEqual((record['status'], record['selected'], record['considered']), ('answered', False, False))
        third = self.models(player(1))
        self.run_main(third, '--case', 'h001')
        self.assertEqual(sum(len(m.prompts) for m in third.values()), 0, 'a finished case is never called again')

    def test_human_text_in_a_prompt_blocks_the_call(self):
        self.words = policy.RULES_DIGEST[:60]  # text that the payload's RULES contains
        models = self.models(player(1))
        self.run_main(models, '--case', 'h001')
        record = json.loads((self.out / 'cases' / 'h001.json').read_text())
        self.assertEqual(record['status'], 'blinding-failed')
        self.assertEqual(sum(len(m.prompts) for m in models.values()), 0)

    def test_changed_configuration_needs_a_new_directory(self):
        self.run_main(self.models(player(1)), '--case', 'h001')
        other = self.models(player(1))
        other['player'].name = 'another-model'
        self.assertEqual(self.run_main(other, '--case', 'h001'), 2)

    def test_restore_mismatch_is_recorded(self):
        def wrong(entry):
            raise runner.EvalError('restored board differs from the manifest board')
        with mock.patch.object(runner, 'restore', wrong):
            runner.main(['--manifest', str(self.manifest), '--progress', str(self.previous / 'progress.json'),
                         '--out', str(self.out), '--case', 'h002'], models=self.models(player(1)))
        record = json.loads((self.out / 'cases' / 'h002.json').read_text())
        self.assertEqual(record['status'], 'restore-failed')


if __name__ == '__main__':
    unittest.main()
