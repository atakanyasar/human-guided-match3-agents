"""Experimental advisor flow llm-strategy-v2.23 and its opt-in runner (v2.22 left unchanged).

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
for _path in (ROOT / 'backend', ROOT / 'scripts', ROOT / 'tests'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_common.model import ModelError  # noqa: E402
from agents.match3.llm_v2 import advisors, policy, tools  # noqa: E402
from agents.match3.llm_v2 import advisors_v223 as v223  # noqa: E402
from agents.match3.llm_v2 import prompt as prompt_module  # noqa: E402
from agents.match3.llm_v2.cases import CaseStore  # noqa: E402
import llm_v2_advisor_eval as runner  # noqa: E402
import llm_v2_advisor_eval_v223 as runner_v223  # noqa: E402
import llm_v2_states as states  # noqa: E402
from test_llm_v2_advisors import EPISODE, HUMAN_WORDS, LEVEL, Scripted, advice, env, player  # noqa: E402

TRADEOFF = {'id': 'pair_rule', 'summary': 'Keep a ready pair.',
            'humanTradeoffs': [{'gaveUp': 'two goal units now', 'for': 'a rocket pair next turn'}]}


def reviewed(action_id, review_ids, considered=()):
    body = json.loads(player(action_id, considered))
    return json.dumps({'suggestionReview': [{'actionId': i, 'assessment': f'Facts of {i}.'} for i in review_ids],
                       **body})


class Setup(unittest.TestCase):
    def setUp(self):
        self.parameters = policy.load_parameters()
        self.evidence = tools.collect(env(), self.parameters)
        self.n = len(self.evidence['rows'])
        self.assertGreaterEqual(self.n, 4)  # the fixed board has four legal moves (ids 0-3)

    def case(self, models, strategies=(), **kwargs):
        return v223.decide_case(self.evidence, list(strategies), [], CaseStore([]), set(), self.parameters, models,
                                **kwargs)


class Versions(unittest.TestCase):
    def test_default_and_v222_are_unchanged(self):
        self.assertEqual(policy.POLICY_ID, 'llm-strategy-v2.21')
        self.assertEqual(advisors.POLICY_ID, 'llm-strategy-v2.22')
        self.assertEqual(v223.POLICY_ID, 'llm-strategy-v2.23')
        self.assertEqual(v223.BASE_POLICY_ID, policy.POLICY_ID)
        self.assertEqual(runner.advisors, advisors, 'importing the v2.23 runner does not switch the v2.22 runner')
        for text in (advisors.PLAYER_TASK, advisors.ADVISOR_COMMON, *advisors.ROLE_TEXT.values()):
            self.assertNotIn('MOVE_FACTS', text)
            self.assertNotIn('SUGGESTIONS', text)

    def test_player_task_forbids_vote_counting_and_ranking(self):
        self.assertIn('never count them', v223.PLAYER_TASK)
        self.assertIn('ANY actionId', v223.PLAYER_TASK)
        self.assertIn('suggestionReview', v223.PLAYER_TASK)
        self.assertIn('not evidence', v223.SUGGESTIONS_LEGEND)
        self.assertIn('NOT goal credit', v223.FACTS_LEGEND)
        for text in (*v223.TASK_TEXTS, *v223.FIXED_TEXTS):
            self.assertNotIn('best action', text.lower())
            self.assertNotIn('strongest', text.lower())
            self.assertNotIn('agree', text.lower())


class Facts(unittest.TestCase):
    def test_rocket_view_shows_targets_timing_and_shift_without_verdicts(self):
        plan = {'createsRocketNow': True, 'immediateRocketReach': 10,
                'immediateTargets': [f'cell:0,{c}' for c in range(10)], 'immediateRepositionable': True,
                'preparesRocket': True, 'preparedRocketReach': 3, 'preparedTargets': ['column:a', 'cell:4,4', 'cell:5,4'],
                'preparationRepositionable': False, 'preparationRefillDependent': True, 'fallEnabled': False,
                'followupActions': [5, 6, 7], 'bestImmediateRocketReach': 10, 'prepareVsImmediate': 'x'}
        view = v223.rocket_view({'rocketPlan': plan})
        self.assertEqual(view['now']['targets'], [f'cell:0,{c}' for c in range(8)])
        self.assertEqual((view['now']['reach'], view['now']['moreTargets'], view['now']['shiftable']), (10, 2, True))
        self.assertIn('later turn', view['now']['timing'])
        self.assertEqual(view['prep']['targets'], ['column:a', 'cell:4,4', 'cell:5,4'])
        self.assertEqual((view['prep']['followUp'], view['prep']['refillDependent'], view['prep']['shiftable']),
                         ([5, 6], True, False))
        self.assertIn('one more move', view['prep']['timing'])
        flat = json.dumps(view)
        self.assertFalse([k for k in tools.VERDICT_KEYS if k in flat])
        self.assertEqual(v223.rocket_view({'rocketPlan': {'createsRocketNow': False, 'preparesRocket': False}}), {})

    def test_unknown_credit_is_kept_apart_from_reach(self):
        evidence = {'rows': [{'detectors': {'immediate_effect': {'signals': {
            'immediateClearCount': 9, 'obstacleContacts': 4}}}}]}
        random = {'firstWave': {'certainty': 'unknown', 'goalDelta': None}, 'knownCascade': {'goalDelta': None},
                  'uncertainty': [{'code': 'random-target'}, {'code': 'unknown-refill'}]}
        with mock.patch.object(tools, 'goal_effect', return_value=random):
            credit, reach = v223.credit_and_reach(evidence, 0)
        self.assertEqual(credit, {'status': 'unknown', 'because': ['random-target']})
        self.assertEqual(reach, {'clearedCells': 9, 'obstacleContacts': 4, 'basis': 'one random realization'})
        fixed = {'firstWave': {'certainty': 'lowerBound', 'goalDelta': {'box': 2, 'ice': 0}},
                 'knownCascade': {'goalDelta': {'box': 3, 'ice': 0}}, 'uncertainty': [{'code': 'unknown-refill'}]}
        with mock.patch.object(tools, 'goal_effect', return_value=fixed):
            credit, reach = v223.credit_and_reach(evidence, 0)
        self.assertEqual(credit, {'status': 'atLeast', 'firstWave': {'box': 2}, 'afterFallAtLeast': {'box': 3}})
        self.assertEqual(reach['basis'], 'fixed first wave')

    def test_opportunities_kept_broken_cashed_and_formed(self):
        pair = {'kind': 'combination', 'specials': [{'type': 'rocket-h', 'at': [2, 2]}, {'type': 'tnt', 'at': [2, 3]}]}
        changes = {
            0: {'supported': True, 'settledBoard': 'known', 'chained': [],
                'specials': {'uses': [{'type': 'rocket-h', 'from': [2, 2]}, {'type': 'tnt', 'from': [2, 3]}],
                             'keeps': [], 'atRisk': [], 'creates': []}, 'shapes': {'opens': [], 'breaks': []}},
            1: {'supported': True, 'settledBoard': 'known', 'chained': [{'type': 'tnt', 'at': [2, 3]}],
                'specials': {'uses': [{'type': 'tnt', 'from': [2, 3]}],
                             'keeps': [{'type': 'rocket-h', 'from': [2, 2], 'at': [3, 2]}], 'atRisk': [],
                             'creates': []}, 'shapes': {'opens': [], 'breaks': []}},
            2: {'supported': True, 'settledBoard': 'known', 'chained': [], 'movesAfter': 5,
                'specials': {'uses': [], 'keeps': [{'type': 'rocket-h', 'from': [2, 2], 'at': [2, 2]},
                                                   {'type': 'tnt', 'from': [2, 3], 'at': [4, 3]}],
                             'atRisk': [], 'creates': [{'type': 'rocket-v', 'at': [5, 3], 'source': 'move'}]},
                'shapes': {'opens': [{'colour': 1, 'gap': [0, 2], 'status': 'ready', 'movesNeeded': 1}],
                           'breaks': []}},
            3: {'supported': True, 'settledBoard': 'unknown', 'chained': [],
                'specials': {'uses': [], 'keeps': [], 'atRisk': [], 'creates': []},
                'shapes': {'opens': [], 'breaks': []}},
            4: {'supported': False, 'missingInput': 'random-conversion'},
        }

        class Sensor:
            def tactical_evidence(self, action, full=True):
                return changes[action]
        rows = [{'action': i, 'specialUse': pair if i == 0 else {'kind': 'none', 'specials': []}} for i in range(5)]
        evidence = {'rows': rows, '_sensor': Sensor()}
        pairs = v223.ready_pairs(evidence)
        self.assertEqual([(p['label'], p['actionIds']) for p in pairs], [('rocket-h@2,2+tnt@2,3', [0])])
        view = [v223.opportunity_view(evidence, i, pairs) for i in range(5)]
        self.assertEqual(view[0], {'cashes': ['rocket-h@2,2+tnt@2,3']})
        self.assertEqual(view[1], {'breaks': ['rocket-h@2,2+tnt@2,3 (spent)'], 'chained': ['tnt@2,3']})
        self.assertEqual(view[2]['breaks'], ['rocket-h@2,2+tnt@2,3 (moved apart)'])
        self.assertEqual(view[2]['creates'], ['rocket-v@5,3'])
        self.assertEqual(view[2]['formsPair'], ['rocket-v@5,3+tnt@4,3'])
        self.assertEqual(view[2]['discoOpens'], [{'colour': 1, 'gap': [0, 2], 'status': 'ready'}])
        self.assertEqual(view[3]['atRisk'], ['rocket-h@2,2+tnt@2,3'])
        self.assertIn('not measured', view[3]['unknown'])
        self.assertEqual(view[4], {'unknown': 'random-conversion'})

    def test_suggestion_review_keeps_suggested_ids_once(self):
        raw = json.dumps({'suggestionReview': [{'actionId': 1, 'assessment': 'a'}, {'actionId': 1, 'assessment': 'b'},
                                               {'actionId': 999, 'assessment': 'c'}, {'actionId': '2'}],
                          'actionId': 1})
        items, coverage = v223.suggestion_review(raw, {1, 2, 3})
        self.assertEqual(items, [{'actionId': 1, 'assessment': 'a'}])
        self.assertEqual(coverage, {'reviewed': 1, 'suggested': 3, 'missing': [2, 3]})
        self.assertEqual(v223.suggestion_review('not json', {1})[1]['missing'], [1])


class Prompts(Setup):
    def test_every_role_sees_move_facts_and_human_tradeoffs(self):
        for role in v223.ROLES:
            body = prompt_module.read_payload(v223.advisor_prompt(role, self.evidence, [TRADEOFF]))
            self.assertEqual(body['MOVE_FACTS']['legend'], v223.FACTS_LEGEND)
            self.assertEqual(body['HUMAN_TRADEOFFS']['strategies'],
                             [{'strategy': 'pair_rule', 'tradeoffs': TRADEOFF['humanTradeoffs']}])
            self.assertEqual([a['actionId'] for a in body['ACTIONS']], list(range(self.n)))
            self.assertTrue(set(m['actionId'] for m in body['MOVE_FACTS']['moves']) <= set(range(self.n)))
        long = prompt_module.read_payload(v223.advisor_prompt('longTerm', self.evidence, [TRADEOFF]))
        self.assertEqual(list(long).index('HUMAN_TRADEOFFS') + 1, list(long).index('STRATEGY_NOTE'))
        self.assertNotIn('HUMAN_TRADEOFFS', prompt_module.read_payload(
            v223.advisor_prompt('shortTerm', self.evidence, [{'id': 's', 'summary': 'r'}])))

    def test_every_move_has_credit_status_and_reach_when_full(self):
        pairs = v223.ready_pairs(self.evidence)
        for index in range(self.n):
            facts = v223.move_facts(self.evidence, index, pairs, full=True)
            self.assertIn(facts['credit']['status'], ('exact', 'atLeast', 'unknown'))
            self.assertIn(facts['reach']['basis'], ('fixed first wave', 'one random realization'))
            self.assertIsInstance(facts['measured'], str)

    def test_suggestions_are_unique_equal_and_unranked(self):
        result = self.case({'shortTerm': Scripted(advice(3, 1)), 'longTerm': Scripted(advice(1, 2)),
                            'player': Scripted(reviewed(2, [1, 2, 3]))}, [TRADEOFF])
        body = prompt_module.read_payload(result['playerInitialPrompt'])
        self.assertTrue(result['playerInitialPrompt'].startswith(v223.PLAYER_TASK))
        moves = body['SUGGESTIONS']['moves']
        self.assertEqual([m['actionId'] for m in moves], [1, 2, 3])
        self.assertEqual(sorted(moves[0]['notes']), ['longTerm', 'shortTerm'])
        self.assertEqual(list(moves[1]['notes']), ['longTerm'])
        for move in moves:
            self.assertEqual(set(move), {'actionId', 'action', 'facts', 'notes'})
            self.assertTrue({'credit', 'reach', 'measured'} <= set(move['facts']))
        self.assertNotIn('ADVICE', body)
        self.assertEqual(list(body).index('SUGGESTIONS') + 1, list(body).index('RETRIEVAL'))
        self.assertEqual(list(body).index('HUMAN_TRADEOFFS') + 1, list(body).index('STRATEGY_CHECKS'))
        self.assertIn('MOVE_FACTS', body)
        self.assertEqual(result['player']['reviewCoverage'], {'reviewed': 3, 'suggested': 3, 'missing': []})
        self.assertEqual(result['chosenFrom'], 'longTerm')


class Flow(Setup):
    def test_unavailable_advisor_and_choice_outside_suggestions(self):
        result = self.case({'shortTerm': Scripted(advice(2)), 'longTerm': Scripted('not json'),
                            'player': Scripted(reviewed(3, [2], [3, 2]))})
        self.assertEqual(result['advisors']['longTerm']['status'], 'invalid-output')
        self.assertEqual(result['advice']['unavailable'], ['longTerm'])
        self.assertEqual([m['actionId'] for m in result['advice']['moves']], [2])
        self.assertEqual(result['chosenFrom'], 'neither')
        self.assertEqual([c['actionId'] for c in result['player']['consideredActions']], [3, 2])

    def test_reuse_only_same_v223_prompt_and_errors_carry_parts(self):
        old = advisors.decide_case(self.evidence, [], [], CaseStore([]), set(), self.parameters,
                                   {'shortTerm': Scripted(advice(1)), 'longTerm': Scripted(advice(2)),
                                    'player': Scripted(player(1))})['advisors']
        short = Scripted(advice(1))
        with self.assertRaises(ModelError) as caught:
            self.case({'shortTerm': short, 'longTerm': Scripted(fail_on={1}), 'player': Scripted(player(1))},
                      previous=old)
        self.assertEqual(len(short.prompts), 1, 'a v2.22 answer is not reused for a v2.23 prompt')
        self.assertIn('MOVE_FACTS', short.prompts[0])
        finished = caught.exception.advisors
        again = Scripted(advice(3))
        result = self.case({'shortTerm': again, 'longTerm': Scripted(advice(2)), 'player': Scripted(player(2))},
                           previous=finished)
        self.assertEqual(again.prompts, [])
        self.assertTrue(result['advisors']['shortTerm']['reused'])

    def test_illegal_player_choice_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.case({'shortTerm': Scripted(advice(1)), 'longTerm': Scripted(advice(2)),
                       'player': Scripted(player(999))})
        self.assertEqual([m['actionId'] for m in caught.exception.advice['moves']], [1, 2])


class Runner(unittest.TestCase):
    def setUp(self):
        self.saved_out = runner.DEFAULT_OUT
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        game = env()
        self.legal = game.legal_actions()
        board = policy.board_fingerprint(game)
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text(json.dumps({'cases': [
            {'id': 'h001', 'episode': EPISODE, 'step': 0, 'level': LEVEL, 'strong': True, 'boardFingerprint': board}]}))
        self.progress = self.root / 'previous' / 'progress.json'
        self.progress.parent.mkdir()
        self.progress.write_text(json.dumps({'best': {'round': 0, 'memory': 'baseline'}}))
        self.out = self.root / 'out'

    def tearDown(self):
        runner.use_flow(advisors, self.saved_out)
        self.tmp.cleanup()

    def restore(self, entry):
        target = states.Target(env(), self.legal[3], {'text': HUMAN_WORDS, 'author': 'human'},
                               {'source': 'human-episode', 'episode': entry['episode'], 'step': entry['step']})
        return target, {'actor': 'human', 'action': self.legal[3], 'rationale': HUMAN_WORDS}

    def args(self):
        return ['--manifest', str(self.manifest), '--progress', str(self.progress), '--out', str(self.out)]

    def test_v223_runner_writes_its_own_records_and_refuses_v222_resume(self):
        models = {'shortTerm': Scripted(advice(3, 1)), 'longTerm': Scripted(advice(2)),
                  'player': Scripted(reviewed(3, [1, 2, 3], [3, 2]))}
        with mock.patch.object(runner, 'restore', self.restore):
            self.assertEqual(runner_v223.main(self.args(), models=models), 0)
        self.assertEqual(runner.build_parser().parse_args([]).out, runner_v223.DEFAULT_OUT)
        self.assertNotEqual(runner_v223.DEFAULT_OUT, self.saved_out)
        record = json.loads((self.out / 'cases' / 'h001.json').read_text())
        self.assertEqual((record['policyId'], record['status'], record['selected']), ('llm-strategy-v2.23', 'answered', True))
        self.assertEqual(record['player']['reviewCoverage']['missing'], [])
        for model in models.values():
            for text in model.prompts:
                self.assertNotIn(HUMAN_WORDS, text)
                self.assertNotIn(EPISODE, text)
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual((summary['policyId'], summary['metrics']['reviewComplete']), ('llm-strategy-v2.23', 1))
        self.assertIn('v2.23 h001 strong True considered True strict True selected True',
                      (self.out / 'run.log').read_text())
        runner.use_flow(advisors, self.saved_out)
        with mock.patch.object(runner, 'restore', self.restore):
            self.assertEqual(runner.main(self.args(), models=models), 2, 'a v2.23 directory is not resumed as v2.22')


if __name__ == '__main__':
    unittest.main()
