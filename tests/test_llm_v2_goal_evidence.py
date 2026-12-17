"""Every guaranteed goal credit reaches the V2 prompts, as facts in scan order and never as a ranking.

Reproduces a Locked Aqueduct position with four moves left: the only listed move that
clears a goal item is tagged ``move`` and has a low internal score, so a score-ordered
prompt once showed no credit for it. The board is written out here; no game log is read.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3.llm_v2 import policy, tools
from agents.match3.llm_v2 import prompt as prompt_module
import llm_v2_paired as paired

# Digits are tile colours, V is a vase, '.' is no cell.
BOARD = ('..40221..', '.4420404.', '011211004', '142404122', '020442404', '..21241..', '.114.002.', '0204.0411',
         'V041.VVVV')
IVY = ((6, 7), (7, 6), (7, 7), (8, 8))
CLEARED = {'vase': 13, 'ivy': 20, 'crate': 8, 'stone': 1}
VASE_MOVE = {'type': 'swap', 'from': [7, 1], 'to': [8, 1]}  # 0-0-0 at [7,0]-[7,2], beside the vase at [8,0]


def aqueduct():
    env = Match3('locked-aqueduct')
    env.reset('goal-evidence-001')
    for r, row in enumerate(BOARD):
        for c, code in enumerate(row):
            assert ((r, c) in env.absent) == (code == '.')
            env.board[r][c] = int(code) if code.isdigit() else None
            env.obstacles[r][c], env.obstacle_types[r][c] = (1, 'vase') if code == 'V' else (None, None)
            env.specials[r][c] = env.chains[r][c] = None
            env.grass[r][c] = 1 if (r, c) in IVY else None
    env.goal_cleared.update(CLEARED)
    env.crates_cleared, env.moves = CLEARED['crate'], 4
    return env


def effect(first, cascade=None, *, certainty='exact', remaining=3):
    """A ``goal-effect-v1`` result, as far as the compact views read it."""
    return {'activeGoals': [{'type': 'vase', 'remaining': remaining}, {'type': 'ivy', 'remaining': remaining}],
            'firstWave': {'certainty': certainty, 'goalDelta': first},
            'knownCascade': {'certainty': 'unknown' if first is None else 'at-least',
                             'goalDelta': first if cascade is None else cascade}}


class Effects:
    def __init__(self, effects):
        self.effects = effects

    def goal_effect(self, action):
        return self.effects[action]


def leaders(*effects, **options):
    return tools.goal_leaders({'rows': [{'action': i} for i in range(len(effects))], '_sensor': Effects(effects)},
                              **options)


class AqueductReplay(unittest.TestCase):
    def setUp(self):
        self.env = aqueduct()
        self.built = policy.build_prompt(self.env)
        self.payload = prompt_module.read_payload(self.built['prompt'])
        self.index = self.env.legal_actions().index(VASE_MOVE)

    def test_position_has_the_sensor_gap(self):
        evidence = self.built['evidence']
        self.assertEqual((len(evidence['rows']), self.index), (18, 16))
        self.assertNotIn(self.index, evidence['candidateOrder'])
        row = evidence['rows'][self.index]
        self.assertEqual((row['tag'], row['detectors']['immediate_effect']['signals']['obstacleFinishes']), ('move', 0))

    def test_direct_vase_credit_is_visible_at_its_scan_position(self):
        listed = self.payload['ACTIONS'][self.index]
        self.assertEqual((listed['actionId'], listed['action'], listed['goalNow']),
                         (self.index, VASE_MOVE, {'vase': 1}))


class PlayerOwnsTheDecision(unittest.TestCase):
    def test_no_section_or_flag_ranks_or_names_a_best_move(self):
        for text in (policy.build_prompt(aqueduct())['prompt'],
                     paired.make_render(self.base())(None, [], rounds_left=1, items_per_round=4, retrieved=None)):
            for word in ('BEST_', 'SHORTLIST', 'shortlisted', 'bestFinish', '"score"'):
                self.assertNotIn(word, text)
        for text in (prompt_module.TASK, paired.NEUTRAL_TASK, policy.RULES_DIGEST):  # learned advice may say "best"
            for word in ('strongest', 'best action', 'best alternative', 'ranks'):
                self.assertNotIn(word, text)

    def base(self):
        env = aqueduct()
        return paired.neutral_base(env, tools.collect(env, policy.load_parameters()))

    def test_internal_scores_cannot_change_the_facts_or_their_order(self):
        def facts(parameters):
            payload = prompt_module.read_payload(policy.build_prompt(aqueduct(), parameters)['prompt'])
            return payload['ACTIONS'], payload.get('TACTICS')
        plain, reversed_scores = policy.load_parameters(), policy.load_parameters()
        reversed_scores['weights'] = {k: -v for k, v in reversed_scores['weights'].items()}
        reversed_scores['thresholds']['candidate_limit'] = 1
        self.assertEqual(facts(plain), facts(reversed_scores))
        self.assertEqual([item['actionId'] for item in facts(plain)[0]], list(range(18)))
        self.assertEqual([item['actionId'] for item in self.base()['ACTIONS']], list(range(18)))

    def test_requested_details_carry_no_verdicts_but_the_internal_evidence_keeps_them(self):
        evidence = tools.collect(aqueduct(), policy.load_parameters())
        ids = list(range(len(evidence['rows'])))
        for view in (tools.player_details, paired.neutral_details):
            details, _ = view(evidence, ids, limit=99)
            self.assertEqual([d['actionId'] for d in details], ids)
            for key in tools.VERDICT_KEYS | {'bestFinishNowActionId', 'reviewFinishNow'}:
                self.assertNotIn(f'"{key}"', json.dumps(details))
        self.assertIn('prepareVsImmediate', tools.action_detail(evidence, 0)['rocketPlan'])

    def test_tasks_go_from_memory_checks_to_facts_to_missing_facts_to_a_tie(self):
        for task, key in ((prompt_module.TASK, 'STRATEGIES'), (paired.NEUTRAL_TASK, 'STRATEGY_MEMORY')):
            steps = [task.index(text) for text in (prompt_module.OWNER_TASK, prompt_module.strategy_task(key),
                                                   prompt_module.COMPARE_TASK, '{"request":', prompt_module.TIE_TASK)]
            self.assertEqual(steps, sorted(steps))
            self.assertNotIn('still leave the choice uncertain or tied', task)
            self.assertIn('"missingMeasurement"', task)
            self.assertNotIn('Consult every', task)

    def test_facts_come_before_memory_in_both_payloads(self):
        arm = paired.make_render(self.base())(None, [], rounds_left=1, items_per_round=4, retrieved=None)
        for text, memory in ((policy.build_prompt(aqueduct())['prompt'], 'STRATEGIES'), (arm, 'STRATEGY_MEMORY')):
            self.assertEqual(list(prompt_module.read_payload(text))[-2:], [memory, 'RETRIEVAL'])


class EveryCreditIsVisible(unittest.TestCase):
    def test_no_guaranteed_or_random_credit_is_hidden_and_the_game_is_untouched(self):
        for name in ('royal-kingdom-48', 'royal-kingdom-69', 'locked-aqueduct'):
            env = Match3(name)
            env.reset('goal-evidence-002')
            before, rng = env.observe(), env.rng.getstate()
            parameters = policy.load_parameters()
            parameters['thresholds']['candidate_limit'] = 1
            built = policy.build_prompt(env, parameters)
            payload, evidence = prompt_module.read_payload(built['prompt']), built['evidence']
            self.assertEqual((before, rng), (env.observe(), env.rng.getstate()))
            for index, item in enumerate(payload['ACTIONS']):
                with self.subTest(level=name, action=index):
                    shown = {k: v for k, v in item.items() if k.startswith('goal')}
                    self.assertEqual((item['actionId'], shown), (index, tools.goal_view(evidence, index)))


class GoalLeaders(unittest.TestCase):
    def test_direct_credit_comes_before_a_larger_cascade(self):
        ranked = leaders(effect({'vase': 0, 'ivy': 0}), effect({'vase': 0, 'ivy': 0}, {'vase': 3, 'ivy': 0}),
                         effect({'vase': 1, 'ivy': 0}), effect({'vase': 1, 'ivy': 0}, {'vase': 1, 'ivy': 1}),
                         effect({'vase': 1, 'ivy': 1}, certainty='at-least'))
        self.assertEqual([item['actionId'] for item in ranked], [4, 3, 2, 1])
        self.assertEqual(ranked[0], {'actionId': 4, 'goalNowAtLeast': {'vase': 1, 'ivy': 1}})
        self.assertEqual(ranked[3], {'actionId': 1, 'goalNow': {}, 'goalCascadeAtLeast': {'vase': 3}})

    def test_limit_surplus_and_unknown_credit(self):
        one = effect({'vase': 1, 'ivy': 0})
        self.assertEqual(len(leaders(*[one] * 9)), tools.MAX_GOAL_LEADERS)
        self.assertEqual(leaders(effect(None, certainty='unknown')), [])
        surplus = effect({'vase': 5, 'ivy': 0}, remaining=1)
        both = effect({'vase': 1, 'ivy': 1}, remaining=1)
        self.assertEqual([item['actionId'] for item in leaders(surplus, both)], [1, 0])


class BestFinish(unittest.TestCase):
    def test_a_real_estimate_is_still_named(self):
        rows = [{'detectors': {'immediate_effect': {'signals': {'obstacleFinishes': n}}},
                 'rocketPlan': {'createsRocketNow': False}} for n in (0, 2, 1)]
        self.assertEqual(tools._finish_now_comparison(rows, 4), {'actionId': 1, 'estimatedFinishes': 2})
        self.assertIsNone(tools._finish_now_comparison(rows[:1], 4))


if __name__ == '__main__':
    unittest.main()
