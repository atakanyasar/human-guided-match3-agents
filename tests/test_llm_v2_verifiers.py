"""Per-board verification of a strategy's mechanics: visible gravity that enables a disco-ball swap.

Offline. The boards are written into the open area of Kingdom 69 (rows 7-10, columns 0-4; every other
cell is locked, solid or absent there). Each claim of the sensor is compared with the real engine:
refills in ``engine_result`` are distinct unknown colours, so nothing is guessed.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3.helpers import Match3Features
from agents.match3.llm_common import decision_memo as decision_cache
from agents.match3.llm_v2 import policy, tools, verifiers
from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_v2.cases import CaseStore
from agents.match3.llm_v2.strategies import StrategyStore
import llm_v2_learn as learn
import llm_v2_strategy_generator as generator
from test_known_gravity import engine_result
from test_llm_v2_strategy_workflow import GENERATED, strategy

LEVEL = 'royal-kingdom-69'
DISCO = 'visible_gravity_disco'
MOVE = {'type': 'swap', 'from': [10, 0], 'to': [10, 1]}  # makes a vertical match in column 0
BOTTOM = {'type': 'swap', 'from': [9, 2], 'to': [10, 2]}

# Column 0 clears its three lower cells, so the 0 at [7,0] falls to [10,0] and completes 0 0 _ 0 0.
VISIBLE = ((0, 2, 4, 2, 1),
           (1, 4, 2, 1, 4),
           (1, 2, 0, 4, 1),
           (0, 1, 2, 0, 0))
# Row 9 becomes ? 0 _ 0 0: the line needs a 0 as the refill of [9,0].
REFILL = ((2, 4, 1, 2, 4),
          (1, 2, 0, 4, 2),
          (1, 0, 2, 0, 0),
          (4, 1, 4, 2, 1))
# As VISIBLE, but no 0 is next to the gap.
NO_DONOR = VISIBLE[:2] + ((1, 2, 4, 4, 1),) + VISIBLE[3:]
# The disco swap is there already; the other move only clears row 7.
ALREADY = ((1, 1, 2, 4, 2),
           (2, 4, 1, 2, 4),
           (4, 2, 0, 4, 1),
           (0, 0, 2, 0, 0))


def board(rows):
    env = Match3(LEVEL)
    env.reset('verifier-001')
    for offset, row in enumerate(rows):
        env.board[7 + offset][:5] = row
    assert not env.runs(), 'a test board must not start with a match'
    return env


def check(env, action):
    return Match3Features(env).color_ball_setup(action)


def makes_disco(env, action):
    """The engine plays ``action``: legal, and a disco ball exists afterwards."""
    if env.normalize_action(action) not in env.legal_actions():
        return False
    assert env.step(action)['ok']
    return any('color' in row for row in env.specials)


class ColorBallSetup(unittest.TestCase):
    def test_visible_gravity_is_supported_and_the_engine_can_play_the_follow_up(self):
        env = board(VISIBLE)
        before, rng = env.observe(), env.rng.getstate()
        result = check(env, MOVE)
        self.assertEqual((result['status'], result['trigger']['status'], result['effect']['status']),
                         ('supported',) * 3, result)
        found = result['evidence']
        self.assertEqual((found['followupAction'], found['createdAt'], found['dependsOn']), (BOTTOM, [10, 2], []))
        self.assertIn({'at': [10, 0], 'startedAt': [7, 0], 'fell': True}, found['tiles'])
        self.assertEqual(found['availableBefore'], [])
        self.assertEqual((env.observe(), env.rng.getstate()), (before, rng), 'the live game is untouched')
        real, _ = engine_result(env, MOVE)
        self.assertTrue(makes_disco(real, found['followupAction']))
        json.dumps(result)

    def test_sampled_refills_agree_when_they_cause_no_extra_match(self):
        checked = 0
        for seed in range(12):
            real = board(VISIBLE)
            real.rng.seed(seed)
            if real.step(MOVE)['cascades'] == 1:
                checked += 1
                self.assertTrue(makes_disco(real, BOTTOM), seed)
        self.assertGreater(checked, 0)

    def test_one_unknown_refill_is_conditional_and_the_colour_is_listed_not_assumed(self):
        env = board(REFILL)
        result = check(env, MOVE)
        self.assertEqual((result['status'], result['effect']['status']), ('conditional', 'conditional'), result)
        found = result['evidence']
        self.assertEqual(found['dependsOn'], [{'cell': [9, 0], 'needsColour': 0}])
        self.assertNotIn([9, 0], [tile['at'] for tile in found['tiles']], 'a refill is never reported as a visible tile')
        for colour, expected in ((0, True), (1, False)):
            real, _ = engine_result(env, MOVE)
            real.board[9][0] = colour
            with self.subTest(refill=colour):
                self.assertEqual(makes_disco(real, found['followupAction']), expected)

    def test_negative_cases_are_contradicted(self):
        self.assertEqual(check(board(NO_DONOR), MOVE)['status'], 'contradicted')
        last = board(VISIBLE)
        last.moves = 1
        result = check(last, MOVE)
        self.assertEqual((result['status'], result['trigger']['status'], result['effect']['status']),
                         ('contradicted', 'supported', 'contradicted'))
        self.assertIn('last move', result['effect']['detail'])

    def test_swap_that_was_available_before_is_not_credited_to_the_move(self):
        env = board(ALREADY)
        result = check(env, {'type': 'swap', 'from': [7, 2], 'to': [8, 2]})
        self.assertEqual((result['status'], result['evidence']['availableBefore']), ('contradicted', [BOTTOM]), result)
        self.assertIn('already available', result['trigger']['detail'])

    def test_random_effect_is_unknown_and_illegal_actions_are_refused(self):
        env = board(VISIBLE)
        env.specials[7][4] = 'propeller'
        result = check(env, {'type': 'activate', 'at': [7, 4]})
        self.assertEqual((result['status'], result['evidence']['missingInput']), ('unknown', 'propeller-random-target'))
        self.assertNotIn('followupAction', result['evidence'])
        with self.assertRaises(ValueError):
            check(env, {'type': 'swap', 'from': [7, 0], 'to': [7, 1]})


class CitingModel:
    """Chooses one action and cites strategies; not a ``fake`` adapter."""

    def __init__(self, action_id, strategies):
        self.reply = {'actionId': action_id, 'strategies': strategies, 'rationale': 'Scripted choice.',
                      'expectation': {'observable': 'the next swap', 'conditions': 'none'}}

    def config(self):
        return {'adapter': 'scripted-test', 'model': 'scripted', 'timeoutSeconds': 1, 'effort': 'low'}

    def decide(self, prompt_text):
        return {'text': json.dumps(self.reply), 'model': 'scripted', 'durationMs': 1, 'cliDurationMs': None,
                'costUsd': None, 'raw': {}}


class StrategyBinding(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()

    def memory(self, *entries):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return learn._save_memory(Path(directory.name) / 'memory', StrategyStore(list(entries)), CaseStore([]))

    def test_player_sees_per_action_checks_and_unverified_labels(self):
        env = board(VISIBLE)
        memory = self.memory(strategy(id='drop_for_disco', verifier=DISCO), strategy(id='open_gap_first'),
                             strategy(id='future_idea', verifier='not_built_yet'))
        built = policy.build_prompt(env, memory=memory)
        index = env.legal_actions().index(MOVE)
        offered = {s['id']: s['verification'] for s in prompt_module.read_payload(built['prompt'])['STRATEGIES']}
        self.assertEqual((offered['open_gap_first'], offered['future_idea']), ('unverified', 'unverified'))
        [hit] = [item for item in offered['drop_for_disco']['supported'] if item['actionId'] == index]
        self.assertEqual(hit['nextSwap'], BOTTOM)
        self.assertNotIn(index, offered['drop_for_disco']['contradicted'])
        self.assertIn(verifiers.VERIFICATION_TASK, built['prompt'])

        decision = policy.decide(env, model=CitingModel(index, ['drop_for_disco', 'open_gap_first', 'future_idea']),
                                 record=False, memory=memory)
        status = {item['strategy']: item for item in decision['strategyVerification']}
        self.assertEqual({k: v['status'] for k, v in status.items()},
                         {'drop_for_disco': 'supported', 'open_gap_first': 'unverified', 'future_idea': 'unverified'})
        self.assertEqual(status['drop_for_disco']['evidence']['followupAction'], BOTTOM)
        self.assertIn('not_built_yet', status['future_idea']['reason'])

    def test_conditional_board_names_the_refill_in_the_prompt(self):
        env = board(REFILL)
        built = policy.build_prompt(env, memory=self.memory(strategy(verifier=DISCO)))
        [offered] = prompt_module.read_payload(built['prompt'])['STRATEGIES']
        index = env.legal_actions().index(MOVE)
        [hit] = [item for item in offered['verification']['conditional'] if item['actionId'] == index]
        self.assertEqual(hit['needsRefill'], [{'cell': [9, 0], 'needsColour': 0}])
        self.assertNotIn(index, [item['actionId'] for item in offered['verification']['supported']])

    def test_every_registered_strategy_can_be_offered_and_supported_ones_go_first(self):
        parameters = policy.load_parameters()
        limit = int(parameters['thresholds']['strategy_limit'])
        store = StrategyStore([strategy(id=f'idea_{i}') for i in range(limit + 2)]
                              + [strategy(id='drop_for_disco', verifier=DISCO)])
        evidence = tools.collect(board(VISIBLE), parameters)
        seen = set()
        for draw in range(40):
            summaries, _ = policy.strategy_context({**evidence, 'tieBreakSeed': f'board-{draw}'}, store, CaseStore([]),
                                                   parameters)
            self.assertEqual(len(summaries), limit)
            self.assertIn('drop_for_disco', [s['id'] for s in summaries])
            seen |= {s['id'] for s in summaries}
        self.assertEqual(seen, {s['id'] for s in store.strategies()}, 'no hypothesis is starved')

    def test_verifier_field_is_checked_and_does_not_survive_new_text(self):
        with self.assertRaises(ValueError):
            StrategyStore([strategy(verifier='not an id')])
        store = StrategyStore([strategy(verifier=DISCO)])
        linked = store.revise('open_gap_first', rationale='r', date='2026-12-12')
        self.assertEqual(linked['verifier'], DISCO)
        rewritten = store.revise('open_gap_first', rationale='r', date='2026-12-12', summary='Another rule.')
        self.assertNotIn('verifier', rewritten)

    def test_reviewer_sees_every_verifier_for_the_compared_actions(self):
        evidence = tools.collect(board(VISIBLE), policy.load_parameters())
        index = next(i for i, row in enumerate(evidence['rows']) if row['action'] == MOVE)
        view = verifiers.review_view(evidence, [strategy(), strategy(id='bound', verifier=DISCO)], [index])
        self.assertEqual(view['strategies'], {'open_gap_first': 'unverified', 'bound': DISCO})
        [item] = view['verifiers']
        self.assertEqual((item['id'], item['actions'][0]['status']), (DISCO, 'supported'))

    def test_generator_binds_only_known_verifiers_and_requests_a_missing_check(self):
        bound = generator.parse({**GENERATED, 'verifier': DISCO})
        self.assertEqual((bound['verifier'], generator.parse(bound)), (DISCO, bound))
        proposal = {'kind': 'propose-strategy', 'strategy': 'x'}
        self.assertEqual(generator.apply_to_proposal(dict(proposal), bound)['verifier'], DISCO)
        invented = generator.parse({**GENERATED, 'verifier': 'invented_check'})
        self.assertIsNone(invented['verifier'])
        self.assertNotIn('verifier', generator.apply_to_proposal(dict(proposal), invented))

        env = board(VISIBLE)
        evidence = tools.collect(env, policy.load_parameters())
        for part, requested in ((bound, False), (invented, True)):
            review = generator.link({'proposal': proposal, generator.KEY: deepcopy(part)}, evidence, env)
            self.assertEqual(bool(review[generator.KEY]['missingMeasurement']), requested)


if __name__ == '__main__':
    unittest.main()
