"""Known-gravity projection for turtle / grouped-column boards (Kingdom 64)."""
from collections import defaultdict
from copy import deepcopy
from itertools import count
import json
import unittest

from match3 import Match3
from agents.match3.helpers import Match3Features


def kingdom64():
    env = Match3('royal-kingdom-64')
    env.reset('pilot-001')
    return env


def engine_result(env, action):
    """The real engine step with distinct refills that can never match (no sampled colours)."""
    real = deepcopy(env)
    refill = count(-1, -1)
    real.random_color = lambda: next(refill)
    real.fresh = lambda: None
    real.collected = defaultdict(int, enumerate(real.collected))
    result = real.step(action)
    assert result['ok'], result
    return real, result


def known(board):
    return [[None if v is None or v < 0 else v for v in row] for row in board]


def turtles(env):
    return {(r, c) for r, row in enumerate(env.turtles) for c, v in enumerate(row) if v}


class KnownGravity(unittest.TestCase):
    def test_every_plain_move_matches_the_engine(self):
        env = kingdom64()
        sensor = Match3Features(env)
        before, rng = env.observe(), env.rng.getstate()
        self.assertTrue(env.legal_actions())
        for action in env.legal_actions():
            with self.subTest(action=action):
                old = sensor.structural_setup_context(action)
                self.assertEqual((old['supported'], 'projection' in old), (False, False), 'frozen answer unchanged')
                context = sensor.known_gravity_context(action)
                self.assertTrue(context['supported'], context)
                real, result = engine_result(env, action)
                self.assertEqual(context['knownBoard'], known(real.board))
                self.assertEqual(context['specials'], real.specials)
                self.assertEqual(context['knownCascadeWaves'], result['cascades'])
                moved = {tuple(m['from']): tuple(m['to']) for m in context['tileMovements']}
                self.assertEqual(len(moved), len(context['tileMovements']), 'each item moves once')
                self.assertTrue(turtles(real) <= {moved.get(t, t) for t in turtles(env)})
                json.dumps(context)
        self.assertEqual((env.observe(), env.rng.getstate()), (before, rng), 'the live game is untouched')

    def test_sampled_refills_agree_when_they_cause_no_extra_cascade(self):
        env = kingdom64()
        sensor, checked = Match3Features(env), 0
        for action in env.legal_actions():
            context = sensor.known_gravity_context(action)
            real = deepcopy(env)
            result = real.step(action)
            if context['knownCascadeWaves'] != 1 or result['cascades'] != 1 or result['reshuffled']:
                continue
            checked += 1
            for r, row in enumerate(context['knownBoard']):
                for c, value in enumerate(row):
                    if value is not None:
                        self.assertEqual(value, real.board[r][c], (action, r, c))
        self.assertGreater(checked, 0)

    def test_blast_shrinks_columns_and_moves_turtles_like_the_engine(self):
        env = kingdom64()
        env.obstacles[10][8] = env.obstacle_types[10][8] = None
        env.board[10][8], env.specials[10][8] = 0, 'rocket-v'
        action = {'type': 'activate', 'at': [10, 8]}
        context = Match3Features(env).known_gravity_context(action)
        real, _ = engine_result(env, action)
        self.assertTrue(context['supported'])
        self.assertIn([10, 8], context['removedCells'])
        self.assertEqual(context['knownBoard'], known(real.board))
        moved = {tuple(m['from']): tuple(m['to']) for m in context['tileMovements']}
        self.assertEqual({moved.get(t, t) for t in turtles(env)}, turtles(real))

        env = kingdom64()  # a rocket across the top row hits every column group once
        lane = next(c for c in range(env.size) if not env.locked(0, c) and env.board[0][c] is not None)
        env.specials[0][lane] = 'rocket-h'
        action = {'type': 'activate', 'at': [0, lane]}
        context = Match3Features(env).known_gravity_context(action)
        real, _ = engine_result(env, action)
        self.assertLess(sum(map(len, real.columns.values())), sum(map(len, env.columns.values())))
        self.assertEqual(context['knownBoard'], known(real.board))

    def test_random_effects_stay_unsupported_with_the_exact_missing_input(self):
        for kind, missing in (('propeller', 'propeller-random-target'), ('color', 'light-ball-effect')):
            env = kingdom64()
            lane = next(c for c in range(env.size) if not env.locked(0, c) and env.board[0][c] is not None)
            env.specials[0][lane] = kind
            context = Match3Features(env).known_gravity_context({'type': 'activate', 'at': [0, lane]})
            self.assertEqual((context['supported'], context['missingInput']), (False, missing))
            self.assertNotIn('knownBoard', context)

    def test_other_boards_return_the_existing_context(self):
        env = Match3('royal-kingdom-48')
        env.reset('known-gravity')
        sensor = Match3Features(env)
        for action in env.legal_actions()[:5]:
            self.assertEqual(sensor.known_gravity_context(action), sensor.structural_setup_context(action))


if __name__ == '__main__':
    unittest.main()
