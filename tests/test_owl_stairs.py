"""User layout Owl Stairs: transcribed layout, fixed opening, reachability and level selection."""
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from level_loader import read_reference
from match3 import Match3, canonical_action
import evaluate

LEVEL = 'owl-stairs'
ROWS = ('.VVVVVBYR', '.VVVVVRBR', '.VVVVVRBB', '..VVVVBYG', '...VVVBBY', '...DDDGBG', '..DDDDGYG',
        'HDDDDDYYB', 'HDDDDDRBG', 'HDDDDDRBR', 'HHHH.....')
COLORS = {'R': 0, 'Y': 1, 'G': 2, 'B': 4}
ITEMS = {'V': ('vase', 1), 'D': ('stone', 1), 'H': ('birdhouse', 1)}
GOALS = {'stone': 22, 'vase': 22, 'owl': 35}


def swap(a, b):
    return {'type': 'swap', 'from': a, 'to': b}


LIGHT_BALL = swap([3, 6], [3, 7])   # column 7 rows 1-5: five blue
OPENING = (
    LIGHT_BALL,
    swap([0, 6], [0, 7]), swap([2, 6], [2, 7]), swap([5, 6], [5, 7]), swap([7, 7], [7, 8]),
    swap([2, 6], [3, 6]), swap([2, 7], [3, 7]), swap([3, 7], [4, 7]), swap([3, 8], [4, 8]),
    swap([7, 8], [8, 8]),
)


def fresh(seed):
    env = Match3(LEVEL)
    env.reset(seed)
    return env


class OwlStairs(unittest.TestCase):
    def test_layout_goals_and_palette(self):
        env = fresh('layout')
        self.assertEqual((env.size, env.height, env.moves, env.tile_colors), (9, 11, 26, (0, 1, 2, 4)))
        self.assertEqual(env.goal_targets, GOALS)
        self.assertEqual(env.metadata['levelName'], 'Owl Stairs · user layout')
        self.assertEqual(tuple(read_reference(LEVEL)['layoutRows']), ROWS)
        self.assertEqual(sum(row.count('V') for row in ROWS), GOALS['vase'])
        self.assertEqual(sum(row.count('D') for row in ROWS), GOALS['stone'])
        self.assertEqual(sum(row.count('H') for row in ROWS), 7)
        for r, row in enumerate(ROWS):
            for c, code in enumerate(row):
                with self.subTest(cell=(r, c)):
                    self.assertEqual((r, c) in env.absent, code == '.')
                    self.assertEqual((env.obstacle_types[r][c], env.obstacles[r][c]), ITEMS.get(code, (None, None)))
                    if code in COLORS:
                        self.assertEqual(env.board[r][c], COLORS[code])

    def test_opening_is_the_same_for_every_seed(self):
        expected = sorted(repr(canonical_action(a)) for a in OPENING)
        self.assertEqual(len(expected), 10)
        for seed in ('owl-stairs-001', 'owl-stairs-002', 'other'):
            env = fresh(seed)
            self.assertFalse(env.runs(), 'no match before the first move')
            self.assertEqual(sorted(repr(a) for a in env.legal_actions()), expected)

    def test_five_in_column_makes_a_light_ball(self):
        env = fresh('route')
        result = env.step(LIGHT_BALL)
        self.assertTrue(result['ok'])
        self.assertTrue(any(env.specials[r][7] == 'color' for r in range(10)))

    def test_matches_do_not_hit_metal_boxes(self):
        env = fresh('metal')
        self.assertTrue(env.step(swap([5, 6], [5, 7]))['ok'])   # green three next to the box at [5,5]
        self.assertEqual((env.obstacle_types[5][5], env.obstacles[5][5]), ('stone', 1))
        self.assertEqual(env.goal_cleared['stone'], 0)

    def test_engine_play_can_clear_every_goal(self):
        """Reachability only: the move budget is raised, so this says nothing about difficulty."""
        for seed in ('reach-1', 'reach-2'):
            env, pick = fresh(seed), random.Random(seed)
            env.moves = 5000
            while env.status == 'playing':
                self.assertTrue(env.step(pick.choice(env.legal_actions()))['ok'])
            self.assertEqual((env.status, env.goal_cleared), ('won', GOALS), seed)

    def test_level_is_selectable(self):
        self.assertIn(LEVEL, evaluate.LEVELS)
        self.assertIn('<option value="owl-stairs">Owl Stairs · user layout</option>',
                      (ROOT / 'match3' / 'index.html').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
