"""Original level Birdhouse Ridge: layout, fixed opening, vase hopper, ridge rocket, reachability and selection."""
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

LEVEL = 'birdhouse-ridge'
ROWS = ('.....DHH', '.....DDH', 'VVV.DDCD', 'VVV.DCDD', 'VVV.CDDD', 'BRBGBRRG', 'YBBRYGBR', 'BRYGBBYB')
COLORS = {'R': 0, 'Y': 1, 'G': 2, 'B': 4}
ITEMS = {'V': ('vase', 1), 'H': ('birdhouse', 1), 'C': ('crate', 2), 'D': ('crate', 1)}
GOALS = {'crate': 15, 'vase': 9, 'owl': 8}


def swap(a, b):
    return {'type': 'swap', 'from': a, 'to': b}


VASES_NOW = swap([5, 1], [6, 1])     # row 5 under the hopper: three vases
RIDGE_NOW = swap([5, 7], [6, 7])     # row 5 under the ridge: three crates
ROCKET = swap([6, 6], [7, 6])        # row 7 four: vertical rocket under the birdhouse column
OPENING = (
    VASES_NOW, RIDGE_NOW, ROCKET,
    swap([5, 0], [5, 1]),                        # 2x2 propeller under the hopper
    swap([6, 0], [6, 1]),                        # column 0 three: one vase
    swap([5, 0], [6, 0]), swap([6, 0], [7, 0]),  # row 6 three: nothing
    swap([7, 6], [7, 7]),                        # row 7 three: nothing
)


def fresh(seed):
    env = Match3(LEVEL)
    env.reset(seed)
    return env


def layers(env, r, c):
    return env.obstacles[r][c] or 0


class BirdhouseRidge(unittest.TestCase):
    def test_layout_goals_and_palette(self):
        env = fresh('layout')
        self.assertEqual((env.size, env.height, env.moves, env.tile_colors), (8, 8, 20, (0, 1, 2, 4)))
        self.assertEqual(env.goal_targets, GOALS)
        self.assertEqual(env.metadata['levelName'], 'Birdhouse Ridge')
        self.assertEqual(tuple(read_reference(LEVEL)['layoutRows']), ROWS)
        self.assertEqual(sum(row.count('V') for row in ROWS), GOALS['vase'])
        self.assertEqual(sum(row.count(code) for row in ROWS for code in 'CD'), GOALS['crate'])
        for r, row in enumerate(ROWS):
            for c, code in enumerate(row):
                with self.subTest(cell=(r, c)):
                    self.assertEqual((r, c) in env.absent, code == '.')
                    self.assertEqual((env.obstacle_types[r][c], env.obstacles[r][c]), ITEMS.get(code, (None, None)))
                    if code in COLORS:
                        self.assertEqual(env.board[r][c], COLORS[code])

    def test_opening_is_the_same_for_every_seed(self):
        expected = sorted(repr(canonical_action(a)) for a in OPENING)
        self.assertEqual(len(expected), 8)
        for seed in ('birdhouse-ridge-001', 'birdhouse-ridge-002', 'other'):
            env = fresh(seed)
            self.assertFalse(env.runs(), 'no match before the first move')
            self.assertEqual(sorted(repr(a) for a in env.legal_actions()), expected)

    def test_vases_fall_into_reach(self):
        for seed in ('route-1', 'route-2', 'route-3'):
            env = fresh(seed)
            self.assertTrue(env.step(VASES_NOW)['ok'])
            self.assertGreaterEqual(env.goal_cleared['vase'], 3, seed)
            # The vases above drop toward the band (one falls into row 5 when no cascade intervenes).
            self.assertTrue(any(env.obstacle_types[r][c] == 'vase' for r in range(4, 8) for c in range(3)), seed)

    def test_ridge_now_versus_rocket_later(self):
        for seed in ('route-1', 'route-2', 'route-3'):
            env = fresh(seed)
            self.assertTrue(env.step(RIDGE_NOW)['ok'])
            self.assertEqual([layers(env, 4, c) for c in (5, 6, 7)], [0, 0, 0])

            env = fresh(seed)
            self.assertTrue(env.step(ROCKET)['ok'])
            self.assertEqual(env.specials[7][6], 'rocket-v', seed)
            self.assertEqual(env.goal_cleared['owl'], 0)
            self.assertTrue(env.step({'type': 'activate', 'at': [7, 6]})['ok'])
            self.assertGreaterEqual(env.goal_cleared['owl'], 1, seed)
            self.assertEqual(env.obstacle_types[0][6], 'birdhouse')
            self.assertLess(layers(env, 2, 6), 2)

    def test_engine_play_can_clear_every_goal(self):
        """Reachability only: the move budget is raised, so this says nothing about difficulty."""
        for seed in ('reach-1', 'reach-2', 'reach-3'):
            env, pick = fresh(seed), random.Random(seed)
            env.moves = 3000
            while env.status == 'playing':
                self.assertTrue(env.step(pick.choice(env.legal_actions()))['ok'])
            self.assertEqual((env.status, env.goal_cleared), ('won', GOALS), seed)

    def test_level_is_selectable(self):
        self.assertIn(LEVEL, evaluate.LEVELS)
        self.assertIn('<option value="birdhouse-ridge">Birdhouse Ridge</option>',
                      (ROOT / 'match3' / 'index.html').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
