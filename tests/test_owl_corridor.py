"""Original level Owl Corridor: layout, fixed opening, wall and owl routes, reachability and selection."""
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

LEVEL = 'owl-corridor'
ROWS = ('VVDBRYDVV', 'VHDYBBDHV', 'DDCBBGCDD', 'VVDGGBDVV', '.HDBBYDH.', '..CYGBC..', '...BRY...', '...YGB...')
COLORS = {'R': 0, 'Y': 1, 'G': 2, 'B': 4}
ITEMS = {'V': ('vase', 1), 'H': ('birdhouse', 1), 'C': ('crate', 2), 'D': ('crate', 1)}
GOALS = {'crate': 16, 'vase': 10, 'owl': 10}
BIRDHOUSES = ((1, 1), (4, 1), (1, 7), (4, 7))


def swap(a, b):
    return {'type': 'swap', 'from': a, 'to': b}


ROCKET = swap([3, 4], [3, 5])        # column-4 four: the rocket drops into the birdhouse row
DOUBLE = swap([2, 5], [3, 5])        # rows 2 and 3 at once: four wall hits
LEFT_WALL = swap([1, 3], [1, 4])     # column 3 three: three left wall hits
OPENING = (
    ROCKET, DOUBLE, LEFT_WALL,
    swap([2, 4], [2, 5]), swap([4, 4], [4, 5]),     # column 5 threes: right wall
    swap([0, 3], [1, 3]),                           # row 1 line with a 2x2: propeller
    swap([1, 3], [2, 3]), swap([1, 5], [2, 5]),     # row 1 / row 2 threes
    swap([3, 5], [4, 5]), swap([4, 5], [5, 5]),     # row 4 threes
    swap([0, 3], [0, 4]), swap([3, 4], [4, 4]),     # column 4 threes that hit nothing
)


def fresh(seed):
    env = Match3(LEVEL)
    env.reset(seed)
    return env


def layers(env, r, c):
    return env.obstacles[r][c] or 0


class OwlCorridor(unittest.TestCase):
    def test_layout_goals_and_palette(self):
        env = fresh('layout')
        self.assertEqual((env.size, env.height, env.moves, env.tile_colors), (9, 8, 15, (0, 1, 2, 4)))
        self.assertEqual(env.goal_targets, GOALS)
        self.assertEqual(env.metadata['levelName'], 'Owl Corridor')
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
        self.assertEqual(len(expected), 12)
        for seed in ('owl-corridor-001', 'owl-corridor-002', 'other'):
            env = fresh(seed)
            self.assertFalse(env.runs(), 'no match before the first move')
            self.assertEqual(sorted(repr(a) for a in env.legal_actions()), expected)

    def test_rocket_reaches_both_birdhouse_rows(self):
        for seed in ('route-1', 'route-2', 'route-3'):
            env = fresh(seed)
            result = env.step(ROCKET)
            self.assertTrue(result['ok'])
            self.assertEqual(env.specials[4][4], 'rocket-h', seed)
            self.assertEqual(env.goal_cleared['owl'], 0)
            self.assertTrue(env.step({'type': 'activate', 'at': [4, 4]})['ok'])
            self.assertGreaterEqual(env.goal_cleared['owl'], 2, seed)
            self.assertEqual((layers(env, 4, 2), layers(env, 4, 6)), (0, 0))

    def test_wall_moves_hit_crates_now(self):
        for seed in ('route-1', 'route-2', 'route-3'):
            env = fresh(seed)
            self.assertTrue(env.step(DOUBLE)['ok'])
            self.assertEqual((layers(env, 3, 2), layers(env, 3, 6)), (0, 0))
            self.assertLess(layers(env, 2, 2), 2)
            self.assertLess(layers(env, 2, 6), 2)

            env = fresh(seed)
            self.assertTrue(env.step(LEFT_WALL)['ok'])
            self.assertEqual((layers(env, 0, 2), layers(env, 1, 2)), (0, 0))
            self.assertLess(layers(env, 2, 2), 2)

    def test_birdhouses_stay_and_release_an_owl_per_hit(self):
        env = fresh('items')
        before = 0
        for _ in range(2):
            env.specials[4][4] = 'rocket-h'
            self.assertTrue(env.step({'type': 'activate', 'at': [4, 4]})['ok'])
            self.assertGreaterEqual(env.goal_cleared['owl'], before + 2)
            before = env.goal_cleared['owl']
            for r, c in BIRDHOUSES:
                self.assertEqual(env.obstacle_types[r][c], 'birdhouse')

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
        self.assertIn('<option value="owl-corridor">Owl Corridor</option>',
                      (ROOT / 'match3' / 'index.html').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
