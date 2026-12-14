"""Original level Locked Aqueduct: layout, fixed opening, gates, reachable pockets and level selection."""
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

LEVEL = 'locked-aqueduct'
ROWS = ('..YBRGY..', '.IGRGYBI.', 'WIBGYBRIW', 'WCGYRGBCW', 'WCRRYRGCW', '..CCSCC..', '.III.III.', 'VIIV.VIIV',
        'WVVW.WVVW')
COLORS = {'R': 0, 'Y': 1, 'G': 2, 'B': 4}
ITEMS = {'V': ('vase', 1), 'W': ('vase', 1), 'C': ('crate', 2), 'S': ('stone', 2)}
GOALS = {'vase': 18, 'ivy': 24, 'crate': 8, 'stone': 1}


def swap(a, b):
    return {'type': 'swap', 'from': a, 'to': b}


LEFT, RIGHT = swap([2, 2], [2, 3]), swap([2, 5], [2, 6])
GATE, ROCKET = swap([4, 4], [4, 5]), swap([3, 4], [4, 4])
OPENING = (LEFT, RIGHT, GATE, ROCKET, swap([1, 3], [2, 3]), swap([3, 3], [3, 4]))


def fresh(seed):
    env = Match3(LEVEL)
    env.reset(seed)
    return env


class LockedAqueduct(unittest.TestCase):
    def test_layout_goals_and_palette(self):
        env = fresh('layout')
        self.assertEqual((env.size, env.height, env.moves, env.tile_colors), (9, 9, 25, (0, 1, 2, 4)))
        self.assertEqual(env.goal_targets, GOALS)
        self.assertEqual(env.metadata['levelName'], 'Locked Aqueduct')
        self.assertEqual(tuple(read_reference(LEVEL)['layoutRows']), ROWS)
        self.assertEqual(sum(row.count(code) for row in ROWS for code in 'VW'), GOALS['vase'])
        self.assertEqual(sum(row.count(code) for row in ROWS for code in 'IW'), GOALS['ivy'])
        for r, row in enumerate(ROWS):
            for c, code in enumerate(row):
                with self.subTest(cell=(r, c)):
                    self.assertEqual((r, c) in env.absent, code == '.')
                    self.assertEqual((env.obstacle_types[r][c], env.obstacles[r][c]), ITEMS.get(code, (None, None)))
                    self.assertEqual(bool(env.grass[r][c]), code in 'IW')
                    if code in COLORS:
                        self.assertEqual(env.board[r][c], COLORS[code])
                    elif code == 'I':
                        self.assertIn(env.board[r][c], env.tile_colors)

    def test_opening_is_the_same_for_every_seed(self):
        for seed in ('locked-aqueduct-001', 'locked-aqueduct-002', 'other'):
            env = fresh(seed)
            self.assertFalse(env.runs(), 'no match before the first move')
            self.assertCountEqual([repr(a) for a in env.legal_actions()],
                                  [repr(canonical_action(a)) for a in OPENING])

    def test_openings_start_different_routes(self):
        """Opened ivy and damaged crates; a cascade may add to them but never undoes them."""
        for action, ivy, crates in ((LEFT, [(1, 1), (2, 1)], [(3, 1)]), (RIGHT, [(1, 7), (2, 7)], [(3, 7)]),
                                    (GATE, [], [(4, 1), (5, 2), (5, 3)]),
                                    (ROCKET, [], [(4, 1), (5, 2), (5, 3), (5, 5)])):
            env = fresh('routes')
            result = env.step(action)
            self.assertTrue(result['ok'])
            for r, c in ivy:
                self.assertFalse(env.grass[r][c], (action, r, c))
            for r, c in crates:
                self.assertLess(env.obstacles[r][c] or 0, 2, (action, r, c))
            if action is ROCKET:
                self.assertGreaterEqual(result['created'], 1)

    def test_stone_takes_one_layer_per_blast(self):
        env = fresh('items')
        self.assertFalse(env.match_damageable(5, 4))
        for left in (1, None):
            env.specials[4][4] = 'rocket-v'
            self.assertTrue(env.step({'type': 'activate', 'at': [4, 4]})['ok'])
            self.assertEqual(env.obstacles[5][4], left)

    def test_engine_play_can_clear_every_pocket(self):
        """Reachability only: the move budget is raised, so this says nothing about difficulty."""
        for seed in ('reach-1', 'reach-2', 'reach-3'):
            env, pick = fresh(seed), random.Random(seed)
            env.moves = 3000
            while env.status == 'playing':
                self.assertTrue(env.step(pick.choice(env.legal_actions()))['ok'])
            self.assertEqual((env.status, env.goal_cleared), ('won', GOALS), seed)

    def test_level_is_selectable(self):
        self.assertIn(LEVEL, evaluate.LEVELS)
        self.assertIn('<option value="locked-aqueduct">Locked Aqueduct</option>',
                      (ROOT / 'match3' / 'index.html').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
