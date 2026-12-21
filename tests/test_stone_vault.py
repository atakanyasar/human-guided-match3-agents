"""Original level Stone Vault: layout, fixed opening, opening routes, stones and level selection."""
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

LEVEL = 'stone-vault'
ROWS = ('.GBGRGGB.', 'GBGYGBRYG', 'RGDDCDDBR', 'GGDWSWDYG', 'IYCSSSCBI', 'GBDWSWDYB', 'RYDDCDDBR',
        'GBRYGRRBG', '.IGBRYGI.')
COLORS = {'R': 0, 'Y': 1, 'G': 2, 'B': 4}
ITEMS = {'W': ('vase', 1), 'C': ('crate', 2), 'D': ('crate', 1), 'S': ('stone', 2)}
GOALS = {'vase': 4, 'ivy': 8, 'crate': 16, 'stone': 5}
STONES = ((3, 4), (4, 3), (4, 4), (4, 5), (5, 4))


def swap(a, b):
    return {'type': 'swap', 'from': a, 'to': b}


ROCKET_COLUMN = swap([0, 4], [1, 4])     # vertical rocket above the stone column, no objective hit
TNT = swap([0, 1], [1, 1])               # T shape; the TNT drops into row 3 beside the vault
BOTTOM = swap([7, 4], [8, 4])            # three crate hits now, no power-up
RIGHT_ROCKET = swap([5, 7], [5, 8])      # crate and ivy hits now; the rocket falls to the bottom
OPENING = (
    ROCKET_COLUMN, TNT, BOTTOM, RIGHT_ROCKET,
    swap([0, 3], [1, 3]),                # row 1 three-match under three top crates
    swap([1, 0], [1, 1]), swap([1, 1], [1, 2]),   # left column four: horizontal rocket
    swap([1, 0], [2, 0]),                # 2x2 propeller on the left
    swap([1, 1], [2, 1]),                # row 1 three-match, one crate
    swap([2, 0], [2, 1]),                # left column three-match, one ivy
    swap([4, 7], [5, 7]),                # right column three-match
    swap([0, 3], [0, 4]), swap([0, 2], [1, 2]),   # top-row matches that hit nothing
)


def fresh(seed):
    env = Match3(LEVEL)
    env.reset(seed)
    return env


def layers(env, r, c):
    return env.obstacles[r][c] or 0


class StoneVault(unittest.TestCase):
    def test_layout_goals_and_palette(self):
        env = fresh('layout')
        self.assertEqual((env.size, env.height, env.moves, env.tile_colors), (9, 9, 14, (0, 1, 2, 4)))
        self.assertEqual(env.goal_targets, GOALS)
        self.assertEqual(env.metadata['levelName'], 'Stone Vault')
        self.assertEqual(tuple(read_reference(LEVEL)['layoutRows']), ROWS)
        self.assertEqual(sum(row.count('W') for row in ROWS), GOALS['vase'])
        self.assertEqual(sum(row.count(code) for row in ROWS for code in 'IW'), GOALS['ivy'])
        self.assertEqual(sum(row.count(code) for row in ROWS for code in 'CD'), GOALS['crate'])
        self.assertEqual(sum(row.count('S') for row in ROWS), GOALS['stone'])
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
        expected = sorted(repr(canonical_action(a)) for a in OPENING)
        self.assertEqual(len(expected), 13)
        for seed in ('stone-vault-001', 'stone-vault-002', 'other'):
            env = fresh(seed)
            self.assertFalse(env.runs(), 'no match before the first move')
            self.assertEqual(sorted(repr(a) for a in env.legal_actions()), expected)

    def test_column_rocket_is_setup_without_progress(self):
        for seed in ('route-1', 'route-2', 'route-3'):
            env = fresh(seed)
            result = env.step(ROCKET_COLUMN)
            self.assertTrue(result['ok'])
            self.assertGreaterEqual(result['created'], 1)
            rows = [r for r in (0, 1) if env.specials[r][4] == 'rocket-v']
            self.assertEqual(len(rows), 1, seed)
            for r, c in STONES:
                self.assertEqual(layers(env, r, c), 2)
            self.assertTrue(env.step({'type': 'activate', 'at': [rows[0], 4]})['ok'])
            for r, c in ((3, 4), (4, 4), (5, 4)):
                self.assertLess(layers(env, r, c), 2, (seed, r, c))
            for r, c in ((2, 4), (6, 4)):
                self.assertLess(layers(env, r, c), 2, (seed, r, c))

    def test_tnt_drops_beside_the_vault(self):
        for seed in ('route-1', 'route-2', 'route-3'):
            env = fresh(seed)
            result = env.step(TNT)
            self.assertTrue(result['ok'])
            self.assertTrue(any(env.specials[r][1] == 'bomb' for r in range(3, 9)), seed)
            for r, c in ((2, 2), (3, 2)):
                self.assertEqual(layers(env, r, c), 0, (seed, r, c))

    def test_immediate_moves_hit_crates_and_ivy(self):
        for seed in ('route-1', 'route-2', 'route-3'):
            env = fresh(seed)
            self.assertTrue(env.step(BOTTOM)['ok'])
            self.assertLess(layers(env, 6, 4), 2)
            self.assertEqual((layers(env, 6, 5), layers(env, 6, 6)), (0, 0))

            env = fresh(seed)
            result = env.step(RIGHT_ROCKET)
            self.assertTrue(result['ok'])
            self.assertTrue(any(env.specials[r][7] == 'rocket-h' for r in range(9)), seed)
            self.assertLess(layers(env, 4, 6), 2)
            self.assertEqual((layers(env, 5, 6), layers(env, 6, 6)), (0, 0))
            self.assertFalse(env.grass[4][8] or env.grass[8][7])

    def test_stones_take_only_blasts(self):
        env = fresh('items')
        for r, c in STONES:
            self.assertFalse(env.match_damageable(r, c))
        env.specials[0][4] = 'rocket-v'
        self.assertTrue(env.step({'type': 'activate', 'at': [0, 4]})['ok'])
        self.assertEqual([layers(env, r, 4) for r in (3, 4, 5)], [1, 1, 1])
        self.assertEqual((layers(env, 4, 3), layers(env, 4, 5)), (2, 2))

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
        self.assertIn('<option value="stone-vault">Stone Vault</option>',
                      (ROOT / 'match3' / 'index.html').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
