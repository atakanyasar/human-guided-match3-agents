"""Original level Double Passage: layout, fixed opening, reachable regions and level selection."""
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from level_loader import read_reference
from match3 import Match3
import evaluate

LEVEL = 'double-passage'
ROWS = ('VVI...IVV', 'VVI.R.IVV', 'VIIYBGIIV', 'IIRGBYRII', 'CGBRYBGRC', 'CYRBGYRBC', '..GRYBG..', '..YBGRY..',
        '...GYB...')
COLORS = {'R': 0, 'Y': 1, 'G': 2, 'B': 4}


def swap(a, b):
    return {'type': 'swap', 'from': a, 'to': b}


# Each opens a match of three; the first and third also touch the ivy of the left and right passage.
OPENING = (swap([4, 2], [4, 3]), swap([4, 4], [4, 5]), swap([4, 6], [4, 7]), swap([5, 2], [5, 3]),
           swap([5, 4], [5, 5]))


def fresh(seed):
    env = Match3(LEVEL)
    env.reset(seed)
    return env


class DoublePassage(unittest.TestCase):
    def test_layout_goals_and_palette(self):
        env = fresh('layout')
        self.assertEqual((env.size, env.height, env.moves, env.tile_colors), (9, 9, 32, (0, 1, 2, 4)))
        self.assertEqual(env.goal_targets, {'vase': 10, 'ivy': 12, 'crate': 4})
        self.assertEqual(env.metadata['levelName'], 'Double Passage')
        self.assertEqual(tuple(read_reference(LEVEL)['layoutRows']), ROWS)
        for r, row in enumerate(ROWS):
            for c, code in enumerate(row):
                with self.subTest(cell=(r, c)):
                    self.assertEqual((r, c) in env.absent, code == '.')
                    self.assertEqual((env.obstacle_types[r][c], env.obstacles[r][c]),
                                     {'V': ('vase', 1), 'C': ('crate', 2)}.get(code, (None, None)))
                    self.assertEqual(bool(env.grass[r][c]), code == 'I')
                    if code in COLORS:
                        self.assertEqual(env.board[r][c], COLORS[code])
                    elif code == 'I':
                        self.assertIn(env.board[r][c], env.tile_colors)

    def test_visible_opening_is_fixed_and_has_the_same_moves_for_every_seed(self):
        openings = []
        for seed in ('double-passage-001', 'double-passage-002', 'other'):
            env = fresh(seed)
            self.assertFalse(env.runs(), 'no match before the first move')
            openings.append(env.legal_actions())
            for action in OPENING:
                self.assertIn(action, openings[-1])
        self.assertTrue(all(actions == openings[0] for actions in openings))

    def test_first_moves_open_the_left_and_the_right_passage(self):
        for action, side in ((OPENING[0], range(0, 3)), (OPENING[2], range(6, 9))):
            env = fresh('sides')
            self.assertTrue(env.step(action)['ok'])
            self.assertLess(sum(bool(env.grass[r][c]) for r in range(9) for c in side), 6, action)

    def test_engine_play_can_clear_every_region(self):
        """Reachability only: the move budget is raised, so this says nothing about difficulty."""
        for seed in ('reach-1', 'reach-2'):
            env, pick = fresh(seed), random.Random(seed)
            env.moves = 2000
            while env.status == 'playing':
                self.assertTrue(env.step(pick.choice(env.legal_actions()))['ok'])
            self.assertEqual((env.status, env.goal_cleared), ('won', {'vase': 10, 'ivy': 12, 'crate': 4}), seed)

    def test_level_is_selectable(self):
        self.assertIn(LEVEL, evaluate.LEVELS)
        self.assertIn('<option value="double-passage">Double Passage</option>',
                      (ROOT / 'match3' / 'index.html').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
