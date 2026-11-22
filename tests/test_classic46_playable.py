import json
from pathlib import Path
import unittest
from match3 import Match3
from agents.match3.helpers import Match3Features
from agents.match3.prior_v1.policy import recommend


class Classic46PlayableTests(unittest.TestCase):
    def test_exact_reference_placements_and_royal_mapping(self):
        env=Match3('candy-46-royal');env.reset('mapping')
        reference=json.loads((Path(__file__).resolve().parents[1]/'levels/reference/candy-classic-46.json').read_text())
        self.assertEqual((env.size,env.moves),(9,15))
        self.assertEqual(env.goals(),[{'type':'chain','target':9,'cleared':0}])
        for cell in reference['cells']:
            r,c=cell['position'];elements=cell['elements']
            self.assertEqual(env.obstacles[r][c],1 if 'regularFrosting' in elements else None)
            self.assertEqual(env.grass[r][c],None)
            self.assertEqual(env.chains[r][c],1 if 'liquoriceLock' in elements else None)
        self.assertEqual(env.observe()['width'],9)
        self.assertFalse(env.runs())
        self.assertTrue(env.valid([8,8]));self.assertFalse(env.valid([9,0]))
        self.assertEqual(Match3Features(env).count_adjacent_obstacles([1,4]),1)

    def test_full_games_are_deterministic_and_actions_stay_in_bounds(self):
        for seed in ('classic-a','classic-b','classic-c'):
            a,b=Match3('candy-46-royal'),Match3('candy-46-royal')
            a.reset(seed);b.reset(seed)
            while a.status=='playing':
                action=recommend(a)['preferredAction']
                self.assertIsNotNone(action)
                self.assertTrue(a.step(action)['ok']);b.step(action)
                self.assertEqual(a.observe(),b.observe())
                self.assertFalse(a.runs())
                self.assertTrue(all(len(row)==9 for row in a.board))
                for r in range(9):
                    for c in range(9):
                        if a.obstacles[r][c]:self.assertIsNone(a.board[r][c])
                        else:self.assertIsInstance(a.board[r][c],int)
            self.assertEqual(a.legal_actions(),[])

    def test_powerup_reaches_last_row_and_column(self):
        env=Match3('candy-46-royal');env.reset('edge')
        self.assertEqual(env.effect('rocket-h',80),set(range(72,81)))
        self.assertEqual(env.effect('rocket-v',80),set(range(8,81,9)))
        self.assertIn(80,env.area(70,2))
