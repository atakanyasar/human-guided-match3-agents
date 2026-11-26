import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from test_royal_rules import board
from match3 import Match3


class SharedMechanicsTests(unittest.TestCase):
    def test_columns_turtles_and_lanterns_work_on_a_non_kingdom_level(self):
        e=board();self.assertEqual(e.level_id,'pilot')
        e.goal_targets={'column':1,'turtle':1,'lantern':1};e.goal_cleared={k:0 for k in e.goal_targets}
        e.columns={'arbitrary-group':[[r,3] for r in range(4)]}
        for r,c in e.columns['arbitrary-group']:e.obstacles[r][c]=1;e.obstacle_types[r][c]='column';e.board[r][c]=None
        self.assertEqual(e.damage_wave({r*8+3 for r in range(4)}),1)
        self.assertIsNone(e.obstacles[0][3]);self.assertEqual(e.goal_cleared['column'],0)
        for _ in range(3):e.damage_wave({r*8+3 for r in range(4) if e.obstacles[r][3]})
        self.assertEqual(e.goal_cleared['column'],1)
        for r in range(8):e.board[r][7]=None
        e.turtles[0][7]=True;e.obstacles[2][7]=2;e.obstacle_types[2][7]='lantern'
        e.gravity()
        self.assertEqual(e.obstacles[7][7],2);self.assertTrue(e.turtles[6][7])
        e.damage_obstacle(7,7);e.damage_obstacle(7,7);e.gravity()
        self.assertEqual(e.goal_cleared['turtle'],1)
        self.assertEqual(e.goal_cleared['lantern'],1)

    def test_reference_layout_works_under_an_unrecognized_level_name(self):
        reference=Path(__file__).resolve().parents[1]/'levels/reference/royal-kingdom-64.json'
        original=Match3('royal-kingdom-64');original.reset('generic-layout')
        with tempfile.TemporaryDirectory() as directory,patch('level_loader.REFERENCE',Path(directory)):
            definition=json.loads(reference.read_text());definition['id']='another-layout'
            (Path(directory)/'another-layout.json').write_text(json.dumps(definition))
            other=Match3('another-layout');other.reset('generic-layout')
            for _ in range(5):
                self.assertEqual(other.observe(),original.observe())
                self.assertEqual(other.legal_actions(),original.legal_actions())
                action=original.legal_actions()[0]
                self.assertEqual(other.step(action),original.step(action))
                self.assertEqual(other.rng.getstate(),original.rng.getstate())
