from copy import deepcopy
import unittest
from match3 import Match3


class FallingLanternTests(unittest.TestCase):
    def isolated_column(self,level,legacy=False):
        e=Match3(level,stationary_lanterns=legacy);e.reset('falling-lantern')
        c=8
        for r in range(e.height):
            e.board[r][c]=e.specials[r][c]=e.obstacles[r][c]=e.obstacle_types[r][c]=e.chains[r][c]=e.grass[r][c]=None
            if level=='royal-kingdom-64':e.turtles[r][c]=None
        e.obstacles[2][c]=2;e.obstacle_types[2][c]='lantern'
        return e

    def test_falls_with_hit_layers_and_leaves_no_ghost_obstacle(self):
        for level in ('royal-kingdom-64','royal-kingdom-69'):
            e=self.isolated_column(level)
            e.damage_obstacle(2,8)
            clone=deepcopy(e);e.gravity();clone.gravity()
            self.assertEqual(e.observe(),clone.observe())
            self.assertEqual(e.obstacles[10][8],1)
            self.assertEqual(e.obstacle_types[10][8],'lantern')
            self.assertIsNone(e.obstacles[2][8]);self.assertIsNone(e.obstacle_types[2][8])
            self.assertEqual(e.goal_cleared['lantern'],0)
            e.damage_obstacle(10,8)
            self.assertEqual(e.goal_cleared['lantern'],1)

    def test_lantern_and_turtle_preserve_order_above_a_solid_barrier(self):
        e=self.isolated_column('royal-kingdom-64')
        e.turtles[0][8]=True
        e.obstacles[8][8]=1;e.obstacle_types[8][8]='crate'
        e.gravity()
        self.assertEqual(e.obstacle_types[7][8],'lantern')
        self.assertTrue(e.turtles[6][8]);self.assertEqual(e.goal_cleared['turtle'],0)
        self.assertTrue(e.locked(7,8));self.assertFalse(e.gravity_blocked(7,8))

    def test_legacy_versions_keep_stationary_lanterns(self):
        for level,version in [('royal-kingdom-64','0.11.0'),('royal-kingdom-69','0.10.0')]:
            e=self.isolated_column(level,legacy=True);e.gravity()
            self.assertEqual(e.metadata['version'],version)
            self.assertEqual(e.obstacle_types[2][8],'lantern')
            self.assertEqual(e.obstacles[2][8],2)
