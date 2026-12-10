import unittest
from match3 import Match3
from mechanics.orbs import accepts

class Kingdom48Tests(unittest.TestCase):
    def test_layout_and_orb_case(self):
        env=Match3('royal-kingdom-48');env.reset('layout')
        self.assertEqual(len(env.absent),11)
        self.assertEqual(sum(bool(x) for row in env.grass for x in row),56)
        self.assertEqual(sum(x=='vase' for row in env.obstacle_types for x in row),42)
        env.damage_wave({7*9+5,7*9+6})
        self.assertEqual(env.obstacles[7][5],1)
        self.assertEqual(env.obstacles[7][6],1)
        self.assertEqual(env.goal_cleared['magic-orb'],0)

    def test_orb_color_and_blast(self):
        env=Match3('royal-kingdom-48');env.reset('colors')
        env.damage_wave({7*9+5})
        env.board[6][5]=3
        self.assertFalse(accepts(env,7,5,{6*9+5},set()))
        env.board[6][5]=env.tile_colors[(7+5)%len(env.tile_colors)]
        self.assertTrue(accepts(env,7,5,{6*9+5},set()))
        self.assertTrue(accepts(env,7,5,set(),{7*9+5}))


    def test_vase_falls_and_ivy_holds_it(self):
        env=Match3('royal-kingdom-48');env.reset('fall')
        env.grass[6][0]=None
        for r in range(7,11):env.board[r][0]=None
        env.gravity()
        self.assertEqual(env.obstacle_types[10][0],'vase')
        self.assertEqual(env.obstacle_types[5][0],'vase')
        self.assertIsNone(env.obstacles[6][0])


    def test_orb_case_stays_solid_until_last_orb(self):
        env=Match3('royal-kingdom-48');env.reset('case')
        env.damage_wave({7*9+5})
        env.damage_wave({7*9+5})
        self.assertEqual(env.goal_cleared['magic-orb'],1)
        self.assertTrue(env.gravity_blocked(7,5))
        env.damage_wave({7*9+5})
        self.assertEqual(env.goal_cleared['magic-orb'],1)
        env.damage_wave({7*9+6,8*9+5,8*9+6})
        self.assertEqual(env.goal_cleared['magic-orb'],4)
        self.assertFalse(env.gravity_blocked(7,5))


    def test_only_three_colors_on_initial_board_and_refill(self):
        env=Match3('royal-kingdom-48');env.reset('palette')
        self.assertEqual(env.tile_colors,(0,1,4))
        for _ in range(10):
            self.assertTrue(all(v in (None,0,1,4) for row in env.board for v in row))
            if env.status!='playing':break
            env.step(env.legal_actions()[0])
