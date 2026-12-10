import unittest
from match3 import Match3

class SpecialSwapMatchTests(unittest.TestCase):
    def test_swap_with_propeller_also_creates_tnt(self):
        env=Match3('pilot');env.reset('special-swap-match')
        env.obstacles=[[None]*8 for _ in range(8)]
        env.obstacle_types=[[None]*8 for _ in range(8)]
        env.grass=[[None]*8 for _ in range(8)]
        env.chains=[[None]*8 for _ in range(8)]
        env.board=[[(r+c)%5 for c in range(8)] for r in range(8)]
        env.specials=[[None]*8 for _ in range(8)]
        for r,c in ((3,0),(3,1),(4,2),(5,2),(2,2)):env.board[r][c]=1
        env.specials[3][2]='propeller'
        env.target=lambda *args:None
        env.gravity=lambda:None
        result=env.step(dict(type='swap',**{'from':[2,2],'to':[3,2]}))
        self.assertTrue(result['ok'])
        self.assertEqual(env.specials[3][2],'bomb')
