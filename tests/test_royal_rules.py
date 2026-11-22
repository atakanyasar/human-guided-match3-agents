import unittest
from match3 import Match3


def board():
    env=Match3();env.reset('rules')
    env.obstacles=[[None]*8 for _ in range(8)]
    env.grass=[[None]*8 for _ in range(8)];env.chains=[[None]*8 for _ in range(8)];env.obstacle_types=[[None]*8 for _ in range(8)]
    env.specials=[[None]*8 for _ in range(8)]
    env.board=[[(r+c)%5 for c in range(8)] for r in range(8)]
    return env


class RoyalRules(unittest.TestCase):
    def test_square_creation_and_legal_swap(self):
        env=board()
        for r,c in [(0,0),(0,1),(1,0),(1,2)]:env.board[r][c]=0
        env.board[1][1]=3
        action={'type':'swap','from':[1,2],'to':[1,1]}
        self.assertIn(env.normalize_action(action),env.legal_actions())
        result=env.step(action)
        self.assertTrue(result['ok'])
        self.assertGreaterEqual(result['created'],1)
        self.assertTrue(any('propeller' in row for row in env.specials))

    def test_match_creation_shapes(self):
        cases=[([(0,c) for c in range(4)],'rocket-v'),
               ([(r,0) for r in range(4)],'rocket-h'),
               ([(0,c) for c in range(5)],'color'),
               ([(0,0),(0,1),(0,2),(1,0),(2,0)],'bomb')]
        for cells,kind in cases:
            env=board()
            for r,c in cells:env.board[r][c]=0
            made=env.creations(env.runs(),[])
            self.assertIn(kind,made.values())

    def test_colorless_special_and_tap(self):
        env=board()
        env.board[0][:3]=[0,0,0]
        env.specials[0][1]='rocket-h'
        self.assertFalse(env.runs())
        action={'type':'activate','at':[0,1]}
        self.assertIn(action,env.legal_actions())
        self.assertTrue(env.step(action)['ok'])
        self.assertEqual(env.moves,31)
        before=env.observe()
        self.assertFalse(env.step({'type':'activate','at':[-1,0]})['ok'])
        self.assertEqual(env.observe(),before)

    def test_tnt_radius_and_no_blast_adjacency_damage(self):
        env=board()
        env.specials[3][3]='bomb'
        env.obstacles[3][6]=2
        env.board[3][6]=None
        result=env.step({'type':'activate','at':[3,3]})
        self.assertGreaterEqual(result['cleared'],25)
        # Outside the 5x5 TNT area: not hit just because a blast was adjacent.
        self.assertEqual(env.obstacles[3][6],2)

    def test_all_combinations(self):
        kinds=['rocket-h','rocket-v','bomb','propeller','color']
        for index,ka in enumerate(kinds):
            for kb in kinds[index:]:
                with self.subTest(ka=ka,kb=kb):
                    env=board()
                    env.specials[3][3]=ka;env.specials[3][4]=kb
                    result=env.step({'type':'swap','from':[3,3],'to':[3,4]})
                    self.assertTrue(result['ok'])
                    self.assertTrue(result['combined'])
                    self.assertGreaterEqual(result['activated'],2)
                    self.assertEqual(env.moves,31)

    def test_double_light_ball_crate_layer(self):
        env=board()
        env.specials[0][0]=env.specials[0][1]='color'
        env.obstacles[4][4]=2;env.board[4][4]=None
        result=env.step({'type':'swap','from':[0,0],'to':[0,1]})
        self.assertTrue(result['ok'])
        self.assertGreaterEqual(result['damaged'],1)
        self.assertGreaterEqual(result['cleared'],61)

    def test_combination_footprints(self):
        for ka,kb,expected in [('rocket-h','rocket-h',13),('rocket-v','bomb',37),('bomb','bomb',62),('color','color',62)]:
            env=board()
            env.gravity=lambda:None
            env.specials[3][3]=ka;env.specials[3][4]=kb
            result=env.step({'type':'swap','from':[3,3],'to':[3,4]})
            self.assertEqual(result['cleared'],expected,(ka,kb,result))
        env=board();env.gravity=lambda:None
        env.specials[0][0]=env.specials[0][1]='color'
        env.obstacles[4][4]=2;env.board[4][4]=None
        result=env.step({'type':'swap','from':[0,0],'to':[0,1]})
        self.assertEqual(result['damaged'],1)
        self.assertEqual(env.obstacles[4][4],1)

    def test_propeller_targets_crate(self):
        env=board()
        env.specials[0][0]='propeller'
        env.obstacles[7][7]=2;env.board[7][7]=None
        result=env.step({'type':'activate','at':[0,0]})
        self.assertTrue(result['ok'])
        self.assertLess(env.obstacles[7][7] or 0,2)


if __name__=='__main__': unittest.main()
