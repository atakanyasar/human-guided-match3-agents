import unittest
from match3 import Match3
from agents.match3.helpers import Match3Features


def clean():
    env=Match3();env.reset('obstacles')
    for name in ('obstacles','obstacle_types','grass','chains','specials'):
        setattr(env,name,[[None]*8 for _ in range(8)])
    env.board=[[(r+c)%5 for c in range(8)] for r in range(8)]
    env.gravity=lambda:None
    return env


class ObstacleTests(unittest.TestCase):
    def test_obstacle_only_goals(self):
        env=Match3();env.reset('goals')
        self.assertEqual(env.targets,[0]*5)
        self.assertEqual({g['type']:g['target'] for g in env.goals()},dict(crate=4,stone=2,grass=12,chain=4))
        self.assertEqual(env.moves,32)
        self.assertFalse(env.runs())
        self.assertEqual(sum(bool(v) for row in env.grass for v in row),12)

    def test_grass_needs_on_cell_match_and_win(self):
        env=clean()
        env.board[0][:4]=[0,0,1,0];env.board[1][2]=0
        env.grass[0][0]=2
        env.grass[1][0]=2
        result=env.step({'type':'swap','from':[1,2],'to':[0,2]})
        self.assertTrue(result['ok'])
        self.assertEqual(env.grass[0][0],1)
        self.assertEqual(env.grass[1][0],2)  # adjacency is insufficient
        self.assertNotEqual(env.status,'won')  # zero color targets do not win
        env=clean();env.goal_targets={'crate':0,'stone':0,'grass':1,'chain':0}
        env.board[0][:4]=[0,0,1,0];env.board[1][2]=0;env.grass[0][0]=1
        env.step({'type':'swap','from':[1,2],'to':[0,2]})
        self.assertEqual(env.status,'won')

    def test_chain_blocks_swap_and_preserves_released_tile(self):
        env=clean();env.chains[0][4]=1
        before=env.observe()
        self.assertFalse(env.step({'type':'swap','from':[0,4],'to':[1,4]})['ok'])
        self.assertEqual(env.observe(),before)
        color=env.board[0][4];env.specials[0][0]='rocket-h';env.specials[7][7]='bomb'
        env.step({'type':'activate','at':[0,0]})
        self.assertIsNone(env.chains[0][4])
        self.assertEqual(env.board[0][4],color)
        self.assertEqual(env.goal_cleared['chain'],1)

    def test_stone_ignores_match_but_takes_three_blasts(self):
        env=clean();env.obstacles[1][0]=3;env.obstacle_types[1][0]='stone';env.board[1][0]=None
        env.board[0][:4]=[0,0,1,0];env.board[1][2]=0
        env.step({'type':'swap','from':[1,2],'to':[0,2]})
        self.assertEqual(env.obstacles[1][0],3)
        for remaining in (2,1,0):
            env.board[1][7]=2;env.specials[1][7]='rocket-h'
            env.step({'type':'activate','at':[1,7]})
            self.assertEqual(env.obstacles[1][0] or 0,remaining)
        self.assertEqual(env.goal_cleared['stone'],1)

    def test_chain_pins_gravity_and_helpers_include_new_types(self):
        env=clean();env.chains[3][0]=1;env.obstacles[2][1]=3;env.obstacle_types[2][1]='stone';env.board[2][1]=None
        color=env.board[3][0];env.board[4][0]=None
        Match3.gravity(env)
        self.assertEqual(env.board[3][0],color)
        helper=Match3Features(env)
        self.assertEqual(helper.count_adjacent_obstacles([2,0]),0)
        self.assertEqual({o['type'] for o in helper.adjacent_game_elements([2,0])},{'chain','stone'})
