import unittest
from match3 import Match3

class RocketHitTests(unittest.TestCase):
    def test_two_rockets_each_damage_same_obstacle(self):
        env=Match3('pilot');env.reset('two-rockets')
        env.obstacles=[[None]*env.size for _ in range(env.height)]
        env.obstacle_types=[[None]*env.size for _ in range(env.height)]
        env.grass=[[None]*env.size for _ in range(env.height)]
        env.chains=[[None]*env.size for _ in range(env.height)]
        env.obstacles[3][3]=3;env.obstacle_types[3][3]='stone'
        env.specials[3][0]='rocket-h';env.specials[0][3]='rocket-v'
        env.specials[3][1]='rocket-v'
        # Horizontal fires the vertical at (3,1), which fires row-0 rocket.
        env.specials[0][1]='rocket-h'
        env.gravity=lambda:None
        env.runs=lambda:[]
        env.legal_actions=lambda:[{}]
        result=env.step({'type':'activate','at':[3,0]})
        self.assertTrue(result['ok'])
        self.assertEqual(env.obstacles[3][3],1)
