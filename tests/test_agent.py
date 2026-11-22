import unittest
from agents.match3.prior_v1.policy import recommend
from agents.match3.greedy_v1.policy import greedy_score_move
from agents.match3.helpers import Match3Features
from match3 import Match3


class AgentTests(unittest.TestCase):
    def test_helpers_are_read_only_and_return_copies(self):
        env=Match3();env.reset('helpers')
        before=env.observe();rng=env.rng.getstate()
        helpers=Match3Features(env)
        for action in helpers.legal_actions():
            features=helpers.analyze_action(action)
            self.assertEqual(greedy_score_move(features),features['immediateClearCount'])
            features['affectedCells'].append([-1,-1])
            self.assertNotIn([-1,-1],helpers.analyze_action(action)['affectedCells'])
        observation=helpers.observation();observation['board'][0][0]=99
        self.assertEqual(env.observe(),before)
        self.assertEqual(env.rng.getstate(),rng)
        self.assertEqual(recommend(env),recommend(env))
        self.assertEqual(env.observe(),before)
        self.assertEqual(env.rng.getstate(),rng)

    def test_obstacle_sensor(self):
        env=Match3();env.reset('neighbors')
        helpers=Match3Features(env)
        self.assertEqual(helpers.count_adjacent_obstacles([2,1]),1)
        self.assertEqual(helpers.adjacent_obstacles([2,1]),[{'position':[2,2],'layers':2}])
        self.assertEqual(len(helpers.neighbors([0,0])),2)
        with self.assertRaises(ValueError):helpers.neighbors([-1,0])

    def test_special_creation_sensor(self):
        env=Match3();env.reset('special')
        env.obstacles=[[None]*8 for _ in range(8)]
        env.grass=[[None]*8 for _ in range(8)];env.chains=[[None]*8 for _ in range(8)];env.obstacle_types=[[None]*8 for _ in range(8)]
        env.specials=[[None]*8 for _ in range(8)]
        env.board=[[(r+c)%5 for c in range(8)] for r in range(8)]
        env.board[0][:4]=[0,0,1,0];env.board[1][2]=0
        action={'type':'swap','from':[1,2],'to':[0,2]}
        helpers=Match3Features(env)
        self.assertTrue(helpers.will_create_special(action))
        self.assertTrue(helpers.will_create_special(action,'rocket-v'))
        self.assertFalse(helpers.will_create_special(action,'color'))
        self.assertIn({'position':[0,2],'type':'rocket-v'},helpers.created_specials(action))
        with self.assertRaises(ValueError):helpers.analyze_action({'type':'activate','at':[-1,0]})

    def test_policy_injection(self):
        from server import Session
        session=Session(Match3(),'no-agent',agent=None)
        self.assertIsNone(session.snapshot()['agent'])
