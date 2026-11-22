import unittest
from match3 import Match3
from agents.match3.prior_v1.policy import recommend


class CurtainTests(unittest.TestCase):
    def test_hidden_cells_are_not_observable_or_playable(self):
        env=Match3('curtain-garden');env.reset('hidden')
        observation=env.observe()
        self.assertEqual(env.moves,36)
        self.assertEqual(observation['curtain']['collected'],0)
        for r in range(4,8):
            for c in range(8):
                for key in ('board','specials','obstacles','obstacleTypes','grass','chains'):
                    self.assertIsNone(observation[key][r][c])
        for action in env.legal_actions():
            points=[action['at']] if action['type']=='activate' else [action['from'],action['to']]
            self.assertTrue(all(p[0]<4 for p in points))
        before=env.observe()
        self.assertFalse(env.step({'type':'swap','from':[4,0],'to':[4,1]})['ok'])
        self.assertEqual(env.observe(),before)

    def test_blast_cannot_damage_hidden_targets(self):
        env=Match3('curtain-garden');env.reset('protected')
        layers=[row[:] for row in env.obstacles]
        env.specials[0][0]='rocket-v'
        env.step({'type':'activate','at':[0,0]})
        self.assertFalse(env.curtain['open'])
        self.assertEqual(env.obstacles,layers)

    def test_unlock_and_seed_determinism(self):
        a,b=Match3('curtain-garden'),Match3('curtain-garden')
        a.reset('unlock');b.reset('unlock')
        # Reach the quota on the next valid action; opening is checked after a wave.
        a.collected[0]=b.collected[0]=12
        action=a.legal_actions()[0]
        result=a.step(action);b.step(action)
        self.assertTrue(result['curtainOpened'])
        self.assertTrue(a.observe()['curtain']['open'])
        self.assertFalse(any(any(row) for row in a.observe()['covered']))
        self.assertTrue(any(any(row) for row in a.observe()['obstacles']))
        self.assertEqual(a.observe(),b.observe())
        self.assertFalse(a.runs())
        for r in range(8):
            for c in range(8):
                if not a.obstacles[r][c]:self.assertIsInstance(a.board[r][c],int)

    def test_baseline_can_reach_second_stage(self):
        env=Match3('curtain-garden');env.reset('curtain-smoke')
        while env.status=='playing' and not env.curtain['open']:
            recommendation=recommend(env)
            self.assertIsNotNone(recommendation['preferredAction'])
            self.assertTrue(env.step(recommendation['preferredAction'])['ok'])
        self.assertTrue(env.curtain['open'])
