import unittest
from match3 import Match3
from agents.match3.registry import create_agent

class Kingdom69Tests(unittest.TestCase):
    def test_reference_geometry_and_initial_state(self):
        e=Match3('royal-kingdom-69');e.reset('test69')
        self.assertEqual((e.size,e.height,e.moves),(9,11,29))
        self.assertEqual(len(e.absent),5)
        self.assertEqual(sum(bool(v) for row in e.grass for v in row),28)
        self.assertTrue(all(e.board[r][c] is not None for r in range(7) for c in range(5,9)))
        self.assertFalse(e.valid([6,0]));self.assertTrue(e.valid([10,8]))
        self.assertFalse(e.runs())
        for action in e.legal_actions():
            self.assertTrue(all(e.valid(p) for p in ([action['at']] if action['type']=='activate' else [action['from'],action['to']])))

    def test_lantern_and_birdhouse_hits(self):
        e=Match3('royal-kingdom-69');e.reset('test69')
        e.damage_obstacle(0,0);self.assertEqual(e.obstacles[0][0],1)
        self.assertEqual(e.goal_cleared['lantern'],0)
        e.damage_obstacle(0,0);self.assertEqual(e.goal_cleared['lantern'],1)
        for _ in range(45):e.damage_obstacle(5,0)
        self.assertEqual(e.goal_cleared['owl'],40)
        self.assertEqual(e.obstacle_types[5][0],'birdhouse')

    def test_agent_works_without_mutating_live_state(self):
        e=Match3('royal-kingdom-69');e.reset('test69')
        before=e.observe();rng=e.rng.getstate()
        a=create_agent('human-v1')(e)['preferredAction']
        self.assertEqual(before,e.observe());self.assertEqual(rng,e.rng.getstate())
        self.assertTrue(e.step(a)['ok'])
        self.assertEqual(e.moves,28)
