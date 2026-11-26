from copy import deepcopy
import unittest
from match3 import Match3
from recording import compact_observation
from agents.match3.registry import create_agent


class Kingdom64Tests(unittest.TestCase):
    def env(self):
        e=Match3('royal-kingdom-64');e.reset('pilot-001');return e

    def test_screenshot_layout_and_recording(self):
        e=self.env();s=e.observe()
        self.assertEqual((e.size,e.height,e.moves),(9,11,50))
        self.assertEqual(e.metadata['version'],'0.12.0')
        self.assertEqual(len(e.absent),12)
        self.assertEqual(sum(k=='lantern' for row in e.obstacle_types for k in row),34)
        self.assertEqual(sum(k=='column' for row in e.obstacle_types for k in row),33)
        self.assertEqual(sum(bool(x) for row in e.turtles for x in row),4)
        self.assertEqual(e.board[0][:2],[2,1]);self.assertFalse(e.runs())
        compact=compact_observation(s)
        self.assertNotIn('turtles',compact)
        self.assertEqual(sum(c.get('item')=='turtle' for row in compact['grid'] for c in row),4)
        self.assertEqual(len(compact['columns']),3)

    def test_one_hit_per_group_per_wave_shrinks_from_the_top(self):
        e=self.env()
        hits={r*9+c for r in range(11) for c in (2,3,4)}
        self.assertEqual(e.damage_wave(hits),3)
        self.assertTrue(all(e.obstacles[0][c] is None for c in (2,3,4)))
        self.assertTrue(all(e.obstacles[1][c] for c in (2,3,4)))
        self.assertEqual(e.goal_cleared['column'],0)
        for _ in range(10):
            e.damage_wave({r*9+c for r in range(11) for c in (2,3,4) if e.obstacles[r][c]})
        self.assertEqual(e.goal_cleared['column'],3)
        self.assertTrue(all(not cells for cells in e.columns.values()))

    def test_turtle_survives_blast_and_collects_only_at_exit(self):
        e=self.env()
        # Replace one bottom lantern by a rocket to isolate the effect.
        e.obstacles[10][8]=e.obstacle_types[10][8]=None
        e.board[10][8]=0;e.specials[10][8]='rocket-v'
        self.assertTrue(e.step({'type':'activate','at':[10,8]})['ok'])
        self.assertTrue(any(row[8] for row in e.turtles))
        self.assertEqual(e.goal_cleared['turtle'],0)
        # Remove all remaining solid barriers in the same column.
        for r in range(11):
            while e.obstacles[r][8]:e.damage_obstacle(r,8)
        e.board[10][8]=2
        e.gravity()
        self.assertEqual(e.goal_cleared['turtle'],0) # One normal tile still occupies the exit.
        e.board[10][8]=e.specials[10][8]=None
        e.gravity()
        self.assertEqual(e.goal_cleared['turtle'],1)
        self.assertFalse(any(row[8] for row in e.turtles))

    def test_replay_and_agent_analysis_preserve_turtle_identity(self):
        e=self.env();before=e.observe();rng=e.rng.getstate()
        action=create_agent('human-v2.2')(e)['preferredAction']
        self.assertEqual(before,e.observe());self.assertEqual(rng,e.rng.getstate())
        other=deepcopy(e)
        self.assertEqual(e.step(action),other.step(action))
        self.assertEqual(e.observe(),other.observe())
        self.assertEqual(e.moves,49)
        self.assertEqual(sum(bool(x) for row in e.turtles for x in row)+e.goal_cleared['turtle'],4)
