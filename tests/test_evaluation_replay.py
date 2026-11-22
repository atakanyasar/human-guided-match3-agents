import unittest
from unittest.mock import patch
from copy import deepcopy
from match3 import Match3
from agents.match3.registry import create_agent
import evaluation_replay

class ReplayTests(unittest.TestCase):
    def test_replay_and_counterfactual_are_ephemeral(self):
        e=Match3('royal-kingdom-69');e.reset('replay-test');e.moves=100
        agent=create_agent('human-v1');cfg=agent(e)
        first=cfg['preferredAction'];e.step(first)
        row=dict(status='won',level='royal-kingdom-69',seed='replay-test',moveLimit=100,actions=[first],environment=e.metadata,agent='human-v1',agentConfig=cfg)
        original=deepcopy(row)
        with patch.object(evaluation_replay.evaluation_results,'read_run',return_value={'episodes':[row]}):
            before=evaluation_replay.inspect(dict(run='r',episode=0,step=0))
            after=evaluation_replay.inspect(dict(run='r',episode=0,step=1))
            branch=evaluation_replay.inspect(dict(run='r',episode=0,step=0,branch=[first]))
            self.assertEqual(after['observation'],e.observe())
            self.assertEqual(branch['observation'],after['observation'])
            self.assertEqual(before['recordedAction'],first)
            self.assertIsNone(branch['recordedAction'])
            with self.assertRaises(ValueError):evaluation_replay.inspect(dict(run='r',episode=0,step=0,branch=[{'type':'activate','at':[0,0]}]))
            with self.assertRaises(ValueError):evaluation_replay.inspect(dict(run='r',episode=0,step=-1))
        self.assertEqual(row,original)
