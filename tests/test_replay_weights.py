"""Interactive overrides must change scoring without changing a saved trajectory."""
from copy import deepcopy
import unittest
from agents.match3.config import with_weights
from agents.match3.registry import create_agent
from match3 import Match3
import evaluation_replay


class InteractiveWeightTests(unittest.TestCase):
    def test_override_rescores_same_state_and_preserves_saved_parameters(self):
        env=Match3('royal-kingdom-64');env.reset('weight-editor')
        config=create_agent('human-v3')(env)
        row=dict(status='won',level=env.level_id,seed=env.seed,moveLimit=100,
                 actions=[],environment=env.metadata,agent='human-v3',agentConfig=config)
        original=deepcopy(row)
        before=evaluation_replay.inspect_episode(row,{})
        zero={key:0 for key in config['parameters']['weights']}
        after=evaluation_replay.inspect_episode(row,dict(weights=zero))
        self.assertEqual(before['observation'],after['observation'])
        self.assertTrue(all(r['score']==0 for r in after['ranking']))
        self.assertEqual(after['originalParameters'],config['parameters'])
        self.assertEqual(row,original)
        self.assertEqual(before,evaluation_replay.inspect_episode(row,{}))

    def test_invalid_overrides_rejected(self):
        from agents.match3.human_v3.policy import load_parameters
        parameters=load_parameters()
        for invalid in ([],{'unknown':1},{'v2_combo':float('nan')},{'v2_combo':True}):
            with self.assertRaises(ValueError):with_weights(parameters,invalid)
