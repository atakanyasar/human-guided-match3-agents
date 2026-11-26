import unittest
from unittest.mock import patch
from agents.match3 import registry
from agents.match3.human_v1 import policy as v1
from agents.match3.human_v2 import policy as v2


class AgentVersionLayoutTests(unittest.TestCase):
    def test_parameter_snapshots_are_independent(self):
        a,b=v1.load_parameters(),v2.load_parameters()
        a['weights']['v2_setup']=999
        self.assertNotEqual(a,b)
        self.assertEqual(v2.load_parameters(),b)

    def test_registry_uses_version_loader_and_freezes_parameters(self):
        parameters=v2.load_parameters()
        seen=[]
        def evaluate(env,p):
            seen.append(p)
            return {'id':'test','ranking':[]}
        with patch.dict(registry.IMPLEMENTATIONS,{'human-v2':(evaluate,lambda:parameters)}):
            run=registry.create_agent('human-v2')
            result=run(None)
        self.assertEqual(result['selectionId'],'human-v2')
        self.assertIs(seen[0],parameters)

    def test_v1_is_independent_of_live_prior(self):
        from match3 import Match3
        env=Match3();env.reset('v1-isolation')
        before=v1.recommend_human(env)
        with patch('agents.match3.prior_v1.policy.recommend',side_effect=AssertionError('Live prior called')), patch('agents.match3.prior_v1.policy.STRATEGIES',()):
            self.assertEqual(before,v1.recommend_human(env))

    def test_prior_snapshot_preserves_existing_scores(self):
        from agents.match3.prior_v1 import policy
        from agents.match3.human_v1 import prior_snapshot
        from match3 import Match3
        for level in ('pilot','royal-kingdom-69'):
            env=Match3(level);env.reset('prior-snapshot')
            parameters=v1.load_parameters()
            self.assertEqual(policy.recommend(env,parameters),prior_snapshot.recommend(env,parameters))
