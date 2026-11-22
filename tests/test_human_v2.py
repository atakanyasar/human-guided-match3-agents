import unittest
from unittest.mock import patch
from match3 import Match3
from agents.match3.config import load_parameters
from agents.match3.human_v2.policy import rationale_v2_contributions, recommend_human_v2

class HumanV2Tests(unittest.TestCase):
    def features(self, **kw):
        f=dict(movesLeft=10,createdGoalReach=0,createdSpecials=[],createsColorBall=False,colorDistanceBefore=None,colorDistancePreview=None,colorCombo=False,ordinaryCombo=False,obstacleFinishes=0,obstacleContacts=0,usesSpecial=False,owlReleases=0,createsNearSpecial=False,hasColorBall=False,immediateClearCount=0)
        return dict(f,**kw)

    def test_obstacle_fallback_is_gated_and_finishes_have_priority(self):
        p=load_parameters()
        terms=lambda f,o:{x['id']:x['score'] for x in rationale_v2_contributions(f,p,o)}
        f=self.features(obstacleContacts=2)
        self.assertGreater(terms(f,False)['v2_fallback_hits'],0)
        self.assertEqual(terms(f,True)['v2_fallback_hits'],0)
        self.assertGreater(sum(terms(self.features(obstacleContacts=1,obstacleFinishes=1),False).values()),sum(terms(self.features(obstacleContacts=1),False).values()))

    def test_policy_does_not_call_prior_or_mutate_environment(self):
        e=Match3('royal-kingdom-69');e.reset('v2-test')
        before=e.observe();rng=e.rng.getstate();p=load_parameters()
        p['thresholds']['v2_setup_candidates']=1
        with patch('agents.match3.prior_v1.policy.recommend',side_effect=AssertionError('Prior called')):
            result=recommend_human_v2(e,p)
        self.assertIn(result['preferredAction'],e.legal_actions())
        self.assertTrue(all(x['id'].startswith('v2_') for x in result['ranking'][0]['contributions']))
        self.assertEqual(before,e.observe());self.assertEqual(rng,e.rng.getstate())
        self.assertEqual(result['simulationCalls'],2)

    def test_combo_outranks_empty_activation(self):
        p=load_parameters()
        score=lambda f:sum(x['score'] for x in rationale_v2_contributions(f,p,True))
        self.assertGreater(score(self.features(colorCombo=True,usesSpecial=True)),score(self.features(usesSpecial=True,hasColorBall=True)))

    def test_strategic_analysis_does_not_reenumerate_legal_actions(self):
        from agents.match3.helpers import Match3Features
        e=Match3('royal-kingdom-69');e.reset('sensor-cost')
        sensor=Match3Features(e);action=sensor.legal_actions()[0]
        before=e.observe();rng=e.rng.getstate()
        with patch.object(Match3,'legal_actions',side_effect=AssertionError('Repeated legal scan')):
            first=sensor.strategic_features(action)
            second=sensor.strategic_features(action)
        self.assertEqual(first,second)
        self.assertEqual(before,e.observe());self.assertEqual(rng,e.rng.getstate())
