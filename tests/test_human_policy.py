import unittest
from agents.match3.human_v1.policy import human_contributions
from agents.match3.config import load_parameters


class HumanPolicyTests(unittest.TestCase):
    def test_context_and_time_control_the_new_preferences(self):
        p=load_parameters()
        base=dict(movesLeft=10,createdGoalReach=0,createsColorBall=False,usesSpecial=False,goalHitEstimate=0)
        total=lambda f,best=0:sum(x['score'] for x in human_contributions(f,p,best))
        self.assertGreater(total(dict(base,createdGoalReach=3)),total(base))
        self.assertGreater(total(dict(base,createsColorBall=True)),total(base))
        self.assertEqual(total(dict(base,movesLeft=1,createdGoalReach=3)),0)
        self.assertLess(total(dict(base,usesSpecial=True),1),0)
        self.assertEqual(total(dict(base,usesSpecial=True),0),0)
        self.assertEqual(total(dict(base,usesSpecial=True,goalHitEstimate=1),1),0)
