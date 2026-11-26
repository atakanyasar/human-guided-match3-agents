from copy import deepcopy
import unittest
from agents.match3.explanations import annotate,leading_reasons


class AgentExplanationTests(unittest.TestCase):
    def test_rank_by_weighted_contribution_ignore_penalties_and_zero(self):
        item={'contributions':[{'id':'v2_special_create','score':2,'weight':100,'value':.02},
                               {'id':'v2_finish','score':6,'weight':6,'value':1},
                               {'id':'v2_setup','score':0}, {'id':'v2_defer_color','score':-10}]}
        reasons=leading_reasons(item,'human-v2')
        self.assertEqual([r['id'] for r in reasons],['finish','create'])
        self.assertEqual(reasons[0]['source'],'agent-strategy')

    def test_same_rationale_is_combined_and_only_three_are_shown(self):
        item={'contributions':[{'id':'objective_progress','score':3}, {'id':'plan_goal','score':4},
                               {'id':'v2_finish','score':5},{'id':'color_preparation','score':2},
                               {'id':'rocket_preparation','score':1}]}
        reasons=leading_reasons(item,'human-v2.2')
        self.assertEqual(len(reasons),3)
        self.assertEqual(reasons[0]['score'],7)
        self.assertEqual(reasons[0]['strategyIds'],['objective_progress','plan_goal'])

    def test_annotation_does_not_change_actions_scores_or_contributions(self):
        result={'ranking':[{'action':{'type':'activate','at':[0,0]},'score':3,
                            'features':{},'contributions':[{'id':'color_preparation','score':3}]}]}
        before=deepcopy(result);annotate(result,'human-v2.2')
        after=deepcopy(result)
        for row in after['ranking']:row.pop('agentReasons')
        self.assertEqual(before,after)

    def test_random_and_zero_scores_do_not_fabricate_strategy_reasons(self):
        self.assertIn('Random',leading_reasons({'contributions':[]},'random')[0]['text'])
        reason=leading_reasons({'contributions':[{'id':'v2_color_create','score':0}]},'human-v2')[0]
        self.assertEqual(reason['score'],None)
        self.assertEqual(reason['strategyIds'],[])
