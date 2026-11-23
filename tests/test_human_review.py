import unittest
from unittest.mock import patch
from match3 import Match3
from recording import compact_state
from agents.match3.registry import create_agent
import human_review

class HumanReviewTests(unittest.TestCase):
    def test_saved_state_verified_and_gap_decomposed(self):
        e=Match3('royal-kingdom-69');e.reset('review')
        action=e.legal_actions()[-1]
        snapshot=dict(step=0,observation=e.observe(),agent=None,outcome=e.outcome(),legalActions=e.legal_actions())
        episode=dict(schemaVersion=2,environment=e.metadata,seed='review',states=[compact_state(snapshot)],decisions=[dict(beforeStateId='s0',action=action,rationale='My explanation')])
        with patch.object(human_review,'read_episode',return_value=episode):
            r=human_review.inspect(dict(humanEpisode='test',step=0));h=r['humanReview']
            self.assertAlmostEqual(sum(t['difference'] for t in h['terms']),h['humanScore']-h['agentScore'])
            self.assertEqual(h['reason'],'My explanation')
            episode['states'][0]['observation']['moves']=1
            with self.assertRaisesRegex(ValueError,'differs'):human_review.inspect(dict(humanEpisode='test',step=0))
        with self.assertRaises(ValueError):human_review.read_episode('../bad')

    def test_legacy_rectangular_state_without_absent_mask(self):
        e=Match3('candy-46-royal',directional_swaps=True);e.reset('legacy-review')
        snapshot=dict(step=0,observation=e.observe(),agent=None,outcome=e.outcome(),legalActions=e.legal_actions())
        saved=compact_state(snapshot)
        saved['observation'].pop('absent')
        episode=dict(schemaVersion=2,environment=e.metadata,seed='legacy-review',states=[saved],
                     decisions=[dict(beforeStateId='s0',action=e.legal_actions()[0],rationale='Legacy reason')])
        with patch.object(human_review,'read_episode',return_value=episode):
            result=human_review.inspect({'humanEpisode':'test','step':0})
            self.assertEqual(result['humanReview']['reason'],'Legacy reason')

    def test_v22_review_uses_selected_policy_and_supplied_parameters(self):
        from agents.match3.human_v2_2.policy import load_parameters
        e=Match3('pilot');e.reset('v22-review')
        snapshot=dict(step=0,observation=e.observe(),agent=None,outcome=e.outcome(),legalActions=e.legal_actions())
        episode=dict(schemaVersion=2,environment=e.metadata,seed='v22-review',states=[compact_state(snapshot)],
                     decisions=[dict(beforeStateId='s0',action=e.legal_actions()[0],rationale='Create a useful rocket')])
        parameters=load_parameters();parameters['weights']['rocket_preparation']=1.25
        with patch.object(human_review,'read_episode',return_value=episode):
            r=human_review.inspect({'humanEpisode':'test','step':0},parameters=parameters,agent_id='human-v2.2')
        self.assertEqual(r['agent'],'human-v2.2')
        self.assertEqual(r['policyId'],'human-rationale-v2.2.3')
        terms=r['ranking'][0]['contributions']
        self.assertEqual(next(t['weight'] for t in terms if t['id']=='rocket_preparation'),1.25)
