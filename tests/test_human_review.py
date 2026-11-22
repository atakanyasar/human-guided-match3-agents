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
