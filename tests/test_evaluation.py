import unittest
from scripts.evaluate import run_episode, summarize, bounded_episode


class EvaluationTests(unittest.TestCase):
    def test_reproducible_episode_and_metrics(self):
        a=run_episode('random','candy-46-royal','eval-unit')
        b=run_episode('random','candy-46-royal','eval-unit')
        for key in ('actions','won','goals','movesUsed','movesRemaining','goalProgress','agentConfig'):
            self.assertEqual(a[key],b[key])
        self.assertEqual(a['movesUsed']+a['movesRemaining'],100)
        self.assertEqual(a['moveLimit'],100)
        self.assertEqual(a['originalMoveLimit'],15)
        self.assertEqual(a['simulationCalls'],0)
        rows=[dict(a,agent='random',level='test',status='lost',won=False),dict(agent='random',level='test',status='timeout')]
        result=summarize(rows)[0]
        self.assertEqual(result['attempted'],2);self.assertEqual(result['completed'],1)
        self.assertEqual(result['timeouts'],1)
        self.assertEqual(result['meanGoalProgress'],a['goalProgress'])
        won=dict(a,status='won',won=True,movesUsed=7,movesRemaining=8,agent='random',level='test')
        summary=summarize(rows+[won])[0]
        self.assertEqual(summary['meanMovesToWin'],7)
        self.assertEqual(summary['bestMovesToWin'],7)

    def test_worker_error_is_reported(self):
        result=bounded_episode('unknown','pilot','error',10)
        self.assertEqual(result['status'],'error')
        self.assertIn('Unknown agent',result['error'])
