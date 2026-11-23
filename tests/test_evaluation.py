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

    def test_parameter_variant_is_separate_and_traceable(self):
        from agents.match3.greedy_v1.policy import load_parameters
        from agents.match3.config import parameter_hash
        original=load_parameters();candidate=load_parameters()
        candidate['weights']['immediate_clear']=7
        row=bounded_episode('greedy','pilot','variant-unit',20,1,candidate,'greedy-candidate')
        self.assertEqual(row['status'],'lost')
        self.assertEqual(row['agent'],'greedy-candidate')
        self.assertEqual(row['policyAgent'],'greedy')
        self.assertEqual(row['agentConfig']['parameterHash'],parameter_hash(candidate))
        self.assertEqual(load_parameters(),original)

    def test_seed_subset_is_explicit_and_deterministic(self):
        from scripts.evaluate import select_seeds
        splits={'train':['a','b','c']}
        self.assertEqual(select_seeds(splits,'train',2),['a','b'])
        self.assertEqual(select_seeds(splits,'train'),['a','b','c'])
        for count in (0,-1,4,True):
            with self.assertRaises(ValueError):select_seeds(splits,'train',count)
        self.assertEqual(splits['train'],['a','b','c'])
