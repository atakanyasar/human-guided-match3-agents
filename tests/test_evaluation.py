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

    def test_llm_agents_are_labelled_as_fallback(self):
        from scripts.evaluate import FALLBACK_LABELS, display_label
        self.assertEqual(display_label('greedy'),'greedy')
        for agent,label in FALLBACK_LABELS.items():
            row=bounded_episode(agent,'pilot','fallback-unit',60,2,None,display_label(agent))
            self.assertIn(row['status'],('won','lost'),row.get('error'))
            self.assertEqual((row['agent'],row['policyAgent'],row['level']),(label,agent,'pilot'))
            self.assertEqual(row['decisionSources'],['evidence-fallback'])
            summary=summarize([row])[0]
            self.assertEqual((summary['agent'],summary['level'],summary['decisionSource']),
                             (label,'pilot','evidence-fallback'))

    def test_every_playable_level_is_selectable(self):
        from match3 import Match3
        from scripts.evaluate import LEVELS
        self.assertEqual(set(LEVELS),{'pilot','curtain-garden','candy-46-royal','double-passage','locked-aqueduct',
                                      'stone-vault','owl-corridor','birdhouse-ridge','owl-stairs','chalice-terrace','royal-kingdom-48','royal-kingdom-64','royal-kingdom-69'})
        for level in LEVELS:self.assertTrue(Match3(level).metadata)

    def test_seed_subset_is_explicit_and_deterministic(self):
        from scripts.evaluate import select_seeds
        splits={'train':['a','b','c']}
        self.assertEqual(select_seeds(splits,'train',2),['a','b'])
        self.assertEqual(select_seeds(splits,'train'),['a','b','c'])
        for count in (0,-1,4,True):
            with self.assertRaises(ValueError):select_seeds(splits,'train',count)
        self.assertEqual(splits['train'],['a','b','c'])
