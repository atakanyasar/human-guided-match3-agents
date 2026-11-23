from copy import deepcopy
import unittest
from scripts.compare_evaluations import assemble


def source(agent,moves):
    return {'id':agent+'-run','manifest':{'seeds':['a','b','c'],'levels':['pilot'],
            'provenance':{'fileHashes':{'backend/match3.py':'same-engine'}}},
            'episodes':[dict(agent=agent,level='pilot',seed=s,status='won',won=True,
                             movesUsed=moves,movesRemaining=100-moves,moveLimit=100,
                             goalProgress=1,seconds=2,decisionSeconds=1,simulationCalls=0,
                             environment={'id':'match3','version':'0.10.0'}) for s in ('a','b','c')]}


class ComparisonRunTests(unittest.TestCase):
    def test_shared_subset_preserves_sources_and_episode_identity(self):
        a,b=source('v2',12),source('v22',10);before=deepcopy((a,b))
        m,rows,summary=assemble([(a,'v2'),(b,'v22')],2,'Comparison')
        self.assertEqual(m['seeds'],['a','b']);self.assertEqual(len(rows),4)
        self.assertEqual(rows[1]['sourceEpisode'],{'run':'v22-run','index':0})
        self.assertEqual(summary[0]['meanMovesToWin'],12)
        self.assertEqual((a,b),before)

    def test_mismatched_engine_budget_or_environment_is_rejected(self):
        for change in ('engine','budget','environment'):
            a,b=source('v2',12),source('v22',10)
            if change=='engine':b['manifest']['provenance']['fileHashes']['backend/match3.py']='different'
            elif change=='budget':b['episodes'][0]['moveLimit']=29
            else:b['episodes'][0]['environment']['version']='0.9.0'
            with self.assertRaises(ValueError):assemble([(a,'v2'),(b,'v22')],2,'Comparison')
