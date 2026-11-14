import unittest
from recording import compact_observation
from match3 import Match3


class CompactRecordingTests(unittest.TestCase):
    def test_single_grid_preserves_layers_and_hides_cells(self):
        env=Match3();env.reset('compact')
        s=env.observe();s['board'][0][0]=1;s['chains'][0][0]=1;s['grass'][0][0]=2
        s['specials'][0][1]='bomb';s['covered'][0][2]=True
        result=compact_observation(s)
        self.assertEqual(result['grid'][0][0],{'tile':'gold','chain':1,'grass':2})
        self.assertEqual(result['grid'][0][1],{'special':'bomb'})
        self.assertEqual(result['grid'][0][2],{'covered':True})
        self.assertNotIn('board',result)
        self.assertNotIn('obstacles',result)
        self.assertIn('board',s)
