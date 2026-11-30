import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from copy import deepcopy

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import search_random_weights as search


class ConfirmationTests(unittest.TestCase):
    def test_only_independent_confirmation_can_promote_candidate(self):
        for confirmation_moves,expected in ((70,False),(45,True)):
            with self.subTest(expected=expected), TemporaryDirectory() as directory:
                root=Path(directory)
                initial=search.defaults()
                source=root/'initial.json';source.write_text(json.dumps(initial))
                candidate=deepcopy(initial);candidate['weights']['v2_finish']+=1
                clock=[0]
                seen=[]
                def episode(agent,level,seed,timeout,limit,parameters):
                    seen.append(seed)
                    is_candidate=parameters==candidate
                    moves=confirmation_moves if seed.startswith('random-confirm-') else 40
                    return dict(level=level,seed=seed,status='won',movesUsed=moves if is_candidate else 50)
                def stop_after_trial(directory,state):
                    if state['trials']:clock[0]=61
                args=['search','--output',str(root/'run'),'--initial-parameters',str(source),
                      '--status-file',str(root/'status.json'),'--minutes','1']
                change=dict(weight='v2_finish',direction=1,step=1,before=6,after=7)
                with patch.object(sys,'argv',args), patch.object(search,'bounded_episode',side_effect=episode), \
                     patch.object(search,'propose',return_value=(candidate,change)), \
                     patch.object(search.time,'monotonic',side_effect=lambda:clock[0]), \
                     patch.object(search,'heatmap',side_effect=stop_after_trial), patch('builtins.print'):
                    search.main()
                state=json.loads((root/'run/search.json').read_text())
                self.assertEqual(state['trials'][0]['accepted'],expected)
                self.assertEqual(state['current'],candidate if expected else initial)
                self.assertEqual(len({s for s in seen if s.startswith('random-search-')}),4)
                self.assertEqual(len({s for s in seen if s.startswith('random-confirm-')}),6)
