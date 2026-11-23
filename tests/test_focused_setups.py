import unittest
from unittest.mock import patch
from test_royal_rules import board
from test_gap_preparation import layout
from agents.match3.helpers import Match3Features
from agents.match3.local_setup import build


class FocusedSetupTests(unittest.TestCase):
    def test_no_target_means_no_projection(self):
        e=board()
        def forbidden(action):raise AssertionError('No speculative projection allowed')
        result=build(e,e.legal_actions(),forbidden)
        self.assertEqual(result['targets'],[])
        self.assertEqual(result['statistics']['validatedActions'],0)

    def test_existing_match_or_rocket_is_selected_by_focused_color(self):
        for mode in ('match','rocket'):
            e=layout()
            action={'type':'swap','from':[3,1],'to':[4,1]}
            if mode=='rocket':e.specials[4][7]='rocket-h';action={'type':'activate','at':[4,7]}
            before=e.observe();rng=e.rng.getstate();sensor=Match3Features(e)
            with patch.object(Match3Features,'rationale_transition',side_effect=AssertionError('No sampling')):
                result=sensor.focused_setup_contexts()
            context=result['contexts'][repr(action)]
            item=next(x for x in context['opportunities'] if x['type']=='color' and x['position']==[5,2])
            self.assertEqual(item['focus']['target']['color'],2)
            self.assertEqual(item['focus']['source'],[3,2])
            self.assertEqual(item['focus']['requiredCells'],[[4,2]])
            self.assertLess(result['statistics']['validatedActions'],len(e.legal_actions()))
            self.assertEqual(e.observe(),before);self.assertEqual(e.rng.getstate(),rng)

    def test_no_current_clearer_does_not_search_for_a_future_one(self):
        e=layout()
        # Restrict the input to an actual legal move that cannot clear q.
        from agents.match3.local_setup import affected_cells
        actions=[a for a in e.legal_actions() if (4,2) not in affected_cells(e,a)]
        self.assertTrue(actions)
        def forbidden(action):raise AssertionError('Irrelevant action must not be projected')
        # Isolate this target so unrelated targets cannot legitimately validate.
        from agents.match3.local_setup import targets
        target=next(t for t in targets(e) if t['type']=='color' and t['gap']==[5,2])
        with patch('agents.match3.local_setup.targets',return_value=[target]):
            result=build(e,actions,forbidden)
        self.assertEqual(result['statistics']['validatedActions'],0)

    def test_existing_legal_swap_can_transfer_the_donor_from_another_column(self):
        e=layout()
        e.board[4][2]=0;e.board[4][3]=2;e.board[4][4]=e.board[4][5]=0
        action={'type':'swap','from':[4,2],'to':[4,3]}
        self.assertIn(action,e.legal_actions())
        result=Match3Features(e).focused_setup_contexts()
        item=next(x for x in result['contexts'][repr(action)]['opportunities']
                  if x['type']=='color' and x['position']==[5,2])
        self.assertEqual(item['focus']['source'],[4,3])
        self.assertEqual(item['focus']['entry'],[4,2])
        self.assertEqual(item['focus']['requiredCells'],[])
