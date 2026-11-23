import unittest
from unittest.mock import patch
from test_royal_rules import board
from agents.match3.helpers import Match3Features
from agents.match3.human_v2_2.patterns import detect
from agents.match3.human_v2_2.policy import recommend_human_v2_2
from match3 import Match3


def setup_board(color=2):
    e=board()
    e.goal_targets={'crate':1};e.goal_cleared={'crate':0}
    e.obstacles[0][1]=1;e.obstacle_types[0][1]='crate';e.board[0][1]=None
    for c,v in enumerate((2,1,2,2)):e.board[5][c]=v
    e.board[3][1]=2
    e.board[6][1]=4 # No already-available direct completion from below.
    e.board[4][0]=e.board[4][1]=0;e.board[4][2]=3;e.board[3][2]=0
    # Permute colors, rather than encoding a purple/yellow-specific pattern.
    for r in range(8):
        for c in range(8):
            if e.board[r][c] is not None:e.board[r][c]=(e.board[r][c]+color)%5
    return e,{'type':'swap','from':[3,2],'to':[4,2]}


class StructuralPatternsTests(unittest.TestCase):
    def test_known_drop_prepares_positioned_rocket_for_every_color(self):
        for color in range(5):
            e,a=setup_board(color);before=e.observe();rng=e.rng.getstate()
            with patch.object(Match3,'step',side_effect=AssertionError('Rollout forbidden')):
                context=Match3Features(e).structural_setup_context(a)
            self.assertTrue(context['supported'])
            evidence=detect(context)['rocket_preparation']
            target=next(x for x in evidence if x['position']==[5,1] and x['type']=='rocket-v')
            self.assertEqual(target['followupAction'],{'type':'swap','from':[4,1],'to':[5,1]})
            self.assertIn([0,1],target['goalTargets'])
            self.assertIn({'at':[5,1],'source':[3,1]},target['tileSources'])
            self.assertEqual(e.observe(),before);self.assertEqual(e.rng.getstate(),rng)
            self.assertTrue(any(v is None for row in context['knownBoard'] for v in row))

    def test_v22_never_calls_sampled_setup(self):
        e,a=setup_board()
        with patch.object(Match3Features,'rationale_transition',side_effect=AssertionError('No sampled setup')):
            r=recommend_human_v2_2(e)
        self.assertEqual(r['id'],'human-rationale-v2.2.3')
        self.assertEqual(r['simulationCalls'],0)
        row=next(x for x in r['ranking'] if x['action']==a)
        self.assertTrue(row['patterns']['rocket_preparation'])

    def test_random_special_activation_is_explicitly_unsupported(self):
        e,a=setup_board();e.specials[7][7]='propeller'
        context=Match3Features(e).structural_setup_context({'type':'activate','at':[7,7]})
        self.assertFalse(context['supported'])
        self.assertEqual(detect(context)['rocket_preparation'],[])

    def test_new_pattern_plugin_needs_no_policy_dispatch_change(self):
        from agents.match3.human_v2_2 import patterns
        from agents.match3.human_v2_2.policy import load_parameters
        e,a=setup_board();parameters=load_parameters();parameters['weights']['extension_example']=2
        plugin=patterns.Pattern('extension_example',lambda context: [{'goalReach':1}] if context['supported'] else [],'availability')
        with patch.object(patterns,'PATTERNS',patterns.PATTERNS+(plugin,)):
            result=recommend_human_v2_2(e,parameters)
        self.assertIn('extension_example',result['strategyIds'])
        row=next(x for x in result['ranking'] if x['action']==a)
        term=next(x for x in row['contributions'] if x['id']=='extension_example')
        self.assertEqual(term['score'],2)
