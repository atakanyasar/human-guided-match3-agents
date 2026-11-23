import unittest
from unittest.mock import patch
from test_royal_rules import board
from match3 import Match3
from agents.match3.helpers import Match3Features
from agents.match3.human_v2_2.patterns import detect


def layout(color=0):
    e=board()
    for c,v in enumerate((2,2,1,2,2)):e.board[5][c]=v
    e.board[3][2]=2
    e.board[4][0]=0;e.board[4][1]=3;e.board[4][2]=0;e.board[3][1]=0
    for r in range(8):
        for c in range(8):e.board[r][c]=(e.board[r][c]+color)%5
    return e


class GapPreparationTests(unittest.TestCase):
    def evidence(self,e,action):
        before=e.observe();rng=e.rng.getstate()
        with patch.object(Match3,'step',side_effect=AssertionError('No sampled rollout')):
            context=Match3Features(e).structural_setup_context(action)
        self.assertTrue(context['supported'])
        self.assertEqual(e.observe(),before);self.assertEqual(e.rng.getstate(),rng)
        return context,detect(context)['color_preparation']

    def test_normal_match_and_rocket_enable_the_same_color_ball_for_all_colors(self):
        for color in range(5):
            for method in ('match','tap','swap','chain'):
                e=layout(color)
                if method=='match':a={'type':'swap','from':[3,1],'to':[4,1]}
                else:
                    e.specials[4][7]='rocket-h';a={'type':'activate','at':[4,7]}
                    if method=='swap':a={'type':'swap','from':[4,6],'to':[4,7]}
                    if method=='chain':
                        e.specials[0][7]='rocket-v';a={'type':'activate','at':[0,7]}
                _,patterns=self.evidence(e,a)
                target=next(x for x in patterns if x['position']==[5,2])
                self.assertEqual(target['followupAction'],{'type':'swap','from':[4,2],'to':[5,2]})
                self.assertIn({'at':[5,2],'source':[3,2]},target['tileSources'])
                self.assertEqual(len(target['matchCells']),5)

    def test_a_hit_that_only_unlocks_or_damages_a_gap_is_not_a_clear(self):
        for blocker in ('chain','crate'):
            e=layout();e.specials[4][7]='rocket-h'
            e.goal_targets={'chain':1,'crate':1};e.goal_cleared={'chain':0,'crate':0}
            if blocker=='chain':e.chains[4][2]=1
            else:e.obstacles[4][2]=2;e.obstacle_types[4][2]='crate';e.board[4][2]=None
            _,patterns=self.evidence(e,{'type':'activate','at':[4,7]})
            self.assertFalse(any(x['position']==[5,2] for x in patterns))

    def test_bomb_and_rocket_combo_are_deterministic_supported_effects(self):
        e=layout();e.specials[7][7]='bomb'
        context,_=self.evidence(e,{'type':'activate','at':[7,7]})
        self.assertIn([7,7],context['removedCells'])
        e=layout();e.specials[4][6]='rocket-v';e.specials[4][7]='rocket-h'
        context,_=self.evidence(e,{'type':'swap','from':[4,6],'to':[4,7]})
        self.assertIn([4,2],context['removedCells'])

    def test_more_than_one_intervening_cell_can_be_removed(self):
        e=layout();e.board[2][2]=2;e.board[3][2]=0
        e.specials[3][6]='rocket-h';e.specials[3][7]='rocket-v';e.specials[4][7]='rocket-h'
        _,patterns=self.evidence(e,{'type':'activate','at':[3,6]})
        target=next(x for x in patterns if x['position']==[5,2])
        self.assertIn({'at':[5,2],'source':[2,2]},target['tileSources'])
