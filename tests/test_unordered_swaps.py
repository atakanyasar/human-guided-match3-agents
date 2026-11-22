import unittest
from copy import deepcopy
from match3 import Match3,canonical_action
from agents.match3.helpers import Match3Features

class UnorderedSwapTests(unittest.TestCase):
    def test_reverse_actions_have_identical_features_and_transitions(self):
        for level in ('pilot','candy-46-royal','royal-kingdom-69'):
            e=Match3(level);e.reset('unordered')
            swaps=[a for a in e.legal_actions() if a['type']=='swap']
            keys=[repr(canonical_action(a)) for a in swaps]
            self.assertEqual(len(keys),len(set(keys)))
            for a in swaps[:4]:
                reverse=dict(type='swap',**{'from':a['to'],'to':a['from']})
                sensor=Match3Features(e)
                self.assertEqual(sensor.rationale_features(a),sensor.rationale_features(reverse))
                x,y=deepcopy(e),deepcopy(e)
                self.assertEqual(x.step(a),y.step(reverse))
                self.assertEqual(x.observe(),y.observe());self.assertEqual(x.rng.getstate(),y.rng.getstate())

    def test_special_combos_and_creation_anchors_ignore_direction(self):
        e=Match3();e.reset('combo-direction')
        e.specials[0][0]='color';e.specials[0][1]='rocket-h'
        a={'type':'swap','from':[0,0],'to':[0,1]};b={'type':'swap','from':[0,1],'to':[0,0]}
        x,y=deepcopy(e),deepcopy(e)
        self.assertEqual(x.step(a),y.step(b));self.assertEqual(x.observe(),y.observe())

    def test_creation_anchor_is_identical(self):
        from test_royal_rules import board
        e=board()
        for r,c in [(0,0),(0,1),(1,0),(1,2)]:e.board[r][c]=0
        e.board[1][1]=3
        a={'type':'swap','from':[1,2],'to':[1,1]}
        b={'type':'swap','from':[1,1],'to':[1,2]}
        x,y=deepcopy(e),deepcopy(e)
        result=x.step(a)
        self.assertGreater(result['created'],0)
        self.assertEqual(result,y.step(b))
        self.assertEqual(x.observe(),y.observe())
