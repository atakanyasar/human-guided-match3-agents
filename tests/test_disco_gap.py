import unittest
from test_royal_rules import board
from agents.match3.local_setup import disco_gap, targets
from agents.match3.first_wave import _gaps


class DiscoGapTests(unittest.TestCase):
    def test_only_center_gap_is_counted_in_both_orientations(self):
        for vertical in (False,True):
            for gap in range(5):
                with self.subTest(vertical=vertical,gap=gap):
                    env=board()
                    cells=[(1+i,3) if vertical else (3,1+i) for i in range(5)]
                    for i,(r,c) in enumerate(cells):
                        env.board[r][c]=1 if i==gap else 2
                    evidence=[t for t in targets(env,centered_disco=True)
                              if t['type']=='color' and t['cells']==[list(p) for p in cells]]
                    self.assertEqual(bool(evidence),gap==2)
                    start=cells[0]
                    found=any((r,c)==start and (dr,dc)==((1,0) if vertical else (0,1))
                              and color==2 for r,c,dr,dc,color,point in _gaps(env))
                    self.assertEqual(found,gap==2)

    def test_unknown_refill_can_only_fill_center(self):
        self.assertTrue(disco_gap([2,2,-1,2,2]))
        self.assertFalse(disco_gap([-1,2,2,2,2]))
        self.assertFalse(disco_gap([None,None,2,None,None]))
        self.assertFalse(disco_gap([2,2,2,2,2]))
