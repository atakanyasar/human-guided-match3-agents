import unittest
from optimization.random_search import dominates, propose, summarize_levels


class RandomSearchTests(unittest.TestCase):
    def test_accepts_net_relative_gain(self):
        levels=('64','69')
        def scores(a,b):
            return {'64':dict(failures=0,meanMoves=a),'69':dict(failures=0,meanMoves=b)}
        self.assertTrue(dominates(scores(40,61),scores(50,60),levels))
        self.assertTrue(dominates(scores(95,101),scores(100,100),levels))
        self.assertFalse(dominates(scores(99,105),scores(100,100),levels))
        self.assertFalse(dominates(scores(95,105),scores(100,100),levels))
        self.assertFalse(dominates(scores(50,60),scores(50,60),levels))
        self.assertTrue(dominates(scores(49,60),scores(50,60),levels))

    def test_three_to_one_percentage_tradeoff(self):
        def scores(a, b):
            return {'64': dict(failures=0, meanMoves=a),
                    '69': dict(failures=0, meanMoves=b)}
        levels = ('64', '69')
        baseline = scores(100, 50)
        self.assertTrue(dominates(scores(95, 50.5), baseline, levels))
        self.assertFalse(dominates(scores(98, 50.5), baseline, levels))
        self.assertTrue(dominates(scores(97, 50.5), baseline, levels))
        candidate = scores(95, 50.5)
        candidate['69']['failures'] = 1
        self.assertFalse(dominates(candidate, baseline, levels))

    def test_momentum_reuses_coordinate_direction_and_step(self):
        params={'weights':{'a':0,'b':2}}
        candidate,change=propose(params,params,('a','b'),1,'run',
                                dict(weight='a',direction=1,step=3))
        self.assertEqual(candidate['weights']['a'],3)
        self.assertEqual(params['weights']['a'],0)
        continued,_=propose(candidate,params,('a','b'),2,'run',
                           dict(weight='a',direction=1,step=4.5))
        self.assertEqual(continued['weights']['a'],7.5)

    def test_failed_episode_has_full_budget_cost(self):
        rows=[dict(level='64',status='won',movesUsed=40),dict(level='64',status='timeout')]
        self.assertEqual(summarize_levels(rows,('64',))['64'],
                         dict(episodes=2,failures=1,meanMoves=70,meanMovesToWin=40))
