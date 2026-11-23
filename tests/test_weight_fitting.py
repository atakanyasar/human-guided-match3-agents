import unittest
from optimization.ranking import fit,metrics,constraints


def decision(values,human=0,ties=None):
    return {'episode':'synthetic','step':0,'reason':'test','humanIndex':human,
            'candidates':[{'values':v,'randomScore':(ties or [0.9,0.1])[i],
                           'action':{'type':'activate','at':[0,i]}} for i,v in enumerate(values)]}


class WeightFittingTests(unittest.TestCase):
    def test_regularized_solution_matches_analytic_minimum(self):
        result=fit([decision([[1],[0]])],[0],regularization=0.5,max_sweeps=30)
        self.assertAlmostEqual(result['last']['weights'][0],2/3,places=7)
        objectives=[r['objective'] for r in result['history']]
        self.assertTrue(all(b<=a+1e-10 for a,b in zip(objectives,objectives[1:])))

    def test_separable_preferences_and_nonnegative_weights(self):
        d=[decision([[1,0],[0,1]])]
        result=fit(d,[0,4],regularization=0,max_sweeps=30)
        self.assertEqual(metrics(d,result['selected']['weights'])['matches'],1)
        self.assertTrue(all(w>=0 for w in result['last']['weights']))
        self.assertEqual(metrics(d,result['last']['weights'])['strictMarginDecisions'],1)
        self.assertEqual(result,fit(d,[0,4],regularization=0,max_sweeps=30))

    def test_identical_features_keep_actual_seeded_tie_break(self):
        d=[decision([[1],[1]],ties=[0.1,0.9])]
        m=metrics(d,[100])
        self.assertEqual(m['matches'],0)
        self.assertEqual(m['decisions'][0]['identicalFeatureAlternatives'],[1])
        self.assertEqual(m['decisions'][0]['gap'],0)

    def test_each_decision_has_equal_total_constraint_weight(self):
        a=decision([[1],[0]]);b=decision([[1],[0],[0]],ties=[0.9,0.2,0.1])
        rows=constraints([a,b])
        self.assertAlmostEqual(rows[0][1],sum(q for _,q in rows[1:]))

    def test_unobserved_weight_keeps_starting_value(self):
        result=fit([decision([[1,0],[0,0]])],[0,18],regularization=0,max_sweeps=30)
        self.assertEqual(result['last']['weights'][1],18)
