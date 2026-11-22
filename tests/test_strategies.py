import unittest
from unittest.mock import patch
from agents.match3.prior_v1 import policy
from agents.match3.config import load_parameters
from match3 import Match3
from agents.match3.greedy_v1.policy import recommend_greedy


class StrategyTests(unittest.TestCase):
    def test_empty_policy_and_baseline(self):
        env = Match3(); env.reset('empty-strategies')
        before, rng = env.observe(), env.rng.getstate()
        with patch.object(policy, 'STRATEGIES', ()):
            result = policy.recommend(env)
            self.assertEqual(result, policy.recommend(env))
        self.assertEqual(result['strategyIds'], [])
        self.assertTrue(all(x['score'] == 0 and x['contributions'] == [] for x in result['ranking']))
        self.assertTrue(any(x['score'] > 0 for x in recommend_greedy(env)['ranking']))
        self.assertEqual(before, env.observe()); self.assertEqual(rng, env.rng.getstate())

    def test_weighted_contributions_and_invalid_values(self):
        params = load_parameters(); params['weights'].update(first=2, second=3)
        with patch.object(policy, 'STRATEGIES', (('first', lambda f,p: 0.5), ('second', lambda f,p: -1))):
            self.assertEqual(policy.score_move({}, params), -2)
            self.assertEqual([x['score'] for x in policy.strategy_contributions({}, params)], [1, -3])
        for value in (float('nan'), float('inf'), 2, True):
            with patch.object(policy, 'STRATEGIES', (('first', lambda f,p: value),)):
                with self.assertRaises(ValueError): policy.score_move({}, params)

    def test_prior_policy_rewards_objectives_and_preserves_game(self):
        env=Match3('candy-46-royal');env.reset('prior')
        before,rng=env.observe(),env.rng.getstate()
        result=policy.recommend(env)
        self.assertEqual(result,policy.recommend(env))
        self.assertEqual(env.observe(),before);self.assertEqual(env.rng.getstate(),rng)
        for item in result['ranking']:
            self.assertAlmostEqual(item['score'],sum(x['score'] for x in item['contributions']))
        f=dict(goalHitEstimate=0,blockerHitEstimate=0,createdSpecials=[],movesLeft=5,immediateClearCount=3,usesSpecial=False)
        base=policy.score_move(f)
        f.update(goalHitEstimate=1,blockerHitEstimate=1)
        self.assertGreater(policy.score_move(f),base)
