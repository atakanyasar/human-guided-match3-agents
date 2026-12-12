"""Engine-measured goal credit (Match3Features.goal_effect) on the harder levels."""
from collections import defaultdict
from copy import deepcopy
from itertools import count
import json
import unittest

from match3 import Match3
from agents.match3.helpers import Match3Features

LEVELS = ('royal-kingdom-48', 'royal-kingdom-64', 'royal-kingdom-69')


def level(name, seed='goal-effect-001'):
    env = Match3(name)
    env.reset(seed)
    return env


def special(env, r, c, kind):
    """Put a power-up on a plain cell (or a cleared obstacle cell)."""
    env.obstacles[r][c] = env.obstacle_types[r][c] = env.grass[r][c] = env.chains[r][c] = None
    env.board[r][c], env.specials[r][c] = env.tile_colors[0], kind
    return {'type': 'activate', 'at': [r, c]}


def credited(env, action, *, sampled=False):
    """``(credit before the first gravity, total credit)`` of a real engine step."""
    real, first = deepcopy(env), []
    start, gravity = dict(real.goal_cleared), real.gravity

    def observed():
        if not first:
            first.append(delta())
        gravity()

    def delta():
        return {k: real.goal_cleared[k] - start[k] for k, target in real.goal_targets.items() if target > start[k]}

    real.gravity = observed
    if not sampled:
        refill = count(-1, -1)
        real.random_color = lambda: next(refill)
        real.fresh = lambda: None
        real.collected = defaultdict(int, enumerate(real.collected))
    assert real.step(action)['ok']
    return first[0], delta()


class GoalEffect(unittest.TestCase):
    def test_plain_moves_match_the_engine_and_leave_the_game_untouched(self):
        for name in LEVELS:
            env = level(name)
            before, rng = env.observe(), env.rng.getstate()
            sensor = Match3Features(env)
            for action in env.legal_actions():
                with self.subTest(level=name, action=action):
                    effect = sensor.goal_effect(action)
                    first, total = credited(env, action)
                    self.assertEqual(effect['firstWave']['certainty'], 'exact')
                    self.assertEqual(effect['firstWave']['goalDelta'], first)
                    cascade = effect['knownCascade']['goalDelta']
                    final = (effect['furtherProjection'] or {'goalDelta': cascade})['goalDelta']
                    self.assertEqual(final, total)
                    _, sampled = credited(env, action, sampled=True)
                    self.assertTrue(all(first[k] <= cascade[k] <= sampled[k] for k in first),
                                    'real refills can only add to the guaranteed minimum')
                    self.assertIn('unknown-refill', [u['code'] for u in effect['uncertainty']])
                    json.dumps(effect)
            self.assertEqual((env.observe(), env.rng.getstate()), (before, rng))

    def test_column_hit_is_not_column_credit(self):
        env = level('royal-kingdom-64')
        action = special(env, 7, 1, 'rocket-h')
        wave = Match3Features(env).goal_effect(action)['firstWave']
        column = next(e for e in wave['effects'] if e['type'] == 'column')
        self.assertEqual((len(column['removedCells']), column['goalCredit'], column['activeGoal']), (3, 0, True))
        self.assertEqual((wave['certainty'], wave['goalDelta']['column']), ('exact', 0))

        group = env.columns['column-1']
        for r, c in list(group)[:-1]:  # only the lowest cell of the first column is left
            env.obstacles[r][c] = env.obstacle_types[r][c] = None
            env.board[r][c] = env.tile_colors[r % 2]
            group.remove([r, c])
        action = special(env, 10, 3, 'rocket-h')
        env.columns['column-2'].remove([10, 3])
        self.assertEqual(Match3Features(env).goal_effect(action)['firstWave']['goalDelta']['column'], 1)

    def test_birdhouse_credits_an_owl_without_removing_the_obstacle(self):
        env = level('royal-kingdom-69')
        action = special(env, 7, 2, 'rocket-v')
        wave = Match3Features(env).goal_effect(action)['firstWave']
        self.assertEqual(wave['goalDelta'], credited(env, action)[0])
        owl = next(e for e in wave['effects'] if e['type'] == 'owl')
        self.assertEqual((owl['goalCredit'], owl['removedCells']), (1, []))
        lantern = next(e for e in wave['effects'] if e['type'] == 'lantern')
        self.assertEqual((len(lantern['damagedCells']), lantern['goalCredit']), (5, 0), 'one of two layers each')

    def test_turtle_exit_belongs_to_the_known_fall_not_the_first_wave(self):
        env = level('royal-kingdom-64')
        for r in range(2, 11):
            env.obstacles[r][8] = env.obstacle_types[r][8] = None
            env.board[r][8] = env.tile_colors[r % 2]
        env.turtles[9][8], env.board[9][8] = True, None
        action = special(env, 10, 8, 'rocket-h')
        effect = Match3Features(env).goal_effect(action)
        self.assertEqual(effect['firstWave']['goalDelta']['turtle'], 0)
        self.assertGreaterEqual(effect['knownCascade']['goalDelta']['turtle'], 1)
        self.assertEqual(effect['knownCascade']['certainty'], 'at-least')

    def test_random_propeller_target_is_a_minimum_and_a_single_target_is_exact(self):
        env = level('royal-kingdom-69')
        action = special(env, 8, 2, 'propeller')
        effect = Match3Features(env).goal_effect(action)
        self.assertEqual(effect['firstWave']['certainty'], 'at-least')
        self.assertIn('random-target', [u['code'] for u in effect['uncertainty']])
        self.assertIsNone(effect['furtherProjection'])
        for seed in range(4):
            other = deepcopy(env)
            other.rng.seed(seed)
            real = credited(other, action, sampled=True)[0]
            self.assertTrue(all(effect['firstWave']['goalDelta'][k] <= real[k] for k in real))

        for r in range(env.height):
            for c in range(env.size):
                if env.obstacles[r][c] or env.grass[r][c]:
                    env.obstacles[r][c] = env.obstacle_types[r][c] = env.grass[r][c] = None
                    env.board[r][c] = env.tile_colors[(r + c) % 2]
        env.obstacles[7][8], env.obstacle_types[7][8], env.board[7][8] = 1, 'crate', None
        wave = Match3Features(env).goal_effect(action)['firstWave']
        self.assertEqual((wave['certainty'], wave['goalDelta']['crate']), ('exact', 1))

    def test_random_rocket_conversion_is_unknown(self):
        env = level('royal-kingdom-69')
        special(env, 8, 1, 'color')
        special(env, 8, 2, 'rocket-h')
        effect = Match3Features(env).goal_effect({'type': 'swap', 'from': [8, 1], 'to': [8, 2]})
        self.assertEqual((effect['firstWave']['certainty'], effect['firstWave']['goalDelta']), ('unknown', None))
        self.assertEqual(effect['knownCascade']['certainty'], 'unknown')

    def test_illegal_action_is_refused(self):
        with self.assertRaises(ValueError):
            Match3Features(level('royal-kingdom-48')).goal_effect({'type': 'activate', 'at': [0, 0]})


if __name__ == '__main__':
    unittest.main()
