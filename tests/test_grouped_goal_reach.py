from unittest.mock import patch
import unittest
from match3 import Match3
from agents.match3.helpers import Match3Features
from agents.match3.pattern_sensors import rocket_activation_options
from agents.match3.human_v3.policy import recommend_human_v3


class GroupedGoalReachTests(unittest.TestCase):
    def environment(self):
        env=Match3('royal-kingdom-64');env.reset('grouped-reach')
        return env

    def test_vertical_rocket_counts_one_column_and_three_groups_separately(self):
        env=self.environment()
        # Put a hypothetical unlocked rocket just above the remaining column.
        for c in (2,3,4):
            env.damage_obstacle(0,c)
            env.board[0][c]=1
        env.specials[0][2]='rocket-v'
        options=rocket_activation_options(env,'rocket-v',[0,2],grouped_targets=True)
        tap=next(x for x in options if x['action']['type']=='activate')
        self.assertEqual(tap['obstacleReach'],1)
        self.assertEqual(tap['goalReach'],1)
        self.assertEqual(len(tap['obstacleTargets']),1)
        # Horizontal blast sees three independent grouped columns and normal lanterns.
        env.specials[0][1]='rocket-h'
        horizontal=rocket_activation_options(env,'rocket-h',[0,1],grouped_targets=True)
        tap=next(x for x in horizontal if x['action']['type']=='activate')
        self.assertEqual(tap['obstacleReach'],0)

    def test_creation_reach_groups_columns_but_keeps_independent_lanterns(self):
        env=self.environment();sensor=Match3Features(env)
        feature=dict(createdSpecials=[dict(position=[0,1],type='bomb')])
        footprint={r*env.size+c for r in range(env.height) for c in (2,3,4)}
        footprint.update((4*env.size+5,5*env.size+5))
        with patch.object(Match3Features,'strategic_features',return_value=feature), \
             patch.object(Match3,'effect',return_value=footprint):
            result=sensor.human_strategy_features({},grouped_targets=True)
        self.assertEqual(result['createdGoalReach'],5)

    def test_v3_requests_grouped_reach_and_is_read_only(self):
        env=self.environment();before=env.observe();rng=env.rng.getstate()
        with patch.object(Match3Features,'created_rocket_activation_options',
                          wraps=Match3Features(env).created_rocket_activation_options) as sensor:
            result=recommend_human_v3(env)
        self.assertEqual(result['id'],'human-rationale-v3.0.2')
        self.assertTrue(all(call.kwargs['grouped_targets'] for call in sensor.call_args_list))
        self.assertEqual(env.observe(),before);self.assertEqual(env.rng.getstate(),rng)
