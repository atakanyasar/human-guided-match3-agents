from copy import deepcopy
import tempfile
import json
from unittest.mock import patch
from pathlib import Path
import unittest
from agents.match3.config import load_parameters, validate_parameters, parameter_hash
from agents.match3.greedy_v1.policy import greedy_score_move
from agents.match3.prior_v1.policy import recommend, create_policy
from match3 import Match3


class ParameterTests(unittest.TestCase):
    def test_weight_changes_scoring(self):
        parameters = load_parameters()
        features = dict(immediateClearCount=3, createdSpecials=[{'type':'bomb'}], combinesSpecials=True, adjacentObstacleCount=2)
        self.assertEqual(greedy_score_move(features, parameters), 3)
        parameters['weights'].update(create_special=5, combine_specials=7, adjacent_crates=2)
        self.assertEqual(greedy_score_move(features, parameters), 19)

    def test_invalid_parameters(self):
        base = load_parameters()
        for bad in (None, True, float('nan'), float('inf'), '1'):
            value = deepcopy(base)
            value['weights']['immediate_clear'] = bad
            with self.assertRaises(ValueError): validate_parameters(value)
        value = deepcopy(base); del value['weights']['create_special']
        with self.assertRaises(ValueError): validate_parameters(value)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'params.json'
            path.write_text('{"weights":{},"weights":{}}')
            with self.assertRaises(ValueError): load_parameters(path)

    def test_episode_parameters_are_frozen(self):
        env=Match3();env.reset('frozen')
        parameters=load_parameters()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'parameters.json'
            path.write_text(json.dumps(parameters))
            with patch('agents.match3.config.PARAMETERS_PATH',path):
                policy=create_policy()
                parameters['weights']['immediate_clear']=2
                path.write_text(json.dumps(parameters))
                old=policy(env)
                new=create_policy()(env)
                self.assertEqual(old['parameters']['weights']['immediate_clear'],1)
                self.assertEqual(new['parameters']['weights']['immediate_clear'],2)
                self.assertNotEqual(old['parameterHash'],new['parameterHash'])

    def test_parameter_traceability(self):
        env = Match3(); env.reset('parameters')
        result = recommend(env)
        self.assertEqual(result['parameterHash'],parameter_hash(result['parameters']))
        changed = deepcopy(result['parameters']); changed['weights']['create_special'] = 1
        self.assertNotEqual(parameter_hash(changed),result['parameterHash'])
