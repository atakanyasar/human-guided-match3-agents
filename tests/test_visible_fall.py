"""Shared visible-fall replay: private copy, refused draws, module boundaries and recorded key order."""
import ast
from pathlib import Path
import unittest

from match3 import Match3
from agents.match3.helpers import Match3Features
from agents.match3.visible_fall import UnknownDraw, replay, unknown_future_copy

PACKAGE = Path(__file__).resolve().parents[1] / 'backend' / 'agents' / 'match3'


def level(name):
    env = Match3(name)
    env.reset('visible-fall-001')
    return env


def imported(name):
    """Agent modules a source file imports anywhere, including inside functions."""
    tree = ast.parse((PACKAGE / f'{name}.py').read_text(encoding='utf8'))
    return {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level}


class VisibleFall(unittest.TestCase):
    def test_copy_refuses_draws_and_never_touches_the_game(self):
        env = level('royal-kingdom-69')
        before, rng = env.observe(), env.rng.getstate()
        copy = unknown_future_copy(env)
        refills = [copy.random_color() for _ in range(3)]
        self.assertEqual((len(set(refills)), max(refills) < 0), (3, True))
        self.assertEqual(copy.rng.choice(['only']), 'only')
        for draw in (lambda: copy.rng.choice([1, 2]), lambda: copy.rng.randrange(5), copy.rng.random):
            with self.assertRaises(UnknownDraw):
                draw()
        copy.moves = 1  # the engine skips its reshuffle check after the last move
        self.assertTrue(copy.step(env.legal_actions()[0])['ok'])
        self.assertEqual((env.observe(), env.rng.getstate()), (before, rng))

    def test_settled_copy_is_a_plain_engine_again(self):
        env = level('royal-kingdom-64')
        settled = replay(env, env.legal_actions()[0])
        self.assertTrue(settled['supported'])
        for name in ('effect', 'combination', 'gravity', 'legal_actions', 'random_color'):
            self.assertNotIn(name, vars(settled['env']))
        values = [v for row in settled['env'].board for v in row if v is not None]
        self.assertTrue(all(type(v) is int and v >= 0 for v in values))

    def test_recorded_setup_context_keeps_its_keys_in_order(self):
        """Tool Author prompts and fixtures serialise this dict as it is."""
        env = level('royal-kingdom-64')
        context = Match3Features(env).known_gravity_context(env.legal_actions()[0])
        self.assertEqual(list(context), ['supported', 'beforeOpportunities', 'opportunities', 'removedCells',
                                         'tileMovements', 'knownBoard', 'specials', 'knownCascadeWaves',
                                         'projection', 'uncertainty'])
        lane = next(c for c in range(env.size) if not env.locked(0, c) and env.board[0][c] is not None)
        env.specials[0][lane] = 'propeller'
        context = Match3Features(env).known_gravity_context({'type': 'activate', 'at': [0, lane]})
        self.assertEqual(list(context), ['supported', 'reason', 'missingInput', 'opportunities', 'projection'])
        self.assertEqual(context['projection'], 'engine-replay-known-gravity')

    def test_dependencies_point_one_way(self):
        self.assertEqual(imported('visible_fall'), set())
        self.assertEqual(imported('goal_effects'), {'visible_fall'})
        self.assertEqual(imported('color_setup'), {'visible_fall'})
        self.assertEqual(imported('known_gravity'), {'visible_fall', 'pattern_sensors'})
        self.assertEqual(imported('tactical'), {'visible_fall', 'first_wave', 'pattern_sensors'})
        self.assertEqual(imported('pattern_sensors'), {'goal_targets'}, 'the frozen projection stays separate')
        self.assertFalse([m for m in imported('helpers') if m.startswith(('llm_', 'human_', 'prior_', 'planning_'))])


if __name__ == '__main__':
    unittest.main()
