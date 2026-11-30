import unittest
from types import SimpleNamespace
from agents.match3.registry import create_agent
from match3 import Match3
import game_preview


class PreviewTests(unittest.TestCase):
    def test_forward_uses_weights_and_back_restores_board_without_mutation(self):
        env=Match3('royal-kingdom-64');env.reset('preview-navigation')
        session=SimpleNamespace(environment=env,agent=create_agent('human-v3'),index=0,seed=env.seed)
        before=env.observe();rng=env.rng.getstate()
        first=game_preview.inspect(session,dict(step=0,branch=[],forward=True,weights={'v2_finish':0}))
        self.assertEqual(first['snapshot']['observation']['moves'],env.moves-1)
        again=game_preview.inspect(session,dict(step=0,branch=[],forward=True,weights={'v2_finish':0}))
        self.assertEqual(first,again)
        back=game_preview.inspect(session,dict(step=0,branch=[]))
        self.assertEqual(back['snapshot']['observation'],before)
        self.assertEqual(env.observe(),before)
        self.assertEqual(env.rng.getstate(),rng)
        with self.assertRaises(ValueError):game_preview.inspect(session,dict(step=1))
