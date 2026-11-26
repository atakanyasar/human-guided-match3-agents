import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from server import Session
from match3 import Match3
from agents.match3.registry import create_agent
from episode_state import restore


class UndoEpisodeTests(unittest.TestCase):
    def test_undo_crosses_migrated_checkpoint_and_preserves_original_records(self):
        with tempfile.TemporaryDirectory() as directory,patch('server.DATA',Path(directory)), \
             patch('server.reasons.add'),patch('server.reasons.options',return_value=[]):
            old=Session(Match3('royal-kingdom-64',stationary_lanterns=True),'undo-case',create_agent('prior'))
            for i in range(4):
                self.assertTrue(old.commit({'expectedStep':i,'action':old.environment.legal_actions()[0],'rationale':'Recorded reason'})['ok'])
            identity=old.episode['episodeId'];original=(Path(directory)/(identity+'.json')).read_bytes()
            migrated,_=Session.resume(identity)
            self.assertTrue(migrated.snapshot()['canUndo'])
            expected=restore(old.episode,3,lambda identity:None)
            undone,_=Session.resume(migrated.episode['episodeId'],undo=True)
            self.assertEqual(undone.environment.moves,47)
            expected_observation=expected.observe();expected_observation['moves']+=20
            self.assertEqual(undone.environment.observe(),expected_observation)
            self.assertEqual(undone.environment.rng.getstate(),expected.rng.getstate())
            self.assertEqual(undone.snapshot()['recordedMoves'],3)
            self.assertEqual(undone.episode['undo']['decisionIndex'],3)
            self.assertEqual((Path(directory)/(identity+'.json')).read_bytes(),original)
            reopened,_=Session.resume(undone.episode['episodeId'])
            self.assertEqual(reopened.snapshot()['recordedMoves'],3)
            self.assertEqual(reopened.environment.observe(),undone.environment.observe())
            current=reopened
            for moves in (48,49,50):
                current,_=Session.resume(current.episode['episodeId'],undo=True)
                self.assertEqual(current.environment.moves,moves)
            self.assertFalse(current.snapshot()['canUndo'])
            with self.assertRaisesRegex(ValueError,'No saved move'):Session.resume(current.episode['episodeId'],undo=True)
            self.assertEqual((Path(directory)/(identity+'.json')).read_bytes(),original)

    def test_new_session_cannot_undo(self):
        session=Session(Match3('pilot'),'new',None)
        self.assertFalse(session.snapshot()['canUndo'])
        self.assertEqual(session.snapshot()['recordedMoves'],0)
