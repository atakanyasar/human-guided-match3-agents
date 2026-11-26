from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from match3 import Match3
from recording import compact_state
from server import Session
from agents.match3.registry import create_agent


class MoveBudgetResumeTests(unittest.TestCase):
    def old_session(self,budget):
        session=Session(Match3('royal-kingdom-64'),'budget-case',create_agent('prior'))
        session.environment.moves=budget;session.environment.metadata['moveLimit']=budget
        session.episode['environment']['moveLimit']=budget
        session.episode['states'][0]=compact_state(session.snapshot())
        return session

    def test_budget_extension_is_persistent_and_not_added_twice(self):
        with tempfile.TemporaryDirectory() as directory,patch('server.DATA',Path(directory)), \
             patch('server.reasons.add'),patch('server.reasons.options',return_value=[]):
            old=self.old_session(30)
            old.commit({'expectedStep':0,'action':old.environment.legal_actions()[0],'rationale':'Recorded choice'})
            path=Path(directory)/(old.episode['episodeId']+'.json');original=path.read_bytes()
            new,_=Session.resume(old.episode['episodeId'])
            self.assertEqual(new.environment.moves,49)
            self.assertEqual(new.episode['continuation']['moveBudgetDelta'],20)
            self.assertEqual(new.environment.rng.getstate(),old.environment.rng.getstate())
            again,_=Session.resume(new.episode['episodeId'])
            self.assertEqual(again.environment.moves,49)
            self.assertEqual(again.episode['episodeId'],new.episode['episodeId'])
            undone,_=Session.resume(again.episode['episodeId'],undo=True)
            self.assertEqual(undone.environment.moves,50)
            self.assertEqual(path.read_bytes(),original)

    def test_exhausted_old_budget_can_continue_after_extension(self):
        with tempfile.TemporaryDirectory() as directory,patch('server.DATA',Path(directory)), \
             patch('server.reasons.add'),patch('server.reasons.options',return_value=[]):
            old=self.old_session(1)
            old.commit({'expectedStep':0,'action':old.environment.legal_actions()[0],'rationale':'Last move'})
            self.assertEqual(old.environment.status,'lost')
            new,_=Session.resume(old.episode['episodeId'])
            self.assertEqual(new.environment.status,'playing')
            self.assertEqual(new.environment.moves,49)
