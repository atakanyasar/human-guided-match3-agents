import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from server import Session
from match3 import Match3
from agents.match3.registry import create_agent
from episode_state import restore


class ResumeEpisodeTests(unittest.TestCase):
    def test_migration_preserves_saved_board_rng_and_original_then_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory, patch('server.DATA',Path(directory)), \
             patch('server.reasons.add'),patch('server.reasons.options',return_value=[]):
            old=Session(Match3('royal-kingdom-64',stationary_lanterns=True),'resume-case',create_agent('prior'))
            for i in range(4):
                result=old.commit({'expectedStep':i,'action':old.environment.legal_actions()[0],'rationale':'My original explanation'})
                self.assertTrue(result['ok'])
            identity=old.episode['episodeId'];source=Path(directory)/(identity+'.json');original=source.read_bytes()
            resumed,migrated=Session.resume(identity)
            self.assertTrue(migrated)
            expected=old.environment.observe();expected['moves']+=20
            self.assertEqual(resumed.environment.observe(),expected)
            self.assertEqual(resumed.environment.rng.getstate(),old.environment.rng.getstate())
            self.assertEqual(resumed.environment.moves,46)
            self.assertFalse(resumed.environment.stationary_lanterns)
            self.assertNotEqual(resumed.episode['episodeId'],identity)
            self.assertEqual(resumed.episode['continuation']['sourceStep'],4)
            self.assertEqual(source.read_bytes(),original)
            result=resumed.commit({'expectedStep':0,'action':resumed.environment.legal_actions()[0],'rationale':'Continue with the corrected rules'})
            self.assertTrue(result['ok']);self.assertEqual(resumed.environment.moves,45)
            reopened,migrated=Session.resume(resumed.episode['episodeId'])
            self.assertFalse(migrated);self.assertEqual(reopened.index,1)
            self.assertEqual(reopened.environment.observe(),resumed.environment.observe())
            self.assertEqual(reopened.environment.rng.getstate(),resumed.environment.rng.getstate())
            self.assertEqual(source.read_bytes(),original)
            self.assertEqual(len(list(Path(directory).glob('*.json'))),2)

    def test_tampered_checkpoint_and_unsafe_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory,patch('server.DATA',Path(directory)):
            session=Session(Match3('royal-kingdom-64'),'resume-case',create_agent('prior'))
            identity=session.episode['episodeId'];path=Path(directory)/(identity+'.json')
            episode=session.episode;episode['states'][0]['observation']['moves']=1
            path.write_text(json.dumps(episode))
            with self.assertRaisesRegex(ValueError,'differs'):Session.resume(identity)
            for identity in ('../unsafe','xyz',None):
                with self.assertRaises(ValueError):Session.resume(identity)
            self.assertEqual(len(list(Path(directory).glob('*.json'))),1)

    def test_continuation_cycles_are_rejected(self):
        s=Session(Match3('pilot'),'cycle',None);x=s.episode
        x['continuation']={'sourceEpisode':x['episodeId'],'sourceStep':0}
        with self.assertRaisesRegex(ValueError,'chain'):restore(x,0,lambda identity:x)

    def test_latest_agent_switch_keeps_board_rng_and_old_episode_configuration(self):
        from agents.match3.registry import LATEST_AGENT
        with tempfile.TemporaryDirectory() as directory,patch('server.DATA',Path(directory)), \
             patch('server.reasons.add'),patch('server.reasons.options',return_value=[]):
            old=Session(Match3('royal-kingdom-64'),'latest-resume',create_agent('prior'))
            self.assertTrue(old.commit({'expectedStep':0,'action':old.environment.legal_actions()[0],'rationale':'My choice'})['ok'])
            path=Path(directory)/(old.episode['episodeId']+'.json');original=path.read_bytes()
            new,migrated=Session.resume(old.episode['episodeId'],agent_id='latest')
            self.assertFalse(migrated);self.assertTrue(new.agent_changed)
            self.assertEqual(new.environment.observe(),old.environment.observe())
            self.assertEqual(new.environment.rng.getstate(),old.environment.rng.getstate())
            self.assertEqual(new.snapshot()['agent']['selectionId'],LATEST_AGENT)
            self.assertEqual(new.episode['continuation']['mode'],'agent-change')
            self.assertEqual(path.read_bytes(),original)
            again,_=Session.resume(new.episode['episodeId'],agent_id='latest')
            self.assertFalse(again.agent_changed)
            self.assertEqual(again.episode['episodeId'],new.episode['episodeId'])
