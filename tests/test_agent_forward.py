import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from agents.match3.registry import create_agent
from match3 import Match3
import server


class AgentForwardTests(unittest.TestCase):
    def test_agent_move_saves_without_reason_then_human_can_explain(self):
        with TemporaryDirectory() as directory, patch.object(server,'DATA',Path(directory)), patch.object(server.reasons,'options',return_value=[]), patch.object(server.reasons,'add') as add_reason:
            session=server.Session(Match3('royal-kingdom-64'),'forward-real',create_agent('human-v3'))
            recommendation=session.agent(session.environment)
            result=session.commit(dict(expectedStep=0,action=recommendation['preferredAction']),actor='agent',recommendation=recommendation)
            self.assertTrue(result['ok'])
            decision=session.episode['decisions'][0]
            self.assertEqual(decision['actor'],'agent')
            self.assertNotIn('rationale',decision)
            self.assertNotIn('rationaleInput',decision)
            self.assertNotIn('rejectedAlternatives',decision)
            add_reason.assert_not_called()
            self.assertEqual(session.index,1)
            action=session.agent(session.environment)['preferredAction']
            result=session.commit(dict(expectedStep=1,action=action,rationale='My reason'))
            self.assertTrue(result['ok'])
            self.assertEqual(session.episode['decisions'][1]['actor'],'human')
            saved=json.loads(next(Path(directory).glob('*.json')).read_text())
            self.assertEqual(len(saved['decisions']),2)
