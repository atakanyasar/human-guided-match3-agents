"""The server's model calls run without the state lock and never play on a changed board. No CLI is called."""
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from agents.match3.registry import create_agent
from agents.match3.llm_common.model import ModelError
from match3 import Match3
import server


def lock_is_free():
    """Whether another thread could take the (reentrant) state lock now."""
    result = []

    def probe():
        free = server.STATE_LOCK.acquire(blocking=False)
        if free:
            server.STATE_LOCK.release()
        result.append(free)
    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    return result[0]


class LlmDecisionLock(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for patcher in (patch.object(server, 'DATA', Path(directory.name)), patch.dict(server.SESSIONS, clear=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.session = server.Session(Match3('pilot'), 'lock-test', create_agent('random'))
        self.sid = self.session.episode['episodeId']
        server.SESSIONS[self.sid] = self.session
        self.committed = []

    def ask(self, decide, **body):
        def commit(session, decision, expected):
            self.committed.append((decision['action'], expected, not lock_is_free()))
            return {'ok': True}
        return server._llm_decision({'sessionId': self.sid, 'expectedStep': 0, 'commit': True, **body}, 'model',
                                    decide, ('action',), commit)

    def test_model_runs_unlocked_on_a_copy_and_commit_is_locked(self):
        seen = []

        def decide(environment, model, timeout):
            seen.append((lock_is_free(), environment is not self.session.environment, model, timeout))
            return {'action': 'a'}
        self.assertEqual(self.ask(decide), ({'ok': True, 'decision': {'action': 'a'}}, 200))
        self.assertEqual(seen, [(True, True, 'model', 60)])
        self.assertEqual(self.committed, [('a', 0, True)])
        self.assertFalse(self.session.deciding)

    def test_answer_for_a_changed_board_is_not_played(self):
        def moved(*_):
            self.session.index += 1
            return {'action': 'a'}

        def replaced(*_):
            server.SESSIONS.pop(self.sid)
            return {'action': 'a'}
        self.assertEqual(self.ask(moved)[1], 409)
        self.session.index = 0
        self.assertEqual(self.ask(replaced)[1], 409)
        self.assertEqual(self.committed, [])

    def test_second_call_for_the_same_game_is_refused(self):
        inner = []

        def decide(*_):
            inner.append(self.ask(lambda *_: self.fail('a second model call started')))
            return {'action': 'a'}
        self.assertEqual(self.ask(decide)[1], 200)
        self.assertEqual(inner[0][1], 409)

    def test_failed_call_can_be_retried(self):
        for error, status in ((ModelError('offline'), 502), (ValueError('bad answer'), 400)):
            def decide(*_, error=error):
                raise error
            self.assertEqual(self.ask(decide)[1], status)
            self.assertFalse(self.session.deciding)

    def test_both_endpoints_use_their_own_policy(self):
        for name, endpoint in (('llm_policy', server.llm_v1_decision), ('llm_v2_policy', server.llm_v2_decision)):
            with patch.object(getattr(server, name), 'decide', side_effect=ModelError('offline')) as decide:
                result, status = endpoint({'sessionId': self.sid, 'expectedStep': 0})
            self.assertEqual((status, result['recoverable']), (502, True))
            decide.assert_called_once()


if __name__ == '__main__':
    unittest.main()
