import tempfile
import unittest
from pathlib import Path
from match3 import Match3
import server


class SystemTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        self.reason_dir=tempfile.TemporaryDirectory()
        self.addCleanup(self.reason_dir.cleanup)
        self.reason_patch=patch('reasons.PATH',Path(self.reason_dir.name)/'reasons.json')
        self.reason_patch.start()
        self.addCleanup(self.reason_patch.stop)

    def test_deterministic_games(self):
        for seed in range(20):
            a,b=Match3(),Match3()
            a.reset(str(seed));b.reset(str(seed))
            while not a.outcome()['terminated']:
                actions=a.legal_actions()
                self.assertTrue(actions)
                action=actions[(seed+a.moves)%len(actions)]
                self.assertTrue(a.step(action)['ok'])
                b.step(action)
                self.assertEqual(a.observe(),b.observe())
                self.assertFalse(a.runs())
                for r in range(8):
                    for c in range(8):
                        if a.obstacles[r][c]:
                            self.assertIsNone(a.board[r][c])
                            self.assertIsNone(a.specials[r][c])
                        else:
                            self.assertIs(type(a.board[r][c]),int)
            self.assertEqual(a.legal_actions(),[])

    def test_recording_and_disk_failure(self):
        old=server.DATA
        with tempfile.TemporaryDirectory() as directory:
            try:
                server.DATA=Path(directory)
                session=server.Session(Match3(),'record')
                before=session.snapshot()
                request={'expectedStep':0,'action':before['legalActions'][0],'rationale':' '}
                self.assertFalse(session.commit(request)['ok'])
                self.assertEqual(session.snapshot(),before)
                request['rationale']='Hedefe ilerlemek için'
                self.assertTrue(session.commit(request)['ok'])
                decision=server.episodes()[0]['decisions'][0]
                self.assertEqual(decision['beforeStateId'],'s0')
                self.assertEqual(server.episodes()[0]['states'][0],server.compact_state(before))
                self.assertEqual(decision['afterStateId'],'s1')
                self.assertEqual(len(server.episodes()[0]['states']),2)
                self.assertFalse(session.commit(request)['ok'])
                server.DATA=Path(directory)/'blocked'
                server.DATA.write_text('not a directory')
                before=session.snapshot()
                result=session.commit({'expectedStep':1,'action':before['legalActions'][0],'rationale':'test'})
                self.assertFalse(result['ok'])
                self.assertEqual(session.snapshot(),before)
                self.assertEqual(len(session.episode['decisions']),1)
                self.assertEqual(len(session.episode['states']),2)
            finally:
                server.DATA=old

    def test_specials_and_crates(self):
        for kind in ('rocket-h','rocket-v','bomb','color'):
            env=Match3();env.reset('special')
            env.obstacles=[[None]*8 for _ in range(8)]
            env.grass=[[None]*8 for _ in range(8)];env.chains=[[None]*8 for _ in range(8)];env.obstacle_types=[[None]*8 for _ in range(8)]
            env.board=[[(r+c)%5 for c in range(8)] for r in range(8)]
            env.specials=[[None]*8 for _ in range(8)]
            env.specials[0][0]=kind
            result=env.step({'type':'swap','from':[0,0],'to':[0,1]})
            self.assertTrue(result['ok'])
            self.assertGreaterEqual(result['activated'],1)
        env=Match3();env.reset('blocked')
        before=env.observe()
        self.assertFalse(env.step({'type':'swap','from':[2,2],'to':[2,3]})['ok'])
        self.assertEqual(env.observe(),before)


if __name__=='__main__':
    unittest.main()
