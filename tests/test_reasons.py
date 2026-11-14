import tempfile
import unittest
from pathlib import Path
import reasons
import server
from match3 import Match3


class ReasonTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        self.reason_dir=tempfile.TemporaryDirectory()
        self.addCleanup(self.reason_dir.cleanup)
        self.reason_patch=patch('reasons.PATH',Path(self.reason_dir.name)/'reasons.json')
        self.reason_patch.start()
        self.addCleanup(self.reason_patch.stop)

    def test_selection_and_mixed_recording(self):
        original=server.DATA
        with tempfile.TemporaryDirectory() as directory:
            try:
                server.DATA=Path(directory)
                session=server.Session(Match3(),'reasons')
                chosen=[{'id':'objective','text':'Hedefe ilerlemek istiyorum.','source':'preset'}]
                for step,note,mode in [(0,'','selection'),(1,'Sandığın yanını açacağım.','mixed')]:
                    action=session.snapshot()['legalActions'][0]
                    result=session.commit({'expectedStep':step,'action':action,'selectedReasons':chosen,'rationale':note})
                    self.assertTrue(result['ok'])
                    record=server.episodes()[0]['decisions'][step]
                    self.assertEqual(record['rationaleInput']['mode'],mode)
                    self.assertEqual(record['rationaleInput']['selectedReasons'],chosen)
                    self.assertIn(chosen[0]['text'],record['rationale'])
                    self.assertIn(chosen[0]['text'],[o['text'] for o in result['reasonOptions']])
                    if note:
                        self.assertIn(note,record['rationale'])
                        self.assertIn(note,[o['text'] for o in result['reasonOptions']])
                        self.assertIn(note,[o['text'] for o in reasons.options()])
                before=session.snapshot()
                result=session.commit({'expectedStep':2,'action':before['legalActions'][0],'selectedReasons':[],'rationale':' '})
                self.assertFalse(result['ok'])
                self.assertEqual(session.snapshot(),before)
            finally:server.DATA=original

    def test_agent_ranking_and_rejection(self):
        original=server.DATA
        with tempfile.TemporaryDirectory() as directory:
            try:
                server.DATA=Path(directory)
                session=server.Session(Match3(),'alternatives')
                before=session.snapshot()
                ranking=before['agent']['ranking']
                self.assertEqual(ranking,session.snapshot()['agent']['ranking'])
                self.assertEqual(len(ranking),len(before['legalActions']))
                self.assertEqual(ranking[0]['score'],max(x['score'] for x in ranking))
                annotation={'action':ranking[1]['action'],'reasons':[reasons.REJECTION_OPTIONS[0]],'note':'Sonraki hamleyi hazırlıyorum.'}
                result=session.commit({'expectedStep':0,'action':ranking[0]['action'],'rationale':'Test','rejectedAlternatives':[annotation]})
                self.assertTrue(result['ok'])
                record=server.episodes()[0]['decisions'][0]
                self.assertEqual(record['rejectedAlternatives'][0]['reasons'],annotation['reasons'])
                self.assertEqual(record['rationaleInput']['freeText'],'Test')
                self.assertEqual(record['rationaleInput']['mode'],'free-text')
                self.assertEqual(server.episodes()[0]['states'][0]['agent']['ranking'][1]['score'],ranking[1]['score'])
            finally:server.DATA=original

    def test_custom_options_persist_and_deduplicate(self):
        original=reasons.PATH
        with tempfile.TemporaryDirectory() as directory:
            try:
                reasons.PATH=Path(directory)/'reasons.json'
                self.assertEqual(reasons.options(),[])
                item=reasons.add('Sonraki roketi hazırlıyorum.')
                self.assertEqual(item['source'],'custom')
                self.assertIn(item,reasons.options())
                self.assertEqual(reasons.add('  Sonraki roketi hazırlıyorum. '),item)
                self.assertEqual(len([o for o in reasons.options() if o['source']=='custom']),1)
                with self.assertRaises(ValueError):reasons.add(' ')
            finally:reasons.PATH=original
