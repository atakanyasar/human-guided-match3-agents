import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import evaluation_results as results


class ResultsTests(unittest.TestCase):
    def test_listing_partial_reads_and_path_boundary(self):
        with tempfile.TemporaryDirectory() as d, patch.object(results,'RESULTS',Path(d)):
            p=Path(d)/'run';p.mkdir()
            (p/'manifest.json').write_text(json.dumps({'split':'smoke','levels':['pilot']}))
            (p/'episodes.jsonl').write_text('{"status":"lost"}\n{"partial":')
            self.assertFalse(results.runs()[0]['complete'])
            self.assertEqual(len(results.read_run('run')['episodes']),1)
            (p/'summary.json').write_text('[]')
            self.assertTrue(results.read_run('run')['complete'])
            for bad in ('../outside','..','/tmp/test',''):
                with self.assertRaises(ValueError):results.read_run(bad)
