"""Run state shared by the V2 orchestrators: code identity on resume, atomic writes, parent-memory repair."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from agents.match3.llm_common import atomic_io
from agents.match3.llm_v2 import memory as memory_module
import llm_v2_discover as discover
import llm_v2_ingest as ingest
import llm_v2_learn as learn
import llm_v2_run as runs

SETTINGS = {'budgets': {'review': 1}}


class RunBase(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def run_dir(self):
        return runs.Run.create(self.root / '20261213T000000000000Z', SETTINGS)


class CodeIdentity(RunBase):
    def changed(self):
        current = runs.code_identity()
        current['policyId'] = 'another-policy'
        current['sources'] = {**current['sources'], 'backend/match3.py': 'other'}
        return patch.object(runs, 'code_identity', return_value=current)

    def test_identity_covers_engine_agent_and_scripts(self):
        sources = self.run_dir().data['identity']['sources']
        for name in ('backend/match3.py', 'backend/agents/match3/helpers.py', 'backend/agents/match3/llm_v2/tools.py',
                     'scripts/llm_v2_learn.py'):
            self.assertIn(name, sources)

    def test_same_code_resumes_and_changed_code_is_refused(self):
        run = self.run_dir()
        run.check_identity()
        with self.changed(), self.assertRaises(runs.RunError) as caught:
            run.check_identity()
        self.assertIn('policyId', str(caught.exception))
        self.assertIn('backend/match3.py', str(caught.exception))

    def test_override_is_recorded(self):
        run = self.run_dir()
        before = run.data['identity']
        with self.changed():
            run.check_identity(allow=True)
            saved = runs.Run(run.root)
            [entry] = saved.data['identityOverrides']
            self.assertEqual((entry['changed'], entry['previous']), (['policyId', 'backend/match3.py'], before))
            saved.check_identity()  # the new identity is now the recorded one

    def test_runs_without_identity_and_finished_runs_stay_usable(self):
        run = self.run_dir()
        identity = run.data.pop('identity')
        with self.changed():
            run.check_identity()
            run.data['identity'] = identity
            for stage in run.data['stages'].values():
                stage['status'] = 'done'
            run.check_identity()
        self.assertNotIn('identityOverrides', run.data)

    def test_pipeline_checks_before_any_stage(self):
        run = self.run_dir()
        with self.changed(), patch.object(learn, 'stage_source') as source, self.assertRaises(learn.RunError):
            learn.run_pipeline(run, models={'review': None})
        source.assert_not_called()
        self.assertFalse(run.path('run.lock').exists())

    def test_series_resume_checks_the_series_identity(self):
        path = self.root / 'series.json'
        series = {'identity': runs.code_identity(), 'settings': {'rounds': 1}, 'rounds': [], 'status': 'failed'}
        path.write_text(json.dumps(series))
        with self.changed(), self.assertRaises(learn.RunError):
            learn.run_series(path, models={'review': None})
        self.assertEqual(json.loads(path.read_text()), series)

    def test_every_orchestrator_has_the_override_and_shares_the_error_type(self):
        for module in (learn, ingest, discover):
            args = module.build_parser().parse_args(['--resume', 'x', '--allow-code-change'])
            self.assertTrue(args.allow_code_change)
        self.assertIs(learn.RunError, runs.RunError)
        self.assertIs(learn.Run, runs.Run)


class ParentMemoryCopy(RunBase):
    def setUp(self):
        super().setUp()
        self.parent = memory_module.describe(None)
        self.learning = self.run_dir()
        self.v0 = self.learning.path('memory', 'v000')

    def assert_exact_copy(self):
        self.assertEqual(sorted(p.name for p in self.v0.iterdir()), ['cases.json', 'meta.json', 'strategies.json'])
        self.assertEqual(runs.sha(self.v0 / 'strategies.json'), self.parent['strategiesSha256'])
        self.assertEqual(runs.sha(self.v0 / 'cases.json'), self.parent['casesSha256'])
        self.assertEqual([p.name for p in self.v0.parent.iterdir()], ['v000'])

    def test_torn_copy_is_set_aside_and_repaired(self):
        self.v0.mkdir(parents=True)
        (self.v0 / 'strategies.json').write_text('{"torn"')
        runs.copy_parent_memory(self.learning, self.parent)
        self.assert_exact_copy()
        self.assertEqual(self.learning.data['activeMemory'], 'v000')
        [aside] = self.learning.root.glob('memory-abandoned-*')
        self.assertEqual((aside / 'strategies.json').read_text(), '{"torn"')

    def test_interrupted_copy_leaves_no_version(self):
        with patch.object(runs.shutil, 'copyfile', side_effect=OSError('disk full')), self.assertRaises(OSError):
            runs.copy_parent_memory(self.learning, self.parent)
        self.assertEqual(list(self.v0.parent.iterdir()), [])
        runs.copy_parent_memory(self.learning, self.parent)
        self.assert_exact_copy()

    def test_complete_copy_is_kept(self):
        runs.copy_parent_memory(self.learning, self.parent)
        before = (self.v0 / 'meta.json').stat().st_mtime_ns
        runs.copy_parent_memory(self.learning, self.parent)
        self.assertEqual((self.v0 / 'meta.json').stat().st_mtime_ns, before)
        self.assertEqual(list(self.learning.root.glob('memory-abandoned-*')), [])


class AtomicWrite(RunBase):
    def test_failed_write_keeps_the_old_file(self):
        target = self.root / 'record.json'
        atomic_io.write_text(target, 'old')
        with patch.object(atomic_io.os, 'replace', side_effect=OSError('crash')), self.assertRaises(OSError):
            atomic_io.write_text(target, 'new')
        self.assertEqual(target.read_text(), 'old')
        self.assertEqual([p.name for p in self.root.iterdir()], ['record.json'])


if __name__ == '__main__':
    unittest.main()
