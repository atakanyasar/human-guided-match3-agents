"""Automatic validation and isolated activation of saved Tool Author drafts.

No model is called and nothing is written outside temporary directories. Most tests run the
checks in this process on one small board; ``Worker`` starts the real validation process.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / 'scripts', ROOT / 'tests'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from match3 import canonical_action
from agents.match3.llm_common import decision_memo
from agents.match3.llm_v2 import activated, detectors, memory as memory_module, plugins, policy, tools
import llm_v2_activation as activation
import llm_v2_discover as discover
import llm_v2_explore as explore
import llm_v2_learn as learn
import llm_v2_run as runs
import llm_v2_training as training
import play_llm_v2
from test_llm_v2_author_access import MOVE, NAME, SOURCE, author_run, board, reply

OTHER_SOURCE = SOURCE + '\n\ndef unused(value):\n    return value\n'


def entry_for(source=SOURCE, name=NAME):
    entry = {'name': name, 'sourceFingerprint': plugins.source_fingerprint(source), 'description': 'Test tool.',
             'applicability': 'A move that makes a rocket.', 'readsPostFall': plugins.reads_post_fall(source)}
    return {**entry, 'sourceFile': f'sources/{activated.source_name(entry)}'}


def tool_set(source=SOURCE, name=NAME):
    return activated.build([entry_for(source, name)], {name: source})


def tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(Path(root).rglob('*')) if p.is_file()}


class ActivationBase(unittest.TestCase):
    def setUp(self):
        decision_memo.clear()
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.runs_root = self.root / 'runs'
        samples = patch.object(training, '_sample_contexts', side_effect=lambda limit=400, post_fall=False: list(
            training._action_contexts(board(), 'pilot', post_fall=post_fall)))
        worker = patch.object(activation, '_run_worker',
                              side_effect=lambda request, seed, timeout: activation.run_checks(request))
        self.samples, self.worker = samples.start(), worker.start()
        self.addCleanup(samples.stop)
        self.addCleanup(worker.stop)
        silence = contextlib.redirect_stdout(io.StringIO())
        silence.__enter__()
        self.addCleanup(silence.__exit__, None, None, None)
        self.surface = self.global_files()

    def tearDown(self):
        self.assertEqual(self.global_files(), self.surface, 'activation never writes the global tool files')

    @staticmethod
    def global_files():
        return (plugins.MANIFEST_PATH.read_bytes(), sorted(p.name for p in plugins.APPROVED_DIR.glob('*.py')),
                sorted(p.name for p in training.PROPOSALS_DIR.glob('*') if p.name != '__pycache__'))

    def draft(self, label, **changes):
        directory = self.root / label / 'tool-authoring' / 'episode-test'
        record = author_run(directory, reply(**changes))
        self.assertEqual(record['outcome'], 'authored', record['reason'])
        return directory / 'record.json'

    def review(self, *records, active=activated.EMPTY):
        return activation.review_drafts(records, active)['decisions']

    def derive(self, *records, parent='baseline', **options):
        return activation.derive_run(records, parent, runs_root=self.runs_root, **options)


class Derived(ActivationBase):
    def test_a_sound_draft_is_active_only_with_its_run(self):
        record = self.draft('a')
        before = tree(self.root / 'a')
        result = self.derive(record)
        [decision] = result['decisions']
        self.assertEqual((decision['name'], decision['outcome']), (NAME, 'activated'), decision)
        run = result['run']
        active = activated.load(run.root)
        self.assertEqual([d.id for d in active.detectors], [NAME])
        self.assertEqual(activated.load(run.path('memory', 'v000')).fingerprint, active.fingerprint)
        self.assertFalse(activated.load(None) or activated.load('baseline'))
        self.assertEqual(tree(self.root / 'a'), before, 'the author run is only read')
        baseline = memory_module.describe(None)
        self.assertEqual(memory_module.describe(run.root)['strategiesSha256'], baseline['strategiesSha256'])
        audit = json.loads(run.path('active-tools', 'audit.json').read_text())
        [checked] = audit['decisions']
        self.assertEqual(checked['sourceFingerprint'], plugins.source_fingerprint(SOURCE))
        self.assertTrue(checked['validation']['passed'])
        self.assertGreater(checked['validation']['runtimeSamples']['opportunities'], 0)
        self.assertEqual(audit['records'], [{'record': runs.rel(record), 'sha256': runs.sha(record)}])

    def test_the_same_request_returns_the_same_run(self):
        record = self.draft('a')
        first = self.derive(record)
        before = tree(self.runs_root)
        self.worker.reset_mock()
        again = self.derive(record)
        self.assertEqual((again['reused'], again['run'].root), (True, first['run'].root))
        self.worker.assert_not_called()
        self.assertEqual(tree(self.runs_root), before)

    def test_check_only_and_refused_drafts_write_nothing(self):
        self.assertEqual(self.derive(self.draft('a'), confirm=False)['decisions'][0]['outcome'], 'activated')
        self.assertFalse(self.runs_root.exists())
        result = self.derive(self.draft('b', name='preparation'))
        self.assertIsNone(result['run'])
        self.assertEqual(list(self.runs_root.iterdir()), [])

    def test_a_child_run_inherits_and_extends_the_set(self):
        parent = self.derive(self.draft('a'))['run']
        child = self.derive(self.draft('b', name='second_tool', source=OTHER_SOURCE), parent=parent.root)['run']
        self.assertEqual([e['name'] for e in activated.load(child.root).entries], [NAME, 'second_tool'])
        self.assertEqual([e['name'] for e in activated.load(parent.root).entries], [NAME])
        self.assertIn('second_tool', [t['name'].split(':')[-1]
                                      for t in explore.tool_catalog(activated.load(child.root))['tools']])

    def test_newest_runs_are_found_without_the_derived_ones(self):
        for name, settings, status in (('1', {}, 'completed'), ('2', {}, 'failed'), ('3', {}, 'completed'),
                                       ('4', {'kind': activation.KIND}, 'completed')):
            runs.write_json(self.runs_root / name / 'run.json', {'status': status, 'settings': settings})
        self.assertEqual([p.name for p in activation.latest_runs(5, self.runs_root)], ['1', '3'])
        self.assertEqual([p.name for p in activation.latest_runs(1, self.runs_root)], ['3'])


class Refusals(ActivationBase):
    def assert_refused(self, stage, reason, decision):
        self.assertEqual((decision['outcome'], decision.get('stage')), ('refused', stage), decision)
        self.assertRegex(decision['reason'], reason)

    def test_unsound_sources(self):
        body = SOURCE.split('def detect')[0]
        found = '{"type": "x", "position": [0, 0]'
        cases = {
            'swallows': ('gate', 'bare except', SOURCE.replace('    found = []\n', '    found = []\n    try:\n'
                         '        found = []\n    except:\n        found = []\n')),
            'endless': ('worker', 'fixtures failed', body + 'def detect(context):\n    while True:\n        pass\n'),
            'rates': ('worker', 'fixtures failed', body + f'def detect(context):\n    return [{found}, "bestMove": 1'
                      '}] if context.get("postFall") else []\n'),
            'mutates': ('worker', 'violations', SOURCE.replace('    return found[:6]', '    context["seen"] = 1\n'
                        '    return found[:6]')),
            'out_of_bounds': ('worker', 'violations', SOURCE.replace('[row, column]', '[row, column + 50]')),
        }
        for label, (stage, reason, source) in cases.items():
            with self.subTest(label), patch.object(activated, 'MAX_LINES', 5000):
                [decision] = self.review(self.draft(label, source=source))
                self.assert_refused(stage, reason, decision)

    def test_a_tool_that_never_fires_during_play(self):
        self.samples.side_effect = lambda **_: []
        [decision] = self.review(self.draft('a'))
        self.assert_refused('worker', 'no finding', decision)
        self.assertTrue(all(f['passed'] for f in decision['validation']['fixtures']))

    def test_findings_that_depend_on_the_hash_seed(self):
        def checks(request, seed, timeout):
            return {**activation.run_checks(request), 'findingsSha256': seed}
        self.worker.side_effect = checks
        self.assert_refused('worker', 'hash seed', self.review(self.draft('a'))[0])

    def test_records_and_fixtures_must_be_as_saved(self):
        def edit(path, name, change):
            data = json.loads((path.parent / name).read_text())
            change(data)
            (path.parent / name).write_text(json.dumps(data))
        cases = {
            'fake model': ('record', 'fake', 'record.json', lambda d: d['model'].update(adapter='fake')),
            'not authored': ('record', 'no-tool', 'record.json', lambda d: d.update(outcome='no-tool')),
            'other source': ('record', 'changed', 'record.json', lambda d: d.update(sourceFingerprint='sha256:0')),
            'only positive': ('fixtures', 'near-negative', 'fixtures.json', lambda d: d.pop()),
            'dishonest count': ('fixtures', 'does not fit', 'fixtures.json', lambda d: d[1].update(expectCount=1)),
            'edited context': ('fixtures', 'differs', 'fixtures.json', lambda d: d[0]['context'].update(supported=3)),
            'invented only': ('fixtures', 'real context', 'fixtures.json', lambda d: d[0].update(contextRef=None)),
        }
        for number, (label, (stage, reason, name, change)) in enumerate(cases.items()):
            with self.subTest(label):
                path = self.draft(f'case-{number}')
                edit(path, name, change)
                [decision] = self.review(path)
                self.assert_refused(stage, reason, decision)
        self.worker.assert_not_called()

    def test_names_and_sources_are_unique(self):
        active = tool_set()
        # Each refused draft has exactly one conflict: its source, its active name or its reserved name.
        same, renamed, replaced, reserved = (
            self.draft('same'), self.draft('renamed', name='other_name'), self.draft('replaced', source=OTHER_SOURCE),
            self.draft('reserved', name='combination', source=OTHER_SOURCE))
        self.worker.reset_mock()
        decisions = self.review(same, renamed, replaced, reserved, active=active)
        self.assertEqual(decisions[0]['outcome'], 'already-active')
        for decision, reason in zip(decisions[1:], ('same source', 'never replaced', 'is taken')):
            self.assert_refused('name', reason, decision)
        self.worker.assert_not_called()


class Storage(ActivationBase):
    def test_an_interrupted_activation_finishes_without_a_second_validation(self):
        record = self.draft('a')
        target = self.root / 'run'
        with patch.object(activated, 'save_set', side_effect=OSError('disk full')), self.assertRaises(OSError):
            activation.activate_run(target, [record])
        self.assertFalse((target / 'active-tools' / 'activated.json').exists())
        with patch.object(activation, 'validate_draft', side_effect=AssertionError('validated twice')):
            first = activation.activate_run(target, [record])
            files = tree(target)
            self.assertEqual(activation.activate_run(target, [record]), first)
        self.assertEqual(tree(target), files)
        with self.assertRaisesRegex(runs.RunError, 'refusing to mix'):
            activation.activate_run(target, [self.draft('b', name='second_tool', source=OTHER_SOURCE)])

    def test_nothing_is_overwritten_and_changed_files_are_refused(self):
        run = self.derive(self.draft('a'))['run']
        [source] = run.path('active-tools', 'sources').iterdir()
        with self.assertRaisesRegex(activated.ToolError, 'never overwritten'):
            activated.write_once(source, 'other')
        self.assertEqual(source.read_text(), SOURCE)
        source.write_text(OTHER_SOURCE)
        with self.assertRaisesRegex(ValueError, 'does not match its fingerprint'):
            activated.load(run.root)
        with self.assertRaises(ValueError):
            play_llm_v2.run_game(training.FakeDecisionModel(), level='pilot', seed='x', max_decisions=1,
                                 memory=run.root, output=self.root / 'game')
        self.assertFalse((self.root / 'game').exists())


class FactsOnly(ActivationBase):
    def collect(self, active=None):
        return tools.collect(board(), policy.load_parameters(), active_tools=active)

    @staticmethod
    def row(evidence):
        return next(i for i, r in enumerate(evidence['rows'])
                    if canonical_action(r['action']) == canonical_action(MOVE))

    def test_the_player_sees_the_fact_and_no_score_changes(self):
        plain, active = self.collect(), self.collect(tool_set())
        for key in ('score', 'contributions', 'rocketPlan', 'tag'):
            self.assertEqual([r[key] for r in active['rows']], [r[key] for r in plain['rows']], key)
        self.assertEqual(active['candidateOrder'], plain['candidateOrder'])
        index = self.row(active)
        self.assertEqual(tools.all_actions_view(active)[index]['detectorFindings'], {NAME: 1})
        self.assertNotIn(NAME, json.dumps(tools.all_actions_view(plain)))
        self.assertIn('A move that makes a rocket.', tools.detector_glossary(active)['DETECTORS'][NAME])
        [[detail], _] = tools.player_details(active, [index], limit=1)
        [shown] = [d for d in detail['approvedDetectors'] if d['id'] == NAME]
        self.assertEqual(shown['opportunities'][0]['position'], [7, 2])

    def test_without_active_tools_nothing_changes(self):
        self.assertEqual(tools.fingerprint(activated.EMPTY), tools.fingerprint())
        self.assertNotIn('+', tools.fingerprint())
        self.assertEqual(tools.active_tools_record(self.collect(activated.EMPTY)), {})
        plain = policy.build_prompt(board(), model_config={'adapter': 'probe'})
        empty = policy.build_prompt(board(), model_config={'adapter': 'probe'}, active_tools=activated.EMPTY)
        self.assertEqual((empty['prompt'], empty['stateFingerprint']), (plain['prompt'], plain['stateFingerprint']))
        active = policy.build_prompt(board(), model_config={'adapter': 'probe'}, active_tools=tool_set())
        self.assertIn(NAME, active['prompt'])
        self.assertNotEqual(active['stateFingerprint'], plain['stateFingerprint'], 'no memoised decision is shared')

    def test_a_failing_tool_reports_nothing_and_is_recorded(self):
        source = 'def detect(context):\n    return [context["postFall"]["absent"]]\n'
        evidence = self.collect(tool_set(source, 'broken_tool'))
        self.assertNotIn('broken_tool', json.dumps(tools.all_actions_view(evidence)))
        record = tools.active_tools_record(evidence)['activeTools']
        self.assertGreater(record['errorCount'], 0)
        self.assertIn('KeyError', record['errors'][0]['error'])

    def test_the_line_limit_stops_a_loop_and_restores_tracing(self):
        detect = activated.compile_source('endless', 'def detect(context):\n    while True:\n        try:\n'
                                          '            n = 1\n        except Exception:\n            n = 2\n')
        before = sys.gettrace()
        with self.assertRaisesRegex(activated.ToolError, 'executed lines'):
            activated.run_bounded(detect, {}, max_lines=500)
        self.assertIs(sys.gettrace(), before)

    def test_a_globally_approved_tool_of_the_same_name_replaces_it(self):
        approved = detectors.DETECTORS + tool_set().detectors
        with patch.object(detectors, 'DETECTORS', approved):
            active = tool_set()
        self.assertFalse(active)
        self.assertEqual([e['name'] for e in active.entries], [NAME])


class Game(ActivationBase):
    def test_a_game_keeps_the_tools_it_started_with(self):
        run = self.derive(self.draft('a'))['run']
        with patch.object(activated, 'load', wraps=activated.load) as load:
            output, _ = play_llm_v2.run_game(training.FakeDecisionModel(), level='pilot', seed='auto-activation',
                                             max_decisions=2, memory=run.root, output=self.root / 'game')
        self.assertEqual(load.call_count, 1)
        config = json.loads((output / 'config.json').read_text())
        self.assertEqual([t['name'] for t in config['activeTools']['tools']], [NAME])
        for step in ('000', '001'):
            record = json.loads((output / f'{step}.json').read_text())
            self.assertEqual(record['activeTools']['fingerprint'], config['activeTools']['fingerprint'])
            self.assertEqual(record['toolFingerprint'],
                             f'{tools.fingerprint()}+{config["activeTools"]["fingerprint"]}')


class Pipelines(ActivationBase):
    def run_with(self, label, settings):
        run = runs.Run.create(self.root / label, {'budgets': {}, **settings})
        author_run(run.path('tool-authoring', 'episode-test'), reply())
        return run

    def test_learning_activates_unless_disabled_or_older(self):
        setting = {'enabled': True, 'timeoutSeconds': 5}
        run = self.run_with('learn', {'toolActivation': setting})
        learn.activate_tools(run)
        self.assertEqual(run.data['toolActivation']['activated'], [NAME])
        self.assertTrue(activated.load(run.root))
        for label, settings, status in (('older', {}, None),
                                        ('off', {'toolActivation': {**setting, 'enabled': False}}, 'disabled')):
            with self.subTest(label):
                other = self.run_with(label, settings)
                learn.activate_tools(other)
                self.assertEqual((other.data.get('toolActivation') or {}).get('status'), status)
                self.assertFalse(other.path('active-tools').exists())

    def test_a_refused_draft_does_not_fail_the_run(self):
        self.worker.side_effect = lambda *_: {'error': 'the validation did not finish within 5 seconds'}
        run = self.run_with('learn', {'toolActivation': {'enabled': True, 'timeoutSeconds': 5}})
        learn.activate_tools(run)
        [decision] = run.data['toolActivation']['decisions']
        self.assertEqual((decision['outcome'], decision['stage']), ('refused', 'worker'))
        self.assertFalse(activated.load(run.root))

    def test_an_ingest_run_activates_the_archived_draft(self):
        record = self.draft('discovery')
        run = runs.Run.create(self.root / 'ingest', {
            'budgets': {}, 'toolActivation': {'enabled': True, 'timeoutSeconds': 5}})
        runs.write_json(run.path('archived-tools.json'),
                        {'records': [{'record': str(record), 'outcome': 'authored'}]})
        learn.activate_tools(run)
        self.assertEqual(run.data['toolActivation']['activated'], [NAME])

    def test_discovery_activates_a_draft_without_any_strategy(self):
        run = self.run_with('discovery', {
            'registration': {'enabled': True}, 'memory': {'memorySpec': None},
            'toolActivation': {'enabled': True, 'timeoutSeconds': 5}})
        runs.write_json(run.path('selection.json'), {'cases': []})
        with patch.object(learn, 'RUNS_ROOT', self.runs_root):
            record = discover.register(run)
            self.assertEqual(record['status'], 'done', record)
            self.assertTrue(activated.load(learn._abs(record['run'])))
            self.assertIn(f'{NAME}: activated', discover.registration_line(record))
            self.worker.reset_mock()
            self.assertEqual(discover.register(run), record)
            self.worker.assert_not_called()

    def test_activation_is_the_default_of_new_runs(self):
        args = learn.build_parser().parse_args(['--play'])
        self.assertEqual(learn.settings_from_args(args)['toolActivation'],
                         {'enabled': True, 'timeoutSeconds': activation.TIMEOUT})


class Worker(unittest.TestCase):
    """The real separate process."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name) / 'run' / 'tool-authoring' / 'episode-test'
        author_run(directory, reply())
        self.draft = activation.read_draft(directory / 'record.json')

    def test_a_sound_draft_passes_on_real_boards(self):
        validation = activation.validate_draft(self.draft)
        self.assertTrue(validation['passed'], validation)
        self.assertGreater(validation['runtimeSamples']['opportunities'], 0)

    def test_the_process_is_stopped_at_the_timeout(self):
        with self.assertRaisesRegex(activation.Refused, 'did not finish'):
            activation.validate_draft(self.draft, timeout=0.01)


if __name__ == '__main__':
    unittest.main()
