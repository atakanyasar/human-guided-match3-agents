"""Tool Author access: read-only engine excerpts, ``postFall`` facts, gated helper code and offline replay.

No model is called. Authored source runs only in the one test that validates a staged proposal, from
a temporary proposals directory, as a human's ``--validate`` would.
"""
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3, canonical_action
from agents.match3.helpers import Match3Features
from agents.match3.llm_common.detectors import Detector, _value_plugin
from agents.match3.llm_common.model import ClaudeModel
from agents.match3.llm_v2 import activated, detectors, plugins, policy, proposals, tools
import llm_v2_author_replay as author_replay
import llm_v2_engine_source as engine_source
import llm_v2_tool_author as tool_author
import llm_v2_tool_spec as tool_spec
import llm_v2_training as training

MOVE = {'type': 'swap', 'from': [5, 1], 'to': [5, 2]}
NAME = 'created_special_fire'
SOURCE = '''KINDS = ("rocket-h", "rocket-v", "bomb")


def goal_units(activation):
    """Total goal units of one way to fire a special."""
    return sum((activation.get("goalUnits") or {}).values())


def detect(context):
    facts = context.get("postFall") or {}
    if not facts.get("supported"):
        return []
    found = []
    for special in facts.get("specials") or []:
        units = [goal_units(a) for a in special.get("activations") or []]
        if special.get("type") in KINDS and max(units, default=0):
            row, column = special["at"]
            found.append({"type": "created-special-fire", "position": [row, column], "goalReach": max(units)})
    return found[:6]
'''


def board():
    """An 8x8 board where MOVE makes a rocket in row 5 that falls to row 7.

    One stone is in row 7 and one in row 5, so only a reading after the fall hits the right one.
    """
    env = Match3('pilot')
    env.reset('author-access')
    for r in range(8):
        for c in range(8):
            env.board[r][c] = (r + 2 * c) % 5
            for layer in (env.specials, env.obstacles, env.obstacle_types, env.grass, env.chains):
                layer[r][c] = None
    env.collected = [0] * 10  # the engine counts cleared tiles per colour, here up to 9
    for r, c in ((4, 2), (6, 2), (7, 2), (5, 1)):
        env.board[r][c] = 9
    for r, c, kind, layers in ((7, 6, 'stone', 1), (5, 6, 'stone', 1), (6, 5, 'crate', 2)):
        env.board[r][c], env.obstacles[r][c], env.obstacle_types[r][c] = None, layers, kind
    return env


def reply(**changes):
    """An episode Tool Author answer for ``author_run``'s one context."""
    return {'decision': 'tool', 'name': NAME, 'description': 'Goal units a created special can clear next turn.',
            'applicability': 'A move that makes a rocket or TNT.',
            'missingMeasurement': 'Goal units hit from the cell where the created special lands.',
            'inputs': ['specials'],
            'evidenceRefs': [{'step': 0, 'contextRef': 's0-logged', 'why': 'The rocket falls two rows.'}],
            'source': SOURCE,
            'fixtures': [{'name': 'falls_to_the_stone', 'role': 'positive', 'contextRef': 's0-logged',
                          'expectCount': 1},
                         {'name': 'no_facts', 'role': 'near-negative', 'context': {'supported': False},
                          'expectCount': 0}], **changes}


def author_run(directory, answer, *, steps=None, contexts=None, episode=None):
    """One offline episode author run in ``directory``; returns its record."""
    contexts = contexts or [{'id': 's0-logged', 'step': 0, 'role': 'logged move', 'actionId': 0, 'action': MOVE,
                             'context': tool_author._context(Match3Features(board()), MOVE)}]
    steps = steps or [{'step': 0, 'decisionType': 'setup', 'pickedBecause': 'test', 'contextRefs': ['s0-logged']}]
    record = {'schemaVersion': 1, 'kind': 'episode', 'run': 'test', 'name': 'episode', 'episode': episode or {},
              'episodeFingerprint': 'episode:0123456789abcdef', 'executed': False, 'promoted': False}
    return tool_author.run_episode_author(
        directory, record, record_path=str(Path(directory) / 'record.json'),
        author=author_replay.SavedReply(json.dumps(answer)), steps=steps, contexts=contexts, episode=episode or {},
        catalog={'tools': []}, existing_tools=[], existing_names=(), hints=[], event=lambda *_: None)


class PostFallFacts(unittest.TestCase):
    def test_a_created_rocket_is_fired_from_where_it_lands(self):
        env = board()
        before, rng = json.dumps(env.observe()), env.rng.getstate()
        facts = Match3Features(env).post_fall_facts(MOVE)
        self.assertTrue(facts['supported'])
        self.assertEqual(facts['movesAfter'], env.moves - 1)
        [rocket] = [s for s in facts['specials'] if 'activations' in s]
        self.assertEqual((rocket['type'], rocket['at'], rocket['source']), ('rocket-h', [7, 2], 'move'))
        fired = {tuple(a['firesAt']): a for a in rocket['activations']}
        self.assertEqual({at: a['goalUnits'] for at, a in fired.items()},
                         {(7, 2): {'stone': 1}, (6, 2): {}, (7, 1): {'stone': 1}, (7, 3): {'stone': 1}})
        self.assertEqual([(h['type'], h['removed']) for h in fired[7, 2]['hits']], [('stone', [[7, 6]])])
        self.assertEqual([(h['type'], h['damaged']) for h in fired[6, 2]['hits']], [('crate', [[6, 5]])])
        self.assertEqual((json.dumps(env.observe()), env.rng.getstate()), (before, rng))

    def test_no_next_turn_means_no_activation(self):
        env = board()
        env.moves = 1
        facts = Match3Features(env).post_fall_facts(MOVE)
        self.assertEqual(facts['movesAfter'], 0)
        self.assertFalse(any('activations' in s for s in facts['specials']))

    def test_unknown_boards_and_illegal_actions_are_not_guessed(self):
        env = board()
        env.specials[2][6] = 'propeller'
        facts = Match3Features(env).post_fall_facts({'type': 'activate', 'at': [2, 6]})
        self.assertEqual((facts['supported'], facts['missingInput']), (False, 'propeller-random-target'))
        curtain = Match3('curtain-garden')
        curtain.reset('author-access')
        facts = Match3Features(curtain).post_fall_facts(curtain.legal_actions()[0])
        self.assertEqual((facts['supported'], facts['missingInput']), (False, 'hidden-curtain-cells'))
        with self.assertRaises(ValueError):
            Match3Features(board()).post_fall_facts({'type': 'swap', 'from': [0, 0], 'to': [0, 1]})


class ReadOnlySource(unittest.TestCase):
    def test_only_listed_ids_can_be_read(self):
        for identity in ('match3.py', '../README.md', '/etc/passwd', 'step/../step', 'Match3.step', '', None, ['step']):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                engine_source.read(identity)

    def test_the_packet_is_complete_bounded_and_changes_no_file(self):
        files = {engine_source.BACKEND / e.file for e in engine_source.EXCERPTS.values()}
        before = {path: path.read_bytes() for path in files}
        packet = engine_source.packet()
        self.assertEqual([e['id'] for e in packet['excerpts']], list(engine_source.EXCERPTS))
        self.assertNotIn('omitted', packet)
        self.assertLessEqual(sum(len(e['code']) for e in packet['excerpts']), engine_source.MAX_TOTAL_CHARS)
        for excerpt in packet['excerpts']:
            self.assertNotIn('truncated', excerpt['code'])
            self.assertIn(excerpt['code'], before[engine_source.BACKEND / excerpt['file']].decode('utf8'))
        self.assertEqual({path: path.read_bytes() for path in files}, before)

    def test_a_reply_cannot_ask_for_more_source(self):
        answer = {'decision': 'no-tool', 'reason': 'Covered.', 'readSource': ['../README.md'], 'id': 'match3.py'}
        with TemporaryDirectory() as directory, \
                patch.object(engine_source, 'read', wraps=engine_source.read) as read:
            record = author_run(directory, answer)
            self.assertEqual(record['outcome'], 'no-tool')
            self.assertEqual([call.args[0] for call in read.call_args_list], list(engine_source.EXCERPTS))
            packet = tool_author.read_packet((Path(directory) / 'prompt.txt').read_text())
        self.assertEqual(len(packet['ENGINE_SOURCE']['excerpts']), len(engine_source.EXCERPTS))
        self.assertIn('postFall', packet['CONTEXT_SCHEMA']['inputs'])
        self.assertEqual(packet['REUSABLE_HELPERS'], tool_author.reusable_helpers())

    def test_both_author_prompts_state_the_runtime_limit(self):
        limit = f'{activated.MAX_LINES:,} traced Python events'
        for task in (tool_author.TASK, tool_author.EPISODE_TASK):
            self.assertEqual(task.count(tool_author.RUNTIME_RULES), 1)
            self.assertIn(limit, task)

    def test_the_author_model_has_no_tools(self):
        command = ClaudeModel()._build_command()
        self.assertEqual(command[command.index('--tools') + 1], '')


class AuthoredGate(unittest.TestCase):
    def test_accepts_pure_code_with_helpers(self):
        approved = (plugins.APPROVED_DIR / 'fall_enabled_rocket.py').read_text(encoding='utf8')
        for source in (SOURCE, approved, tool_author.FakeToolAuthor.SOURCE):
            self.assertEqual(plugins.authored_gate(source), [])

    def test_refuses_code_that_could_escalate(self):
        def body(line):
            return f'def detect(context):\n    {line}\n    return []\n'
        refused = {
            'import': 'import os\n' + body('pass'),
            'import inside': body('from match3 import Match3'),
            'aliased builtin': body('run = eval'),
            'open': body('open("x", "w")'),
            'getattr': body('getattr(context, "x")'),
            'frame access': body('(x for x in []).gi_frame.f_builtins'),
            'traceback access': body('context.tb_frame'),
            'str.format': body('"{0.__class__}".format(context)'),
            'dunder': body('context.__class__'),
            'attribute write': body('context.x = 1'),
            'global': body('global STATE'),
            'with': body('with context: pass'),
            'class': 'class A: pass\n' + body('pass'),
            'decorator': 'def wrap(f):\n    return f\n\n\n@wrap\n' + body('pass'),
            'mutable state': 'STATE = []\n' + body('STATE.append(1)'),
            'mutable default': 'def helper(x, seen=[]):\n    return x\n\n\n' + body('pass'),
            'import-time call': 'def helper(x=print("x")):\n    return x\n\n\n' + body('pass'),
            'import-time statement': body('pass') + 'detect({})\n',
            'second detect': body('pass') + body('pass'),
            'no detect': 'def helper(x):\n    return x\n',
            'null byte': body('pass') + '\0',
            'too long': body('pass') + '#' * 12001,
        }
        for label, source in refused.items():
            with self.subTest(label):
                self.assertTrue(plugins.authored_gate(source))


class HelperProposal(unittest.TestCase):
    """reply -> gate -> record -> stage -> validate, with a helper function and ``postFall``."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_dir, self.staged = Path(temporary.name) / 'run', Path(temporary.name) / 'proposals'
        self.staged.mkdir()
        self.module = f'{proposals.__name__}.{NAME}_proposal'
        for patcher in (patch.object(training, 'PROPOSALS_DIR', self.staged),
                        patch.object(proposals, '__path__', [str(self.staged)])):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.forget)
        self.manifest = plugins.MANIFEST_PATH.read_bytes()

    def forget(self):
        sys.modules.pop(self.module, None)
        vars(proposals).pop(f'{NAME}_proposal', None)

    def stage(self):
        record = author_run(self.run_dir, reply())
        self.assertEqual(record['outcome'], 'authored', record['reason'])
        with contextlib.redirect_stdout(io.StringIO()):
            return record, training.stage_authored(self.run_dir / 'record.json', yes=True)

    def test_helper_proposal_is_recorded_staged_and_validated_but_not_promoted(self):
        record, path = self.stage()
        self.assertEqual(record['helpers'],
                         [{'name': 'goal_units', 'purpose': 'Total goal units of one way to fire a special.'}])
        self.assertTrue(record['readsPostFall'])
        self.assertIn('postFall', record['answer']['inputs'])  # added although the reply did not list it
        self.assertFalse(record['executed'] or record['promoted'])
        self.assertIn("'helpers': ['goal_units']", path.read_text())
        self.assertNotIn(self.module, sys.modules)  # staging runs nothing
        importlib.invalidate_caches()
        with contextlib.redirect_stdout(io.StringIO()):
            result = training.validate(NAME, sample_limit=20, write=False)
        self.assertTrue(result['passed'], result)
        self.assertEqual(plugins.MANIFEST_PATH.read_bytes(), self.manifest)
        self.assertFalse((plugins.APPROVED_DIR / f'{NAME}.py').exists())

    def test_module_code_that_differs_from_the_frozen_text_is_never_imported(self):
        _, path = self.stage()
        text = path.read_text()
        head, tail = text.rsplit('return sum(', 1)
        changed = {'helper': head + 'return 1 + sum(' + tail,
                   'constant': text + '\nKINDS = ("bomb",)\n',
                   'rebinding': text + '\nEXTRA = (goal_units := None)\n',
                   'extra function': text + '\ndef other(x):\n    return x\n',
                   'statement': text + '\nif True:\n    detect = None\n'}
        for label, body in changed.items():
            with self.subTest(label):
                path.write_text(body)
                with self.assertRaisesRegex(SystemExit, 'differs from GENERATED_SOURCE|top-level If'):
                    training.gated_proposal(NAME)
                self.assertNotIn(self.module, sys.modules)

    def test_refused_source_gets_no_handoff(self):
        record = author_run(self.run_dir, reply(source=SOURCE + '\nSTATE = []\n'))
        self.assertEqual((record['outcome'], record['helpers']), ('gate-rejected', []))
        self.assertNotIn('handoff', record)
        with self.assertRaises(SystemExit):
            training.stage_authored(self.run_dir / 'record.json', yes=True)
        self.assertEqual(list(self.staged.iterdir()), [])


class PlaySurface(unittest.TestCase):
    def detect(self):
        space = {}
        exec(compile(SOURCE, 'authored-test-source', 'exec'), space)  # this file's own constant
        return space['detect']

    def test_a_post_fall_detector_runs_without_a_focused_setup(self):
        facts = Match3Features(board()).post_fall_facts(MOVE)
        run = detectors._post_fall_detect(self.detect())
        found = run({}, {'supported': False, 'postFall': facts}, [])
        self.assertEqual(found['opportunities'],
                         [{'type': 'created-special-fire', 'position': [7, 2], 'goalReach': 1}])
        silent = run({}, {'supported': False, 'postFall': {'supported': False}}, [])
        self.assertEqual(silent['opportunities'], [])

    def test_collect_gives_the_facts_only_to_a_detector_that_reads_them(self):
        probe = Detector('probe', detectors._post_fall_detect(self.detect()), _value_plugin, 'fall_rocket')
        evidence = tools.collect(board(), policy.load_parameters(), detector_set=detectors.DETECTORS + (probe,))
        [row] = [r for r in evidence['rows'] if canonical_action(r['action']) == canonical_action(MOVE)]
        self.assertEqual([o['position'] for o in row['detectors']['probe']['opportunities']], [[7, 2]])
        with patch.object(Match3Features, 'post_fall_facts', side_effect=AssertionError('not needed')):
            tools.collect(board(), policy.load_parameters())  # the shipped detectors

    def test_a_spec_may_name_the_new_input(self):
        self.assertEqual(tool_spec.map_inputs(['postFall']), (['postFall'], []))


class Replay(unittest.TestCase):
    def test_offline_replay_writes_a_new_run_and_keeps_the_old_one(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            log, old = root / 'log', root / 'run' / 'tool-authoring' / 'episode-old'
            log.mkdir()
            env = Match3('pilot')
            env.reset('author-replay')
            (log / 'config.json').write_text(json.dumps({'level': 'pilot', 'seed': 'author-replay'}))
            (log / '000.json').write_text(json.dumps({'step': 0, 'before': env.observe(),
                                                      'action': env.legal_actions()[0]}))

            def factory(config):
                fresh = Match3(config['level'])
                fresh.reset(config['seed'])
                return fresh
            steps, contexts = tool_author.episode_evidence(log, [({'step': 0, 'decisionType': 'setup'}, 'test')],
                                                           parameters=policy.load_parameters(), env_factory=factory)
            for item in contexts:
                item['context'].pop('postFall')  # saved before the facts existed
            answer = {'decision': 'unsupported', 'reason': 'No layers.', 'missingInputs': ['obstacle-layers']}
            author_run(old, answer, steps=steps, contexts=contexts, episode={'gameLog': str(log)})
            before = {path.name: path.read_bytes() for path in old.iterdir()}

            with contextlib.redirect_stdout(io.StringIO()):
                author = author_replay.SavedReply((old / 'raw-response.txt').read_text())
                directory, record = author_replay.replay(old / 'record.json', author, output=root / 'replays')
                prompt_only, nothing = author_replay.replay(old / 'record.json', None, output=root / 'replays',
                                                            prompt_only=True)
            self.assertEqual((record['outcome'], record['modelCalled']), ('declined-unsupported', False))
            self.assertEqual(record['changedContexts'], [])
            packet = tool_author.read_packet((directory / 'prompt.txt').read_text())
            self.assertTrue(all('postFall' in c['context'] for c in packet['CONTEXTS']))
            self.assertIsNone(nothing)
            self.assertEqual((prompt_only / 'prompt.txt').read_text(), (directory / 'prompt.txt').read_text())
            self.assertEqual({path.name: path.read_bytes() for path in old.iterdir()}, before)

            with self.assertRaises(SystemExit):
                author_replay.load(old / 'contexts.json')


if __name__ == '__main__':
    unittest.main()
