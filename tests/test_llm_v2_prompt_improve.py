"""Versioned prompt overlays and the iterative prompt-improvement loop (offline, no model call).

Covered: overlay bounds, write-once storage, fingerprints and inheritance with a
memory; that every role's real prompt builder appends its notes and that a promoted
overlay reaches the next run's Player prompt; and the improvement loop with scripted
models and probes: accept + holdout promotion, rejection, holdout regression, a
note that repeats human text, the holdout seal, a measurement request, an operational
failure and the board-level split.
"""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3.llm_v2 import overlays, policy
from agents.match3.llm_v2 import memory as memory_module
from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_common.model import ModelError
import llm_v2_paired as paired
import llm_v2_prompt_improve as improve
import llm_v2_run as run_state
import llm_v2_tool_author as tool_author
import llm_v2_training as training

NOTE = 'Before choosing, name any opening that a blocker hides and what a follow-up move would gain.'
HUMAN = {'d1': 'I saw a rocket chance but the crate blocks it, so I clear it and fire next turn instead of the big '
               'match.',
         'd2': 'A second rocket chance where the crate blocks it; I fire next turn instead of the big match.',
         'h1': 'Holdout only: vase chain needs opening first and the payoff comes later on the left side.'}
QUOTES = {'opportunity': 'rocket chance', 'blocker': 'crate blocks it', 'continuation': 'fire next turn',
          'tradeoff': 'instead of the big match'}
HOLDOUT_QUOTES = {'opportunity': 'vase chain', 'continuation': 'payoff comes later'}


class Scripted:
    """A model that answers with ``respond(prompt)``; ``fail_at`` raises a ModelError on that call."""

    def __init__(self, respond, fail_at=None):
        self.respond, self.fail_at, self.prompts = respond, fail_at, []

    def config(self):
        return {'adapter': 'scripted', 'model': 'scripted'}

    def decide(self, prompt):
        self.prompts.append(prompt)
        if self.fail_at is not None and len(self.prompts) == self.fail_at:
            raise ModelError('scripted outage')
        value = self.respond(prompt)
        return {'text': value if isinstance(value, str) else json.dumps(value), 'model': 'scripted'}


def rubric_reply(prompt):
    human = prompt_module.read_payload(prompt)['HUMAN']['rationale']
    quotes = HOLDOUT_QUOTES if 'Holdout' in human else QUOTES
    return {k: ({'text': v, 'quote': v} if v in human else None) for k, v in {**dict.fromkeys(QUOTES), **quotes}.items()
            if v}


def judge_reply(prompt):
    payload = prompt_module.read_payload(prompt)
    output = payload['OUTPUT'].lower()
    return {'elements': {k: ({'recognized': 'yes', 'quote': v} if v.lower() in output else
                             {'recognized': 'no', 'quote': ''}) for k, v in payload['ELEMENTS'].items()}}


def diagnosis_replies(*replies):
    queue = list(replies)
    return lambda prompt: queue.pop(0) if queue else {'action': 'stop', 'diagnosis': 'done'}


CHANGE = {'action': 'change', 'diagnosis': 'The player drops the plan.', 'lossRole': 'player',
          'change': {'role': 'player', 'op': 'add', 'text': NOTE}}


class FakeProbes:
    """Role outputs that depend only on the case and on whether the overlay has a Player note."""

    def __init__(self, holdout_regresses=False, dev_leak=None):
        self.calls, self.holdout_regresses, self.dev_leak = [], holdout_regresses, dev_leak

    def human(self, case_id):
        return {'reveal': {'rationale': HUMAN[case_id]}, 'texts': [('rationale', HUMAN[case_id])],
                'text': HUMAN[case_id]}

    def case_identifier(self, case_id):
        return f'episode-{case_id}'

    def available(self, role):
        return role != 'tool-author'

    def outputs(self, kind, case_ids, overlay, directory):
        noted = bool(overlay.notes.get('player'))
        self.calls.append((kind, tuple(case_ids), noted))
        out = {}
        for case_id in case_ids:
            if kind == 'synthesis':
                texts = {'reviewer': 'The human cleared the crate blocks it first.', 'strategy-generator': 'Clear first.'}
            elif case_id == 'h1':
                texts = {'player': ('vase chain opening, payoff comes later' if noted != self.holdout_regresses
                                    else 'Make the biggest match.')}
            else:
                texts = {'player': ('A rocket chance; fire next turn.' if noted else 'Make the biggest match.')
                         + (f' {self.dev_leak}' if self.dev_leak else '')}
            out[case_id] = {'status': 'answered', 'texts': texts}
        return out


class ImproveCase(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make_run(self, iterations=2):
        settings = {'kind': improve.KIND, 'iterations': iterations, 'minGain': 0.05,
                    'budgets': {'probe': 0, 'rubric': 0, 'judge': 0, 'diagnosis': 0}}
        run = run_state.Run.create(Path(self.tmp.name) / 'improve', settings, stages=improve.STAGES)
        paired.write_json(run.path('split.json'), {'dev': ['d1', 'd2'], 'holdout': ['h1'],
                                                   'holdoutBoards': ['board:h'], 'devBoards': ['board:d']})
        return run

    def models(self, diagnosis, judge=None):
        return {'rubric': Scripted(rubric_reply), 'judge': judge or Scripted(judge_reply),
                'diagnosis': Scripted(diagnosis)}


class Loop(ImproveCase):
    def test_accepted_change_is_promoted_after_one_holdout_check(self):
        run, probes = self.make_run(), FakeProbes()
        models = self.models(diagnosis_replies(CHANGE))
        summary = improve.run_improvement(run, probes, models)
        self.assertTrue(summary['promoted'])
        self.assertEqual(overlays.load(run.root).notes, {'player': (NOTE,)})
        decisions = paired.read_json(run.path('decisions.json'))
        self.assertTrue(decisions['iterations'][0]['accepted'])
        self.assertEqual(decisions['iterations'][1]['action'], 'stop')
        holdout = paired.read_json(run.path('holdout.json'))
        self.assertGreater(holdout['roles']['player']['delta'], 0)
        # Before the holdout stage, nothing touched the holdout case; then exactly one control and one candidate probe.
        self.assertEqual([c for c in probes.calls if 'h1' in c[1]], [('player', ('h1',), False),
                                                                      ('player', ('h1',), True)])
        for path in run.path('diagnosis').glob('*.json'):
            prompt = paired.read_json(path)['prompt']
            self.assertNotIn('vase chain', prompt)
            self.assertNotIn('"h1"', prompt)
        for name in ('start.json', 'candidate-iter-1.json', 'final.json'):
            self.assertTrue(run.path('overlay-versions', name).is_file())
        self.assertTrue(run.path('promotion.json').is_file() and run.path('baseline.json').is_file())

    def test_change_without_gain_is_rejected_and_holdout_stays_sealed(self):
        run, probes = self.make_run(), FakeProbes()
        change = dict(CHANGE, change={'role': 'reviewer', 'op': 'add', 'text': 'Keep the human plan in order.'})
        summary = improve.run_improvement(run, probes, self.models(diagnosis_replies(change)))
        self.assertFalse(summary['promoted'])
        self.assertFalse(paired.read_json(run.path('decisions.json'))['iterations'][0]['accepted'])
        self.assertEqual(paired.read_json(run.path('holdout.json'))['status'], 'not-run')
        self.assertFalse(any('h1' in c[1] for c in probes.calls))
        self.assertFalse(overlays.load(run.root))
        self.assertFalse(run.path('prompt-overlays', overlays.PROMOTED).exists())

    def test_holdout_regression_keeps_the_prior_overlay(self):
        run = self.make_run()
        summary = improve.run_improvement(run, FakeProbes(holdout_regresses=True), self.models(diagnosis_replies(CHANGE)))
        self.assertFalse(summary['promoted'])
        self.assertIn('regression', paired.read_json(run.path('promotion.json'))['reason'])
        self.assertFalse(overlays.load(run.root))

    def test_note_repeating_human_text_is_rejected_without_evaluation(self):
        run, probes = self.make_run(iterations=1), FakeProbes()
        leak = dict(CHANGE, change={'role': 'player', 'op': 'add', 'text': 'Remember: the crate blocks it, so I clear it.'})
        improve.run_improvement(run, probes, self.models(diagnosis_replies(leak)))
        entry = paired.read_json(run.path('decisions.json'))['iterations'][0]
        self.assertFalse(entry['accepted'])
        self.assertIn('repeats human text', entry['reason'])
        self.assertFalse(any(noted for _, _, noted in probes.calls))

    def test_holdout_text_in_the_diagnosis_prompt_stops_the_run(self):
        run = self.make_run()
        probes = FakeProbes(dev_leak=HUMAN['h1'])
        with self.assertRaises(improve.ImproveError):
            improve.run_improvement(run, probes, self.models(diagnosis_replies(CHANGE)))
        self.assertFalse(run.path('prompt-overlays', overlays.PROMOTED).exists())

    def test_measurement_request_is_saved_and_ends_the_loop(self):
        run = self.make_run()
        reply = {'action': 'measurement', 'diagnosis': 'No tool measures the follow-up.', 'lossRole': 'tool-author',
                 'measurement': {'need': 'whether the follow-up move becomes legal', 'why': 'the plan depends on it'}}
        summary = improve.run_improvement(run, FakeProbes(), self.models(diagnosis_replies(reply)))
        self.assertEqual(summary['stop'], 'measurement-requested')
        self.assertEqual(paired.read_json(run.path('measurement-requests.json'))[0]['lossRole'], 'tool-author')
        self.assertFalse(summary['promoted'])

    def test_operational_failure_promotes_nothing_and_saves_decisions(self):
        run = self.make_run()
        # Judge calls: 2 cases x 3 roles at baseline, then the failing call in the paired control/candidate check.
        judge = Scripted(judge_reply, fail_at=8)
        with self.assertRaises(improve.OperationalFailure):
            improve.run_improvement(run, FakeProbes(), self.models(diagnosis_replies(CHANGE), judge=judge))
        self.assertEqual(paired.read_json(run.path('decisions.json'))['status'], 'failed-operational')
        self.assertFalse(run.path('prompt-overlays', overlays.PROMOTED).exists())
        self.assertFalse(run.path('holdout.json').exists())

    def test_judge_verdict_needs_an_exact_quote(self):
        verdicts, score = improve.parse_judge({'elements': {'blocker': {'recognized': 'yes', 'quote': 'not there'}}},
                                              {'blocker': {'text': 'x'}}, 'some output')
        self.assertEqual((verdicts['blocker']['recognized'], score), ('no', 0.0))

    def test_split_is_disjoint_by_board(self):
        cases = [{'id': 'a', 'board': 'b1'}, {'id': 'b', 'board': 'b1'}, {'id': 'c', 'board': 'b2'},
                 {'id': 'd', 'board': 'b3'}]
        split = improve.split_by_board(cases, 'seed', 0.34)
        boards = {c['id']: c['board'] for c in cases}
        self.assertFalse({boards[c] for c in split['dev']} & {boards[c] for c in split['holdout']})
        self.assertEqual(split, improve.split_by_board(cases, 'seed', 0.34))
        with self.assertRaises(improve.ImproveError):
            improve.split_by_board(cases[:2], 'seed', 0.34)


class Overlays(unittest.TestCase):
    def test_changes_are_bounded_and_versioned(self):
        one = overlays.apply_change(overlays.EMPTY, {'role': 'player', 'op': 'add', 'text': NOTE})
        self.assertEqual((one.version, one.notes), (1, {'player': (NOTE,)}))
        for bad in ({'role': 'judge', 'op': 'add', 'text': 'x'}, {'role': 'player', 'op': 'add', 'text': 'x' * 300},
                    {'role': 'player', 'op': 'replace', 'index': 3, 'text': 'y'}):
            with self.assertRaises(overlays.OverlayError):
                overlays.apply_change(one, bad)
        full = one
        for n in range(overlays.MAX_NOTES - 1):
            full = overlays.apply_change(full, {'role': 'player', 'op': 'add', 'text': f'note {n}'})
        with self.assertRaises(overlays.OverlayError):
            overlays.apply_change(full, {'role': 'player', 'op': 'add', 'text': 'one too many'})
        self.assertFalse(overlays.apply_change(one, {'role': 'player', 'op': 'remove', 'index': 0}))

    def test_role_builders_append_their_notes(self):
        overlay = overlays.make({role: [f'{role} note'] for role in overlays.ROLES}, 1)
        self.assertIn('player note', prompt_module.render({'x': 1}, overlay))
        self.assertNotIn('player note', prompt_module.render({'x': 1}, overlays.EMPTY))
        with overlays.use(overlay):
            self.assertIn('player note', paired.make_render({})(None, [], rounds_left=0, items_per_round=0,
                                                               retrieved=None))
            self.assertIn('reviewer note', training.review_notes())
            self.assertIn('strategy-generator note', training.review_notes())
            packet = {'REQUEST': {}, 'EPISODE_EVIDENCE': []}
            text = tool_author.episode_prompt_from_packet(packet)
            self.assertIn('tool-author note', text)
            self.assertEqual(tool_author.read_packet(text), packet)
        self.assertEqual(training.review_notes(), '')

    def test_note_with_human_text_trips_the_player_blinding_check(self):
        human = 'the crate blocks the rocket so clear it first'
        overlay = overlays.make({'player': [f'Remember {human}.']}, 1)
        text = paired.make_render({}, overlay)(None, [], rounds_left=0, items_per_round=0, retrieved=None)
        self.assertTrue(paired.blinding_problems(text, [('rationale', human)]))

    def test_promoted_overlay_reaches_the_next_runs_player_prompt(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp) / 'parent'
            (parent / 'memory' / 'v000').mkdir(parents=True)
            for name, source in (('strategies.json', memory_module.STRATEGIES_PATH),
                                 ('cases.json', memory_module.CASES_PATH)):
                shutil.copyfile(source, parent / 'memory' / 'v000' / name)
            (parent / 'run.json').write_text(json.dumps({'activeMemory': 'v000'}))
            overlays.save(parent / overlays.DIRECTORY, overlays.PROMOTED, overlays.make({'player': [NOTE]}, 1))
            with self.assertRaises(overlays.OverlayError):  # write-once: never replaced
                overlays.save(parent / overlays.DIRECTORY, overlays.PROMOTED, overlays.make({'player': ['x']}, 2))
            child = run_state.Run.create(Path(tmp) / 'child', {'budgets': {}})
            run_state.copy_parent_memory(child, memory_module.describe(str(parent)))
            child.save()
            self.assertEqual(overlays.load(child.root).notes, {'player': (NOTE,)})
            env = Match3('locked-aqueduct')
            env.reset('prompt-overlay-001')
            with_note = policy.build_prompt(env, model_config={'adapter': 'probe'}, memory=str(child.root))
            plain = policy.build_prompt(env, model_config={'adapter': 'probe'})
            self.assertIn(NOTE, with_note['prompt'])
            self.assertNotIn(NOTE, plain['prompt'])
            self.assertNotEqual(with_note['stateFingerprint'], plain['stateFingerprint'])

    def test_tampered_overlay_file_is_refused(self):
        with TemporaryDirectory() as tmp:
            saved = overlays.save(tmp, 'v.json', overlays.make({'reviewer': ['keep the plan']}, 1))
            document = json.loads(Path(saved.path).read_text())
            document['notes']['reviewer'] = ['something else']
            Path(saved.path).write_text(json.dumps(document))
            with self.assertRaises(overlays.OverlayError):
                overlays.load_file(saved.path)


if __name__ == '__main__':
    unittest.main()
