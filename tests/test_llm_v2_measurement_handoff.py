"""Prompt Improver measurement requests handed to the episode Tool Author (offline, no paid call).

Covered: the full request (beyond the old 400-character bound) reaches the real episode
Tool Author prompt with development evidence only; a draft is validated and activated
in the run's own memory next to the inherited tools; one call per run; the holdout
seal; an identical request is not repeated while a new one on the same decisions is
not suppressed; a finished run's request is re-read whole from the raw diagnosis.
The subprocess validation is replaced by a pass (covered by test_llm_v2_auto_activation).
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

from agents.match3.helpers import Match3Features
from agents.match3.llm_v2 import activated, plugins
import llm_v2_activation as activation
import llm_v2_paired as paired
import llm_v2_prompt_improve as improve
import llm_v2_run as run_state
import llm_v2_tool_author as tool_author
from test_llm_v2_author_access import MOVE, NAME, SOURCE, board, reply
from test_llm_v2_prompt_improve import HUMAN, FakeProbes, Scripted, diagnosis_replies, judge_reply, rubric_reply

HOLDOUT_BOARD = 'board:holdout-sealed-test'
INHERITED_NAME = 'inherited_fire_value'
INHERITED_SOURCE = SOURCE + '\n\ndef unused(value):\n    return value\n'
THIRD_ITEM = '(3) Near-special formations with one blocker in the gap, and whether a visible helper match removes it.'
NEED = ('For each candidate move, measure its next-turn setup payoff. (1) For each special the move creates: its '
        'landing cell after the known fall, plus the goal obstacles its activation would hit from there (count, '
        'layers, finishes). (2) Whether that special sits beside, or can be dropped by one visible match beside, an '
        'existing special to form a combo, and the combo\'s estimated goal hits. ' + THIRD_ITEM)


def measurement(need=NEED):
    return {'action': 'measurement', 'diagnosis': 'No tool measures the follow-up payoff.', 'lossRole': 'player',
            'measurement': {'need': need, 'why': 'The player cannot score what it cannot see.'}}


def author_reply(prompt):
    packet = tool_author.read_packet(prompt)
    ref = packet['EPISODE_EVIDENCE'][0]['ref']
    return reply(evidenceRefs=[{'ref': ref, 'contextRef': f'{ref}-logged', 'why': 'The rocket lands by a stone.'}],
                 fixtures=[{'name': 'falls_to_the_stone', 'role': 'positive', 'contextRef': f'{ref}-logged',
                            'expectCount': 1},
                           {'name': 'no_facts', 'role': 'near-negative', 'context': {'supported': False},
                            'expectCount': 0}])


def no_tool(prompt):
    return {'decision': 'no-tool', 'reason': 'The catalog already reports it.', 'consideredGaps': []}


class HandoffProbes(FakeProbes):
    """``FakeProbes`` plus restored evidence, one real board context per requested case."""

    def __init__(self, leak_case=None, leak_hint=None, **options):
        super().__init__(**options)
        self.leak_case, self.leak_hint, self.handoff_cases = leak_case, leak_hint, []

    def handoff_inputs(self, case_ids):
        self.handoff_cases.append(list(case_ids))
        steps, contexts = [], []
        for case_id in list(case_ids) + ([self.leak_case] if self.leak_case else []):
            ref = f'ep{case_id}-s0'
            contexts.append({'id': f'{ref}-logged', 'ref': ref, 'step': 0, 'role': 'recorded human move',
                             'actionId': 0, 'action': MOVE,
                             'context': tool_author._context(Match3Features(board()), MOVE)})
            steps.append({'ref': ref, 'case': case_id, 'episode': f'ep{case_id}', 'step': 0, 'decisionType': 'setup',
                          'pickedBecause': 'test', 'contextRefs': [f'{ref}-logged'],
                          'humanNote': {'text': HUMAN[case_id]}})
        hints = [{'candidate': 'd-x', 'humanReasonAdds': self.leak_hint}] if self.leak_hint else []
        return {'steps': steps, 'contexts': contexts, 'hints': hints, 'activationTimeout': 5,
                'decisions': {f'ep{c}:0': f'sha-{c}:board:d' for c in case_ids},
                'provenance': {'discovery': 'offline', 'stepRefs': [s['ref'] for s in steps]}}


class Handoff(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        validation = patch.object(activation, 'validate_draft', return_value={'passed': True, 'offline': True})
        validation.start()
        self.addCleanup(validation.stop)
        silence = contextlib.redirect_stdout(io.StringIO())
        silence.__enter__()
        self.addCleanup(silence.__exit__, None, None, None)

    def make_run(self, name):
        settings = {'kind': improve.KIND, 'iterations': 2, 'minGain': 0.05,
                    'budgets': {'probe': 0, 'rubric': 0, 'judge': 0, 'diagnosis': 0, 'handoff': improve.HANDOFF_CALLS}}
        run = run_state.Run.create(self.root / name, settings, stages=improve.STAGES)
        paired.write_json(run.path('split.json'), {'dev': ['d1', 'd2'], 'holdout': ['h1'],
                                                   'holdoutBoards': [HOLDOUT_BOARD], 'devBoards': ['board:dev-test']})
        entry = {'name': INHERITED_NAME, 'sourceFingerprint': plugins.source_fingerprint(INHERITED_SOURCE),
                 'description': 'Inherited test tool.', 'applicability': 'Any move.',
                 'readsPostFall': plugins.reads_post_fall(INHERITED_SOURCE)}
        entry['sourceFile'] = f'sources/{activated.source_name(entry)}'
        activated.save_set(run.path(activated.DIRECTORY), activated.INHERITED, [entry], {INHERITED_NAME: INHERITED_SOURCE})
        return run

    def improve(self, run, author, diagnosis=None, probes=None):
        models = {'rubric': Scripted(rubric_reply), 'judge': Scripted(judge_reply),
                  'diagnosis': Scripted(diagnosis_replies(diagnosis or measurement())),
                  'handoff': run_state.BudgetedModel(author, run, 'handoff', 'prompt-improve-tool-handoff')}
        return improve.run_improvement(run, probes or HandoffProbes(), models)

    def test_full_request_reaches_the_author_and_the_draft_joins_the_inherited_tools(self):
        run, author, probes = self.make_run('a'), Scripted(author_reply), HandoffProbes()
        summary = self.improve(run, author, probes=probes)
        self.assertEqual(summary['stop'], 'measurement-requested')
        self.assertEqual(summary['toolHandoff']['outcome'], 'activated', summary['toolHandoff'])
        self.assertGreater(len(NEED), 400)
        self.assertEqual(paired.read_json(run.path('measurement-requests.json'))[0]['need'], NEED)
        [prompt] = author.prompts
        packet = tool_author.read_packet(prompt)
        self.assertEqual(packet['REVIEWER_HINTS'][0]['need'], NEED)
        self.assertIn(THIRD_ITEM, prompt)
        self.assertEqual(probes.handoff_cases, [['d1', 'd2']])  # development cases only
        self.assertEqual({s['case'] for s in packet['EPISODE_EVIDENCE']}, {'d1', 'd2'})
        for sealed in (HUMAN['h1'], '"h1"', HOLDOUT_BOARD):
            self.assertNotIn(sealed, prompt)
        self.assertIn(INHERITED_NAME, json.dumps(packet['TOOL_CATALOG']))  # the run's current helper catalog
        self.assertEqual({e['name'] for e in activated.load(run.root).entries}, {INHERITED_NAME, NAME})
        record = paired.read_json(run.path(improve.HANDOFF_FILE))
        self.assertEqual(record['toolsBefore']['names'], [INHERITED_NAME])
        self.assertEqual(record['provenance']['devCases'], ['d1', 'd2'])
        self.assertEqual(record['author']['outcome'], 'authored')
        self.assertEqual(run.data['budgets']['handoff']['used'], 1)
        # One handoff per run: a second pass reuses the record and calls nothing.
        again = improve.tool_handoff(run, probes, {'handoff': run_state.BudgetedModel(
            author, run, 'handoff', 'prompt-improve-tool-handoff')}, paired.read_json(run.path('split.json')),
            {'texts': [], 'identifiers': []})
        self.assertEqual((again['outcome'], len(author.prompts)), ('activated', 1))

    def test_identical_request_is_deduplicated_but_a_new_one_is_not_suppressed(self):
        first = Scripted(no_tool)
        self.assertEqual(self.improve(self.make_run('a'), first)['toolHandoff']['outcome'], 'declined')
        repeat = Scripted(no_tool)
        outcome = self.improve(self.make_run('b'), repeat)['toolHandoff']
        self.assertEqual((outcome['outcome'], repeat.prompts), ('skipped-duplicate-request', []))
        fresh = Scripted(author_reply)  # same episode and decisions, different request: a new call
        outcome = self.improve(self.make_run('c'), fresh, measurement(NEED + ' Also report the refill-free count.'))
        self.assertEqual((outcome['toolHandoff']['outcome'], len(fresh.prompts)), ('activated', 1))

    def test_holdout_evidence_never_reaches_the_author(self):
        for probes in (HandoffProbes(leak_case='h1'), HandoffProbes(leak_hint=HUMAN['h1'])):
            with self.subTest(case=probes.leak_case, hint=bool(probes.leak_hint)):
                author = Scripted(author_reply)
                run = self.make_run(f'leak-{probes.leak_case or "hint"}')
                outcome = self.improve(run, author, probes=probes)['toolHandoff']
                self.assertEqual((outcome['outcome'], author.prompts), ('seal-violation', []))
                self.assertEqual({e['name'] for e in activated.load(run.root).entries}, {INHERITED_NAME})

    def test_no_model_records_a_retryable_skip(self):
        run = self.make_run('a')
        models = {'rubric': Scripted(rubric_reply), 'judge': Scripted(judge_reply),
                  'diagnosis': Scripted(diagnosis_replies(measurement()))}
        summary = improve.run_improvement(run, HandoffProbes(), models)
        self.assertEqual(summary['toolHandoff']['outcome'], 'skipped-no-model')
        self.assertIn('skipped-no-model', improve.HANDOFF_RETRY)

    def test_a_finished_run_hands_over_its_request_in_full(self):
        run = self.make_run('a')
        diagnosis = run.path('diagnosis', 'iter-2.json')
        paired.write_json(diagnosis, {'rawText': json.dumps(measurement()), 'status': 'done'})
        paired.write_json(run.path('decisions.json'), {'iterations': [
            {'iteration': 1, 'action': 'change'},
            {'iteration': 2, 'action': 'measurement', 'lossRole': 'player', 'diagnosisFile': str(diagnosis),
             'measurement': {'need': NEED[:400], 'why': ''}}]})  # as an older version saved it
        request = improve.measurement_request_of(run)
        self.assertEqual((request['need'], request['iteration']), (NEED, 2))


if __name__ == '__main__':
    unittest.main()
