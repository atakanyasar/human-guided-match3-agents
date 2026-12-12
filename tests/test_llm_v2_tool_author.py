"""Offline tests for the conditional Tool Author in V2 learning runs.

No CLI model is called: a scripted author stands in for Opus. Generated source is
never imported or executed; runs write only to temporary directories and nothing
is staged into ``llm_v2/proposals`` (checked by ``LearningRunBase.tearDown``).
"""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from agents.match3.llm_common.model import ModelError
from agents.match3.llm_v2 import plugins
import learning_history
import llm_v2_learn as learn
import llm_v2_tool_author as tool_author
import llm_v2_training as training
from test_llm_v2_learning import LearningRunBase, ScriptedReviewer, LINK

NOVEL = {'kind': 'propose-detector', 'name': 'gravity_crate_triple',
         'summary': 'Flag swaps whose gravity drop aligns three same-colour tiles beside a crate cluster.',
         'toolSpec': {'inputs': 'removedCells and tileMovements of the action, knownBoard colours after gravity '
                                'and the new opportunities list.',
                      'output': 'One opportunity per aligned triple with its position and crate reach.',
                      'whyToolsLack': 'Preparation only reports rocket setups, not plain gravity triples.'},
         'novelty': {'decision': 'new-tool', 'closestExisting': 'detector:preparation',
                     'newClaim': 'Gravity-aligned triples beside crate clusters are invisible to every detector.',
                     'evidence': 'tileMovements shows the drop; no tool reports the triple.'}}
OTHER = dict(NOVEL, name='lantern_lane_window',
             summary='Mark lantern lanes opened when a vertical clear leaves an empty landing window.',
             novelty=dict(NOVEL['novelty'], newClaim='Opened lantern landing windows are not reported anywhere.'))
CHAIN = dict(NOVEL, name='chain_trace_gap',
             summary='Count obstacles reached by every chained rocket activation of a combo.',
             toolSpec=dict(NOVEL['toolSpec'], inputs='Engine trace of each chained activation of rockets and bombs '
                                                     'plus the specials grid.'),
             novelty=dict(NOVEL['novelty'], newClaim='Chained activation reach is unknown to the decision model.'))
NO_SPEC = {k: v for k, v in NOVEL.items() if k != 'toolSpec'}
CASE_ONLY_TOOL = dict(NOVEL, novelty=dict(NOVEL['novelty'], decision='case-only'))


class ScriptedAuthor:
    """Stands in for the Opus Tool Author; ``reply(packet)`` builds each answer.

    Candidate (reviewer-requested) prompts go to ``prompts``; the once-per-episode
    prompt goes to ``episode_prompts`` and is answered by ``episode_reply``
    (default: a structured no-tool).
    """

    GOOD_SOURCE = 'def detect(context):\n    if not context.get("supported"):\n        return []\n    return []\n'
    NO_TOOL = {'decision': 'no-tool', 'reason': 'The catalog already covers this episode.',
               'consideredGaps': [{'gap': 'rocket reach', 'why': 'covered by rocketPlan'}]}

    def __init__(self, reply=None, fail_with=None, episode_reply=None):
        self.reply = reply or self.good
        self.episode_reply = episode_reply or (lambda packet: self.NO_TOOL)
        self.fail_with = fail_with
        self.prompts = []
        self.episode_prompts = []

    def config(self):
        return {'adapter': 'fake', 'model': 'fake-opus-author', 'timeoutSeconds': 1, 'effort': 'medium'}

    @classmethod
    def good(cls, packet):
        return {'name': packet['REQUEST']['name'], 'description': 'Gravity triples.', 'applicability': 'Crates.',
                'source': cls.GOOD_SOURCE,
                'fixtures': [{'name': 'reviewed_move', 'role': 'positive', 'contextRef': 'decision', 'expectCount': 1},
                             {'name': 'no_triple', 'role': 'near-negative', 'context': {'supported': False},
                              'expectCount': 0}]}

    def decide(self, prompt_text):
        packet = tool_author.read_packet(prompt_text)
        episode = packet['REQUEST'].get('kind') == tool_author.EPISODE_KIND
        (self.episode_prompts if episode else self.prompts).append(prompt_text)
        if self.fail_with is not None:
            raise self.fail_with
        text = json.dumps(self.episode_reply(packet) if episode else self.reply(packet))
        return {'text': text, 'model': 'fake-opus-author', 'durationMs': 7, 'cliDurationMs': None,
                'costUsd': 0.0, 'raw': {}}


def models(reviewer, author=None):
    out = {'decision': training.FakeDecisionModel(model='fake-haiku'), 'review': reviewer,
           'validation': training.FakeDecisionModel(model='fake-haiku')}
    if author is not None:
        out['author'] = author
    return out


def _supported_context(_env, _report):
    """Deterministic, supported decision contexts (level mechanics vary)."""
    context = {'supported': True, 'removedCells': [[1, 1]], 'tileMovements': [], 'knownBoard': [[0, 1], [1, 0]],
               'specials': [[None, None], [None, None]], 'knownCascadeWaves': 1, 'beforeOpportunities': [],
               'opportunities': [{'type': 'rocket-h', 'position': [0, 1]}]}
    return ([{'id': 'decision', 'role': 'reviewed move', 'action': {'type': 'swap', 'from': [0, 0], 'to': [0, 1]},
              'context': context}], {'goals': [], 'movesLeft': 5})


class ToolAuthorRuns(LearningRunBase):
    def setUp(self):
        super().setUp()
        patcher = patch.object(tool_author, 'decision_contexts', side_effect=_supported_context)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_with(self, *proposals, author=None, extra=()):
        argv = self.argv('--max-cases', str(len(proposals)), '--no-behavioral-validation', *extra)
        return learn.main(argv, models=models(ScriptedReviewer(*proposals), author))

    def all_records(self, run):
        return [json.loads(p.read_text()) for p in sorted(run.path('tool-authoring').glob('*/record.json'))]

    def records(self, run):
        """Reviewer-requested (candidate) records only."""
        return [r for r in self.all_records(run) if r.get('kind') != tool_author.EPISODE_KIND]

    def episode(self, run):
        [record] = [r for r in self.all_records(run) if r.get('kind') == tool_author.EPISODE_KIND]
        return record

    def test_novel_supported_spec_triggers_one_author_call_with_saved_artifacts(self):
        author = ScriptedAuthor()
        run = self.run_with(NOVEL, author=author)
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual(len(author.prompts), 1)
        self.assertEqual(len(author.episode_prompts), 1)  # plus the unconditional episode call
        self.assertEqual(run.data['budgets']['author'], {'limit': 2, 'used': 2})
        self.assertEqual([c['role'] for c in run.data['calls'] if c['pool'] == 'author'],
                         ['tool-author', 'tool-author-episode'])
        hints = tool_author.read_packet(author.episode_prompts[0])['REVIEWER_HINTS']
        self.assertEqual([(h['kind'], h['toolAuthorOutcome']) for h in hints], [('propose-detector', 'authored')])
        self.assertTrue(any(t['name'] == 'authored-this-run:gravity_crate_triple'
                            for t in tool_author.read_packet(author.episode_prompts[0])['EXISTING_TOOLS']))
        packet = tool_author.read_packet(author.prompts[0])
        self.assertEqual(packet['TOOL_SPEC']['toolSpec'], NOVEL['toolSpec'])
        self.assertEqual(packet['CONTEXTS'][0]['id'], 'decision')
        self.assertIn('removedCells', packet['CONTEXT_SCHEMA']['specInputsMapTo'])
        self.assertTrue(any(t['name'].startswith('detector:') for t in packet['EXISTING_TOOLS']))
        self.assertIn('near-negative', author.prompts[0])
        review = json.loads(learn.review_path(run, 1).read_text())
        self.assertEqual(packet['DECISION_EVIDENCE']['signals'], review['signals'])
        self.assertEqual(packet['DECISION_EVIDENCE']['recordedAction'], review['report']['reveal']['recordedAction'])

        [record] = self.records(run)
        self.assertEqual(record['outcome'], 'authored')
        self.assertEqual(record['model']['model'], 'fake-opus-author')
        self.assertTrue(record['gate']['passed'])
        self.assertEqual(record['sourceFingerprint'], plugins.source_fingerprint(ScriptedAuthor.GOOD_SOURCE))
        self.assertTrue(record['specFingerprint'].startswith('spec:'))
        self.assertEqual({f['role'] for f in record['fixtures']}, {'positive', 'near-negative'})
        self.assertFalse(record['executed'] or record['promoted'])
        self.assertIn('--stage-authored', record['handoff']['command'])
        directory = learn.author_dir(run, {'id': record['candidate'], 'detector': record['name'],
                                           'step': record['step']})
        self.assertEqual((directory / 'prompt.txt').read_text(), author.prompts[0])
        for name in ('raw-response.txt', 'generated_source.txt', 'fixtures.json', 'contexts.json'):
            self.assertTrue((directory / name).is_file(), name)
        self.assertNotIn('agents.match3.llm_v2.proposals.gravity_crate_triple_proposal', sys.modules)

        candidate = json.loads(run.path('candidates.json').read_text())['candidates'][0]
        self.assertEqual((candidate['status'], candidate['toolAuthor']['outcome']), ('retained-for-review', 'authored'))
        retained = json.loads(run.path('proposals', 'gravity_crate_triple.json').read_text())
        self.assertIn('--stage-authored', retained['nextSteps'][0])
        self.assertEqual(run.data['activeMemory'], 'v000')  # a tool proposal never changes memory
        authored = learn.explore.prior_exposure(str(run.root))['authoredTools']
        self.assertEqual([(a['name'], a['specFingerprint']) for a in authored],
                         [('gravity_crate_triple', record['specFingerprint'])])  # later runs skip this spec

        detail = learning_history.read_run(run.root.name, root=Path(self.runs.name))
        [shown] = [a for a in detail['toolAuthoring'] if a['kind'] == 'candidate']
        self.assertEqual(shown['outcome'], 'authored')
        self.assertEqual(shown['promptText'], author.prompts[0])
        self.assertIn('def detect', shown['sourceText'])

        # Explicit, reviewed handoff into the normal proposal workflow (temp proposals dir).
        record_path = directory / 'record.json'
        with TemporaryDirectory() as staged, patch.object(training, 'PROPOSALS_DIR', Path(staged)):
            self.assertIsNone(training.stage_authored(record_path))  # dry run without --yes
            self.assertEqual(list(Path(staged).iterdir()), [])
            target = training.stage_authored(record_path, yes=True)
            body = target.read_text()
            self.assertEqual(plugins.ast_gate(body), [])
            self.assertIn('PROVENANCE', body)
            self.assertIn("'expectCount': 1", body)
            self.assertIn(record['sourceFingerprint'], body)
            with self.assertRaises(SystemExit):
                training.stage_authored(record_path, yes=True)  # never overwrites
            (directory / 'generated_source.txt').write_text(ScriptedAuthor.GOOD_SOURCE + '# edited\n')
            with self.assertRaises(SystemExit):
                training.stage_authored(record_path, yes=True, name='other_name')  # fingerprint mismatch

    def test_skip_paths_make_no_call(self):
        author = ScriptedAuthor()
        run = self.run_with(NO_SPEC, CHAIN, author=author)
        self.assertEqual(author.prompts, [])
        self.assertEqual(run.data['budgets']['author']['used'], 1)  # only the episode call
        self.assertEqual(self.episode(run)['outcome'], 'no-tool')
        outcomes = {r['name']: r for r in self.records(run)}
        self.assertEqual(outcomes['gravity_crate_triple']['outcome'], 'skipped-missing-spec')
        chain = outcomes['chain_trace_gap']
        self.assertEqual(chain['outcome'], 'skipped-unsupported-input')
        self.assertEqual(chain['missingInputs'][0]['input'], 'engine-chain-activation-trace')
        self.assertFalse(chain['modelCalled'])

    def test_case_only_duplicate_and_strategy_edits_are_not_authored(self):
        author = ScriptedAuthor()
        run = self.run_with(CASE_ONLY_TOOL, LINK, author=author)
        self.assertEqual(author.prompts, [])
        [record] = self.records(run)  # the link candidate gets no record at all
        self.assertEqual(record['outcome'], 'skipped-not-novel')
        duplicate = dict(NOVEL, name='preparation')  # a frozen detector id
        run = self.run_with(duplicate, author=author)
        self.assertEqual(author.prompts, [])
        self.assertEqual(self.records(run)[0]['outcome'], 'skipped-duplicate')

    def test_budget_pool_bounds_calls(self):
        author = ScriptedAuthor()
        run = self.run_with(NOVEL, OTHER, author=author)
        self.assertEqual(len(author.prompts), 1)
        self.assertEqual([r['outcome'] for r in self.records(run)], ['authored', 'skipped-budget'])
        self.assertIn('reserved for the episode', self.records(run)[1]['reason'])
        self.assertEqual((len(author.episode_prompts), self.episode(run)['outcome']), (1, 'no-tool'))
        none = self.run_with(NOVEL, author=ScriptedAuthor(), extra=('--max-author-calls', '0'))
        self.assertEqual(self.records(none)[0]['outcome'], 'skipped-budget')
        self.assertEqual(self.episode(none)['outcome'], 'skipped-budget')
        one = ScriptedAuthor()
        run = self.run_with(NOVEL, author=one, extra=('--max-author-calls', '1'))  # the episode call goes first
        self.assertEqual((one.prompts, len(one.episode_prompts)), ([], 1))
        self.assertEqual(self.records(run)[0]['outcome'], 'skipped-budget')

    def test_series_cap_counts_and_blocks_author_calls(self):
        original = learn.stage_author

        def capped(run, models):
            run.data['callCap'] = {'limit': 4, 'used': 4}
            return original(run, models)

        author = ScriptedAuthor()
        with patch.object(learn, 'stage_author', side_effect=capped):
            run = self.run_with(NOVEL, author=author)
        self.assertEqual((author.prompts, author.episode_prompts), ([], []))
        record = self.records(run)[0]
        self.assertEqual(record['outcome'], 'skipped-budget')
        self.assertIn('Series', record['reason'])
        self.assertIn('Series', self.episode(run)['reason'])
        self.assertIn('author', learn.settings_from_args(learn.build_parser().parse_args(
            ['--play', '--rounds', '2']))['budgets'])  # per-round pool, summed into the series cap

    def test_disabled_and_missing_model_record_eligibility_only(self):
        run = self.run_with(NOVEL, author=ScriptedAuthor(), extra=('--no-tool-author',))
        self.assertEqual(self.records(run)[0]['outcome'], 'skipped-disabled')
        self.assertEqual(self.episode(run)['outcome'], 'skipped-disabled')
        self.assertEqual(run.data['budgets']['author']['limit'], 0)
        run = self.run_with(NOVEL, author=None)
        self.assertEqual(self.records(run)[0]['outcome'], 'skipped-no-model')
        self.assertEqual(self.episode(run)['outcome'], 'skipped-no-model')
        self.assertEqual(run.data['budgets']['author']['used'], 0)

    def test_gate_invalid_and_declined_replies(self):
        bad_source = ScriptedAuthor(lambda p: dict(ScriptedAuthor.good(p), source='import os\ndef detect(context):\n'
                                                                                  '    return []\n'))
        record = self.records(self.run_with(NOVEL, author=bad_source))[0]
        self.assertEqual(record['outcome'], 'gate-rejected')
        self.assertIn('imports are not allowed', record['gate']['reasons'])
        self.assertNotIn('handoff', record)
        no_negative = ScriptedAuthor(lambda p: dict(ScriptedAuthor.good(p), fixtures=ScriptedAuthor.good(p)['fixtures'][:1]))
        self.assertEqual(self.records(self.run_with(NOVEL, author=no_negative))[0]['outcome'], 'invalid-response')
        declined = ScriptedAuthor(lambda p: {'unsupported': 'Needs an engine activation trace.',
                                             'missingInputs': ['engine-chain-activation-trace']})
        record = self.records(self.run_with(NOVEL, author=declined))[0]
        self.assertEqual(record['outcome'], 'declined-unsupported')
        self.assertEqual(record['missingInputs'][0]['input'], 'engine-chain-activation-trace')
        self.assertNotIn('source', record)

    def test_resume_retries_an_interrupted_call_and_never_repeats_a_finished_one(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_with(NOVEL, author=ScriptedAuthor(fail_with=KeyboardInterrupt()))
        run_dir = next(Path(self.runs.name).iterdir())
        failed = learn.Run(run_dir)
        self.assertEqual(failed.data['stages']['author']['status'], 'failed')
        self.assertEqual(json.loads(next(run_dir.glob('tool-authoring/*/record.json')).read_text())['outcome'],
                         'calling')
        author = ScriptedAuthor()
        run = learn.main(['--resume', str(run_dir), '--max-author-calls', '3'], models=models(ScriptedReviewer(NOVEL),
                                                                                              author))
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual((len(author.prompts), len(author.episode_prompts)), (1, 1))
        self.assertEqual(run.data['budgets']['author'], {'limit': 3, 'used': 3})
        self.assertEqual(self.records(run)[0]['outcome'], 'authored')
        again = ScriptedAuthor()
        learn.main(['--resume', str(run_dir)], models=models(ScriptedReviewer(NOVEL), again))
        self.assertEqual((again.prompts, again.episode_prompts), ([], []))

    def test_model_error_is_recorded_without_failing_the_run(self):
        run = self.run_with(NOVEL, author=ScriptedAuthor(fail_with=ModelError('CLI timed out')))
        self.assertEqual(run.data['status'], 'completed')
        record = self.records(run)[0]
        self.assertEqual(record['outcome'], 'author-error')
        self.assertEqual(self.episode(run)['outcome'], 'author-error')
        self.assertFalse([c for c in run.data['calls'] if c['pool'] == 'author' and c['ok']])

    def test_legacy_run_without_author_pool_stays_compatible(self):
        run = self.run_with(NOVEL, author=ScriptedAuthor())
        data = json.loads(run.path('run.json').read_text())
        for container, key in ((data['stages'], 'author'), (data['budgets'], 'author'),
                               (data['settings'], 'toolAuthor'), (data['settings']['models'], 'author')):
            container.pop(key)
        data['stages']['activate']['status'] = 'pending'
        run.path('run.json').write_text(json.dumps(data))
        author = ScriptedAuthor()
        resumed = learn.main(['--resume', str(run.root), '--max-author-calls', '3'],
                             models=models(ScriptedReviewer(NOVEL), author))
        self.assertEqual(resumed.data['status'], 'completed')
        self.assertEqual((author.prompts, author.episode_prompts), ([], []))
        self.assertEqual(resumed.data['stages']['author']['summary']['status'], 'not-configured')
        self.assertNotIn('author', resumed.data['budgets'])
        self.assertEqual(set(learn.make_models({'fake': True, 'models': {}})), {'decision', 'review', 'validation'})


class BrokenReviewer(ScriptedReviewer):
    """Every synthesis reply is unparseable: all review cases fail (unresolved)."""

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        return {'text': 'no json here', 'model': 'fake-opus', 'durationMs': 1, 'cliDurationMs': None,
                'costUsd': 0.0, 'raw': {}}


def episode_tool(packet, **overrides):
    """A grounded episode tool reply built from the packet's own steps and contexts."""
    context = packet['CONTEXTS'][0]
    reply = {'decision': 'tool', 'name': 'episode_gap_probe', 'description': 'Flags a gap seen in the episode.',
             'applicability': 'Boards like the referenced steps.',
             'missingMeasurement': 'Cells cleared next to obstacle clusters; no catalog tool counts them.',
             'inputs': ['removedCells', 'knownBoard'],
             'evidenceRefs': [{'step': context['step'], 'contextRef': context['id'], 'why': 'The gap is visible.'}],
             'source': ScriptedAuthor.GOOD_SOURCE,
             'fixtures': [{'name': 'episode_step', 'role': 'positive', 'contextRef': context['id'], 'expectCount': 1},
                          {'name': 'unsupported_board', 'role': 'near-negative', 'context': {'supported': False},
                           'expectCount': 0}]}
    reply.update(overrides)
    return reply


class EpisodeToolAuthor(LearningRunBase):
    """One unconditional, independent Tool Author call per completed episode."""

    records = ToolAuthorRuns.records
    all_records = ToolAuthorRuns.all_records
    episode = ToolAuthorRuns.episode

    def run_with(self, author, reviewer=None, extra=()):
        argv = self.argv('--max-cases', '1', '--no-behavioral-validation', *extra)
        return learn.main(argv, models=models(reviewer or ScriptedReviewer(LINK), author))

    def test_zero_reviewer_proposals_still_make_one_episode_call(self):
        author = ScriptedAuthor()
        run = self.run_with(author)
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual((author.prompts, len(author.episode_prompts)), ([], 1))
        self.assertEqual(run.data['budgets']['author'], {'limit': 2, 'used': 1})
        self.assertEqual([c['role'] for c in run.data['calls'] if c['pool'] == 'author'], ['tool-author-episode'])
        packet = tool_author.read_packet(author.episode_prompts[0])
        selection = json.loads(run.path('selection.json').read_text())
        steps = packet['EPISODE_EVIDENCE']
        self.assertTrue(0 < len(steps) <= tool_author.MAX_EPISODE_STEPS)
        logged = {e['step']: e['action'] for e in selection['steps']}
        for step in steps:  # move references are the real logged moves
            self.assertEqual(step['loggedAction'], logged[step['step']])
            self.assertTrue(step['contextRefs'])
        self.assertEqual({c['id'] for c in packet['CONTEXTS']}, {r for s in steps for r in s['contextRefs']})
        self.assertEqual(len({s['decisionType'] for s in steps}),
                         min(len({e['decisionType'] for e in selection['steps']}), len(steps)))  # diverse types
        self.assertTrue(any(t['name'].startswith('detector:') for t in packet['TOOL_CATALOG']['tools']))
        self.assertEqual(packet['CONTEXT_SCHEMA']['inputs'], sorted(tool_author.SUPPORTED_INPUTS))
        self.assertEqual([h['kind'] for h in packet['REVIEWER_HINTS']], ['link'])  # optional hints
        record = self.episode(run)
        self.assertEqual((record['outcome'], record['modelCalled'], record['executed'], record['promoted']),
                         ('no-tool', True, False, False))
        self.assertEqual(record['answer']['consideredGaps'][0]['gap'], 'rocket reach')
        directory = run.path('tool-authoring', f'episode-{record["episodeFingerprint"].split(":")[1][:12]}')
        self.assertEqual((directory / 'prompt.txt').read_text(), author.episode_prompts[0])
        self.assertTrue((directory / 'raw-response.txt').is_file())
        self.assertEqual(run.data['stages']['author']['summary']['episode']['outcome'], 'no-tool')
        [shown] = learning_history.read_run(run.root.name, root=Path(self.runs.name))['toolAuthoring']
        self.assertEqual((shown['kind'], shown['outcome']), ('episode', 'no-tool'))
        # The history API previews a bounded prefix; the run directory keeps the complete prompt.
        full = author.episode_prompts[0]
        self.assertEqual(shown['promptText'], full[:learning_history._TEXT_LIMIT])
        self.assertLessEqual(len(shown['promptText']), learning_history._TEXT_LIMIT)
        self.assertEqual((directory / 'prompt.txt').read_text(), full)
        self.assertEqual((record['prompt']['chars'], record['prompt']['sha256']),
                         (len(full), hashlib.sha256(full.encode('utf8')).hexdigest()))
        self.assertEqual(shown['evidence']['steps'][0]['step'], steps[0]['step'])

    def test_failed_review_cases_do_not_block_the_episode_call(self):
        author = ScriptedAuthor()
        run = self.run_with(author, reviewer=BrokenReviewer(LINK))
        candidates = json.loads(run.path('candidates.json').read_text())['candidates']
        self.assertTrue(candidates and all(c['status'] == 'unresolved' for c in candidates))
        self.assertEqual(len(author.episode_prompts), 1)
        self.assertEqual(tool_author.read_packet(author.episode_prompts[0])['REVIEWER_HINTS'], [])
        self.assertEqual(self.episode(run)['outcome'], 'no-tool')
        self.assertEqual(run.data['activeMemory'], 'v000')

    def test_grounded_tool_is_gated_saved_and_handed_off_explicitly(self):
        author = ScriptedAuthor(episode_reply=episode_tool)
        run = self.run_with(author)
        record = self.episode(run)
        self.assertEqual(record['outcome'], 'authored')
        self.assertEqual(record['name'], 'episode_gap_probe')
        self.assertTrue(record['gate']['passed'])
        self.assertEqual(record['answer']['inputs'], ['knownBoard', 'removedCells'])
        self.assertTrue(record['specFingerprint'].startswith('spec:'))
        self.assertFalse(record['executed'] or record['promoted'])
        self.assertNotIn('agents.match3.llm_v2.proposals.episode_gap_probe_proposal', sys.modules)
        self.assertIn('--stage-authored', record['handoff']['command'])
        record_path = run.path('tool-authoring', f'episode-{record["episodeFingerprint"].split(":")[1][:12]}',
                               'record.json')
        with TemporaryDirectory() as staged, patch.object(training, 'PROPOSALS_DIR', Path(staged)):
            self.assertIsNone(training.stage_authored(record_path))  # dry run
            body = training.stage_authored(record_path, yes=True).read_text()
            self.assertEqual(plugins.ast_gate(body), [])
            self.assertIn("'kind': 'episode'", body)
            self.assertIn(record['episodeFingerprint'], body)
        shown = learning_history.read_run(run.root.name, root=Path(self.runs.name))['toolAuthoring'][0]
        self.assertIn('def detect', shown['sourceText'])

    def test_ungrounded_duplicate_unsafe_and_unsupported_replies(self):
        cases = (
            (lambda p: episode_tool(p, evidenceRefs=[{'step': 999, 'why': 'not in the episode'}]), 'invalid-response'),
            (lambda p: episode_tool(p, name='preparation'), 'invalid-response'),  # an existing detector
            (lambda p: episode_tool(p, inputs=['refillColours']), 'invalid-response'),
            (lambda p: episode_tool(p, fixtures=[f if f['role'] != 'positive' else dict(
                f, contextRef=None, context={'supported': True}) for f in episode_tool(p)['fixtures']]),
             'invalid-response'),  # no positive fixture from this episode
            (lambda p: episode_tool(p, source='import os\ndef detect(context):\n    return []\n'), 'gate-rejected'),
            (lambda p: {'decision': 'unsupported', 'reason': 'Needs refill colours.',
                        'missingInputs': ['refill-colours']}, 'declined-unsupported'),
            (lambda p: {'decision': 'maybe'}, 'invalid-response'),
        )
        for reply, outcome in cases:
            with self.subTest(outcome=outcome):
                record = self.episode(self.run_with(ScriptedAuthor(episode_reply=reply)))
                self.assertEqual(record['outcome'], outcome, record['reason'])
                self.assertNotIn('handoff', record)

    def test_resume_retries_an_interrupted_episode_call_once(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_with(ScriptedAuthor(fail_with=KeyboardInterrupt()))
        run_dir = next(Path(self.runs.name).iterdir())
        self.assertEqual(learn.Run(run_dir).data['stages']['author']['status'], 'failed')
        [saved] = [json.loads(p.read_text()) for p in run_dir.glob('tool-authoring/episode-*/record.json')]
        self.assertEqual(saved['outcome'], 'calling')
        author = ScriptedAuthor()
        run = learn.main(['--resume', str(run_dir)], models=models(ScriptedReviewer(LINK), author))
        self.assertEqual((run.data['status'], len(author.episode_prompts)), ('completed', 1))
        self.assertEqual(run.data['budgets']['author'], {'limit': 2, 'used': 2})  # the interrupted call counted
        again = ScriptedAuthor()
        learn.main(['--resume', str(run_dir)], models=models(ScriptedReviewer(LINK), again))
        self.assertEqual(again.episode_prompts, [])
        self.assertEqual(self.episode(run)['outcome'], 'no-tool')

    def test_budget_and_episode_dedup_skip_with_provenance(self):
        author = ScriptedAuthor()
        run = self.run_with(author, extra=('--max-author-calls', '0'))
        self.assertEqual(author.episode_prompts, [])
        record = self.episode(run)
        self.assertEqual((record['outcome'], record['modelCalled']), ('skipped-budget', False))
        self.assertIn('0/0', record['reason'])
        first = self.run_with(ScriptedAuthor())
        again = ScriptedAuthor()
        second = self.run_with(again, extra=('--parent-memory', str(first.root)))  # same episode, chained run
        self.assertEqual(again.episode_prompts, [])
        self.assertEqual(self.episode(second)['outcome'], 'skipped-duplicate-episode')
        self.assertIn(first.root.name, self.episode(second)['reason'])

    def test_runs_before_the_episode_author_never_make_the_call(self):
        run = self.run_with(None)
        self.assertEqual(self.episode(run)['outcome'], 'skipped-no-model')
        data = json.loads(run.path('run.json').read_text())
        data['settings']['toolAuthor'].pop('episode')
        data['stages']['author'] = {'status': 'pending'}
        run.path('run.json').write_text(json.dumps(data))
        for path in run.path('tool-authoring').glob('episode-*/record.json'):
            path.unlink()
        author = ScriptedAuthor()
        resumed = learn.main(['--resume', str(run.root)], models=models(ScriptedReviewer(LINK), author))
        self.assertEqual(resumed.data['status'], 'completed')
        self.assertEqual(author.episode_prompts, [])
        self.assertEqual(resumed.data['stages']['author']['summary']['episode']['outcome'], 'not-configured')
        self.assertEqual(learning_history.read_run(run.root.name, root=Path(self.runs.name))['toolAuthoring'], [])

    def test_fake_author_answers_a_structured_no_tool(self):
        run = learn.main(self.argv('--max-cases', '1', '--no-behavioral-validation'))  # --fake models
        self.assertEqual(self.episode(run)['outcome'], 'no-tool')
        self.assertIn('Offline fake', self.episode(run)['reason'])


class BrowserSessionsMakeNoAuthorCalls(unittest.TestCase):
    def test_server_and_history_never_reach_the_learning_pipeline(self):
        for name in ('backend/server.py', 'backend/learning_history.py'):
            text = (ROOT / name).read_text(encoding='utf8')
            for forbidden in ('llm_v2_learn', 'llm_v2_tool_author', 'run_pipeline', 'stage_author'):
                self.assertNotIn(forbidden, text, f'{name} must not trigger {forbidden}')


class EpisodeHelpers(unittest.TestCase):
    STEPS = [{'step': i, 'decisionType': kind, 'score': score, 'informativeness': 0, 'status': status,
              'signals': []} for i, (kind, score, status) in enumerate(
        [('rocket-route', 3, 'training'), ('rocket-route', 5, 'not-selected'), ('finish', 0, 'not-selected'),
         ('combo', 1, 'not-selected'), ('low-signal', 0, 'not-selected'), ('rocket-route', 2, 'not-selected'),
         ('setup', 0, 'not-selected'), ('endgame-risk', 1, 'not-selected'), ('finish', 4, 'not-selected')])]

    def test_pick_is_bounded_diverse_and_ordered(self):
        picks = tool_author.pick_episode_steps(self.STEPS, limit=4)
        self.assertEqual(len(picks), 4)
        self.assertEqual(len({e['decisionType'] for e, _ in picks}), 4)
        self.assertEqual([e['step'] for e, _ in picks], sorted(e['step'] for e, _ in picks))
        self.assertIn(8, [e['step'] for e, _ in picks])  # strongest finish, not the weaker one
        everything = tool_author.pick_episode_steps(self.STEPS, limit=20)
        self.assertEqual(len(everything), len(self.STEPS))
        self.assertEqual(tool_author.pick_episode_steps([]), [])

    def test_episode_fingerprint_is_stable(self):
        a = tool_author.episode_fingerprint({'000.json': 'x', '001.json': 'y'})
        self.assertEqual(a, tool_author.episode_fingerprint({'001.json': 'y', '000.json': 'x'}))
        self.assertNotEqual(a, tool_author.episode_fingerprint({'000.json': 'x'}))

    def test_no_tool_needs_a_reason(self):
        with self.assertRaises(ValueError):
            tool_author.parse_episode_response('{"decision": "no-tool"}', [], [])
        parsed = tool_author.parse_episode_response('{"decision": "no-tool", "reason": "Covered."}', [], [])
        self.assertEqual((parsed['decision'], parsed['consideredGaps']), ('no-tool', []))


class Eligibility(unittest.TestCase):
    def candidate(self, proposal, **overrides):
        novelty = {'decision': 'new-tool', 'reviewerDecision': (proposal.get('novelty') or {}).get('decision'),
                   'newClaim': (proposal.get('novelty') or {}).get('newClaim', '')}
        base = {'id': 'c01', 'step': 1, 'detector': proposal['name'], 'status': 'retained-for-review',
                'reviewSource': 'model-second-stage', 'novelty': novelty}
        return {**base, **overrides}

    def test_eligible_and_each_skip(self):
        ok = tool_author.eligibility(self.candidate(NOVEL), NOVEL)
        self.assertTrue(ok['eligible'])
        self.assertEqual(tool_author.eligibility(self.candidate(NOVEL, reviewSource='evidence-derived'),
                                                 NOVEL)['outcome'], 'skipped-unreviewed')
        bad = dict(NOVEL, toolSpec={'inputs': 'board', 'output': ['x'], 'whyToolsLack': ''})
        self.assertEqual(tool_author.eligibility(self.candidate(bad), bad)['outcome'], 'skipped-invalid-spec')
        vague = dict(NOVEL, toolSpec=dict(NOVEL['toolSpec'], inputs='Some unknown signal about luck.'))
        self.assertEqual(tool_author.eligibility(self.candidate(vague), vague)['outcome'], 'skipped-missing-input')
        known = {ok['specFingerprint']: 'run r1'}
        renamed = dict(NOVEL, name='same_spec_new_name')
        self.assertEqual(tool_author.eligibility(self.candidate(renamed), renamed, known_fingerprints=known)['outcome'],
                         'skipped-duplicate-spec')

    def test_chain_obstacles_are_not_chain_activation(self):
        supported, unsupported = tool_author.map_inputs('knownBoard cells next to chain obstacles after removal')
        self.assertEqual(unsupported, [])
        self.assertIn('removedCells', supported)
        _, unsupported = tool_author.map_inputs('a chain reaction of rocket activations; moves left')
        self.assertEqual([u['input'] for u in unsupported], ['engine-chain-activation-trace', 'goals-and-move-budget'])

    @staticmethod
    def prompt(contexts):
        return tool_author.build_prompt(name='x_tool', candidate={'id': 'c01', 'step': 1}, proposal=NOVEL, final={},
                                        decision={}, contexts=contexts, board={}, existing_tools=[],
                                        supported_inputs=['removedCells'])

    def test_fake_author_is_honest_about_missing_examples(self):
        contexts, _ = _supported_context(None, None)
        parsed = tool_author.parse_response(tool_author.FakeToolAuthor().decide(self.prompt(contexts))['text'],
                                            contexts)
        self.assertEqual(plugins.ast_gate(parsed['source']), [])
        self.assertEqual([f['expectCount'] for f in parsed['fixtures']], [1, 0])
        contexts[0]['context']['opportunities'] = []
        reply = tool_author.FakeToolAuthor().decide(self.prompt(contexts))['text']
        self.assertTrue(tool_author.parse_response(reply, contexts)['declined'])

    def test_real_decision_contexts_come_from_the_replayed_board(self):
        env = learn.Match3('royal-kingdom-48')
        env.reset('tool-author-contexts')
        legal = env.legal_actions()
        report = {'reveal': {'recordedAction': legal[0]}, 'stage1Blind': {'action': legal[1]},
                  'candidates': [{'role': 'alternative', 'action': legal[2]}]}
        contexts, board = tool_author.decision_contexts(env, report)
        self.assertEqual([c['id'] for c in contexts], ['decision', 'logged', 'alternative-1'])
        self.assertTrue(all('supported' in c['context'] for c in contexts))
        self.assertIn('movesLeft', json.dumps(board))
        json.dumps(contexts)  # JSON-safe for the saved prompt


if __name__ == '__main__':
    unittest.main()
