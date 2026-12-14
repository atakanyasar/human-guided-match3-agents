"""Offline tests for the V2 learning orchestrator (scripts/llm_v2_learn.py).

No CLI model is called: the existing ``FakeDecisionModel`` plays and validates,
and small scripted reviewers stand in for Opus. Runs write only to temporary
directories; the shipped baseline memory is checked to be byte-identical.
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

from match3 import canonical_action
from agents.match3.llm_v2 import policy, memory as memory_module
from agents.match3.llm_v2.strategies import StrategyStore
from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_common.model import ModelError
from agents.match3.llm_common import decision_memo as decision_cache
import learning_history
import llm_v2_learn as learn
import llm_v2_states as states
import llm_v2_training as training
import play_llm_v2

BASELINE_FILES = [ROOT / 'backend/agents/match3/llm_v2/strategies.json',
                  ROOT / 'backend/agents/match3/llm_v2/cases.json']
PROPOSALS = ROOT / 'backend/agents/match3/llm_v2/proposals'
NEW_SUMMARY = ('Compare distinct-target reach of the immediate rocket and the prepared one; take the immediate '
               'rocket on ties and only prepare when the prepared reach clearly dominates with moves left.')


def _proposal_files():
    return sorted(p.name for p in PROPOSALS.iterdir() if p.name != '__pycache__')


def _hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in BASELINE_FILES}


class ScriptedReviewer:
    """Stands in for the Opus reviewer: a list of proposals, one per call."""

    def __init__(self, *proposals, fail_with=None):
        self.proposals = list(proposals)
        self.fail_with = fail_with
        self.prompts = []

    def config(self):
        return {'adapter': 'fake', 'model': 'fake-opus', 'timeoutSeconds': 1, 'effort': 'medium'}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        if self.fail_with is not None:
            raise self.fail_with
        payload = prompt_module.read_payload(prompt_text)['REVIEW']
        proposal = self.proposals[min(len(self.prompts) - 1, len(self.proposals) - 1)]
        reply = {'verdict': 'recorded-better' if payload.get('humanNote') else 'uncertain',
                 'applicability': 'Rocket boards with obstacle goals.',
                 'decisionImpact': 'The agent preferred a weaker rocket route.',
                 'exceptions': ['Refill may break the run.'], 'proposal': proposal}
        if 'paired' in payload:  # paired synthesis also assesses both blind arms
            reply.update(arms={'no-memory': {'assessment': 'worse', 'explanation': 'Missed the lane rocket.'},
                               'memory': {'assessment': 'equivalent', 'explanation': 'Cited the rocket rule.',
                                          'memoryEffect': 'helped'}},
                         missedOpportunities=[{'actionId': payload['paired']['actions'][0]['actionId'],
                                               'missedBy': ['no-memory'], 'why': 'Reaches more obstacles.'}])
        text = json.dumps(reply)
        return {'text': text, 'model': 'fake-opus', 'durationMs': 3, 'cliDurationMs': None,
                'costUsd': 0.0, 'raw': {}}


REFINE = {'kind': 'refine', 'strategy': 'prepare_rocket_vs_immediate', 'tag': 'supporting',
          'summary': 'Tighten the tie rule.', 'revisedSummary': NEW_SUMMARY}
DETECTOR = {'kind': 'propose-detector', 'name': 'missed_lane_rocket', 'summary': 'Detect missed lane rockets.'}
LINK = {'kind': 'link', 'strategy': 'prepare_rocket_vs_immediate', 'tag': 'supporting',
        'summary': 'The case supports the existing rule.', 'novelty': {'decision': 'case-only'}}
IMPROVED = {'status': 'ran', 'verdict': 'improved', 'why': 'paired goal delta +1.5 (2 wins vs 0 losses)',
            'regressions': [], 'improvements': ['paired goal delta +1.5 (2 wins vs 0 losses)'], 'fakeModel': False,
            'arms': {}, 'note': 'test'}


def legacy_gate():
    """Runs created before registration: an edit of strategy text needs an improved comparison."""
    return patch.object(learn, 'registers', return_value=False)


def _baseline_summary():
    return json.loads(BASELINE_FILES[0].read_text())['strategies'][0]['summary']


def models(reviewer):
    return {'decision': training.FakeDecisionModel(model='fake-haiku'), 'review': reviewer,
            'validation': training.FakeDecisionModel(model='fake-haiku')}


class LearningRunBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.log = Path(cls.tmp.name) / 'game'
        play_llm_v2.run_game(training.FakeDecisionModel(), level='royal-kingdom-48', seed='learn-test-001',
                             max_decisions=6, output=cls.log)
        cls.log2 = Path(cls.tmp.name) / 'game-held-out'
        play_llm_v2.run_game(training.FakeDecisionModel(), level='royal-kingdom-48', seed='learn-test-003',
                             max_decisions=6, output=cls.log2)
        target = states.from_game_log(cls.log, 1)
        cls.human_action = next(a for a in target.env.legal_actions()
                                if canonical_action(a) != canonical_action(target.recorded))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        decision_cache.clear()
        self.runs = TemporaryDirectory()
        patcher = patch.object(learn, 'RUNS_ROOT', Path(self.runs.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runs.cleanup)
        self.baseline = _hashes()
        self.proposals_before = _proposal_files()

    def tearDown(self):
        self.assertEqual(_hashes(), self.baseline, 'shipped baseline memory must never change')
        self.assertEqual(_proposal_files(), self.proposals_before, 'no detector code may be staged automatically')

    def argv(self, *extra):
        return ['--game-log', str(self.log), '--fake', '--max-cases', '2', '--held-out', '2', '--rollouts', '1',
                '--alternatives', '0', '--human-action', '1=' + json.dumps(self.human_action),
                '--human-note', '1=Take the lane rocket now.', *extra]

    def read(self, run, name):
        return json.loads(run.path(name).read_text())


class EndToEndOffline(LearningRunBase):
    def test_run_selects_reviews_validates_and_adopts(self):
        reviewer = ScriptedReviewer(REFINE, DETECTOR)
        with legacy_gate(), patch.object(learn, 'behavioral_check', return_value=IMPROVED) as check:
            run = learn.main(self.argv(), models=models(reviewer))
        self.assertEqual(run.data['status'], 'completed')
        self.assertTrue(all(s['status'] == 'done' for s in run.data['stages'].values()))

        selection = self.read(run, 'selection.json')
        self.assertEqual(selection['training'][0], 1)  # human disagreement is selected first
        self.assertFalse(set(selection['training']) & set(selection['heldOut']))
        trained_types = {e['decisionType'] for e in selection['steps'] if e['status'] == 'training'}
        self.assertTrue(all(h['decisionType'] in trained_types for h in selection['heldOutStates']))
        self.assertEqual(selection['heldOutSource'], 'same-game')
        self.assertEqual(selection['exploration']['seed'], f'learn-test-001|{learn._rel(self.log)}')
        self.assertEqual(set(selection['coverage']), trained_types)
        step1 = next(e for e in selection['steps'] if e['step'] == 1)
        self.assertIn('human-disagreement', [s['kind'] for s in step1['signals']])
        self.assertEqual(step1['selectionMode'], 'human')
        self.assertIn(step1['decisionType'], learn.explore.DECISION_TYPES)
        self.assertTrue(all(e['sha256'] and e['reason'] for e in selection['steps']))

        # One Opus-role call per training case, inside budget; learning context reached the reviewer.
        self.assertEqual(len(reviewer.prompts), len(selection['training']))
        self.assertIn('learningSignals', reviewer.prompts[0])
        packet = prompt_module.read_payload(reviewer.prompts[0])['REVIEW']
        self.assertEqual(packet['selection']['decisionType'], step1['decisionType'])
        self.assertTrue(any(t['name'].startswith('detector:') for t in packet['availableTools']))
        self.assertIn('activeMemory', packet)
        self.assertIn('NOVELTY', reviewer.prompts[0])
        self.assertEqual(run.data['budgets']['review']['used'], len(selection['training']))
        review = json.loads(learn.review_path(run, 1).read_text())
        self.assertEqual(review['reviewSource'], 'model-second-stage')
        self.assertEqual(canonical_action(review['report']['reveal']['recordedAction']),
                         canonical_action(self.human_action))
        self.assertTrue(review['report']['stage2Prompt'])

        candidates = {c['id']: c for c in self.read(run, 'candidates.json')['candidates']}
        refine = candidates['c01']
        self.assertEqual(refine['status'], 'adopted')
        self.assertEqual(refine['changeClass'], 'behavioral')
        self.assertEqual(refine['novelty']['decision'], 'new-condition')
        self.assertEqual(refine['novelty']['source'], 'deterministic-only')
        self.assertTrue(all(c['passed'] for c in refine['validation']['checks']))
        self.assertEqual(check.call_args.kwargs['focus_types'], [step1['decisionType']])
        diff = refine['diff'][0]
        self.assertEqual((diff['oldVersion'], diff['newVersion']), (1, 2))
        self.assertIn('summary', diff['changedFields'])
        self.assertEqual(diff['after']['summary'], NEW_SUMMARY)
        if 'c02' in candidates:
            self.assertEqual(candidates['c02']['status'], 'retained-for-review')
            self.assertTrue(run.path('proposals', 'missed_lane_rocket.json').exists())

        # Versioned memory: v000 is the exact parent, v001 is active and usable.
        self.assertEqual(run.path('memory', 'v000', 'strategies.json').read_bytes(), BASELINE_FILES[0].read_bytes())
        self.assertEqual(run.data['activeMemory'], 'v001')
        strategies, cases, label = memory_module.resolve(run.root)
        self.assertTrue(label.endswith('v001'))
        store = StrategyStore.load(strategies)
        central = store.get('prepare_rocket_vs_immediate')
        self.assertEqual(central['summary'], NEW_SUMMARY)
        self.assertEqual(central['previousVersions'][-1]['version'], 1)
        held_fps = {e['boardFingerprint'] for e in selection['steps'] if e['status'] == 'held-out'}
        self.assertFalse(held_fps & {c['provenance'].get('stateFingerprint')
                                     for c in json.loads(cases.read_text())['cases']})

        validation = self.read(run, 'validation.json')
        self.assertTrue(validation['baselineUnchanged'])
        self.assertEqual(validation['behavioralEdits']['version'], 'v001')
        self.assertIsNone(validation['caseOnly']['version'])
        self.assertEqual(run.data['activation']['comparison'], 'improved')
        self.assertTrue(run.data['activation']['measuredImprovement'])

        # The normal gameplay runner uses the learned memory and records it.
        game = Path(self.runs.name) / 'next-game'
        _, summary = play_llm_v2.run_game(training.FakeDecisionModel(), level='royal-kingdom-48',
                                          seed='learn-test-002', max_decisions=1, memory=run.root, output=game)
        config = json.loads((game / 'config.json').read_text())
        self.assertTrue(config['memory']['memory'].endswith('v001'))
        self.assertEqual(config['memory']['strategyVersions']['prepare_rocket_vs_immediate'], 2)
        first = json.loads((game / '000.json').read_text())
        self.assertEqual(first['memoryFingerprint'], config['memory']['strategyFingerprint'] + ':'
                         + config['memory']['caseFingerprint'])
        if 'prepare_rocket_vs_immediate' in first['strategiesOffered']:
            self.assertIn(NEW_SUMMARY[:40], first['initialPrompt'])

        # The history page reader exposes progress, reasons and diffs.
        detail = learning_history.read_run(run.root.name, root=Path(self.runs.name))
        self.assertEqual(detail['run']['status'], 'completed')
        # The reader lists reviews by step. The explored case depends on the temporary log path (exploration seed): it
        # may come before step 1 and may have no signal, so every review is compared with its own selection entry.
        signals = {r['step']: r['signals'] for r in detail['reviews']}
        self.assertEqual(signals, {e['step']: e['signals'] for e in selection['steps'] if e['status'] == 'training'})
        self.assertIn('human-disagreement', [s['kind'] for s in signals[1]])
        self.assertEqual(detail['memory'][1]['status'], 'active')
        self.assertTrue(detail['memory'][1]['diff'])
        self.assertEqual([r['runId'] for r in learning_history.runs(root=Path(self.runs.name))], [run.root.name])
        with self.assertRaises(ValueError):
            learning_history.read_run('../secrets', root=Path(self.runs.name))

        # A further iteration starts from this run's active memory.
        again = learn.main(['--game-log', str(game), '--fake', '--parent-memory', str(run.root), '--max-cases', '1',
                            '--held-out', '0', '--no-behavioral-validation', '--rollouts', '1',
                            '--alternatives', '0'], models=models(ScriptedReviewer(REFINE)))
        self.assertEqual(again.data['status'], 'completed')
        self.assertEqual(again.path('memory', 'v000', 'strategies.json').read_bytes(),
                         run.path('memory', 'v001', 'strategies.json').read_bytes())
        exposure = self.read(again, 'selection.json')['priorExposure']
        self.assertEqual(exposure['chain'][0]['run'], run.root.name)
        self.assertEqual(sum(exposure['decisionTypes'].values()), len(selection['training']))

    def test_fake_comparison_keeps_behavioral_edit_pending(self):
        with legacy_gate():
            run = learn.main(self.argv(), models=models(ScriptedReviewer(REFINE, DETECTOR)))
        activation = run.data['activation']
        self.assertEqual(activation['outcome'], 'pending')
        self.assertEqual(run.data['activeMemory'], 'v000')
        self.assertEqual(activation['behavioralVersion'], 'v001')
        self.assertIsNone(activation['measuredImprovement'])
        self.assertIn(self.read(run, 'validation.json')['behavioral']['status'], ('ran', 'insufficient-coverage'))
        meta = json.loads(run.path('memory', 'v001', 'meta.json').read_text())
        self.assertEqual((meta['status'], meta['changeClass']), ('pending', 'behavioral'))
        candidate = self.read(run, 'candidates.json')['candidates'][0]
        self.assertEqual(candidate['status'], 'pending-comparison')
        self.assertEqual(memory_module.resolve(run.root)[2], str(run.path('memory', 'v000')))
        detail = learning_history.read_run(run.root.name, root=Path(self.runs.name))
        self.assertEqual(detail['memory'][1]['status'], 'pending')
        self.assertIsNone(detail['series'])

    def test_self_play_refinement_is_registered_and_a_conflicting_one_is_superseded(self):
        other = dict(REFINE, summary='Amber pebbles first.', revisedSummary=(
            'Amber pebbles first: sweep violet ferns toward the northern gate whenever two swaps look equally quiet.'))
        keep = {'kind': 'keep', 'summary': 'No change.'}
        with patch.object(learn, 'behavioral_check', side_effect=AssertionError('no comparison is needed')):
            run, _ = self.all_moves(reviewer=ScriptedReviewer(REFINE, other, keep))
        first, second = self.read(run, 'candidates.json')['candidates'][:2]
        self.assertEqual((first['status'], first['changeClass'], first['mechanics']),
                         ('registered', 'registration', 'unverified'))
        self.assertEqual(second['status'], 'superseded')
        self.assertIn('c01 already replaced the text of prepare_rocket_vs_immediate', second['reason'])
        activation = run.data['activation']
        self.assertEqual((activation['outcome'], activation['refinedStrategies'], activation['measuredImprovement']),
                         ('registered', ['prepare_rocket_vs_immediate'], None))
        entry = memory_module.load(run.root)[0].get('prepare_rocket_vs_immediate')
        self.assertEqual((entry['summary'], entry['version']), (NEW_SUMMARY, 2))
        self.assertEqual(entry['previousVersions'][-1]['summary'], _baseline_summary())
        self.assertEqual(entry['changeLog'][-1]['provenance']['origin'], 'self-play')

    def test_restated_refine_becomes_case_only_link(self):
        reworded = _baseline_summary().replace('Prefer immediate creation', 'Favour immediate creation')
        restated = dict(REFINE, revisedSummary=reworded,
                        novelty={'decision': 'new-condition', 'newClaim': ''})
        with patch.object(learn, 'behavioral_check', side_effect=AssertionError('no comparison for case-only')):
            run = learn.main(self.argv('--max-cases', '1'), models=models(ScriptedReviewer(restated)))
        candidate = self.read(run, 'candidates.json')['candidates'][0]
        self.assertEqual(candidate['novelty']['decision'], 'restatement')
        self.assertEqual((candidate['kind'], candidate['downgradedFrom']['kind']), ('link', 'refine'))
        self.assertEqual((candidate['changeClass'], candidate['status']), ('case-only', 'adopted'))
        activation = run.data['activation']
        self.assertEqual((activation['outcome'], activation['caseOnlyVersion'], activation['behavioralVersion']),
                         ('adopted', 'v001', None))
        self.assertEqual(self.read(run, 'validation.json')['behavioral']['status'], 'not-needed')
        store = StrategyStore.load(run.path('memory', 'v001', 'strategies.json'))
        central = store.get('prepare_rocket_vs_immediate')
        self.assertEqual(central['summary'], _baseline_summary())  # text unchanged, one more case ref
        self.assertEqual(len(central['caseRefs']), 3)

    def test_separate_held_out_replay(self):
        run = learn.main(self.argv('--held-out-log', str(self.log2)), models=models(ScriptedReviewer(LINK)))
        selection = self.read(run, 'selection.json')
        self.assertEqual(selection['heldOutSource'], 'separate-log')
        self.assertTrue(all(h['log'] == learn._rel(self.log2) for h in selection['heldOutStates']))
        self.assertTrue(self.read(run, 'source.json')['heldOutLog']['files'])
        train_fps = {e['boardFingerprint'] for e in selection['steps'] if e['status'] == 'training'}
        self.assertFalse(train_fps & {h['boardFingerprint'] for h in selection['heldOutStates']})
        with self.assertRaises(learn.RunError):
            learn.main(self.argv('--held-out-log', str(self.log)), models=models(ScriptedReviewer(LINK)))

    def test_follow_up_run_skips_boards_already_reviewed(self):
        first = learn.main(self.argv(), models=models(ScriptedReviewer(LINK)))
        trained = self.read(first, 'selection.json')['training']
        second = learn.main(['--game-log', str(self.log), '--fake', '--parent-memory', str(first.root),
                             '--max-cases', '2', '--held-out', '1', '--rollouts', '1', '--alternatives', '0'],
                            models=models(ScriptedReviewer(LINK)))
        selection = self.read(second, 'selection.json')
        self.assertFalse(set(trained) & set(selection['training']))
        skipped = [e['step'] for e in selection['steps'] if e['status'] == 'already-reviewed']
        self.assertEqual(sorted(skipped), sorted(trained))
        self.assertEqual(selection['priorExposure']['chain'][0]['run'], first.root.name)

    def all_moves(self, *extra, reviewer=None):
        run = learn.main(['--game-log', str(self.log), '--fake', '--all-moves', '--rollouts', '1', '--alternatives', '0',
                          *extra], models=models(reviewer or ScriptedReviewer(LINK)))
        return run, self.read(run, 'selection.json')

    def test_all_moves_reviews_every_step_including_zero_signal(self):
        with patch.object(learn, 'step_signals', return_value=[]):  # no step has a signal
            run, selection = self.all_moves()
        steps = [e['step'] for e in selection['steps']]
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual(selection['training'], steps)
        self.assertEqual(selection['exploration']['selectionCounts'],
                         {'logged': len(steps), 'selected': len(steps), 'selectedWithoutSignal': len(steps), 'skipped': {}})
        self.assertTrue(all(learn.review_path(run, step).exists() for step in steps))
        budgets = run.data['budgets']
        self.assertEqual(budgets['review']['limit'], len(steps))
        self.assertEqual(budgets['arms']['limit'], len(steps) * learn._arm_calls_per_case())
        self.assertEqual((selection['heldOut'], selection['heldOutSource']), ([], 'none'))

    def test_all_moves_explicit_budget_then_parent_reviews_the_rest(self):
        first, selection = self.all_moves('--max-review-calls', '2')
        steps = [e['step'] for e in selection['steps']]
        self.assertEqual(selection['training'], steps[:2])
        self.assertEqual(first.data['budgets']['review']['limit'], 2)
        self.assertEqual(first.data['budgets']['arms']['limit'], 2 * learn._arm_calls_per_case())
        self.assertEqual([(s['step'], s['code']) for s in selection['exploration']['skipped']],
                         [(step, 'budget') for step in steps[2:]])
        second, rest = self.all_moves('--parent-memory', str(first.root), '--held-out-log', str(self.log2))
        self.assertEqual(rest['training'], steps[2:])
        self.assertEqual(rest['exploration']['selectionCounts']['skipped'], {'reviewed-in-chain': 2})
        self.assertEqual(second.data['budgets']['review']['limit'], len(steps) - 2)
        source_boards = {e['boardFingerprint'] for e in rest['steps']}
        self.assertEqual(rest['heldOutSource'], 'separate-log')
        self.assertFalse(source_boards & {h['boardFingerprint'] for h in rest['heldOutStates']})

    def test_all_moves_respects_series_cap_and_resume_budget(self):
        per_step = learn._arm_calls_per_case()
        run = type('Stub', (), {'data': {
            'settings': {'derivedBudgets': ['review', 'arms']}, 'callCap': {'limit': 3 * (per_step + 1) + 5, 'used': 5},
            'budgets': {'review': {'limit': 20, 'used': 0}, 'arms': {'limit': 20 * per_step, 'used': 0}}}})()
        self.assertEqual(learn._all_moves_limit(run)[0], 3)
        run.data['settings']['derivedBudgets'] = ['review']  # an explicit arm budget is the tighter bound
        run.data['budgets']['arms']['limit'] = per_step
        self.assertEqual(learn._all_moves_limit(run)[0], 1)
        with self.assertRaises(SystemExit):
            learn.main(['--resume', 'x', '--all-moves'])

    def test_resume_after_failure_reuses_finished_work(self):
        broken = ScriptedReviewer(REFINE, fail_with=RuntimeError('reviewer crashed'))
        with self.assertRaises(learn.RunError):
            learn.main(self.argv(), models=models(broken))
        run_dir = next(Path(self.runs.name).iterdir())
        failed = learn.Run(run_dir)
        self.assertEqual(failed.data['status'], 'failed')
        self.assertEqual(failed.data['stages']['select']['status'], 'done')
        self.assertEqual(failed.data['stages']['review']['status'], 'failed')
        self.assertTrue(failed.data['errors'])
        used = failed.data['budgets']['review']['used']
        self.assertTrue(all(c['ok'] is False for c in failed.data['calls'] if c['pool'] == 'review'))

        reviewer = ScriptedReviewer(REFINE)
        run = learn.main(['--resume', str(run_dir), '--max-review-calls', str(used + 4)], models=models(reviewer))
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual(run.data['stages']['select']['attempts'], 1)  # not repeated
        events = [json.loads(l) for l in run.path('events.jsonl').read_text().splitlines()]
        self.assertIn('select', [e.get('stage') for e in events if e['kind'] == 'stage-skip'])
        self.assertEqual(run.data['budgets']['review']['limit'], used + 4)
        # Resuming a completed run repeats no model call.
        calls = len(run.data['calls'])
        learn.main(['--resume', str(run_dir)], models=models(ScriptedReviewer(REFINE)))
        self.assertEqual(len(learn.Run(run_dir).data['calls']), calls)

    def test_exhausted_review_budget_retains_unresolved_without_adoption(self):
        reviewer = ScriptedReviewer(REFINE)
        run = learn.main(self.argv('--max-review-calls', '0'), models=models(reviewer))
        self.assertEqual(reviewer.prompts, [])
        candidates = self.read(run, 'candidates.json')['candidates']
        self.assertTrue(candidates)
        self.assertTrue(all(c['status'] == 'unresolved' for c in candidates))
        self.assertEqual(run.data['activation']['outcome'], 'no-change')
        self.assertEqual(run.data['activeMemory'], 'v000')
        self.assertFalse(run.path('memory', 'v001').exists())

    def test_held_out_regression_blocks_activation(self):
        regression = {'status': 'ran', 'regressions': ['route confusions 0 -> 2'], 'improvements': [],
                      'fakeModel': False, 'arms': {}, 'note': 'test'}
        with legacy_gate(), patch.object(learn, 'behavioral_check', return_value=regression):
            run = learn.main(self.argv(), models=models(ScriptedReviewer(REFINE)))
        activation = run.data['activation']
        self.assertEqual(activation['outcome'], 'rejected-regression')
        # A second identical refine in the same run is a restatement -> case-only link (adopted);
        # the behavioral refine is rejected and never becomes active.
        self.assertEqual(run.data['activeMemory'], activation['caseOnlyVersion'] or 'v000')
        meta = json.loads(run.path('memory', activation['behavioralVersion'], 'meta.json').read_text())
        self.assertEqual(meta['status'], 'rejected')
        candidates = self.read(run, 'candidates.json')['candidates']
        self.assertEqual(candidates[0]['status'], 'rejected')
        for later in candidates[1:]:
            self.assertEqual((later['kind'], later['novelty']['decision']), ('link', 'restatement'))

    def test_invalid_review_output_is_unresolved(self):
        bad = ScriptedReviewer({'kind': 'refine', 'strategy': 'no_such_strategy', 'tag': 'supporting'})
        run = learn.main(self.argv(), models=models(bad))
        candidates = self.read(run, 'candidates.json')['candidates']
        self.assertTrue(all(c['status'] == 'unresolved' for c in candidates))
        self.assertEqual(run.data['activeMemory'], 'v000')


class SeriesOffline(unittest.TestCase):
    """Opt-in multi-round mode: each round plays a new seeded game with the previous active memory."""

    def setUp(self):
        decision_cache.clear()
        self.runs = TemporaryDirectory()
        patcher = patch.object(learn, 'RUNS_ROOT', Path(self.runs.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runs.cleanup)
        self.baseline = _hashes()

    def tearDown(self):
        self.assertEqual(_hashes(), self.baseline, 'shipped baseline memory must never change')

    def argv(self, *extra):
        return ['--play', '--rounds', '2', '--fake', '--seed', 'series-test', '--play-decisions', '3',
                '--max-cases', '1', '--held-out', '1', '--rollouts', '1', '--alternatives', '0', *extra]

    def test_rounds_chain_active_memory_and_record_trace(self):
        data = learn.main(self.argv(), models=models(ScriptedReviewer(LINK)))
        self.assertEqual(data['status'], 'completed')
        first, second = data['rounds']
        self.assertEqual((first['seed'], second['seed']), ('series-test-r01', 'series-test-r02'))
        self.assertEqual(first['parentMemory'], 'baseline')
        self.assertEqual(second['parentMemory'], first['run'])
        run1, run2 = learn.Run(learn._abs(first['run'])), learn.Run(learn._abs(second['run']))
        active1 = memory_module.resolve(run1.root)[0]
        self.assertEqual(run2.path('memory', 'v000', 'strategies.json').read_bytes(), active1.read_bytes())
        config = json.loads(run2.path('game', 'config.json').read_text())
        self.assertEqual(config['memory']['memory'], str(run1.root / 'memory' / run1.data['activeMemory']))
        self.assertEqual(run2.data['settings']['series'], {'id': data['seriesId'], 'round': 2})
        exposure = json.loads(run2.path('selection.json').read_text())['priorExposure']
        self.assertEqual(exposure['chain'][0]['run'], run1.root.name)
        self.assertEqual(data['callsUsed'], sum(sum(b['used'] for b in r.data['budgets'].values())
                                                for r in (run1, run2)))
        self.assertLessEqual(data['callsUsed'], data['settings']['maxSeriesCalls'])
        self.assertTrue(run1.path('memory', 'v000').exists())  # earlier versions are retained
        # The Learning History reader exposes the series trace for each round.
        detail = learning_history.read_run(run2.root.name, root=Path(self.runs.name))
        self.assertEqual(detail['series']['seriesId'], data['seriesId'])
        self.assertEqual([r['round'] for r in detail['series']['rounds']], [1, 2])
        listed = {r['runId']: r for r in learning_history.runs(root=Path(self.runs.name))}
        self.assertEqual(listed[run1.root.name]['series']['round'], 1)

    def test_resume_series_after_a_failed_round(self):
        with patch.object(learn, 'stage_select', side_effect=learn.RunError('injected failure')):
            with self.assertRaises(learn.RunError):
                learn.main(self.argv(), models=models(ScriptedReviewer(LINK)))
        path = next((Path(self.runs.name) / learn.SERIES_DIR).glob('*.json'))
        failed = json.loads(path.read_text())
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual([r['status'] for r in failed['rounds']], ['failed'])
        run1 = learn.Run(learn._abs(failed['rounds'][0]['run']))
        play_calls = run1.data['budgets']['play']['used']
        data = learn.main(['--resume-series', path.stem], models=models(ScriptedReviewer(LINK)))
        self.assertEqual(data['status'], 'completed')
        self.assertEqual(len(data['rounds']), 2)
        self.assertEqual(learn.Run(run1.root).data['budgets']['play']['used'], play_calls)  # game not replayed

    def test_series_call_cap_stops_further_rounds(self):
        data = learn.main(self.argv('--max-series-calls', '3'), models=models(ScriptedReviewer(LINK)))
        self.assertEqual(data['status'], 'stopped')
        self.assertEqual(len(data['rounds']), 1)
        self.assertIn('cap', data['stopReason'])
        self.assertLessEqual(data['callsUsed'], 3)

    def test_rounds_need_play_and_no_step_notes(self):
        with self.assertRaises(SystemExit):
            learn.main(['--game-log', 'x', '--rounds', '2'], models=models(ScriptedReviewer(LINK)))
        with self.assertRaises(SystemExit):
            learn.main(self.argv('--human-note', '1=text'), models=models(ScriptedReviewer(LINK)))


class SelectionSignals(unittest.TestCase):
    def _row(self, *, now=0, prep=0, verdict=None, tag='move'):
        plan = {'createsRocketNow': now > 0, 'immediateRocketReach': now, 'preparesRocket': prep > 0,
                'preparedRocketReach': prep, 'prepareVsImmediate': verdict}
        return {'tag': tag, 'rocketPlan': plan}

    def _evidence(self, rows, moves=10):
        best = max((r['rocketPlan']['immediateRocketReach'] for r in rows), default=0)
        return {'board': {'movesLeft': moves}, 'bestImmediateRocketReach': best, 'rows': rows}

    def _record(self, observable='', observed=0, rationale='', cited=(), rocket_after=False):
        return {'expectation': {'observable': observable}, 'observedResult': {'goalsClearedDelta': observed},
                'rationale': rationale, 'strategiesCited': list(cited), 'before': {'specials': [[None]]},
                'after': {'specials': [['rocket-h' if rocket_after else None]]}}

    def test_stated_expectation_mismatch(self):
        row = self._row()
        kinds = learn.step_signals(self._record('3 obstacle layers clear', observed=1), self._evidence([row]),
                                   row, None)
        self.assertEqual(kinds[0]['kind'], 'expectation-mismatch')
        self.assertEqual(kinds[0]['evidence']['stated'], 3)

    def test_prepared_rocket_that_did_not_materialise(self):
        row = self._row(prep=4, verdict='preparation-dominates')
        signals = learn.step_signals(self._record(observed=1), self._evidence([row]), row, 0)
        self.assertIn('expectation-mismatch', [s['kind'] for s in signals])

    def test_route_confusion_prepare_when_immediate_matches(self):
        immediate, prepare = self._row(now=4), self._row(prep=3, verdict='immediate-matches-or-beats')
        signals = learn.step_signals(self._record(observed=1), self._evidence([immediate, prepare]), prepare, 4)
        self.assertIn('rocket-route-confusion', [s['kind'] for s in signals])

    def test_text_claims_future_rocket_for_immediate_one(self):
        row = self._row(now=2)
        signals = learn.step_signals(self._record(rationale='Set up a rocket for next turn.', observed=1),
                                     self._evidence([row]), row, None)
        self.assertTrue(any('future' in s['detail'] for s in signals))

    def test_consistent_step_has_no_signal(self):
        row = self._row(now=3)
        record = self._record('a 4-line rocket clears 2 vases', observed=2, rocket_after=True)
        self.assertEqual(learn.step_signals(record, self._evidence([row]), row, None), [])

    def test_created_rocket_missing_afterwards(self):
        row = self._row(now=3)
        signals = learn.step_signals(self._record(observed=2), self._evidence([row]), row, None)
        self.assertEqual([s['kind'] for s in signals], ['expectation-mismatch'])


class MemorySelection(unittest.TestCase):
    def test_baseline_default_and_learned_directory(self):
        strategies, cases, label = memory_module.resolve(None)
        self.assertEqual(label, memory_module.BASELINE)
        self.assertEqual(Path(strategies), BASELINE_FILES[0])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = json.loads(BASELINE_FILES[0].read_text())
            data['strategies'][0]['summary'] = 'LEARNED-SUMMARY-MARKER ' + data['strategies'][0]['summary']
            (root / 'strategies.json').write_text(json.dumps(data))
            (root / 'cases.json').write_bytes(BASELINE_FILES[1].read_bytes())
            env = learn.Match3('royal-kingdom-48')
            env.reset('memory-select-001')
            learned = policy.build_prompt(env, memory=root)
            base = policy.build_prompt(env)
            self.assertNotEqual(learned['strategyStore'].fingerprint(), base['strategyStore'].fingerprint())
            if any(s['id'] == data['strategies'][0]['id'] for s in learned['strategies']):
                self.assertIn('LEARNED-SUMMARY-MARKER', learned['prompt'])
            (root / 'run.json').write_text(json.dumps({'activeMemory': None}))
            with self.assertRaises(ValueError):
                memory_module.resolve(root)

    def test_incomplete_log_is_refused(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / 'config.json').write_text(json.dumps({'policyId': 'llm-strategy-v2.1'}))
            with self.assertRaises(learn.RunError):
                learn.check_log(directory)


class BudgetedModelBounds(unittest.TestCase):
    def test_budget_is_enforced_and_calls_recorded(self):
        with TemporaryDirectory() as directory:
            settings = {'budgets': {'review': 1}}
            run = learn.Run.create(Path(directory) / '20261211T000000000000Z', settings)
            inner = ScriptedReviewer(REFINE)
            model = learn.BudgetedModel(inner, run, 'review', 'opus-review')
            model.decide('{"REVIEW": {}}')
            with self.assertRaises(ModelError):
                model.decide('{"REVIEW": {}}')
            self.assertEqual(len(inner.prompts), 1)  # the over-budget call never reached the model
            self.assertEqual(run.data['budgets']['review']['used'], 1)
            self.assertEqual([c['ok'] for c in run.data['calls']], [True])


if __name__ == '__main__':
    unittest.main()
