"""Offline unit tests for V2 learning exploration helpers (scripts/llm_v2_explore.py).

No model is called. Covers decision typing, seeded training/held-out selection,
provenance exposure, novelty/duplicate decisions and paired outcome summaries.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3.helpers import Match3Features
from agents.match3.llm_v2.detectors import DETECTORS
from agents.match3.llm_v2.strategies import StrategyStore
import llm_v2_explore as explore

# The strategy text before and after the adopted round-2 refine in
# output/llm-v2-learning/20261211T145616148579Z-opus-round-2 (a retelling of
# what considerFinishNow already computes).
V3_SUMMARY = ("When a rocket can be set up for next turn OR created immediately, compare distinct-target reach, time "
              "to payoff, repositionability, any combination needed and the best immediate alternative. Prefer "
              "immediate creation when its reach matches or beats the preparation; prepare only when prepared reach "
              "clearly dominates and enough moves remain. Note: a created rocket scores only its forming match now; "
              "its reach needs a later firing move. Compare creation plus a later fire against activating an existing "
              "special or finishing obstacles this turn.")
V4_SUMMARY = ("When a rocket can be set up for next turn or created now, compare distinct-target reach, time to payoff, "
              "repositionability and any combination needed. Prefer immediate creation over preparation when its "
              "reach matches or beats it. But creation scores only its forming match; its reach needs a later firing "
              "move. Before creating, compare (forming match + reach) over the moves to fire it against the best "
              "finish available now. If a finish clears about half the rocket's reach or more this turn, finish first "
              "unless the rocket's targets are otherwise unreachable.")


def _store(summary=V3_SUMMARY):
    data = json.loads((ROOT / 'backend/agents/match3/llm_v2/strategies.json').read_text())
    data['strategies'][0]['summary'] = summary
    return StrategyStore(data['strategies'])


def _row(*, tag='move', now=0, prep=0, finishes=0, contacts=0, review_finish=False, activate=False):
    plan = {'createsRocketNow': now > 0, 'immediateRocketReach': now, 'preparesRocket': prep > 0,
            'preparedRocketReach': prep, 'prepareVsImmediate': None}
    if review_finish:
        plan['finishNowComparison'] = {'reviewFinishNow': True}
    action = {'type': 'activate', 'at': [0, 0]} if activate else {'type': 'swap', 'from': [0, 0], 'to': [0, 1]}
    return {'tag': tag, 'action': action, 'rocketPlan': plan,
            'detectors': {'immediate_effect': {'signals': {'obstacleFinishes': finishes,
                                                            'obstacleContacts': contacts}}}}


def _evidence(rows, moves=10):
    best = max((r['rocketPlan']['immediateRocketReach'] for r in rows), default=0)
    return {'board': {'movesLeft': moves}, 'bestImmediateRocketReach': best, 'rows': rows,
            'candidateOrder': list(range(len(rows)))}


def _entry(step, kind, score=0.0, info=0.0, board=None, human=False):
    signals = [{'kind': 'human-disagreement', 'severity': 3}] if human else (
        [{'kind': 'expectation-mismatch', 'severity': score}] if score else [])
    return {'step': step, 'decisionType': kind, 'score': score + (3 if human else 0), 'informativeness': info,
            'signals': signals, 'boardFingerprint': board or f'b{step}'}


class DecisionTypes(unittest.TestCase):
    def test_types_follow_the_choice(self):
        combo = _row(tag='combine')
        self.assertEqual(explore.decision_profile(_evidence([combo, _row()]), combo)['decisionType'], 'combo')
        rocket = _row(tag='create-rocket', now=4, finishes=0, review_finish=True)
        finish = _row(tag='finish', finishes=3, contacts=3)
        profile = explore.decision_profile(_evidence([rocket, finish]), rocket)
        self.assertEqual(profile['decisionType'], 'finish-vs-rocket')
        self.assertIn('finish-gap', profile['decisionFeatures'])
        self.assertGreater(profile['informativeness'], 0)
        prep = _row(tag='prepare-rocket', prep=5)
        now = _row(tag='create-rocket', now=4)
        self.assertEqual(explore.decision_profile(_evidence([now, prep]), prep)['decisionType'], 'rocket-route')
        self.assertEqual(explore.decision_profile(_evidence([now, prep], moves=2), prep)['decisionType'],
                         'endgame-risk')
        self.assertEqual(explore.decision_profile(_evidence([_row(activate=True), _row()]), _row())['decisionType'],
                         'activate-special')
        dull = _row()
        profile = explore.decision_profile(_evidence([dull, _row()]), dull)
        self.assertEqual((profile['decisionType'], profile['informativeness']), ('low-signal', 0))

    def test_legacy_entries_are_typed_from_route_and_signals(self):
        self.assertEqual(explore.legacy_type({'route': 'immediate', 'signals': []}), 'rocket-route')
        self.assertEqual(explore.legacy_type({'route': 'other', 'signals': [{'kind': 'rocket-route-confusion'}]}),
                         'rocket-route')
        self.assertEqual(explore.legacy_type({'route': 'other', 'signals': []}), explore.LEGACY_TYPE)


class SeededSelection(unittest.TestCase):
    def rows(self):
        return [_entry(0, 'rocket-route', score=3), _entry(1, 'rocket-route', score=2.5),
                _entry(2, 'finish', score=1), _entry(3, 'low-signal', info=1.5), _entry(4, 'low-signal'),
                _entry(5, 'setup', score=0.5), _entry(6, 'rocket-route', score=2, human=True),
                _entry(7, 'finish', score=1), _entry(8, 'setup', score=1), _entry(9, 'combo', score=1)]

    def choose(self, seed='s1', exposure=None, reviewed=(), max_cases=4):
        rows = self.rows()
        picked, record = explore.choose_training(rows, max_cases=max_cases, explore_fraction=0.5, seed=seed,
                                                 exposure=exposure or {}, reviewed_boards=reviewed)
        return rows, picked, record

    def test_human_first_then_exploit_then_explore_least_exposed(self):
        _, picked, record = self.choose(exposure={'rocket-route': 4})
        self.assertEqual(picked[0]['step'], 6)
        self.assertEqual(picked[0]['selectionMode'], 'human')
        modes = [p['selectionMode'] for p in picked]
        self.assertEqual(modes.count('explore'), 2)
        self.assertEqual(modes.count('exploit'), 1)
        exploit = next(p for p in picked if p['selectionMode'] == 'exploit')
        self.assertNotEqual(exploit['decisionType'], 'rocket-route')  # discounted by prior exposure
        explored = {p['decisionType'] for p in picked if p['selectionMode'] == 'explore'}
        self.assertNotIn('rocket-route', explored)
        self.assertEqual(len({p['decisionType'] for p in picked}), 4)  # materially different decisions
        self.assertEqual(record['explorePicks'], 2)
        self.assertTrue(all(p['reason'] for p in picked))

    def test_selection_is_reproducible_for_a_seed(self):
        steps = lambda seed: [p['step'] for p in self.choose(seed=seed)[1]]  # noqa: E731
        self.assertEqual(steps('alpha'), steps('alpha'))
        variants = {tuple(steps(f'seed-{i}')) for i in range(12)}
        self.assertGreater(len(variants), 1)

    def test_informative_low_signal_steps_qualify_but_flat_ones_do_not(self):
        rows = [_entry(0, 'low-signal', info=2), _entry(1, 'low-signal'), _entry(2, 'rocket-route', score=2)]
        picked, _ = explore.choose_training(rows, max_cases=3, explore_fraction=1.0, seed='x',
                                            exposure={'rocket-route': 9})
        self.assertIn(0, [p['step'] for p in picked])
        self.assertNotIn(1, [p['step'] for p in picked])

    def test_boards_reviewed_earlier_are_skipped(self):
        rows, picked, _ = self.choose(reviewed={'b6', 'b0'})
        self.assertNotIn(6, [p['step'] for p in picked])
        self.assertEqual(next(r for r in rows if r['step'] == 0)['status'], 'already-reviewed')

    def test_held_out_matches_types_and_is_distinct(self):
        rows, picked, _ = self.choose()
        train_steps = [p['step'] for p in picked]
        held = explore.choose_held_out(rows, quota=4, focus_types=[p['decisionType'] for p in picked], seed='s',
                                       training_steps=train_steps)
        self.assertTrue(held)
        for entry in held:
            self.assertNotIn(entry['step'], train_steps)
            self.assertIn(entry['decisionType'], {p['decisionType'] for p in picked})
            self.assertEqual(entry['focusType'], entry['decisionType'])
        coverage = explore.coverage(picked, held, 2)
        self.assertEqual(set(coverage), {p['decisionType'] for p in picked})
        for kind, item in coverage.items():
            self.assertEqual(item['sufficient'], item['heldOut'] >= 2, kind)

    def test_held_out_never_fills_with_unrelated_states(self):
        rows = [_entry(0, 'combo', score=2), _entry(5, 'finish'), _entry(9, 'setup')]
        rows[0]['status'] = 'training'
        held = explore.choose_held_out(rows, quota=3, focus_types=['combo'], seed='s', training_steps=[0])
        self.assertEqual(held, [])
        self.assertFalse(explore.coverage([rows[0]], held, 1)['combo']['sufficient'])


class ProvenanceExposure(unittest.TestCase):
    def test_walks_the_parent_chain_and_stops_on_cycles(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def make(name, parent, steps):
                run = root / name
                (run / 'memory' / 'v001').mkdir(parents=True)
                (run / 'run.json').write_text(json.dumps({'settings': {'parentMemory': parent},
                                                          'activeMemory': 'v001',
                                                          'activation': {'outcome': 'adopted'}}))
                (run / 'selection.json').write_text(json.dumps({'steps': steps}))
                (run / 'candidates.json').write_text(json.dumps({'candidates': [
                    {'id': 'c01', 'kind': 'refine', 'strategy': 'prepare_rocket_vs_immediate',
                     'status': 'pending-comparison', 'revisedSummary': 'x'},
                    {'id': 'c02', 'kind': 'propose-detector', 'detector': 'lane_gap', 'summary': 'lanes',
                     'status': 'retained-for-review'}]}))
            make('a', 'baseline', [{'step': 1, 'status': 'training', 'route': 'immediate', 'signals': [],
                                    'boardFingerprint': 'fa'}])
            make('b', 'a/memory/v001', [{'step': 2, 'status': 'training', 'decisionType': 'finish',
                                         'boardFingerprint': 'fb'},
                                        {'step': 3, 'status': 'held-out', 'decisionType': 'finish',
                                         'boardFingerprint': 'fc'}])
            exposure = explore.prior_exposure('b', root=root)
            self.assertEqual([c['run'] for c in exposure['chain']], ['b', 'a'])
            self.assertEqual(exposure['decisionTypes'], {'finish': 1, 'rocket-route': 1})
            self.assertEqual(exposure['reviewedBoards'], ['fa', 'fb'])
            self.assertEqual(exposure['strategiesTargeted'], {'prepare_rocket_vs_immediate': 2})
            self.assertEqual(len(exposure['pendingChanges']), 2)
            self.assertEqual({p['name'] for p in exposure['toolProposals']}, {'lane_gap'})
            run_a = json.loads((root / 'a' / 'run.json').read_text())
            run_a['settings']['parentMemory'] = 'b'  # a cycle must terminate
            (root / 'a' / 'run.json').write_text(json.dumps(run_a))
            self.assertEqual(explore.prior_exposure('b', root=root)['depth'], 2)
            self.assertEqual(explore.prior_exposure('baseline', root=root)['chain'], [])

    def test_long_chains_are_walked_to_the_baseline(self):
        with TemporaryDirectory() as directory:
            root, parent = Path(directory), 'baseline'
            for number in range(14):
                run = root / f'r{number:02d}'
                (run / 'memory' / 'v001').mkdir(parents=True)
                (run / 'run.json').write_text(json.dumps({'settings': {'parentMemory': parent}, 'activeMemory': 'v001'}))
                (run / 'selection.json').write_text(json.dumps({'steps': [
                    {'step': 1, 'status': 'training', 'decisionType': 'finish', 'boardFingerprint': f'b{number:02d}'}]}))
                parent = run.name
            exposure = explore.prior_exposure(parent, root=root)
            self.assertEqual((exposure['depth'], exposure['truncated']), (14, False))
            self.assertIn('b00', exposure['reviewedBoards'])  # the oldest board is not offered for training again
            self.assertFalse(explore.prior_exposure(parent, root=root, max_depth=14)['truncated'])
            limited = explore.prior_exposure(parent, root=root, max_depth=12)
            self.assertEqual((limited['depth'], limited['truncated']), (12, True))


class Novelty(unittest.TestCase):
    def setUp(self):
        self.catalog = explore.tool_catalog()

    def test_catalog_describes_every_active_detector(self):
        names = {t['name'] for t in self.catalog['tools']}
        for detector in DETECTORS:
            self.assertIn(f'detector:{detector.id}', names)
        self.assertTrue(all(t['provides'] for t in self.catalog['tools']))

    def test_round_two_retelling_is_a_restatement(self):
        proposal = {'kind': 'refine', 'strategy': 'prepare_rocket_vs_immediate', 'tag': 'supporting',
                    'revisedSummary': V4_SUMMARY,
                    'novelty': {'decision': 'new-condition', 'closestExisting': 'prepare_rocket_vs_immediate',
                                'newClaim': "If a finish clears about half the rocket's reach or more this turn, "
                                            "finish first."}}
        result = explore.assess_novelty(proposal, _store(), self.catalog)
        self.assertEqual(result['decision'], 'restatement')
        tool_check = next(c for c in result['checks'] if c['check'] == 'claim-in-tools')
        self.assertTrue(tool_check['duplicate'])
        self.assertIn('finishNowComparison', tool_check['closest'])

    def test_reworded_summary_is_caught_without_a_reviewer_decision(self):
        reworded = V3_SUMMARY.replace('Prefer immediate creation', 'Favour immediate creation')
        result = explore.assess_novelty({'kind': 'refine', 'strategy': 'prepare_rocket_vs_immediate',
                                         'tag': 'supporting', 'revisedSummary': reworded}, _store(), self.catalog)
        self.assertEqual(result['decision'], 'restatement')
        self.assertEqual(result['source'], 'deterministic-only')

    def test_reviewer_restatement_and_case_only_are_honoured(self):
        base = {'kind': 'refine', 'strategy': 'prepare_rocket_vs_immediate', 'tag': 'supporting',
                'revisedSummary': 'Something rather different about lantern columns and stone chains entirely.'}
        for stated, expected in (('restatement', 'restatement'), ('case-only', 'case-only'),
                                 ('no-change', 'no-change'), ('new-condition', 'new-condition')):
            result = explore.assess_novelty(dict(base, novelty={'decision': stated}), _store(), self.catalog)
            self.assertEqual(result['decision'], expected, stated)

    def test_genuinely_new_strategy_is_allowed(self):
        proposal = {'kind': 'propose-strategy', 'strategy': 'endgame_finish_priority',
                    'summary': 'With three or fewer moves left, take the move that finishes the most goal obstacles '
                               'instead of any setup whose payoff needs a later move.',
                    'novelty': {'decision': 'new-strategy',
                                'newClaim': 'With three or fewer moves left, setups whose payoff needs a later move '
                                            'lose to the largest finish.'}}
        result = explore.assess_novelty(proposal, _store(), self.catalog)
        self.assertEqual(result['decision'], 'new-strategy')
        same_run = explore.assess_novelty(proposal, _store(), self.catalog,
                                          earlier=[('c01 (this run)', proposal['summary'])])
        self.assertEqual(same_run['decision'], 'restatement')

    def test_duplicate_tool_proposals(self):
        existing = explore.assess_novelty({'kind': 'propose-detector', 'name': 'preparation',
                                           'summary': 'Find next-turn rocket setups.'}, _store(), self.catalog)
        self.assertEqual(existing['decision'], 'duplicate-tool')
        pending = explore.assess_novelty({'kind': 'propose-detector', 'name': 'lane_gap_two',
                                          'summary': 'Detect blocked lane rockets.'}, _store(), self.catalog,
                                         pending_tools=[{'name': 'lane_gap', 'summary': 'Detect blocked lane rockets'}])
        self.assertEqual(pending['decision'], 'duplicate-tool')
        new = explore.assess_novelty({'kind': 'propose-detector', 'name': 'curtain_reveal_value',
                                      'summary': 'Estimate which hidden curtain cells a swap uncovers.'},
                                     _store(), self.catalog)
        self.assertEqual(new['decision'], 'new-tool')

    def test_change_class(self):
        self.assertEqual(explore.change_class([{'oldVersion': 1, 'changedFields': []}]), 'case-only')
        self.assertEqual(explore.change_class([{'oldVersion': 1, 'changedFields': ['summary']}]), 'behavioral')
        self.assertEqual(explore.change_class([{'oldVersion': None, 'changedFields': []}]), 'behavioral')


class PairedOutcomes(unittest.TestCase):
    def test_same_action_pairs_to_zero_and_samples_are_common(self):
        env = Match3('royal-kingdom-48')
        env.reset('paired-001')
        legal = Match3Features(env).legal_actions()
        same = explore.paired_outcomes(env, legal[0], legal[0], 3)
        self.assertEqual(same['pairedDeltas'], [0, 0, 0])
        other = explore.paired_outcomes(env, legal[0], legal[1], 3)
        again = explore.paired_outcomes(env, legal[0], legal[1], 3)
        self.assertEqual(other, again)  # deterministic common refill samples
        self.assertEqual(other['pairedDeltas'], [c - p for p, c in zip(other['parent'], other['candidate'])])

    def test_summary_verdicts(self):
        def state(delta, changed=True):
            return {'ok': True, 'changed': changed, 'paired': {'meanPairedDelta': delta}}
        self.assertEqual(explore.summarize_paired([state(2), state(1)], fake=False, min_effect=0.5)['verdict'],
                         'improved')
        self.assertEqual(explore.summarize_paired([state(-2), state(-1)], fake=False, min_effect=0.5)['verdict'],
                         'regressed')
        self.assertEqual(explore.summarize_paired([state(0, False)], fake=False, min_effect=0.5)['verdict'],
                         'inconclusive')
        self.assertEqual(explore.summarize_paired([state(2), state(-2)], fake=False, min_effect=0.5)['verdict'],
                         'inconclusive')
        self.assertEqual(explore.summarize_paired([state(3)], fake=True, min_effect=0.5)['verdict'], 'inconclusive')


if __name__ == '__main__':
    unittest.main()
