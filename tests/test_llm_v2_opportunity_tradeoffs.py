"""Human opportunity trade-offs survive training and reach the Player (policy v2.21).

A human who prefers a disco, a rocket or a combo over a larger certain credit states a
trade-off: the opportunity, the actual competing gain and their judgement. Training
used to dilute it into a safe-credit boundary that the human's own case crosses, and a
refine replaced the rule's prerequisites with the latest case's. Covered here: the
stored ``tradeoffs`` field (kept through refines, newest shown, hidden from blind
decisions), the generator and review parts, prerequisite intersection on refine, the
Player prompt and the reviewed memory repair. Offline: no model call, no game rule.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from agents.match3.llm_v2 import policy, prerequisites, tools
from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_v2.cases import CaseStore
from agents.match3.llm_v2.strategies import (MAX_TRADEOFFS, SHOWN_TRADEOFFS, StrategyStore, clean_tradeoff,
                                             tradeoff_text)
import llm_v2_paired as paired
import llm_v2_repair_memory as repair
import llm_v2_strategy_generator as generator
import llm_v2_training as training
from test_llm_v2_verifiers import VISIBLE, board

SPEC = ROOT / 'scripts' / 'llm_v2_repairs' / '20261221-opportunity-tradeoffs.json'
TRADEOFF = {'opportunity': 'A disco ball with no ready combo partner', 'competing': 'At least 7 chalice plus a '
            'cascade propeller', 'judgement': 'Disco potential is much higher.', 'override': 'A move that finishes a goal.'}
RULE = {'trigger': 'a match creates a disco ball', 'preference': 'create the ball',
        'alternative': 'larger certain credit', 'benefit': 'a wide clear later', 'boundary': 'few moves remain'}
GENERATED = {'name': 'Disco over credit', **RULE, 'observedFacts': ['creates color (ACTIONS)'],
             'hypothesis': 'The player values the disco over certain credit.', 'otherExplanations': [],
             'missingMeasurement': None, 'tradeoff': TRADEOFF,
             'prerequisites': [{'fact': 'colorBallCreatingActions', 'min': 1}, {'fact': 'movesLeft', 'min': 2}]}
HUMAN_CASE = {'provenance': {'source': 'human-episode', 'actor': 'human', 'episode': 'b' * 32, 'step': 8,
                             'level': 'chalice-terrace'}, 'state': {'summary': 's'},
              'action': {'type': 'swap', 'from': [2, 3], 'to': [2, 4]},
              'rationale': {'original': 'Disco potential is much higher.', 'originalAuthor': 'human'}}
AGENT_CASE = {**HUMAN_CASE, 'provenance': {'source': 'self-play-log', 'actor': 'agent', 'step': 8},
              'rationale': {'original': 'x'}}


def entry(identity='disco_first', **fields):
    return {'id': identity, 'version': 1, 'name': identity, 'summary': 'Make the disco.', 'applicability': {},
            'expectedBenefit': 'test', 'caseRefs': [],
            'changeLog': [{'version': 1, 'date': '2026-12-21', 'rationale': 'test'}], **fields}


def stored(case_id, **fields):
    return {**TRADEOFF, **fields, 'caseId': case_id}


def review(kind='propose-strategy', strategy='disco_first', **proposal):
    return {'verdict': 'recorded-better', 'applicability': 'Disco boards.', 'decisionImpact': 'Make the disco.',
            'exceptions': [], 'strategyGenerator': GENERATED,
            'proposal': {'kind': kind, 'strategy': strategy, 'tag': 'supporting', 'summary': 'Disco first.',
                         **proposal}}


class StoredTradeoffs(unittest.TestCase):
    def test_a_tradeoff_needs_its_three_parts_and_a_case_when_stored(self):
        self.assertEqual(clean_tradeoff(TRADEOFF), TRADEOFF)
        self.assertIsNone(clean_tradeoff({**TRADEOFF, 'judgement': ' '}))
        self.assertNotIn('caseId', clean_tradeoff(stored('c1')), 'a reply never sets the case id itself')
        self.assertIsNone(clean_tradeoff(TRADEOFF, stored=True))
        self.assertEqual(clean_tradeoff(stored('c1'), stored=True)['caseId'], 'c1')
        text = tradeoff_text(TRADEOFF)
        self.assertTrue(text.startswith(f'{TRADEOFF["opportunity"]} over {TRADEOFF["competing"]}: '))
        self.assertIn(f'Would switch: {TRADEOFF["override"]}', text)
        with self.assertRaises(ValueError):
            StrategyStore([entry(tradeoffs=[TRADEOFF])])

    def test_tradeoffs_survive_a_new_summary_are_deduplicated_and_capped(self):
        store = StrategyStore([entry(rule=RULE)])
        store.revise('disco_first', rationale='r', date='2026-12-21', add_tradeoffs=[stored('c1')])
        revised = store.revise('disco_first', rationale='r', date='2026-12-21', summary='Narrower text.',
                               add_tradeoffs=[stored('c1', judgement='Only one unit.')])
        self.assertNotIn('rule', revised, 'new text drops the old rule')
        self.assertEqual([(t['caseId'], t['judgement']) for t in revised['tradeoffs']],
                         [('c1', TRADEOFF['judgement'])], 'evidence is kept, never overwritten by a later reading')
        for number in range(2, MAX_TRADEOFFS + 3):
            store.revise('disco_first', rationale='r', date='2026-12-21', add_tradeoffs=[stored(f'c{number}')])
        current = store.get('disco_first')
        self.assertEqual(len(current['tradeoffs']), MAX_TRADEOFFS)
        self.assertEqual(current['tradeoffs'][-1]['caseId'], f'c{MAX_TRADEOFFS + 2}')
        self.assertEqual(store.version('disco_first', 2)['tradeoffs'][0]['caseId'], 'c1', 'history keeps it')
        with self.assertRaises(ValueError):
            store.revise('disco_first', rationale='r', date='2026-12-21', add_tradeoffs=[TRADEOFF])

    def test_prompt_shows_the_newest_tradeoffs_first(self):
        trades = [stored(f'c{i}', judgement=f'Judgement {i}.') for i in range(1, 4)]
        summary = StrategyStore([entry(tradeoffs=trades)]).compact_summaries()[0]
        self.assertEqual(len(summary['humanTradeoffs']), SHOWN_TRADEOFFS)
        self.assertIn('Judgement 3.', summary['humanTradeoffs'][0])
        self.assertNotIn('c3', json.dumps(summary['humanTradeoffs']), 'no case id in the prompt line')

    def test_a_blind_decision_never_sees_the_tradeoff_of_its_own_case(self):
        parameters = policy.load_parameters()
        evidence = {**tools.collect(board(VISIBLE), parameters), 'tieBreakSeed': 'board-0'}
        store = StrategyStore([entry(tradeoffs=[stored('own-case', judgement='Own words.'),
                                                stored('other-case', judgement='Other words.')])])
        shown, _ = policy.strategy_context(evidence, store, CaseStore([]), parameters, exclude_ids=['own-case'])
        lines = json.dumps(next(s for s in shown if s['id'] == 'disco_first')['humanTradeoffs'])
        self.assertIn('Other words.', lines)
        self.assertNotIn('Own words.', lines)
        self.assertEqual(len(store.get('disco_first')['tradeoffs']), 2, 'the store itself is unchanged')


class TrainingKeepsTheTradeoff(unittest.TestCase):
    def test_generator_asks_for_it_and_parsing_is_idempotent(self):
        for phrase in ('"tradeoff"', 'actual rejected action and its measured gain',
                       'never add a boundary their own case crosses', 'prerequisites are only those every trigger needs'):
            self.assertIn(phrase, generator.GENERATOR_TASK)
        parsed = generator.parse(GENERATED)
        self.assertEqual(parsed['tradeoff'], TRADEOFF)
        self.assertEqual(generator.parse(parsed), parsed)
        self.assertNotIn('tradeoff', generator.parse({**GENERATED, 'tradeoff': {'opportunity': 'x'}}))
        link = generator.apply_to_proposal({'kind': 'link', 'strategy': 's'}, parsed)
        self.assertEqual(link['tradeoff'], TRADEOFF, 'evidence travels with any edit kind')
        self.assertNotIn('rule', link)
        broken = generator.parse({**GENERATED, 'boundary': ''})
        self.assertIn('problem', broken)
        self.assertEqual(generator.apply_to_proposal({'kind': 'link'}, broken)['tradeoff'], TRADEOFF)

    def test_only_a_human_case_stores_its_tradeoff(self):
        final = training._validate_review(json.loads(json.dumps(review())), [])
        self.assertEqual(final['proposal']['tradeoff'], TRADEOFF)
        derived = {'applicability': {'goalTypes': [], 'signals': []}}
        for case, expected in ((HUMAN_CASE, 1), (AGENT_CASE, 0)):
            store, cases = StrategyStore([]), CaseStore([])
            result = training.stage_edit('propose-strategy', case, final, derived, cases, store,
                                         strategy='disco_first', tag='supporting')
            saved = store.get('disco_first')
            self.assertEqual(len(saved.get('tradeoffs', [])), expected)
            if expected:
                self.assertEqual(saved['tradeoffs'][0]['caseId'], result['caseId'])
                self.assertEqual(saved['tradeoffs'][0]['provenance']['episode'], 'b' * 32)

    def test_link_adds_it_and_refine_keeps_only_shared_prerequisites(self):
        earlier = [{'fact': 'specials', 'min': 1}, {'fact': 'colorBallCreatingActions', 'min': 1}]
        derived = {'applicability': {'goalTypes': [], 'signals': []}}
        store, cases = StrategyStore([entry(rule=RULE, prerequisites=earlier)]), CaseStore([])
        final = training._validate_review(json.loads(json.dumps(review('link'))), ['disco_first'])
        training.stage_edit('link', HUMAN_CASE, final, derived, cases, store, strategy='disco_first',
                            tag='supporting')
        self.assertEqual(len(store.get('disco_first')['tradeoffs']), 1)
        other = {**HUMAN_CASE, 'provenance': {**HUMAN_CASE['provenance'], 'step': 22}}
        final = training._validate_review(json.loads(json.dumps(review('refine', revisedSummary='Disco first.'))),
                                          ['disco_first'])
        training.stage_edit('refine', other, final, derived, cases, store, strategy='disco_first', tag='supporting')
        saved = store.get('disco_first')
        self.assertEqual(saved['prerequisites'], [{'fact': 'colorBallCreatingActions', 'min': 1}],
                         'a refine widens the trigger: the new case does not need a special on the board')
        self.assertEqual(len(saved['tradeoffs']), 2, 'the earlier trade-off survives the new summary')

    def test_refined_prerequisites_are_the_intersection(self):
        bound = {'fact': 'movesLeft', 'min': 3}
        self.assertEqual(prerequisites.refined(entry(prerequisites=[bound]), [{'fact': 'movesLeft', 'min': 2}]),
                         [{'fact': 'movesLeft', 'min': 2}], 'the looser bound of one fact')
        self.assertEqual(prerequisites.refined(entry('combine_two_specials'),
                                               [{'fact': 'bombs', 'min': 1}, {'fact': 'propellers', 'min': 1},
                                                {'fact': 'adjacentSpecialPairs', 'min': 1}]), [],
                         'one bomb+propeller case never narrows the legacy "any special" gate')
        self.assertEqual(prerequisites.refined(entry('no_legacy_entry'), [bound]), [])
        self.assertIsNone(prerequisites.refined(entry(prerequisites=[bound]), None))


class PlayerPrompt(unittest.TestCase):
    def test_opportunities_are_weighed_and_a_weaker_choice_needs_a_named_reason(self):
        compare = prompt_module.COMPARE_TASK
        self.assertIn('Smaller certain credit beats an opportunity (special, disco, combo, blocker removed) only for '
                      'a named stronger move or urgency', compare)
        for task, limit in ((prompt_module.TASK, 4200), (paired.NEUTRAL_TASK, 4400)):
            self.assertIn(compare, task)
            self.assertLess(len(task), limit)
        legend = prompt_module.STRATEGY_CHECKS
        for phrase in ('`humanTradeoffs`', 'never as smaller', 'A check does not choose',
                       'name in the rationale the stronger move or urgency'):
            self.assertIn(phrase, legend)
        self.assertEqual(policy.POLICY_ID, 'llm-strategy-v2.21')


class MemoryRepair(unittest.TestCase):
    def store(self):
        case = {**HUMAN_CASE, 'id': 'human-case', 'label': 'hypothesis'}
        strategy = entry(rule=RULE, prerequisites=[{'fact': 'specials', 'min': 1}],
                         sequence={'opportunity': 'a disco', 'payoff': 'a wide clear'},
                         caseRefs=[{'id': 'human-case', 'tag': 'supporting'}])
        return StrategyStore([strategy]), CaseStore([case])

    def spec(self, **edit):
        return {'name': 'test-repair', 'edits': [{'strategy': 'disco_first', 'expectVersion': 1,
                                                  'rationale': 'repair', **edit}]}

    def test_repair_keeps_history_and_unchanged_parts_and_records_the_tradeoff(self):
        store, cases = self.store()
        trade = {k: TRADEOFF[k] for k in ('opportunity', 'competing', 'judgement')}
        diff = repair.apply(self.spec(summary='Make the disco over larger credit.',
                                      prerequisites=[{'fact': 'colorBallCreatingActions', 'min': 1}],
                                      tradeoffs=[{**trade, 'caseId': 'human-case'}]), store, cases, date='2026-12-21')
        saved = store.get('disco_first')
        self.assertEqual((saved['version'], saved['rule']), (2, RULE), 'a new summary keeps the reviewed rule')
        self.assertEqual(saved['sequence'], {'opportunity': 'a disco', 'payoff': 'a wide clear'})
        self.assertEqual(saved['tradeoffs'][0]['provenance']['episode'], 'b' * 32)
        self.assertEqual(saved['changeLog'][-1]['provenance']['via'], 'memory-repair')
        self.assertEqual(store.version('disco_first', 1)['summary'], 'Make the disco.')
        self.assertEqual(diff[0]['changedFields'], ['prerequisites', 'summary', 'tradeoffs'])

    def test_repair_refuses_a_stale_or_unsupported_edit(self):
        trade = {k: TRADEOFF[k] for k in ('opportunity', 'competing', 'judgement')}
        for edit in ({'expectVersion': 2}, {'summary': 'x' * 601}, {'rule': {**RULE, 'trigger': 'x' * 241}},
                     {'prerequisites': [{'fact': 'unmeasuredFact', 'min': 1}]},
                     {'tradeoffs': [{**trade, 'caseId': 'missing-case'}]}, {'unknownField': 1}):
            store, cases = self.store()
            with self.assertRaises(ValueError, msg=edit):
                repair.apply(self.spec(**edit), store, cases, date='2026-12-21')

    def test_reviewed_spec_repairs_the_latest_chalice_memory(self):
        spec = json.loads(SPEC.read_text(encoding='utf8'))
        parent = ROOT / spec['parent']
        if not (parent / 'strategies.json').is_file():
            self.skipTest('the learning output this spec repairs is not present')
        with TemporaryDirectory() as directory:
            root = repair.derive(SPEC, out=Path(directory) / 'run')
            repaired = StrategyStore.load(root / 'memory' / 'v001' / 'strategies.json')
            self.assertEqual((root / 'memory' / 'v000' / 'strategies.json').read_bytes(),
                             (parent / 'strategies.json').read_bytes(), 'the parent is copied byte for byte')
            run = json.loads((root / 'run.json').read_text(encoding='utf8'))
        disco = repaired.get('create_disco_ball_before_weak_clear')
        self.assertEqual(disco['prerequisites'], [{'fact': 'colorBallCreatingActions', 'min': 1},
                                                  {'fact': 'movesLeft', 'min': 2}])
        self.assertNotIn('about 1 unit', disco['summary'])
        self.assertIn('at least 7', json.dumps(disco['tradeoffs']))
        self.assertEqual(repaired.version('create_disco_ball_before_weak_clear', 6)['summary'][:40],
                         'Create a disco ball now when the best al')
        rocket = repaired.get('prepare_rocket_vs_immediate')
        self.assertNotIn('about half', rocket['summary'])
        self.assertIn('2x2 cabinet completely', json.dumps(rocket['tradeoffs']))
        self.assertEqual(repaired.get('combine_two_specials')['prerequisites'], [{'fact': 'specials', 'min': 1}])
        self.assertEqual((run['activeMemory'], run['kind']), ('v001', 'memory-repair'))


if __name__ == '__main__':
    unittest.main()
