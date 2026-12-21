"""Hard strategy prerequisites on engine facts (llm_v2/prerequisites.py, policy v2.19).

Covered: board and action facts; the audited legacy table for the active memory
(``sequence_multiple_discos_to_preserve`` needs two visible disco balls); stored
prerequisites override the table and ``[]`` disables it; unmeasured facts never
exclude (fail open); storage, revision and Strategy Generator validation; real
engine evidence on Owl Stairs where the gate changes only the offered strategies,
never the legal actions.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3.llm_v2 import policy, prerequisites, tools
from agents.match3.llm_v2.strategies import StrategyStore
import llm_v2_prerequisite_audit as audit
import llm_v2_strategy_generator as generator

DISCOS = 'sequence_multiple_discos_to_preserve'
AUDITED = ('prepare_rocket_vs_immediate', 'finish_distinct_obstacles', 'combine_two_specials',
           'create_disco_ball_before_weak_clear', 'low_signal_tiebreak', 'order_equal_goal_credit_matches',
           'order_compatible_special_creations', 'break_credit_tie_with_ready_disco_setup',
           'stage_special_for_gravity_combo', 'clear_blocker_in_existing_disco_line',
           'sequence_ready_combos_by_interference', DISCOS)


def entry(identity, **fields):
    return {'id': identity, 'version': 1, 'name': identity, 'summary': 's', 'applicability': {},
            'expectedBenefit': 'b', 'caseRefs': [], 'changeLog': [{'version': 1, 'date': '2026-12-19',
                                                                   'rationale': 'test'}], **fields}


def observation(specials, moves=10, covered=None):
    return {'specials': specials, 'moves': moves,
            'covered': covered or [[False] * len(row) for row in specials]}


def evidence(facts, goals=(('vase', 0, 5),)):
    return {'board': {'goals': [{'type': t, 'cleared': c, 'target': n} for t, c, n in goals]},
            'rows': [], 'facts': facts}


class Facts(unittest.TestCase):
    def test_board_facts_count_visible_specials_and_adjacent_pairs(self):
        specials = [['color', 'propeller', None],
                    [None, 'rocket-h', None],
                    ['color', None, 'bomb']]
        covered = [[False] * 3, [False] * 3, [False, False, True]]
        facts = prerequisites.board_facts(observation(specials, moves=7, covered=covered))
        self.assertEqual((facts['discoBalls'], facts['propellers'], facts['lineRockets'], facts['bombs']), (2, 1, 1, 0))
        self.assertEqual(facts['specials'], 4)
        self.assertEqual(facts['adjacentSpecialPairs'], 2)  # color-propeller, propeller-rocket
        self.assertEqual(facts['movesLeft'], 7)

    def test_action_facts_come_from_measured_rows(self):
        rows = [{'features': {'createdSpecials': [{'type': 'color'}], 'obstacleContacts': 0}},
                {'features': {'createdSpecials': [{'type': 'rocket-v'}], 'obstacleContacts': 2}},
                {'features': {'createdSpecials': [], 'obstacleContacts': 1, 'usesSpecial': True}},
                {'features': {'createdSpecials': [], 'obstacleContacts': 0, 'createdRocketReach': 0}}]
        self.assertEqual(prerequisites.action_facts(rows),
                         {'specialCreatingActions': 2, 'colorBallCreatingActions': 1, 'rocketCreatingActions': 1,
                          'obstacleContactActions': 2, 'plainContactActions': 1})

    def test_every_fact_has_a_measurement(self):
        measured = set(prerequisites.engine_facts(observation([[None]]), rows=[]))
        self.assertEqual(set(prerequisites.FACTS), measured)


class Gate(unittest.TestCase):
    def test_multiple_disco_strategy_needs_two_visible_discos(self):
        store = StrategyStore([entry(DISCOS)])
        for balls, offered in ((0, False), (1, False), (2, True), (3, True)):
            with self.subTest(discos=balls):
                gate = store.gate(evidence({'discoBalls': balls, 'movesLeft': 10}))
                self.assertEqual(bool(gate['matched']), offered)
                if not offered:
                    self.assertEqual(gate['excluded'][0]['reason'], 'prerequisites')
                    self.assertEqual(gate['excluded'][0]['source'], 'legacy')
        self.assertEqual(store.applicable(evidence({'discoBalls': 2, 'movesLeft': 1})), [],
                         'a two-move plan is not offered on the last move')

    def test_unmeasured_facts_never_exclude(self):
        store = StrategyStore([entry(DISCOS), entry('low_signal_tiebreak')])
        self.assertEqual(len(store.applicable(evidence(None))), 2, 'old evidence without facts')
        held = store.gate(evidence({'discoBalls': 0}))['excluded']
        self.assertEqual([e['id'] for e in held], [DISCOS], 'action facts missing: low-signal stays offered')

    def test_stored_prerequisites_override_the_legacy_table(self):
        relaxed = entry(DISCOS, prerequisites=[])
        stricter = entry('finish_distinct_obstacles', prerequisites=[{'fact': 'movesLeft', 'min': 3}])
        store = StrategyStore([relaxed, stricter])
        matched = [s['id'] for s in store.applicable(evidence({'discoBalls': 0, 'movesLeft': 2}))]
        self.assertEqual(matched, [DISCOS])
        self.assertEqual(prerequisites.check(relaxed, {})['status'], 'none')

    def test_any_of_groups(self):
        either = entry('x', prerequisites=[{'anyOf': [{'fact': 'specials', 'min': 1},
                                                      {'fact': 'specialCreatingActions', 'min': 1}]}])
        self.assertEqual(prerequisites.check(either, {'specials': 0, 'specialCreatingActions': 1})['status'], 'met')
        self.assertEqual(prerequisites.check(either, {'specials': 0, 'specialCreatingActions': 0})['status'], 'unmet')
        self.assertEqual(prerequisites.check(either, {'specials': 0})['status'], 'unknown')

    def test_soft_applicability_is_unchanged(self):
        soft = entry('finish_distinct_obstacles', applicability={'goalTypes': ['owl'], 'signals': []})
        gate = StrategyStore([soft]).gate(evidence({}))
        self.assertEqual(gate['excluded'], [{'id': 'finish_distinct_obstacles', 'reason': 'goalTypes'}])


class LegacyAudit(unittest.TestCase):
    def test_every_audited_strategy_has_a_reviewed_entry_on_known_facts(self):
        self.assertEqual(set(prerequisites.LEGACY), set(AUDITED))
        for identity, conditions in prerequisites.LEGACY.items():
            with self.subTest(strategy=identity):
                self.assertEqual(prerequisites.clean(conditions, known_only=True), conditions)
        self.assertEqual(prerequisites.LEGACY[DISCOS][0], {'fact': 'discoBalls', 'min': 2})
        self.assertEqual(prerequisites.LEGACY['finish_distinct_obstacles'], [], 'broad rule: not pruned')

    def test_legacy_entries_load_without_rewriting(self):
        old = entry(DISCOS)
        store = StrategyStore([old])
        self.assertNotIn('prerequisites', store.get(DISCOS))
        self.assertEqual(prerequisites.effective(store.get(DISCOS))[1], 'legacy')


class Validation(unittest.TestCase):
    def test_storage_checks_form_but_loads_unknown_future_facts(self):
        for bad in ({'fact': 'discoBalls', 'min': 2}, [{'fact': 'discoBalls'}], [{'fact': 'discoBalls', 'min': -1}],
                    [{'fact': 'discoBalls', 'min': 3, 'max': 1}], [{'fact': 'discoBalls', 'min': 1, 'why': 'x'}],
                    [{'anyOf': [{'fact': 'specials', 'min': 1}]}], [{'fact': 'discoBalls', 'min': True}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                StrategyStore([entry('x', prerequisites=bad)])
        future = entry('x', prerequisites=[{'fact': 'laterFact', 'min': 1}])
        self.assertEqual(len(StrategyStore([future]).applicable(evidence({}))), 1, 'unknown fact is unknown')
        self.assertIsNone(prerequisites.clean(future['prerequisites'], known_only=True))

    def test_revision_keeps_or_drops_prerequisites_with_the_text(self):
        store = StrategyStore([entry('x', prerequisites=[{'fact': 'discoBalls', 'min': 2}])])
        kept = store.revise('x', rationale='link', date='2026-12-19')
        self.assertEqual(kept['prerequisites'], [{'fact': 'discoBalls', 'min': 2}])
        replaced = store.revise('x', rationale='r', date='2026-12-19', summary='new',
                                prerequisites=[{'fact': 'specials', 'min': 1}])
        self.assertEqual(replaced['prerequisites'], [{'fact': 'specials', 'min': 1}])
        dropped = store.revise('x', rationale='r', date='2026-12-19', summary='other')
        self.assertNotIn('prerequisites', dropped)
        self.assertEqual(store.version('x', 1)['prerequisites'], [{'fact': 'discoBalls', 'min': 2}])

    def test_generator_keeps_known_facts_and_names_dropped_ones(self):
        part = {'name': 'n', 'trigger': 't', 'preference': 'p', 'alternative': 'a', 'benefit': 'b',
                'boundary': 'x', 'observedFacts': ['f'], 'hypothesis': 'h',
                'prerequisites': [{'fact': 'discoBalls', 'min': 2}, {'fact': 'refillLuck', 'min': 1}]}
        parsed = generator.parse(part)
        self.assertEqual(parsed['prerequisites'], [{'fact': 'discoBalls', 'min': 2}])
        self.assertIn('refillLuck', parsed['prerequisiteProblem'])
        self.assertEqual(generator.parse(parsed), parsed, 'idempotent')
        proposal = generator.apply_to_proposal({'kind': 'propose-strategy', 'strategy': 'n'}, parsed)
        self.assertEqual(proposal['prerequisites'], [{'fact': 'discoBalls', 'min': 2}])
        self.assertNotIn('prerequisites', generator.parse({k: v for k, v in part.items() if k != 'prerequisites'}))
        for name in prerequisites.FACTS:
            self.assertIn(name, generator.GENERATOR_TASK)


class EngineEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parameters = policy.load_parameters()
        cls.store = StrategyStore([entry(i) for i in AUDITED])

    def collect(self, env):
        return tools.collect(env, self.parameters)

    def test_owl_stairs_opening_holds_back_the_multiple_disco_strategy_only_from_the_prompt(self):
        env = Match3('owl-stairs')
        env.reset('prereq')
        found = self.collect(env)
        facts = found['facts']
        self.assertEqual((facts['discoBalls'], facts['specials'], facts['movesLeft']), (0, 0, 26))
        self.assertGreaterEqual(facts['colorBallCreatingActions'], 1)  # [3,6]-[3,7] lines up five blue
        held = {e['id'] for e in self.store.gate(found)['excluded']}
        self.assertIn(DISCOS, held)
        self.assertIn('sequence_ready_combos_by_interference', held)
        self.assertNotIn('create_disco_ball_before_weak_clear', held)
        self.assertNotIn('finish_distinct_obstacles', held)
        self.assertEqual(len(found['rows']), len(env.legal_actions()), 'every legal action keeps its evidence')

    def test_two_visible_discos_make_it_eligible(self):
        env = Match3('owl-stairs')
        env.reset('prereq')
        env.specials[8][6] = env.specials[9][8] = 'color'
        found = self.collect(env)
        self.assertEqual((found['facts']['discoBalls'], found['facts']['adjacentSpecialPairs']), (2, 0))
        self.assertNotIn(DISCOS, {e['id'] for e in self.store.gate(found)['excluded']})

    def test_tool_fingerprint_tracks_the_gate(self):
        before, tool_before = prerequisites.fingerprint(), tools.fingerprint()
        prerequisites.LEGACY['__probe__'] = [{'fact': 'specials', 'min': 1}]
        try:
            self.assertNotEqual(prerequisites.fingerprint(), before)
            self.assertNotEqual(tools.fingerprint(), tool_before)
        finally:
            del prerequisites.LEGACY['__probe__']
        self.assertEqual(tools.fingerprint(), tool_before)


class AuditSummary(unittest.TestCase):
    def test_summary_counts_offers_and_disco_distribution(self):
        steps = [{'before': [DISCOS, 'a'], 'after': ['a'], 'held': [DISCOS], 'facts': {'discoBalls': 0}},
                 {'before': [DISCOS], 'after': [DISCOS], 'held': [], 'facts': {'discoBalls': 2}}]
        summary = audit.summarize(steps)
        self.assertEqual(summary['strategies'][DISCOS], {'before': 2, 'after': 1, 'heldByPrerequisites': 1})
        self.assertEqual(summary['sequenceMultipleDiscosByVisibleDiscos'],
                         {'before': {0: 1, 2: 1}, 'after': {2: 1}})


if __name__ == '__main__':
    unittest.main()
