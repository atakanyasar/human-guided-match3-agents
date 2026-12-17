"""Tactical opportunity discovery kept apart from certainty (policy v2.13).

Offline, no model call. Covered: the ordered plan (``sequence``) on strategies and
in the Strategy Generator; the discovery synthesis ``humanSequence`` with measured /
unmeasured links; novelty, where overlap with an existing strategy is not enough for
restatement or case-only when the review names a grounded novel element; the
registration duplicate check; and the shared prompt texts (uncertain is not zero,
preparation is compared, a tool may measure one link of a plan).
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_v2.strategies import StrategyStore, clean_sequence
import llm_v2_discover as discover
import llm_v2_explore as explore
import llm_v2_learn as learn
import llm_v2_paired as paired
import llm_v2_strategy_generator as generator
import llm_v2_tool_author as tool_author
import llm_v2_training as training

RULE = {'trigger': 'an access gap beside a closed area is one layer from opening',
        'preference': 'the swap that opens the gap', 'alternative': 'a larger match in the open area',
        'benefit': 'later matches can reach the closed area', 'boundary': 'fewer than three moves remain'}
NEW_RULE = dict(RULE, trigger=RULE['trigger'] + ' and a special sits behind the gap')
SEQUENCE = {'opportunity': 'a special sits behind a blocked gap', 'blocker': 'one layer closes the gap',
            'preparation': 'remove the layer this move', 'payoff': 'the special can reach the closed area later'}
NO_CATALOG = {'tools': []}


def strategy(**fields):
    return {'id': 'open_gap_first', 'version': 1, 'name': 'Open the gap first', 'summary': 'Open access first.',
            'rule': RULE, 'applicability': {}, 'expectedBenefit': RULE['benefit'], 'caseRefs': [],
            'changeLog': [{'version': 1, 'date': '2026-12-15', 'rationale': 'test'}], **fields}


def overlapping(element=None, stated='new-strategy'):
    novelty = {'decision': stated, 'closestExisting': 'open_gap_first'}
    if element is not None:
        novelty['novelElement'] = element
    return {'kind': 'propose-strategy', 'strategy': 'open_gap_behind_special',
            'summary': 'Open access first when a special sits behind the gap.', 'rule': NEW_RULE,
            'sequence': SEQUENCE, 'novelty': novelty}


class SequenceStorage(unittest.TestCase):
    def test_sequence_needs_two_steps_and_marks_provisional(self):
        self.assertIsNone(clean_sequence({'payoff': 'later'}))
        self.assertEqual(clean_sequence({'payoff': ' x ', 'blocker': 'y', 'other': 'z'}), {'blocker': 'y', 'payoff': 'x'})
        store = StrategyStore([strategy(sequence=SEQUENCE)])
        shown = store.compact_summaries()[0]
        self.assertEqual(shown['certainty'], 'provisional')
        self.assertEqual(shown['sequence'], SEQUENCE)
        with self.assertRaises(ValueError):
            StrategyStore([strategy(sequence={'payoff': 'only one step'})])

    def test_new_summary_without_sequence_drops_the_old_one(self):
        store = StrategyStore([strategy(sequence=SEQUENCE)])
        store.revise('open_gap_first', rationale='r', date='2026-12-15', summary='Different text.')
        self.assertNotIn('sequence', store.get('open_gap_first'))
        self.assertEqual(store.get('open_gap_first')['previousVersions'][0]['sequence'], SEQUENCE)

    def test_generator_keeps_the_plan_and_asks_for_one_link(self):
        part = generator.parse({'name': 'Open behind special', **NEW_RULE, 'observedFacts': ['f'],
                                'hypothesis': 'h', 'sequence': SEQUENCE})
        self.assertEqual(part['sequence'], SEQUENCE)
        proposal = generator.apply_to_proposal({'kind': 'propose-strategy', 'strategy': 's'}, part)
        self.assertEqual(proposal['sequence'], SEQUENCE)
        old = generator.parse({'name': 'Old', **RULE, 'observedFacts': ['f'], 'hypothesis': 'h'})
        self.assertIsNone(old['sequence'])
        self.assertNotIn('sequence', generator.apply_to_proposal({'kind': 'propose-strategy', 'strategy': 's'}, old))


class HumanSequence(unittest.TestCase):
    def test_links_keep_unmeasured_apart_from_false(self):
        value = dict(SEQUENCE, links=[
            {'from': 'blocker', 'to': 'preparation', 'status': 'measured', 'source': 'ACTIONS[3].finishes'},
            {'from': 'preparation', 'to': 'payoff', 'status': 'unmeasured', 'need': 'reach after the fall'},
            {'from': 'x', 'to': 'y', 'status': 'proven'}, 'bad'])
        cleaned = discover.clean_human_sequence(value)
        self.assertEqual([link['status'] for link in cleaned['links']], ['measured', 'unmeasured'])
        self.assertEqual(cleaned['links'][1]['need'], 'reach after the fall')
        self.assertNotIn('need', cleaned['links'][0])
        self.assertIsNone(discover.clean_human_sequence({'payoff': 'only one'}))
        self.assertIsNone(discover.clean_human_sequence('not an object'))


class OverlapIsNotRestatement(unittest.TestCase):
    def setUp(self):
        self.store = StrategyStore([strategy()])

    def test_overlap_without_a_named_element_stays_a_restatement(self):
        result = explore.assess_novelty(overlapping(), self.store, NO_CATALOG)
        self.assertTrue(any(c['duplicate'] for c in result['checks']))
        self.assertEqual(result['decision'], 'restatement')

    def test_grounded_novel_condition_keeps_the_strategy_as_provisional(self):
        result = explore.assess_novelty(overlapping('condition: a special sits behind the gap'), self.store,
                                        NO_CATALOG)
        self.assertEqual(result['decision'], 'new-strategy')
        self.assertTrue(result['provisional'])
        self.assertTrue(result['overlapAccepted'])
        check = next(c for c in result['checks'] if c['check'] == 'novel-element')
        self.assertEqual(check['part'], 'condition')

    def test_ungrounded_or_known_element_does_not_rescue_a_retelling(self):
        for element in ('payoff: lantern columns collapse twice', 'trigger: an access gap beside a closed area'):
            result = explore.assess_novelty(overlapping(element), self.store, NO_CATALOG)
            self.assertEqual(result['decision'], 'restatement', element)

    def test_reviewer_case_only_yields_to_a_grounded_element_but_restatement_stays(self):
        refine = {'kind': 'refine', 'strategy': 'open_gap_first', 'tag': 'supporting',
                  'revisedSummary': 'Open access first, also when a special sits behind the gap.',
                  'rule': NEW_RULE, 'novelty': {'decision': 'case-only',
                                                'novelElement': 'condition: a special sits behind the gap'}}
        self.assertEqual(explore.assess_novelty(refine, self.store, NO_CATALOG)['decision'], 'new-condition')
        refine['novelty']['decision'] = 'restatement'
        self.assertEqual(explore.assess_novelty(refine, self.store, NO_CATALOG)['decision'], 'restatement')
        del refine['novelty']['novelElement']
        refine['novelty']['decision'] = 'case-only'
        self.assertEqual(explore.assess_novelty(refine, self.store, NO_CATALOG)['decision'], 'case-only')

    def test_null_optional_novelty_field_keeps_the_decision(self):
        review = training._validate_review({
            'verdict': 'uncertain', 'applicability': 'a', 'decisionImpact': 'b', 'exceptions': [],
            'proposal': {'kind': 'propose-strategy', 'strategy': 'new_one',
                         'novelty': {'decision': 'new-strategy', 'novelElement': None}}}, {'open_gap_first'})
        self.assertEqual(review['proposal']['novelty'], {'decision': 'new-strategy'})

    def test_registration_check_accepts_the_same_overlap(self):
        entry = strategy(id='open_gap_behind_special', summary=overlapping()['summary'], rule=NEW_RULE,
                         sequence=SEQUENCE, provenance={'origin': 'human'},
                         caseRefs=[{'id': 'c1', 'tag': 'supporting'}])
        named = {'kind': 'propose-strategy', 'novelty': {'novelElement': 'condition: a special sits behind the gap'}}
        passed = {c['check']: c['passed'] for c in learn.registration_checks(named, self.store, entry)}
        self.assertTrue(passed['not-a-duplicate'])
        plain = {c['check']: c['passed'] for c in learn.registration_checks({'kind': 'propose-strategy'},
                                                                             self.store, entry)}
        self.assertFalse(plain['not-a-duplicate'])


class PromptTexts(unittest.TestCase):
    def test_player_and_blind_arms_treat_unknown_as_uncertain_and_compare_preparation(self):
        for task in (prompt_module.TASK, paired.NEUTRAL_TASK):
            self.assertIn('nor zero: call it uncertain', task)
            self.assertIn('preparation and board-opening moves', task)

    def test_player_and_blind_arms_judge_progress_against_pace_not_certainty(self):
        compare = prompt_module.COMPARE_TASK
        for phrase in ('Judge progress against PACE over about 3 moves', 'setup cost and its likely payoff on the '
                       'same horizon', 'One or two hits below pace are not enough on their own',
                       'worthwhile risk beats a predictably insufficient return', 'finishes a goal',
                       'time-sensitive', 'few moves remain', 'No count or fixed weight decides'):
            self.assertIn(phrase, compare)
        self.assertNotIn('guarantee', compare.lower())  # certainty is a fact elsewhere, never a preference here
        for task in (prompt_module.TASK, paired.NEUTRAL_TASK):
            self.assertIn(compare, task)

    def test_review_and_author_prompts_separate_discovery_from_proof(self):
        for text in (paired.EXPLORATION_GUIDANCE, discover.SYNTHESIS_TASK, generator.GENERATOR_TASK):
            self.assertIn('novelElement', text)
        self.assertIn('humanSequence', discover.SYNTHESIS_TASK)
        for task in (tool_author.TASK, tool_author.EPISODE_TASK):
            self.assertIn(tool_author.LINK_GUIDANCE, task)


if __name__ == '__main__':
    unittest.main()
