"""Human-first strategy flow (policy v2.18): human reasoning is offered first, linked to the actual
actions before the comparison, and never leaks into a decision that is blind to it.

Offline: scripted models only, no live or paid call, no game rule touched.
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from agents.match3.llm_common import decision_memo as decision_cache
from agents.match3.llm_v2 import policy, tools, verifiers
from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_v2.cases import CaseStore
from agents.match3.llm_v2.strategies import StrategyStore
import llm_v2_learn as learn
import llm_v2_paired as paired
from test_llm_v2_verifiers import DISCO, MOVE, VISIBLE, board

EPISODE = 'a' * 32
OWN = 'human-case-of-this-decision'
HUMAN_WORDS = 'Keep the propeller; open the column first so the rocket falls next to the TNT.'


def strategy(identity, *, provenance=None, refs=(), **fields):
    entry = {'id': identity, 'version': 1, 'name': identity, 'summary': f'Rule {identity}.', 'applicability': {},
             'expectedBenefit': 'test', 'caseRefs': [{'id': r, 'tag': 'supporting'} for r in refs],
             'changeLog': [{'version': 1, 'date': '2026-12-15', 'rationale': 'test'}], **fields}
    if provenance:
        entry['provenance'] = provenance
    return entry


def human(identity, step=7, **fields):
    return strategy(identity, provenance={'origin': 'human', 'reason': 'stated', 'source': 'human-episode',
                                          'episode': EPISODE, 'step': step, 'stateFingerprint': 'board:other'},
                    **fields)


def case(identity, source, *, original='self-play reading', inferred=None, **provenance):
    return {'id': identity, 'label': 'hypothesis', 'provenance': {'source': source, **provenance},
            'state': {'summary': 's'}, 'action': {'type': 'swap', 'from': [0, 0], 'to': [0, 1]},
            'rationale': {'original': original, 'inferred': inferred,
                          **({'originalAuthor': 'human'} if source == 'human-episode' else {})}}


class Selection(unittest.TestCase):
    def setUp(self):
        self.parameters = policy.load_parameters()
        self.limit = int(self.parameters['thresholds']['strategy_limit'])
        self.evidence = tools.collect(board(VISIBLE), self.parameters)

    def context(self, store, cases=None, seed='board-0', **kwargs):
        return policy.strategy_context({**self.evidence, 'tieBreakSeed': seed}, store, cases or CaseStore([]),
                                       self.parameters, **kwargs)

    def test_human_rules_are_offered_first_on_every_board_with_their_origin_and_no_source_ids(self):
        store = StrategyStore([strategy(f'generic_{i}', provenance={'origin': 'self-play'})
                               for i in range(self.limit + 3)] + [human('human_plan')])
        for seed in range(20):
            summaries, _ = self.context(store, seed=f'board-{seed}')
            self.assertEqual(len(summaries), self.limit)
            self.assertEqual(summaries[0]['id'], 'human_plan')
            self.assertEqual(summaries[0]['origin'], {'origin': 'human', 'basis': 'stated'})
            self.assertEqual(summaries[1]['origin'], {'origin': 'self-play'})
            text = json.dumps(summaries)
            self.assertNotIn(EPISODE, text)
            self.assertNotIn('board:other', text)

    def test_a_human_case_raises_a_rule_and_no_hypothesis_is_starved(self):
        cases = CaseStore([case('h1', 'human-episode', episode='b' * 32, step=1)])
        store = StrategyStore([human(f'human_{i}') for i in range(self.limit + 1)]
                              + [strategy('backed', refs=['h1']), strategy('plain')])
        seen = set()
        for seed in range(60):
            summaries, _ = self.context(store, cases, seed=f'board-{seed}')
            tiers = [policy.human_tier(s['origin']) for s in summaries]
            self.assertLessEqual(tiers.count(2), 1)
            seen |= {s['id'] for s in summaries}
        self.assertEqual(seen, {s['id'] for s in store.strategies()}, 'every hypothesis is offered on some boards')
        self.assertEqual(policy.strategy_origin(store.get('backed'), cases), {'origin': 'unrecorded', 'humanCases': 1})

    def test_human_cases_are_reachable_in_the_players_own_words(self):
        selfplay = [case(f's{i}', 'self-play-log', original=f'reading {i}', log='/g', step=i) for i in range(6)]
        cases = CaseStore(selfplay + [case('h1', 'human-episode', original=HUMAN_WORDS,
                                           inferred='finish_distinct_obstacles: clear crates', episode='b' * 32, step=2)])
        store = StrategyStore([strategy('old_generic', refs=[f's{i}' for i in range(6)]),
                               human('human_plan', refs=['s0', 'h1'])])
        summaries, offered = self.context(store, cases)
        self.assertIn('h1', offered)
        self.assertLessEqual(len(offered), int(self.parameters['thresholds']['case_ref_limit']))
        plan = next(s for s in summaries if s['id'] == 'human_plan')
        self.assertEqual(plan['caseRefs'][0], {'id': 'h1', 'tag': 'supporting', 'source': 'human-episode',
                                               'summary': HUMAN_WORDS})
        self.assertTrue(next(s for s in summaries if s['id'] == 'old_generic')['caseRefs'], 'others keep a place')


class BlindIsolation(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()
        self.env = board(VISIBLE)
        self.board = policy.board_fingerprint(self.env)

    def memory(self, strategies, cases):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return learn._save_memory(Path(directory.name) / 'memory', StrategyStore(strategies), CaseStore(cases))

    def stores(self):
        cases = [case(OWN, 'human-episode', original=HUMAN_WORDS, episode=EPISODE, step=7,
                      stateFingerprint=self.board),
                 case('other', 'human-episode', original='Another board, another reason.', episode='c' * 32, step=1)]
        strategies = [strategy('from_case', refs=[OWN]),
                      strategy('from_board', provenance={'origin': 'human', 'reason': 'stated',
                                                         'stateFingerprint': self.board}),
                      human('from_step', step=7),
                      human('same_episode_other_step', step=8, refs=['other']),
                      strategy('refined_from_step', changeLog=[
                          {'version': 1, 'date': '2026-12-15', 'rationale': 'r',
                           'provenance': {'origin': 'human', 'episode': EPISODE, 'step': 7}}])]
        return strategies, cases

    def test_blind_prompt_drops_rules_learned_from_this_decision_and_keeps_the_rest(self):
        memory = self.memory(*self.stores())
        derived = ['from_board', 'from_case', 'from_step', 'refined_from_step']
        built = policy.build_prompt(self.env, blind=True, episode=EPISODE, step=7, memory=memory)
        self.assertEqual(built['excludedStrategies'], derived)
        self.assertEqual([s['id'] for s in built['strategies']], ['same_episode_other_step'])
        for text in derived + [json.dumps(OWN), HUMAN_WORDS]:
            self.assertNotIn(text, built['prompt'])
        self.assertIn('Another board, another reason.', built['prompt'])
        sighted = policy.build_prompt(self.env, memory=memory)
        self.assertEqual(sighted['excludedStrategies'], [])
        self.assertTrue(set(derived) <= {s['id'] for s in sighted['strategies']})

    def test_memory_arm_drops_the_same_rules_before_places_are_filled(self):
        strategies, cases = self.stores()
        parameters = policy.load_parameters()
        evidence = tools.collect(self.env, parameters)
        inputs = paired.arm_inputs('memory', evidence, self.env, {'episode': EPISODE, 'step': 7},
                                   StrategyStore(strategies), CaseStore(cases), parameters)
        self.assertEqual(inputs['isolation']['excludedStrategies'],
                         ['from_board', 'from_case', 'from_step', 'refined_from_step'])
        self.assertEqual([s['id'] for s in inputs['strategies']], ['same_episode_other_step'])
        self.assertEqual(inputs['offered'], ['other'])
        self.assertEqual(inputs['strategies'][0]['origin']['origin'], 'human')


class LinkBeforeChoosing(unittest.TestCase):
    def test_both_prompts_test_rules_first_with_one_legend(self):
        for task, key in ((prompt_module.TASK, 'STRATEGIES'), (paired.NEUTRAL_TASK, 'STRATEGY_MEMORY')):
            self.assertLess(task.index(prompt_module.strategy_task(key)), task.index(prompt_module.COMPARE_TASK))
            self.assertLess(task.index('"strategyChecks"'), task.index('"actionId": <integer from ACTIONS>'))
            self.assertIn('not an order', task)
        env = board(VISIBLE)
        evidence = tools.collect(env, policy.load_parameters())
        arm = prompt_module.read_payload(paired.make_render(paired.neutral_base(env, evidence))(
            evidence, [], rounds_left=1, items_per_round=2, retrieved=None))
        player = prompt_module.read_payload(policy.build_prompt(env)['prompt'])
        self.assertEqual(arm['STRATEGY_CHECKS'], player['STRATEGY_CHECKS'])
        self.assertIn('ANOTHER board', prompt_module.STRATEGY_CHECKS)
        self.assertIn('does not choose', prompt_module.STRATEGY_CHECKS)

    def test_checks_are_bounded_and_never_invalidate_a_choice(self):
        checks = [{'id': 'known', 'fit': 'holds', 'actionId': 2, 'alternativeId': 99, 'evidence': ' x ' * 400},
                  {'id': 'known', 'fit': 'absent'}, {'id': 'unknown', 'fit': 'holds'},
                  {'id': 'other', 'fit': 'certain'}, 'junk']
        choice = prompt_module.validate_choice({'actionId': 1, 'rationale': 'r', 'strategyChecks': checks},
                                               {0, 1, 2}, {'known', 'other'})
        [kept] = choice['strategyChecks']
        self.assertEqual((kept['id'], kept['fit'], kept['actionId'], kept['alternativeId']), ('known', 'holds', 2, None))
        self.assertLessEqual(len(kept['evidence']), 300)
        self.assertEqual(prompt_module.validate_choice({'actionId': 1, 'rationale': 'r'}, {1}, set())['strategyChecks'],
                         [])

    def test_decision_records_each_link_with_its_engine_status(self):
        decision_cache.clear()
        env = board(VISIBLE)
        index = env.legal_actions().index(MOVE)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        memory = learn._save_memory(Path(directory.name) / 'memory', StrategyStore(
            [human('drop_for_disco', verifier=DISCO), human('open_gap_first')]), CaseStore([]))
        reply = {'strategyChecks': [{'id': 'drop_for_disco', 'fit': 'holds', 'actionId': index, 'alternativeId': 0,
                                     'evidence': 'the 0 at [7,0] falls into the line'},
                                    {'id': 'open_gap_first', 'fit': 'absent', 'actionId': None}],
                 'actionId': 0, 'strategies': [], 'rationale': 'Scripted choice.',
                 'expectation': {'observable': 'x', 'conditions': 'none'}}

        class Scripted:
            def config(self):
                return {'adapter': 'scripted-test', 'model': 'scripted', 'timeoutSeconds': 1, 'effort': 'low'}

            def decide(self, prompt_text):
                return {'text': json.dumps(reply), 'model': 'scripted', 'durationMs': 1, 'cliDurationMs': None,
                        'costUsd': None, 'raw': {}}

        decision = policy.decide(env, model=Scripted(), record=False, memory=memory)
        self.assertEqual(decision['actionId'], 0, 'a check that holds does not choose the move')
        checks = {c['id']: c for c in decision['strategyChecks']}
        self.assertEqual(checks['drop_for_disco']['mechanics'], 'supported')
        self.assertEqual(checks['open_gap_first']['mechanics'], verifiers.UNVERIFIED)
        self.assertEqual(decision['strategyOrigins']['drop_for_disco'], {'origin': 'human', 'basis': 'stated'})
        self.assertEqual(decision['policyId'], 'llm-strategy-v2.21')


if __name__ == '__main__':
    unittest.main()
