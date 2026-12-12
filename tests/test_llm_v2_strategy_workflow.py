"""Generic V2 prompts, named conditional strategies, the Strategy Generator and measurement requests.

Offline: scripted models only. Covered: short prompts without rocket advice or
seed examples; blind arms that differ only in STRATEGY_MEMORY when memory holds
structured rules; the optional generator part (old replies stay valid, duplicates,
human provenance, storage); and missing-measurement requests that reach the one
existing episode Tool Author call without another call or any execution.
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
from agents.match3.llm_common import decision_memo as decision_cache
from agents.match3.llm_v2 import policy
from agents.match3.llm_v2 import prompt as prompt_module
from agents.match3.llm_v2.cases import CaseStore
from agents.match3.llm_v2.strategies import StrategyStore, clean_rule
import llm_v2_discover as discover
import llm_v2_explore as explore
import llm_v2_learn as learn
import llm_v2_paired as paired
import llm_v2_states as states
import llm_v2_strategy_generator as generator
import llm_v2_tool_author as tool_author
import llm_v2_training as training
import play_llm_v2
from test_llm_v2_learning import LINK, LearningRunBase, ScriptedReviewer
from test_llm_v2_tool_author import ScriptedAuthor

LEVEL = 'royal-kingdom-69'
RULE = {'trigger': 'an access gap beside a closed area is one layer from opening',
        'preference': 'the swap that opens the gap', 'alternative': 'a larger match in the open area',
        'benefit': 'later matches can reach the closed area', 'boundary': 'fewer than three moves remain'}
GENERATED = {'name': 'Open the gap first', **RULE, 'observedFacts': ['layers 1 at the gap (board.grid)'],
             'hypothesis': 'The player values access over immediate clears.',
             'otherExplanations': ['The larger match was simply not noticed.'], 'missingMeasurement': None}
REVIEW = {'verdict': 'uncertain', 'applicability': 'Closed areas.', 'decisionImpact': 'Opens the area earlier.',
          'exceptions': [], 'proposal': {'kind': 'propose-strategy', 'strategy': 'open_gap_first', 'tag': 'supporting',
                                         'summary': 'Open access before clearing.'}}
NEED = 'Number of same-colour neighbours once the refill colours have arrived'


class AskingPlayer(training.FakeDecisionModel):
    """The offline player, plus a missing-measurement request with every decision."""

    def decide(self, prompt_text):
        completion = super().decide(prompt_text)
        reply = json.loads(completion['text'])
        if 'actionId' in reply:
            reply['missingMeasurement'] = {'need': NEED, 'why': 'It decides between two equal swaps.', 'actionId': 1,
                                           'strategy': 'finish_distinct_obstacles'}
        return {**completion, 'text': json.dumps(reply)}


class GeneratingReviewer(ScriptedReviewer):
    def decide(self, prompt_text):
        completion = super().decide(prompt_text)
        part = {**GENERATED, 'missingMeasurement': {'need': 'How far the closest blocker is from the exit',
                                                    'why': 'It decides the boundary.', 'actionId': 0}}
        return {**completion, 'text': json.dumps({**json.loads(completion['text']), 'strategyGenerator': part})}


def strategy(**fields):
    return {'id': 'open_gap_first', 'version': 1, 'name': 'Open the gap first', 'summary': 'Open access first.',
            'applicability': {}, 'expectedBenefit': RULE['benefit'], 'caseRefs': [],
            'changeLog': [{'version': 1, 'date': '2026-12-12', 'rationale': 'test'}], **fields}


class GenericPrompts(unittest.TestCase):
    def test_tasks_are_short_and_give_no_rocket_advice(self):
        for task, limit in ((prompt_module.TASK, 4200), (paired.NEUTRAL_TASK, 4400)):
            self.assertLess(len(task), limit)
            self.assertIn('finish all GOALS within the moves left', task)
            for text in ('PREPARE', 'Prefer creating', 'prepare only', 'prepareVsImmediate', 'considerFinishNow',
                         'prepare_rocket_vs_immediate', 'finish_distinct_obstacles', 'combine_two_specials'):
                self.assertNotIn(text, task)
        for part in ('trigger', 'alternative', 'benefit', 'boundary'):
            self.assertIn(part, prompt_module.TASK)

    def test_player_payload_has_measurements_but_no_verdicts_or_seed_examples(self):
        env = Match3(LEVEL)
        env.reset('generic-001')
        built = policy.build_prompt(env)
        payload = prompt_module.read_payload(built['prompt'])
        self.assertNotIn('BEST_IMMEDIATE_ROCKET_REACH', payload)
        for row in payload['ACTIONS'] + payload['SHORTLIST']:
            self.assertLessEqual(set(row.get('rocket') or {}), {'now', 'prep'})
        seeds = {c['id'] for c in CaseStore.load().cases() if c['provenance']['source'] in policy.SEED_CASE_SOURCES}
        self.assertTrue(seeds, 'the shipped examples stay in the store')
        self.assertFalse(seeds & set(built['caseRefIds']))
        for identity in seeds:
            self.assertNotIn(identity, built['prompt'])


class ArmIsolationWithRules(unittest.TestCase):
    def test_only_the_memory_arm_sees_the_structured_rule(self):
        env = Match3(LEVEL)
        env.reset('isolation-001')
        ctx = paired.case_context(states.Target(env, env.legal_actions()[0], None, {'level': LEVEL}), texts=[])
        stores = StrategyStore([strategy(rule=RULE)]), CaseStore([])
        with TemporaryDirectory() as directory:
            arms = {arm: paired.run_arm(Path(directory) / f'{arm}.json', arm, ctx,
                                        paired.LimitedModel(training.FakeDecisionModel(retrieve=False), 2), *stores)
                    for arm in paired.ARMS}
        payloads = {arm: prompt_module.read_payload(r['initialPrompt']) for arm, r in arms.items()}
        self.assertEqual(payloads['memory'].pop('STRATEGY_MEMORY')[0]['rule'], RULE)
        self.assertEqual(payloads['no-memory'].pop('STRATEGY_MEMORY'), [])
        self.assertEqual(payloads['memory'], payloads['no-memory'])
        for text in (RULE['trigger'], 'open_gap_first', 'STRATEGY GENERATOR'):
            self.assertNotIn(text, arms['no-memory']['finalPrompt'])
        self.assertNotIn('STRATEGY GENERATOR', arms['memory']['finalPrompt'])
        self.assertIn('First wave', arms['no-memory']['goalSummary']['text'])


class StrategyGenerator(unittest.TestCase):
    def check(self, **extra):
        return training._validate_review(json.loads(json.dumps({**REVIEW, **extra})), ['prepare_rocket_vs_immediate'])

    def test_role_lives_in_the_existing_review_prompts_only(self):
        for prompt in (training.REVIEW_GROUNDING, discover.SYNTHESIS_TASK):
            self.assertIn(generator.GENERATOR_TASK, prompt)
        for prompt in (prompt_module.TASK, paired.NEUTRAL_TASK, tool_author.EPISODE_TASK):
            self.assertNotIn('STRATEGY GENERATOR', prompt)

    def test_replies_without_or_with_a_broken_part_stay_valid(self):
        old = self.check()
        self.assertNotIn('strategyGenerator', old)
        self.assertNotIn('rule', old['proposal'])
        for broken in ('text', {**GENERATED, 'boundary': ''}, {**GENERATED, 'observedFacts': []}):
            out = self.check(strategyGenerator=broken)
            self.assertIn('problem', out['strategyGenerator'])
            self.assertEqual(out['proposal'], old['proposal'])

    def test_complete_rule_travels_with_the_proposal_and_parsing_is_idempotent(self):
        out = self.check(strategyGenerator=GENERATED)
        self.assertEqual((out['proposal']['rule'], out['proposal']['strategyName']), (RULE, GENERATED['name']))
        self.assertEqual(generator.parse(out['strategyGenerator']), out['strategyGenerator'])
        self.assertEqual(out['strategyGenerator']['otherExplanations'], GENERATED['otherExplanations'])
        refine = {'kind': 'refine', 'strategy': 'prepare_rocket_vs_immediate', 'tag': 'supporting', 'summary': 'x'}
        self.assertNotIn('rule', self.check(proposal=refine, strategyGenerator=GENERATED)['proposal'],
                         'a rule is not stored next to a text it does not belong to')

    def test_stored_strategy_keeps_rule_and_human_provenance(self):
        final = self.check(strategyGenerator=GENERATED)
        case = {'provenance': {'source': 'human-episode', 'actor': 'human', 'episode': 'a' * 32, 'step': 3,
                               'stateFingerprint': 'board:x'}, 'state': {'summary': 's'},
                'action': {'type': 'activate', 'at': [0, 0]}, 'rationale': {'original': 'Open it first.'}}
        derived = {'applicability': {'goalTypes': ['owl'], 'signals': []}}
        store, case_store = StrategyStore.load(), CaseStore.load()
        training.stage_edit('propose-strategy', case, final, derived, case_store, store, strategy='open_gap_first',
                            tag='supporting')
        saved = StrategyStore(store.strategies()).get('open_gap_first')
        self.assertEqual((saved['name'], saved['rule'], saved['expectedBenefit']),
                         (GENERATED['name'], RULE, RULE['benefit']))
        self.assertEqual((saved['provenance']['origin'], saved['provenance']['reason'], saved['provenance']['episode']),
                         ('human', 'stated', 'a' * 32))
        self.assertEqual(store.compact_summaries([saved])[0]['rule'], RULE)
        agent = {'provenance': {'source': 'self-play-log', 'actor': 'agent'}, 'rationale': {'original': 'x'}}
        self.assertEqual(generator.provenance(agent)['origin'], 'self-play')
        # New text without a new rule must not keep a rule that says something else; history keeps it.
        revised = store.revise('open_gap_first', rationale='r', date='2026-12-12', summary='Another rule.')
        self.assertNotIn('rule', revised)
        self.assertEqual(store.version('open_gap_first', 1)['rule'], RULE)

    def test_restated_rule_is_a_duplicate_even_under_new_wording(self):
        store = StrategyStore([strategy(rule=RULE)])
        proposal = {'kind': 'propose-strategy', 'strategy': 'corridor_access', 'rule': RULE,
                    'summary': 'Corridors deserve attention when planning several turns together.'}
        novelty = explore.assess_novelty(proposal, store, {'tools': []})
        self.assertEqual(novelty['decision'], 'restatement')
        self.assertTrue(next(c for c in novelty['checks'] if c['check'] == 'rule-duplicate')['duplicate'])
        self.assertEqual(learn._downgrade_target('propose-strategy', proposal, novelty, store), 'open_gap_first')

    def test_entries_without_a_rule_load_and_incomplete_rules_are_refused(self):
        self.assertTrue(all('rule' not in s for s in StrategyStore.load().compact_summaries()))
        self.assertIsNone(clean_rule({**RULE, 'trigger': ' '}))
        with self.assertRaises(ValueError):
            StrategyStore([strategy(rule={'trigger': 'only this'})])


class SelfPlayRegistration(LearningRunBase):
    def test_self_play_strategy_is_registered_with_its_verifier_and_offered_next_game(self):
        class Reviewer(ScriptedReviewer):
            def decide(self, prompt_text):
                packet = prompt_module.read_payload(prompt_text)['REVIEW']
                assert packet['verifierChecks']['verifiers'][0]['actions'], 'the reviewer sees the engine checks'
                completion = super().decide(prompt_text)
                part = {**GENERATED, 'verifier': 'visible_gravity_disco'}
                return {**completion, 'text': json.dumps({**json.loads(completion['text']), 'strategyGenerator': part})}

        run = learn.main(['--game-log', str(self.log), '--fake', '--max-cases', '1', '--held-out', '0', '--rollouts',
                          '1', '--alternatives', '0', '--no-behavioral-validation', '--no-tool-author'],
                         models={'decision': training.FakeDecisionModel(), 'review': Reviewer(REVIEW['proposal']),
                                 'validation': training.FakeDecisionModel()})
        self.assertEqual((run.data['activation']['outcome'], run.data['activeMemory']), ('registered', 'v001'),
                         run.data['activation'])
        saved = StrategyStore.load(run.path('memory', 'v001', 'strategies.json')).get('open_gap_first')
        self.assertEqual((saved['verifier'], saved['provenance']['origin']), ('visible_gravity_disco', 'self-play'))
        env = Match3(LEVEL)
        env.reset('after-registration')
        payload = prompt_module.read_payload(policy.build_prompt(env, memory=run.root)['prompt'])
        offered = next(s for s in payload['STRATEGIES'] if s['id'] == 'open_gap_first')
        self.assertIn('contradicted', offered['verification'])
        self.assertEqual(offered['rule'], RULE)


class MeasurementRequests(LearningRunBase):
    def game(self):
        decision_cache.clear()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        log = Path(directory.name) / 'game'
        player = AskingPlayer(retrieve=False)
        play_llm_v2.run_game(player, level='royal-kingdom-48', seed='ask-001', max_decisions=4, output=log)
        return log, player

    def test_request_is_linked_and_logged_without_an_extra_call(self):
        log, player = self.game()
        self.assertEqual(player.calls, 4, 'one call per decision')
        record = json.loads((log / '000.json').read_text())
        request = record['missingMeasurement']
        self.assertEqual((request['need'], request['actionId'], request['strategy']),
                         (NEED, 1, 'finish_distinct_obstacles'))
        env = states.from_game_log(log, 0).env
        self.assertEqual(request['action'], env.legal_actions()[1])
        self.assertEqual(request['boardFingerprint'], policy.board_fingerprint(env))
        self.assertIn('First wave', record['goalSummary']['text'])

    def test_unusable_request_never_invalidates_the_decision(self):
        for value in ('text', {'need': 'short'}, {'need': NEED}):
            choice = {'actionId': 0, 'rationale': 'ok', 'missingMeasurement': value}
            self.assertIsNone(prompt_module.validate_choice(choice, {0}, set())['missingMeasurement'])
        unknown = {'actionId': 0, 'rationale': 'ok', 'missingMeasurement': {
            'need': NEED, 'why': 'x', 'actionId': 99, 'strategy': 'invented'}}
        kept = prompt_module.validate_choice(unknown, {0}, {'real'})['missingMeasurement']
        self.assertEqual((kept['actionId'], kept['strategy']), (0, None))

    def test_requests_reach_the_single_episode_author_call(self):
        log, _ = self.game()
        author, reviewer = ScriptedAuthor(), GeneratingReviewer(LINK)
        run = learn.main(['--game-log', str(log), '--fake', '--max-cases', '1', '--held-out', '1', '--rollouts', '1',
                          '--alternatives', '0', '--no-behavioral-validation'],
                         models={'decision': training.FakeDecisionModel(), 'review': reviewer, 'author': author,
                                 'validation': training.FakeDecisionModel()})
        self.assertEqual(run.data['status'], 'completed')
        self.assertEqual(len(reviewer.prompts), 1, 'the generator shares the review call')
        self.assertEqual((author.prompts, len(author.episode_prompts)), ([], 1), 'no extra author call')
        packet = tool_author.read_packet(author.episode_prompts[0])
        hints = {h['need']: h for h in packet['REVIEWER_HINTS'] if h['kind'] == 'missing-measurement'}
        self.assertEqual(len(hints), 2, 'equal needs are grouped')
        asked = hints[NEED]['requestedAt'][0]
        self.assertEqual((asked['source'], asked['actionId'], asked['strategy']),
                         ('player', 1, 'finish_distinct_obstacles'))
        shown = {c['actionId'] for c in packet['CONTEXTS'] if c['step'] == asked['step']}
        self.assertIn(1, shown, 'the requested action gets a structural context')
        saved = self.read(run, 'measurement-requests.json')['requests']
        self.assertEqual({r['source'] for r in saved}, {'player', 'strategy-generator'})
        self.assertTrue(all(r['boardFingerprint'] and r['action'] for r in saved))
        sensors = {s['sensor']: s for s in self.read(run, 'missing-sensors.json')['sensors']}
        self.assertIn('player', {r['source'] for r in sensors['refill-colours']['requestedBy']})
        [record] = [json.loads(p.read_text()) for p in run.path('tool-authoring').glob('episode-*/record.json')]
        self.assertEqual((record['outcome'], record['executed'], record['promoted']), ('no-tool', False, False))

    def test_run_without_requests_is_unchanged(self):
        author = ScriptedAuthor()
        run = learn.main(self.argv('--max-cases', '1', '--no-behavioral-validation'),
                         models={'decision': training.FakeDecisionModel(), 'review': ScriptedReviewer(LINK),
                                 'validation': training.FakeDecisionModel(), 'author': author})
        self.assertFalse(run.path('measurement-requests.json').exists())
        hints = tool_author.read_packet(author.episode_prompts[0])['REVIEWER_HINTS']
        self.assertEqual([h['kind'] for h in hints], ['link'])


if __name__ == '__main__':
    unittest.main()
