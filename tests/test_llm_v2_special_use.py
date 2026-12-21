"""Direct combination vs. single activation vs. chain, as engine facts for the V2 player.

Regression for a real V2.19 decision (chalice-terrace-100-cellhit-llm-pilot, step 5): with
a rocket-v at [3,5] and a propeller at [4,6], the swap [3,6]-[4,6] moves the propeller onto
a tile beside the rocket. The propeller fires alone there and its blast chains the rocket.
That is not a combination, but TACTICS listed both under ``uses`` and the model wrote
"combines the rocket and propeller", which nothing checked. A real two-special swap must
still read as a combination. Offline: scripted models only, no model call.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3 import special_use
from agents.match3.helpers import Match3Features
from agents.match3.llm_common import decision_memo as decision_cache
from agents.match3.llm_v2 import claims, policy, tactics, tools
from agents.match3.llm_v2 import prompt as prompt_module

LEVEL = 'chalice-terrace'
CHAIN = {'type': 'swap', 'from': [3, 6], 'to': [4, 6]}      # propeller onto a tile beside the rocket
COMBINE = {'type': 'swap', 'from': [3, 5], 'to': [3, 6]}    # rocket swapped with the propeller itself
WRONG = 'Swapping [3,6]-[4,6] combines the rocket and propeller for the widest blast.'
RIGHT = 'Swapping [3,6]-[4,6] fires the propeller beside the rocket, whose blast chains it.'
LOG = ROOT / 'output' / 'evaluations' / 'chalice-terrace-100-cellhit-llm-pilot' / 'v2.19'


def place(env, r, c, special):
    env.obstacles[r][c] = env.obstacle_types[r][c] = None
    if env.board[r][c] is None:
        env.board[r][c] = 0
    env.specials[r][c] = special


def chain_board():
    """The opening with the record's two specials: rocket-v at [3,5], propeller at [4,6]."""
    env = Match3(LEVEL)
    env.reset('special-use-001')
    place(env, 3, 5, 'rocket-v')
    place(env, 4, 6, 'propeller')
    return env


def combo_board():
    """The rocket-v at [3,5] and a propeller right beside it at [3,6]."""
    env = Match3(LEVEL)
    env.reset('special-use-001')
    place(env, 3, 5, 'rocket-v')
    place(env, 3, 6, 'propeller')
    return env


def index_of(evidence, action):
    return next(i for i, row in enumerate(evidence['rows']) if row['action'] == action)


class Model:
    def __init__(self, *texts):
        self.texts, self.prompts = texts, []

    def config(self):
        return {'adapter': 'fake', 'model': 'fake-special-use', 'timeoutSeconds': 1, 'effort': 'low'}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        text = self.texts[min(len(self.prompts), len(self.texts)) - 1]
        return {'text': text, 'model': 'fake-special-use', 'durationMs': 1, 'cliDurationMs': None,
                'costUsd': None, 'raw': {}}


def answer(action_id, rationale, checks=()):
    return json.dumps({'actionId': action_id, 'strategies': [], 'rationale': rationale, 'goalClaims': [],
                       'strategyChecks': list(checks), 'expectation': None})


class EngineFacts(unittest.TestCase):
    def test_swap_with_a_tile_fires_one_special_and_chains_the_other(self):
        env = chain_board()
        sensor = Match3Features(env)
        self.assertIn(CHAIN, env.legal_actions())
        fact = sensor.special_use(CHAIN)
        self.assertEqual((fact['kind'], fact['specials'], fact['firesAt']),
                         ('activation', [{'type': 'propeller', 'at': [4, 6]}], [3, 6]))
        self.assertFalse(sensor.analyze_action(CHAIN)['combinesSpecials'], 'the engine does not combine them')
        for full in (False, True):
            change = sensor.tactical_evidence(CHAIN, full=full)
            self.assertEqual(change['moveUse'], fact)
            self.assertEqual(change['chained'], [{'type': 'rocket-v', 'at': [3, 5]}], 'set off by the blast')
        self.assertEqual([s['type'] for s in sensor.tactical_evidence(CHAIN)['specials']['uses']],
                         ['rocket-v', 'propeller'], 'both are spent, as the old undivided list said')

    def test_two_specials_swapped_together_are_a_direct_combination(self):
        env = combo_board()
        sensor = Match3Features(env)
        fact = sensor.special_use(COMBINE)
        self.assertEqual((fact['kind'], [s['type'] for s in fact['specials']], fact['firesAt']),
                         ('combination', ['rocket-v', 'propeller'], [3, 6]))
        self.assertTrue(sensor.analyze_action(COMBINE)['combinesSpecials'])
        self.assertEqual(sensor.tactical_evidence(COMBINE, full=False)['chained'], [])

    def test_taps_and_plain_matches(self):
        env = chain_board()
        sensor = Match3Features(env)
        tap = sensor.special_use({'type': 'activate', 'at': [3, 5]})
        self.assertEqual((tap['kind'], tap['firesAt']), ('activation', [3, 5]))
        plain = next(a for a in env.legal_actions() if a['type'] == 'swap'
                     and not any(env.specials[r][c] for r, c in (a['from'], a['to'])))
        self.assertEqual(sensor.special_use(plain)['kind'], 'none')
        self.assertEqual(special_use.direct([[None]], {'type': 'activate', 'at': [0, 0]})['kind'], 'none')

    def test_kind_follows_the_engine_step_on_every_legal_action(self):
        for env in (chain_board(), combo_board()):
            sensor = Match3Features(env)
            for action in env.legal_actions():
                if action['type'] != 'swap':
                    continue
                result = Match3Features(env)._environment.step(action)  # on a private deep copy
                self.assertTrue(result['ok'], action)
                self.assertEqual(sensor.special_use(action)['kind'] == 'combination', result['combined'], action)


class PromptFacts(unittest.TestCase):
    def payload(self, env):
        return prompt_module.read_payload(policy.build_prompt(env)['prompt'])

    def test_actions_and_tactics_say_fires_and_chained_not_combines(self):
        env = chain_board()
        payload = self.payload(env)
        row = next(item for item in payload['ACTIONS'] if item['action'] == CHAIN)
        self.assertEqual(row['fires'], 'propeller@4,6 fires at 3,6')
        self.assertNotIn('combines', row)
        self.assertNotEqual(row['tag'], 'combine')
        moves = {item['actionId']: item for item in payload.get('TACTICS', {}).get('moves', [])}
        if row['actionId'] in moves:
            entry = moves[row['actionId']]
            self.assertEqual((entry['fires'], entry['chained']), (['propeller@4,6 fires at 3,6'], ['rocket-v@3,5']))
            self.assertNotIn('combines', entry)
            self.assertNotIn('uses', entry)
        self.assertIn('only swapping two specials with each other combines them', payload['RULES'])
        self.assertEqual(payload['SPECIALS'], tools.SPECIAL_LEGEND)
        self.assertEqual(tools.special_legend([{'actionId': 0}]), {}, 'no legend without a special move')

    def test_a_real_combination_is_still_shown_as_one(self):
        env = combo_board()
        payload = self.payload(env)
        row = next(item for item in payload['ACTIONS'] if item['action'] == COMBINE)
        self.assertEqual(row['combines'], ['rocket-v@3,5', 'propeller@3,6'])
        self.assertEqual(row['tag'], 'combine')
        evidence = tools.collect(env, policy.load_parameters())
        change = Match3Features(env).tactical_evidence(COMBINE)
        self.assertEqual(tactics.compact(change)['combines'], ['rocket-v@3,5', 'propeller@3,6'])
        detail = tools.action_detail(evidence, index_of(evidence, COMBINE))
        self.assertEqual((detail['specialUse']['kind'], detail['specialUse']['chained']), ('combination', []))

    def test_measurement_without_move_use_keeps_the_undivided_list(self):
        change = Match3Features(chain_board()).tactical_evidence(CHAIN)
        del change['moveUse'], change['chained']
        self.assertEqual(sorted(tactics.compact(change)['uses']), ['propeller@4,6', 'rocket-v@3,5'])


class ClaimCheck(unittest.TestCase):
    ACTIVATION = {'kind': 'activation', 'specials': [{'type': 'propeller', 'at': [4, 6]}], 'firesAt': [3, 6],
                  'chained': [{'type': 'rocket-v', 'at': [3, 5]}]}
    COMBINATION = {'kind': 'combination', 'specials': [{'type': 'rocket-v', 'at': [3, 5]},
                                                       {'type': 'propeller', 'at': [3, 6]}], 'firesAt': [3, 6]}

    def issues(self, text, fact, action_id=8):
        return claims.special_issues({'rationale': text}, action_id, {action_id: fact})

    def test_the_recorded_rationale_is_refused_for_a_chain(self):
        recorded = ('Swapping [3,6]-[4,6] combines the rocket and propeller for a guaranteed minimum of 3 stone and '
                    '2 chalice, matching the best exact stone credit of actions 0/4/7 while adding random upside.')
        [issue] = self.issues(recorded, self.ACTIVATION)
        self.assertEqual((issue['kind'], issue['field'], issue['actionId']), ('special-use-misstated', 'rationale', 8))
        self.assertIn('fires propeller@4,6 alone', issue['detail'])

    def test_other_wrong_wordings_from_the_logs(self):
        for text in ('Swapping [8,5]-[9,5] fires the bomb+propeller combo with at least 1 stone guaranteed.',
                     'Swapping the bomb at [6,5] with the rocket at [7,5] combines two specials.',
                     'Activating at [3,5] combines the propeller with rocket-v@3,6 for a guaranteed minimum.',
                     'Swap [3,4]-[3,5] combines bomb@3,4 with rocket-h@5,3, finishing the stone goal.'):
            with self.subTest(text=text):
                self.assertEqual(len(self.issues(text, self.ACTIVATION)), 1)

    def test_true_combinations_hedges_and_other_actions_pass(self):
        self.assertEqual(self.issues(WRONG.replace('[3,6]-[4,6]', '[3,5]-[3,6]'), self.COMBINATION), [])
        for text in (RIGHT, 'It keeps the rocket and colour ball, so their combo (action 21) is possible later.',
                     'It gives the same credit as the combo 17.', 'It clears 18 tiles, nearly as many as the combo (24).',
                     'Rather than combining the specials at [4,3] and [4,4], it removes 2 crates.',
                     'This is not a combo: the propeller fires alone.', 'The combined goal credit is 5.',
                     'Action 9 combines the rocket and propeller, but this move keeps them.'):
            with self.subTest(text=text):
                self.assertEqual(self.issues(text, self.ACTIVATION), [])

    def test_strategy_check_evidence_is_checked_against_its_own_action(self):
        check = {'id': 'finish_distinct_obstacles', 'fit': 'holds', 'actionId': 8, 'alternativeId': 5,
                 'evidence': 'Action 8 combines rocket-v@3,5 with propeller@4,6 versus action 5.'}
        choice = {'actionId': 8, 'rationale': RIGHT, 'strategyChecks': [check], 'goalClaims': []}
        found = claims.verify(choice, None, [], special=self.ACTIVATION)
        self.assertEqual([(i['field'], i['checkId']) for i in found['issues']],
                         [('strategyChecks', 'finish_distinct_obstacles')])
        trusted = claims.trusted_choice(choice, found)
        self.assertEqual((trusted['actionId'], trusted['rationale'], trusted['explanationSource']), (8, RIGHT, 'model'))
        self.assertIn('fires propeller@4,6 alone', trusted['strategyChecks'][0]['evidence'])
        self.assertEqual(trusted['discardedExplanation']['strategyChecks'], [check])
        self.assertEqual(trusted['discardedExplanation']['reason'], 'special-use-misstated')

    def test_without_engine_facts_nothing_changes(self):
        found = claims.verify({'actionId': 8, 'rationale': WRONG, 'goalClaims': []}, None, [])
        self.assertEqual((found['status'], found['issues']), ('no-claims', []))
        self.assertNotIn('specialUse', found)


class DecisionLoop(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()
        self.env = chain_board()
        self.evidence = tools.collect(self.env, policy.load_parameters())
        self.chain = index_of(self.evidence, CHAIN)

    def test_wrong_combo_text_is_corrected_inside_the_same_budget(self):
        model = Model(answer(self.chain, WRONG), answer(self.chain, RIGHT))
        decision = policy.decide(self.env, model=model)
        self.assertEqual(len(model.prompts), 2)
        shown = prompt_module.read_payload(model.prompts[1])['RETRIEVED']['claimCheck']
        self.assertEqual(shown['issues'][0]['kind'], 'special-use-misstated')
        self.assertIn('a chain, not a combination', shown['specials'])
        self.assertEqual((decision['action'], decision['rationale'], decision['explanationSource']),
                         (CHAIN, RIGHT, 'model'))

    def test_legal_move_is_kept_and_the_explanation_truthfully_replaced(self):
        before = self.env.observe()
        decision = policy.decide(self.env, model=Model(answer(self.chain, WRONG)))
        self.assertEqual((decision['action'], decision['explanationSource']), (CHAIN, 'engine-evidence'))
        self.assertIn('misstated how the move uses specials', decision['rationale'])
        self.assertIn('It fires propeller@4,6 alone, at 3,6 where the swap moves it', decision['rationale'])
        self.assertIn('sets off rocket-v@3,5, each on its own (a chain, not a combination)', decision['rationale'])
        self.assertNotIn('combines the rocket', decision['rationale'])
        refused = decision['discardedExplanation']
        self.assertEqual((refused['reason'], refused['rationale']), ('special-use-misstated', WRONG))
        self.assertEqual(decision['claimVerification']['specialUse']['kind'], 'activation')
        self.assertEqual(decision['policyId'], 'llm-strategy-v2.21')
        self.assertEqual(self.env.observe(), before)

    def test_a_true_combination_keeps_its_explanation(self):
        env = combo_board()
        evidence = tools.collect(env, policy.load_parameters())
        text = 'Swapping [3,5]-[3,6] combines the rocket and propeller.'
        decision = policy.decide(env, model=Model(answer(index_of(evidence, COMBINE), text)))
        self.assertEqual((decision['rationale'], decision['explanationSource']), (text, 'model'))


class RecordedDecision(unittest.TestCase):
    """The stored step-5 record, replayed under its own rules when the log is in this checkout."""

    def test_recorded_move_is_an_activation_with_a_chained_rocket(self):
        if not (LOG / '005.json').exists():
            self.skipTest('the pilot log is not present in this checkout')
        import llm_v2_states as states
        record = json.loads((LOG / '005.json').read_text(encoding='utf8'))
        target = states.from_game_log(LOG, 5)  # verifies every logged observation
        sensor = Match3Features(target.env)
        self.assertEqual((record['before']['specials'][3][5], record['before']['specials'][4][6]),
                         ('rocket-v', 'propeller'))
        self.assertEqual(target.recorded, CHAIN)
        fact = sensor.special_use(target.recorded)
        self.assertEqual((fact['kind'], fact['firesAt']), ('activation', [3, 6]))
        chained = sensor.tactical_evidence(target.recorded, full=False)['chained']
        self.assertIn({'type': 'rocket-v', 'at': [3, 5]}, chained)
        choice = json.loads(record['rawResponse'])
        found = claims.special_issues(choice, choice['actionId'], {choice['actionId']: fact})
        self.assertEqual({i['field'] for i in found}, {'rationale', 'strategyChecks'})


if __name__ == '__main__':
    unittest.main()
