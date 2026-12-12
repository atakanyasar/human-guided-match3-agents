"""Goal claims of the V2 agent are checked against the engine before a move is committed.

Offline: scripted models only. Covered: the claim rules, the plain-text check,
correction inside the unchanged call budget, a legal move that is kept while its
unproven explanation is replaced, the game log, the training review, and both
blind arms (same evidence, no memory or recorded-move text).
"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3.llm_common import decision_memo as decision_cache
from agents.match3.llm_v2 import claims, policy, tools
from agents.match3.llm_v2 import prompt as prompt_module
import llm_v2_learn as learn
import llm_v2_paired as paired
import llm_v2_states as states
import llm_v2_training as training
import play_llm_v2

LEVEL = 'royal-kingdom-69'
ROCKET = {'type': 'activate', 'at': [7, 2]}
GOOD = {'goal': 'owl', 'scope': 'firstWave', 'relation': 'exactly', 'count': 1}
WRONG = {'goal': 'lantern', 'scope': 'firstWave', 'relation': 'exactly', 'count': 5}
REFUSED = 'The rocket at [7,2] clears 5 lanterns at once.'


def rocket_board():
    """The vertical rocket hits five two-layer lanterns (no credit yet) and a birdhouse (one owl)."""
    env = Match3(LEVEL)
    env.reset('claims-001')
    env.specials[7][2] = 'rocket-v'
    return env


def answer(action_id, *goal_claims, rationale='Fire the rocket at [7,2].', observable='contacts'):
    return json.dumps({'actionId': action_id, 'strategies': [], 'rationale': rationale,
                       'goalClaims': list(goal_claims), 'expectation': {'observable': observable}})


class Model:
    def __init__(self, *texts):
        self.texts, self.prompts = texts, []

    def config(self):
        return {'adapter': 'fake', 'model': 'fake-claims', 'timeoutSeconds': 1, 'effort': 'low'}

    def reply(self, prompt_text):
        return self.texts[min(len(self.prompts), len(self.texts)) - 1]

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        return {'text': self.reply(prompt_text), 'model': 'fake-claims', 'durationMs': 1, 'cliDurationMs': None,
                'costUsd': None, 'raw': {}}


class EvidenceModel(Model):
    """Claims exactly what the compact evidence of its action states."""

    def reply(self, prompt_text):
        row = prompt_module.read_payload(prompt_text)['SHORTLIST'][0]
        now = row.get('goalNow', row.get('goalNowAtLeast'))
        relation = 'exactly' if 'goalNow' in row else 'atLeast'
        known = now if isinstance(now, dict) else {}
        return answer(row['actionId'], *({'goal': k, 'scope': 'firstWave', 'relation': relation, 'count': v}
                                         for k, v in known.items()))


def effect(certainty='exact', first=2, cascade=3):
    unknown = certainty == 'unknown'
    return {'firstWave': {'certainty': certainty, 'goalDelta': None if unknown else {'ivy': first, 'vase': 0}},
            'knownCascade': {'certainty': 'unknown' if unknown else 'at-least',
                             'goalDelta': None if unknown else {'ivy': cascade, 'vase': 0}}}


class ClaimRules(unittest.TestCase):
    def check(self, claim, measured=None, **choice):
        return claims.verify({'goalClaims': [claim], **choice}, measured or effect(), ['ivy', 'vase'])

    def test_results(self):
        def claim(scope, relation, number, goal='ivy'):
            return {'goal': goal, 'scope': scope, 'relation': relation, 'count': number}
        for item, measured, expected in (
                (claim('firstWave', 'exactly', 2), effect(), 'verified'),
                (claim('firstWave', 'atLeast', 1), effect(), 'verified'),
                (claim('firstWave', 'exactly', 3), effect(), 'contradicted'),
                (claim('firstWave', 'possible', 3), effect(), 'contradicted'),
                (claim('firstWave', 'exactly', 2), effect('at-least'), 'unprovable'),
                (claim('firstWave', 'exactly', 1), effect('at-least'), 'contradicted'),
                (claim('firstWave', 'atLeast', 2), effect('at-least'), 'verified'),
                (claim('firstWave', 'atLeast', 1), effect('unknown'), 'unprovable'),
                (claim('firstWave', 'possible', 4), effect('unknown'), 'declared-uncertain'),
                (claim('knownCascade', 'atLeast', 3), effect(), 'verified'),
                (claim('knownCascade', 'atLeast', 4), effect(), 'unprovable'),
                (claim('later', 'possible', 9), effect(), 'declared-uncertain'),
                (claim('later', 'atLeast', 1), effect(), 'unprovable'),
                (claim('firstWave', 'exactly', 1, 'crate'), effect(), 'not-an-active-goal'),
                ({'goal': 'ivy', 'count': 'two'}, effect(), 'malformed'), ('ivy', effect(), 'malformed')):
            with self.subTest(claim=item, measured=measured['firstWave']['certainty']):
                out = self.check(item, measured)
                self.assertEqual(out['claims'][0]['result'], expected)
                self.assertEqual(out['status'] == 'rejected', expected not in claims.VALID)

    def test_exactly_zero_is_not_proven_by_a_minimum_of_zero(self):
        """Double Passage step 5: the engine knew "at least 0", the model claimed "exactly 0"."""
        def claim(scope, relation):
            return {'goal': 'ivy', 'scope': scope, 'relation': relation, 'count': 0}
        exact, minimum = effect(first=0, cascade=0), effect('at-least', first=0, cascade=0)
        for item, measured, expected in (
                (claim('firstWave', 'exactly'), exact, 'verified'),
                (claim('firstWave', 'exactly'), minimum, 'unprovable'),
                (claim('knownCascade', 'exactly'), exact, 'unprovable'),
                (claim('knownCascade', 'atLeast'), exact, 'verified')):
            with self.subTest(claim=item, measured=measured['firstWave']['certainty']):
                [result] = self.check(item, measured)['claims']
                self.assertEqual(result['result'], expected)
                if expected == 'unprovable':
                    self.assertIn('a minimum, not an exact total; use relation "atLeast"', result['detail'])

    def test_engine_rationale_separates_exact_minimum_and_unknown(self):
        def text(measured):
            return claims.engine_rationale(claims.goal_summary(measured, ['ivy', 'vase']))
        zero = text(effect(first=0, cascade=0))
        self.assertIn('First wave: exactly 0 ivy, 0 vase.', zero)
        self.assertIn('After visible tiles fall: at least 0 ivy, 0 vase (a minimum; the exact total is unknown).', zero)
        self.assertIn('First wave: at least 2 ivy, 0 vase (a minimum', text(effect('at-least')))
        self.assertIn('First wave: unknown (random).', text(effect('unknown')))

    def test_trusted_choice_changes_only_unproven_explanations(self):
        good = {'goal': 'ivy', 'scope': 'firstWave', 'relation': 'exactly', 'count': 2}
        choice = {'actionId': 4, 'rationale': 'Clears 2 ivy.', 'expectation': {'observable': 'ivy'},
                  'goalClaims': [good]}
        kept = claims.trusted_choice(choice, claims.verify(choice, effect(), ['ivy', 'vase']))
        self.assertEqual(kept, {**choice, 'explanationSource': 'model', 'discardedExplanation': None})
        self.assertEqual(claims.withheld(kept), {})
        self.assertEqual(claims.withheld(choice), {}, 'records written before this field existed')

        mixed = {**choice, 'goalClaims': [good, {**good, 'count': 9}, 'ivy']}
        safe = claims.trusted_choice(mixed, claims.verify(mixed, effect(), ['ivy', 'vase']))
        self.assertEqual((safe['actionId'], safe['goalClaims'], safe['expectation']), (4, [good], None))
        self.assertEqual(safe['discardedExplanation']['goalClaims'], mixed['goalClaims'])

    def test_plain_text_needs_a_matching_claim(self):
        two = {'goal': 'ivy', 'scope': 'firstWave', 'relation': 'exactly', 'count': 2}
        for text, claim, issue in (
                ('This clears 2 ivy at [3,1] and [3,2].', None, 'missing-claim'),
                ('This clears two ivy at [3,1].', two, None),
                ('The match removes 4 ivy.', two, 'text-differs'),
                ('Both vases are broken.', two, 'missing-claim'),
                ('A match beside the ivy clears three tiles.', None, None),
                ('It does not clear ivy yet.', None, None),
                ('Prepares a rocket that could clear 5 ivy next turn.', None, None),
                ('The rocket clears the lane over column 3.', None, None)):
            with self.subTest(text=text):
                out = claims.verify({'goalClaims': [claim] if claim else [], 'rationale': text}, effect(),
                                    ['ivy', 'vase', 'column'])
                self.assertEqual([i['kind'] for i in out['issues']], [issue] if issue else [])


    def test_confident_text_needs_a_claim_proven_for_this_move(self):
        def claim(scope, relation, number):
            return {'goal': 'ivy', 'scope': scope, 'relation': relation, 'count': number}
        later, cascade = claim('later', 'possible', 5), claim('knownCascade', 'atLeast', 3)
        for text, stated, measured, issue in (
                ('The rocket clears 5 ivy.', [later], effect(), 'scope-mismatch'),
                ('This earns 5 ivy.', [claim('firstWave', 'possible', 5)], effect('unknown'), 'scope-mismatch'),
                ('The rocket could clear 5 ivy next turn.', [later], effect(), None),
                ('The match clears 5 ivy.', [claim('firstWave', 'exactly', 2), later], effect(), 'text-differs'),
                ('The match clears 2 ivy.', [claim('firstWave', 'exactly', 2), later], effect(), None),
                ('The fall clears 3 ivy.', [cascade], effect(), None)):
            with self.subTest(text=text, stated=stated):
                out = claims.verify({'goalClaims': stated, 'rationale': text}, measured, ['ivy', 'vase'])
                self.assertEqual([i['kind'] for i in out['issues']], [issue] if issue else [])
                self.assertEqual(out['status'] == 'rejected', bool(issue))

    def test_goal_summary_comes_from_the_engine_not_from_the_claims(self):
        out = self.check({'goal': 'ivy', 'scope': 'later', 'relation': 'possible', 'count': 9},
                         rationale='Best set-up for later.')
        self.assertEqual(out['goalSummary']['firstWave'], {'certainty': 'exact', 'goalDelta': {'ivy': 2, 'vase': 0}})
        self.assertEqual(out['goalSummary']['text'],
                         'First wave: 2 ivy. After visible tiles fall: at least 3 ivy.')
        self.assertIn('unknown', claims.goal_summary(effect('unknown'), ['ivy'])['text'])
        self.assertIn('no goal credit', claims.goal_summary(effect(first=0, cascade=0), ['ivy'])['text'])


class DecisionLoop(unittest.TestCase):
    def setUp(self):
        decision_cache.clear()
        self.env = rocket_board()
        self.evidence = tools.collect(self.env, policy.load_parameters())
        self.rocket = next(i for i, r in enumerate(self.evidence['rows']) if r['action'] == ROCKET)

    def test_verified_claim_is_recorded_with_its_evidence(self):
        model = Model(answer(self.rocket, GOOD, rationale='The rocket at [7,2] frees 1 owl.'))
        decision = policy.decide(self.env, model=model)
        check = decision['claimVerification']
        self.assertEqual((len(model.prompts), check['status'], check['corrections']), (1, 'verified', []))
        self.assertEqual(check['evidence']['action'], ROCKET)
        self.assertEqual(decision['goalClaims'], [GOOD])
        self.assertEqual((decision['rationale'], decision['explanationSource'], decision['discardedExplanation']),
                         ('The rocket at [7,2] frees 1 owl.', 'model', None))
        surfaced = policy.recommendation_for_decision(self.env, decision)['llmDecision']
        self.assertEqual(surfaced['claimVerification'], check)

    def test_wrong_claim_is_corrected_inside_the_same_budget(self):
        model = Model(answer(self.rocket, WRONG), answer(self.rocket, GOOD))
        decision = policy.decide(self.env, model=model)
        self.assertEqual(len(model.prompts), paired.needed_calls(policy.load_parameters()), 'no extra call')
        shown = prompt_module.read_payload(model.prompts[1])
        self.assertEqual(shown['RETRIEVAL']['remainingRounds'], 0)
        self.assertEqual(shown['RETRIEVED']['claimCheck']['issues'][0]['kind'], 'contradicted')
        self.assertEqual(shown['RETRIEVED']['actions'][0]['goalEffect']['firstWave']['goalDelta']['lantern'], 0)
        check = decision['claimVerification']
        self.assertEqual((check['status'], check['corrections'][0]['claims'][0]['count']), ('verified', 5))

    def test_later_claim_stated_as_fact_is_corrected_in_the_same_budget(self):
        later = {'goal': 'lantern', 'scope': 'later', 'relation': 'possible', 'count': 5}
        model = Model(answer(self.rocket, later, rationale='The rocket at [7,2] clears 5 lanterns.'),
                      answer(self.rocket, later, rationale='The rocket at [7,2] prepares the lantern lane.'))
        decision = policy.decide(self.env, model=model)
        self.assertEqual(len(model.prompts), 2, 'no extra call')
        shown = prompt_module.read_payload(model.prompts[1])['RETRIEVED']['claimCheck']
        self.assertEqual(shown['issues'][0]['kind'], 'scope-mismatch')
        self.assertIn('1 owl', shown['measured'])
        self.assertEqual(decision['goalSummary']['firstWave']['goalDelta']['lantern'], 0)

    def test_legal_action_is_kept_without_its_unproven_explanation_when_no_call_is_left(self):
        before = self.env.observe()
        wrong = answer(self.rocket, GOOD, WRONG, rationale=REFUSED, observable='5 lanterns disappear')
        request = json.dumps({'request': {'actions': [self.rocket]}})
        for texts, corrections in (((wrong, wrong), 1), ((request, wrong), 0)):
            with self.subTest(corrections=corrections):
                decision_cache.clear()
                model = Model(*texts)
                decision = policy.decide(self.env, model=model)
                self.assertEqual((len(model.prompts), decision['action']), (2, ROCKET))
                self.assertEqual((decision['explanationSource'], decision['expectation'], decision['goalClaims']),
                                 ('engine-evidence', None, [GOOD]), 'the correct claim remains')
                self.assertRegex(decision['rationale'], r'First wave: exactly [^.]*\b1 owl\b')
                self.assertNotIn(REFUSED, decision['rationale'])
                check, refused = decision['claimVerification'], decision['discardedExplanation']
                self.assertEqual((check['status'], len(check['corrections'])), ('rejected', corrections))
                self.assertEqual([c['result'] for c in check['claims']], ['verified', 'contradicted'])
                self.assertEqual((refused['reason'], refused['rationale'], refused['goalClaims']),
                                 ('goal-claims-not-proven', REFUSED, [GOOD, WRONG]))
                self.assertEqual(refused['expectation'], {'observable': '5 lanterns disappear'})
                self.assertEqual(refused['issues'], check['issues'])
                self.assertEqual(decision['rawTexts'], list(texts))
                surfaced = policy.recommend_llm_v2(self.env, model_config=model.config())
                self.assertEqual(surfaced['preferredAction'], ROCKET)
                self.assertEqual((surfaced['llmDecision']['rationale'], surfaced['llmDecision']['explanationSource']),
                                 (decision['rationale'], 'engine-evidence'))
        self.assertEqual(self.env.observe(), before)

    def test_illegal_or_unreadable_last_answer_is_refused_even_after_a_legal_one(self):
        wrong = answer(self.rocket, WRONG)
        for last in (answer(9999, GOOD), 'no json', answer(self.rocket, GOOD, rationale=' ')):
            with self.subTest(last=last), patch.object(policy.decision_cache, 'put') as put:
                with self.assertRaises(ValueError) as caught:
                    policy.decide(self.env, model=Model(wrong, last))
                put.assert_not_called()
                record = caught.exception.decisionRecord
                self.assertEqual(record['rawTexts'], [wrong, last])
                self.assertEqual([i['rawText'] for i in record['invalidAnswers']], [last])

    def test_illegal_id_is_corrected_with_the_exact_legal_ids_in_the_same_budget(self):
        illegal = answer(9999, GOOD)
        model = Model(illegal, answer(self.rocket, GOOD))
        decision = policy.decide(self.env, model=model)
        self.assertEqual((decision['action'], len(model.prompts)), (ROCKET, 2), 'no extra call')
        shown = prompt_module.read_payload(model.prompts[1])
        notice = shown['RETRIEVED']['invalidAnswer']
        self.assertEqual(shown['RETRIEVAL']['remainingRounds'], 0)
        self.assertEqual((notice['givenActionId'], notice['legalActionIds']),
                         (9999, list(range(len(self.evidence['rows'])))))
        self.assertIn('legal action ids', notice['error'])
        [refused] = decision['invalidAnswers']
        self.assertEqual((refused['rawText'], refused['correctionOffered']), (illegal, True))
        self.assertEqual(decision['rawTexts'], [illegal, answer(self.rocket, GOOD)])

    def test_exhausted_corrections_raise_with_every_raw_answer_and_choose_nothing(self):
        before, legal = self.env.observe(), answer(self.rocket, GOOD)
        blank = answer(self.rocket, GOOD, rationale=' ')
        request = json.dumps({'request': {'actions': [self.rocket]}})
        for texts, reasons in ((('no json', answer(9999)), ('Unparseable', 'legal action ids')),
                               ((blank, request), ('rationale', 'budget was spent')),
                               ((request, 'no json', legal), ('Unparseable',))):
            model = Model(*texts)
            with self.subTest(texts=texts), patch.object(policy.decision_cache, 'put') as put:
                with self.assertRaises(ValueError) as caught:
                    policy.decide(self.env, model=model)
                put.assert_not_called()
                record = caught.exception.decisionRecord
                self.assertEqual((len(model.prompts), record['rawTexts']), (2, list(texts[:2])))
                self.assertEqual(len(record['invalidAnswers']), len(reasons))
                for item, reason in zip(record['invalidAnswers'], reasons):
                    self.assertIn(reason, item['error'])
                self.assertFalse(record['invalidAnswers'][-1]['correctionOffered'])
        self.assertEqual(self.env.observe(), before)

    def test_details_expose_goal_effect_for_any_legal_action(self):
        for index in range(len(self.evidence['rows'])):
            detail = tools.action_detail(self.evidence, index)
            self.assertEqual(detail['goalEffect']['action'], detail['action'])


class GameLog(unittest.TestCase):
    def play(self, model):
        decision_cache.clear()
        with TemporaryDirectory() as directory:
            root, summary = play_llm_v2.run_game(model, level=LEVEL, seed='claims-game', max_decisions=1,
                                                 output=Path(directory) / 'game')
            return summary, [json.loads(p.read_text()) for p in sorted(root.glob('0*.json'))]

    def test_verification_is_logged_per_step(self):
        _, [step] = self.play(EvidenceModel())
        self.assertIn(step['claimVerification']['status'], ('verified', 'no-claims'))
        self.assertEqual(step['claimVerification']['evidence']['action'], step['action'])
        self.assertIsInstance(step['goalClaims'], list)

    def test_legal_move_with_unproven_claims_is_played_and_stays_reviewable(self):
        text = answer(0, {**WRONG, 'count': 99}, rationale='This swap clears 99 lanterns.')
        decision_cache.clear()
        with TemporaryDirectory() as directory:
            root, summary = play_llm_v2.run_game(Model(text), level=LEVEL, seed='claims-game', max_decisions=1,
                                                 output=Path(directory) / 'game')
            step = json.loads((root / '000.json').read_text())
            target = states.from_game_log(root, 0)
        self.assertEqual((summary['stopped'], summary['decisionsMade']), (None, 1))
        self.assertNotEqual(step['after'], step['before'])
        self.assertEqual((step['explanationSource'], step['goalClaims'], step['claimVerification']['status']),
                         ('engine-evidence', [], 'rejected'))
        self.assertEqual(len(step['claimVerification']['corrections']), 1)
        self.assertEqual(step['rawResponses'], [text, text])
        self.assertEqual(step['discardedExplanation']['rationale'], 'This swap clears 99 lanterns.')
        self.assertIsNone(step['observedResult']['expectation'])

        shown = target.recorded_rationale
        self.assertEqual((shown['text'], shown['author']), (step['rationale'], 'engine-evidence'))
        self.assertEqual(shown['discardedExplanation'], step['discardedExplanation'])
        self.assertEqual(learn._logged_blind(step, target.env)['explanationSource'], 'engine-evidence')
        # Hidden from the blind arms: the model's words, not measurements that both arms see anyway.
        hidden = [item for _, item in paired.recorded_texts(target, logged=step)]
        self.assertIn('This swap clears 99 lanterns.', hidden)
        self.assertNotIn(step['rationale'], hidden)

    def test_invalid_answers_are_logged_raw_for_played_and_refused_moves(self):
        legal = answer(0, rationale='Best set-up for later.')
        summary, [step] = self.play(Model('no json', legal))
        self.assertIsNone(summary['stopped'])
        self.assertEqual(([i['rawText'] for i in step['invalidAnswers']], step['rawResponses']),
                         (['no json'], ['no json', legal]))
        summary, steps = self.play(Model(answer(9999), 'still no json'))
        self.assertEqual((steps, summary['stopped']['reason']), ([], 'invalid-decision'))
        self.assertEqual(summary['stopped']['rawTexts'], [answer(9999), 'still no json'])
        self.assertEqual(len(summary['stopped']['invalidAnswers']), 2)


class BlindArms(unittest.TestCase):
    SECRET = 'The recorded player wanted the birdhouse lane.'

    def run_arms(self, text, before=(), **fields):
        env = rocket_board()
        target = states.Target(env, ROCKET, None, {'level': LEVEL, 'source': 'self-play-log'})
        ctx = paired.case_context(target, texts=[('rationale', self.SECRET)])
        rocket = next(i for i, r in enumerate(ctx['evidence']['rows']) if r['action'] == ROCKET)
        stores = policy._stores(None)
        with TemporaryDirectory() as directory:
            arms = {arm: paired.run_arm(Path(directory) / f'{arm}.json', arm, ctx,
                                        paired.LimitedModel(Model(*before, answer(rocket, text, **fields)), 2), *stores)
                    for arm in paired.ARMS}
        return rocket, ctx, arms, stores[0]

    def test_both_arms_see_and_record_the_same_goal_evidence(self):
        rocket, ctx, arms, store = self.run_arms(GOOD)
        payloads = {arm: prompt_module.read_payload(r['initialPrompt']) for arm, r in arms.items()}
        self.assertEqual(payloads['memory']['ACTIONS'], payloads['no-memory']['ACTIONS'])
        self.assertEqual(payloads['no-memory']['ACTIONS'][rocket]['goalNow'], {'owl': 1})
        self.assertEqual(payloads['no-memory']['STRATEGY_MEMORY'], [])
        for record in arms.values():
            self.assertEqual((record['status'], record['claimVerification']['status']), ('answered', 'verified'))
            self.assertNotIn(self.SECRET, record['finalPrompt'])
        review = paired.review_section(arms, ctx, ROCKET, store)
        self.assertEqual(review['arms']['memory']['claimVerification']['claims'][0]['result'], 'verified')

    def test_arms_keep_a_legal_move_and_hand_the_refused_explanation_to_the_reviewer(self):
        rocket, ctx, arms, store = self.run_arms(WRONG, rationale=REFUSED)
        for record in arms.values():
            choice = record['choice']
            self.assertEqual((record['status'], record['modelCalls'], record['claimVerification']['status']),
                             ('answered', 2, 'rejected'))
            self.assertEqual((choice['actionId'], choice['explanationSource'], choice['goalClaims']),
                             (rocket, 'engine-evidence', []))
            self.assertEqual(choice['discardedExplanation']['rationale'], REFUSED)
            self.assertEqual(len(record['rawTexts']), 2)
            self.assertNotIn(self.SECRET, record['finalPrompt'])
        self.assertEqual(prompt_module.read_payload(arms['no-memory']['finalPrompt'])['STRATEGY_MEMORY'], [])
        review = paired.review_section(arms, ctx, ROCKET, store)
        self.assertEqual(review['arms']['no-memory']['discardedExplanation']['rationale'], REFUSED)

        report = training.review_target(ctx['target'], model_review=False, rollouts=1, alternatives=0,
                                        paired_arms=arms, paired_ctx=ctx)
        self.assertEqual(report['stage1Blind']['discardedExplanation']['rationale'], REFUSED)
        self.assertEqual(report['paired']['arms']['memory']['explanationSource'], 'engine-evidence')
        # A case can be shown to the agent later, so the refused text must not enter it.
        self.assertNotIn(REFUSED, json.dumps(report['proposedCase'], default=str))
        self.assertIsNone(report['proposedCase']['rationale']['inferred'])

    def test_arms_correct_an_illegal_id_in_isolation_and_keep_raw_answers(self):
        illegal = answer(9999)
        _, _, arms, _ = self.run_arms(GOOD, before=(illegal,))
        for record in arms.values():
            self.assertEqual((record['status'], record['modelCalls']), ('answered', 2))
            self.assertEqual(record['invalidAnswers'][0]['rawText'], illegal)
            self.assertNotIn(self.SECRET, record['finalPrompt'])
        final = prompt_module.read_payload(arms['no-memory']['finalPrompt'])
        self.assertEqual(final['STRATEGY_MEMORY'], [])
        self.assertIn('legalActionIds', final['RETRIEVED']['invalidAnswer'])

        _, _, arms, _ = self.run_arms(GOOD, before=(illegal, 'no json'))
        for record in arms.values():
            self.assertEqual((record['status'], record['rawTexts']), ('invalid-output', [illegal, 'no json']))
            self.assertEqual(len(record['invalidAnswers']), 2)
            self.assertNotIn('choice', record)


if __name__ == '__main__':
    unittest.main()
