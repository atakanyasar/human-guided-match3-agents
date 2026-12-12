"""The mechanics-only baseline: what its prompt holds, its correction budget and its game log. Offline."""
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
from agents.match3.llm_v2 import policy, tools
from agents.match3.llm_v2 import prompt as prompt_module
import llm_mechanics_only as baseline
import llm_v2_paired as paired
import llm_v2_states as states
import play_llm_v2

LEVEL = 'double-passage'


def answer(action_id, rationale='It clears 99 vases.'):
    return json.dumps({'actionId': action_id, 'rationale': rationale})


class Model:
    def __init__(self, *texts):
        self.texts, self.prompts = texts, []

    def config(self):
        return {'adapter': 'fake', 'model': 'fake-baseline', 'timeoutSeconds': 1, 'effort': 'low'}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        return {'text': self.texts[min(len(self.prompts), len(self.texts)) - 1], 'model': 'fake-baseline',
                'durationMs': 1, 'cliDurationMs': None, 'costUsd': None, 'raw': {}}


def fresh(level=LEVEL):
    env = Match3(level)
    env.reset('baseline-001')
    return env


class Prompt(unittest.TestCase):
    def test_payload_holds_only_rules_board_and_unranked_actions(self):
        env = fresh()
        body = prompt_module.read_payload(baseline.render(baseline.payload(env, env.legal_actions())))
        self.assertEqual(set(body), {'MECHANICS', 'ITEMS', 'TILE_COLORS', 'GOALS', 'MOVES_LEFT', 'BOARD', 'ACTIONS'})
        self.assertEqual(body['ACTIONS'], [{'actionId': i, 'action': a} for i, a in enumerate(env.legal_actions())])
        self.assertEqual((body['GOALS'], body['MOVES_LEFT']), (env.goals(), env.moves))
        self.assertEqual(body['BOARD'][4].split()[0], 'crate:2')

    def test_item_rules_follow_the_level(self):
        for level, expected in ((LEVEL, {'crate', 'vase', 'ivy'}),
                                ('royal-kingdom-69', {'crate', 'lantern', 'birdhouse', 'ivy'}),
                                ('royal-kingdom-64', {'column', 'lantern', 'turtle'}),
                                ('royal-kingdom-48', {'vase', 'ivy', 'magic-orb'}),
                                ('curtain-garden', {'crate', 'stone', 'grass', 'chain', 'curtain'})):
            with self.subTest(level=level):
                env = fresh(level)
                self.assertEqual({text.split(':')[0].split(' ')[0]
                                  for text in baseline.item_rules(env, env.observe())}, expected)


class Decision(unittest.TestCase):
    def test_no_v2_evidence_is_computed_and_the_reason_is_kept_as_written(self):
        env = fresh()
        with patch.object(tools, 'collect', side_effect=AssertionError('no V2 evidence')), \
                patch.object(policy, '_stores', side_effect=AssertionError('no memory')):
            decision = baseline.decide(env, model=Model(answer(1)))
        self.assertEqual(decision['action'], env.legal_actions()[1])
        self.assertEqual((decision['rationale'], decision['claimVerification'], decision['modelCalls']),
                         ('It clears 99 vases.', None, 1))

    def test_unusable_answers_share_the_v2_call_budget(self):
        env = fresh()
        budget = paired.needed_calls(policy.load_parameters())
        for bad in (answer(9999), 'no json', answer(0, ' '), json.dumps({'actionId': True, 'rationale': 'x'})):
            with self.subTest(bad=bad):
                model = Model(bad, answer(0))
                decision = baseline.decide(env, model=model)
                self.assertEqual((decision['actionId'], len(model.prompts)), (0, 2))
                self.assertEqual(decision['invalidAnswers'][0]['rawText'], bad)
                notice = prompt_module.read_payload(model.prompts[1])['INVALID_ANSWER']
                self.assertEqual(notice['legalActionIds'], list(range(len(env.legal_actions()))))

                model = Model(bad)
                with self.assertRaises(ValueError) as caught:
                    baseline.decide(env, model=model)
                self.assertEqual(len(model.prompts), budget)
                self.assertEqual(caught.exception.decisionRecord['rawTexts'], [bad] * budget)


class GameLog(unittest.TestCase):
    def play(self, model, **options):
        with TemporaryDirectory() as directory:
            root, summary = play_llm_v2.run_game(model, level=LEVEL, seed='baseline-game', max_decisions=2,
                                                 move_limit=5, output=Path(directory) / 'game', **options)
            steps = [json.loads(p.read_text()) for p in sorted(root.glob('0*.json'))]
            target = states.from_game_log(root, len(steps) - 1) if steps else None
            return json.loads((root / 'config.json').read_text()), summary, steps, target

    def test_log_has_the_v2_format_and_can_be_replayed(self):
        config, summary, steps, target = self.play(Model(answer(0)), mechanics_only=True)
        self.assertEqual((config['policyId'], config['memory'], summary['policyId'], summary['memory']),
                         (baseline.POLICY_ID, None, baseline.POLICY_ID, None))
        self.assertEqual((summary['stopped'], summary['decisionsMade']), (None, 2))
        self.assertEqual(steps[1]['after']['moves'], 3)
        self.assertEqual(target.recorded_rationale['text'], 'It clears 99 vases.')

        config, _, v2_steps, _ = self.play(Model(answer(0, 'Best move here.')))
        self.assertEqual(config['policyId'], policy.POLICY_ID, 'the default player is unchanged')
        self.assertIsNotNone(config['memory'])
        self.assertEqual(set(steps[0]), set(v2_steps[0]))

    def test_refused_answers_stop_the_game_without_a_move(self):
        _, summary, steps, _ = self.play(Model(answer(9999)), mechanics_only=True)
        self.assertEqual((steps, summary['stopped']['reason']), ([], 'invalid-decision'))
        self.assertEqual(summary['stopped']['rawTexts'], [answer(9999)] * 2)

    def test_memory_is_refused(self):
        with self.assertRaises(ValueError):
            self.play(Model(answer(0)), mechanics_only=True, memory='baseline')


if __name__ == '__main__':
    unittest.main()
