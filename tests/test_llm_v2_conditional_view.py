"""Conditional tool findings in the Player's initial view (offline, no model call).

One activated tool reports three conditional findings per move (a justified chance, an
unknown one and a bare number). Covered: summaries sit on their own action ids in scan
order, also for moves outside the internal shortlist, bounded per action and per prompt;
condition, missing, probability and basis are shown, a bare number becomes unknown; the
measured fields are unchanged; the neutral blind arms show the same; and blocked action
ids lose their findings without spending the bound.
"""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / 'scripts', ROOT / 'tests'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import activated, plugins, policy, tools
from agents.match3.llm_v2 import prompt as prompt_module
import llm_v2_paired as paired
from test_llm_v2_author_access import board

NAME = 'conditional_colour_probe'
BASIS = '1/5: one specified refill cell, colour uniform over 5 tile colours, cascades ignored'
SOURCE = ('def detect(context):\n'
          '    facts = context.get("postFall") or {}\n'
          '    if not facts.get("supported"):\n'
          '        return []\n'
          '    return [{"type": "needs-colour", "position": [0, 0], "condition": "a colour-2 tile lands at [0, 1]", '
          '"missing": {"colour": 2, "cell": [0, 1]}, "probability": 0.2, '
          '"probabilityBasis": "' + BASIS + '"},\n'
          '            {"type": "needs-follow-up", "position": [1, 1], "condition": "the blocker at [1, 2] is gone", '
          '"probability": None, "probabilityBasis": "unknown"},\n'
          '            {"type": "bare-number", "position": [2, 2], "condition": "x", "probability": 0.9}]\n')
CONDITIONAL_KEYS = ('conditional', 'conditionalMore')


def tool_set():
    entry = {'name': NAME, 'sourceFingerprint': plugins.source_fingerprint(SOURCE), 'description': 'Test tool.',
             'applicability': 'Any move with known post-fall facts.', 'readsPostFall': plugins.reads_post_fall(SOURCE)}
    entry['sourceFile'] = f'sources/{activated.source_name(entry)}'
    return activated.build([entry], {NAME: SOURCE})


def measured(actions):
    return [{k: v for k, v in a.items() if k not in CONDITIONAL_KEYS + ('detectorFindings',)} for a in actions]


class ConditionalView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parameters = policy.load_parameters()
        cls.env = board()
        cls.plain = tools.collect(cls.env, parameters)
        cls.evidence = tools.collect(cls.env, parameters, active_tools=tool_set())
        cls.fired = [i for i, row in enumerate(cls.evidence['rows'])
                     if (row['detectors'].get(NAME) or {}).get('opportunities')]

    def test_findings_sit_on_their_actions_bounded_and_unranked(self):
        self.assertTrue(self.fired)
        actions = tools.all_actions_view(self.evidence)
        shown = [a['actionId'] for a in actions if a.get('conditional')]
        budget = tools.MAX_CONDITIONAL_TOTAL // tools.MAX_CONDITIONAL_PER_ACTION
        # Scan order over ALL actions: neither the internal shortlist nor any value decides what is shown.
        self.assertEqual(shown, self.fired[:budget])
        total = sum(len(a.get('conditional', [])) for a in actions)
        self.assertLessEqual(total, tools.MAX_CONDITIONAL_TOTAL)
        first = actions[self.fired[0]]
        self.assertEqual(first['conditionalMore'], 1)
        justified, unknown = first['conditional']
        self.assertEqual(justified, {'tool': NAME, 'type': 'needs-colour', 'position': [0, 0],
                                     'condition': 'a colour-2 tile lands at [0, 1]',
                                     'missing': {'colour': 2, 'cell': [0, 1]}, 'probability': 0.2,
                                     'probabilityBasis': BASIS})
        self.assertEqual((unknown['probability'], unknown['probabilityBasis']), (None, 'unknown'))
        for index in self.fired[budget:]:
            self.assertNotIn('conditional', actions[index])
            self.assertEqual(actions[index]['conditionalMore'], 3)
        self.assertEqual(measured(actions), measured(tools.all_actions_view(self.plain)))

    def test_a_bare_number_is_shown_as_unknown(self):
        summary = tools._conditional_summary(NAME, {'type': 'x', 'condition': 'c', 'probability': 0.9})
        self.assertEqual((summary['probability'], summary['probabilityBasis']), (None, 'unknown'))

    def test_the_prompt_carries_the_legend_only_with_findings(self):
        body = prompt_module.payload(self.evidence, [], 'rules', rounds_left=1, items_per_round=2)
        self.assertEqual(body['CONDITIONAL'], tools.CONDITIONAL_LEGEND)
        self.assertNotIn('CONDITIONAL', prompt_module.payload(self.plain, [], 'rules', rounds_left=1,
                                                              items_per_round=2))
        text = prompt_module.render(body)
        shown = json.dumps([a[k] for a in body['ACTIONS'] for k in CONDITIONAL_KEYS if k in a]).lower()
        for word in ('best', 'rank', 'score', 'case', 'strateg'):
            self.assertNotIn(word, shown)
        self.assertIn('"probabilityBasis":"unknown"', text)

    def test_neutral_arms_match_and_blocked_actions_lose_their_findings(self):
        base = paired.neutral_base(self.env, self.evidence)
        conditional = {a['actionId']: {k: a[k] for k in CONDITIONAL_KEYS if k in a}
                       for a in tools.all_actions_view(self.evidence)}
        self.assertEqual({a['actionId']: {k: a[k] for k in CONDITIONAL_KEYS if k in a} for a in base['ACTIONS']},
                         conditional)
        self.assertEqual(base['CONDITIONAL'], tools.CONDITIONAL_LEGEND)
        blocked = self.fired[:2]
        restricted = paired.restricted_context({'base': base, 'evidence': self.evidence, 'texts': []}, blocked)
        actions = restricted['base']['ACTIONS']
        self.assertFalse({a['actionId'] for a in actions} & set(blocked))
        budget = tools.MAX_CONDITIONAL_TOTAL // tools.MAX_CONDITIONAL_PER_ACTION
        self.assertEqual([a['actionId'] for a in actions if a.get('conditional')], self.fired[2:2 + budget])
        self.assertNotIn('conditional', json.dumps(restricted['base']['UNAVAILABLE']))
        only_blocked = paired.restricted_context({'base': base, 'evidence': self.evidence, 'texts': []},
                                                 self.fired)
        self.assertNotIn('CONDITIONAL', only_blocked['base'])


if __name__ == '__main__':
    unittest.main()
