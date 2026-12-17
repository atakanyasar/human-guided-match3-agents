"""Conditional probability / opportunity measurements from the Tool Author (offline, no model call).

Covered: both Tool Author prompts carry the shared conditional guidance (visible
prerequisites, hypothetical missing colour/cell, a number only with a stated basis, else
null with an unknown basis, never full-plan success, measured fields kept apart); and
activation accepts a justified or explicitly unknown chance but refuses a bare number.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / 'scripts', ROOT / 'tests'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import activated
import llm_v2_activation as activation
import llm_v2_tool_author as tool_author
from test_llm_v2_author_access import SOURCE
from test_llm_v2_auto_activation import ActivationBase

BASIS = '1/5: one specified refill cell, colour drawn uniformly from 5 tile colours, cascades ignored'


def conditional_source(fields):
    """A postFall detector that reports one conditional finding with ``fields``."""
    body = SOURCE.split('def detect')[0]
    return (body + 'def detect(context):\n'
            '    if not (context.get("postFall") or {}).get("supported"):\n'
            '        return []\n'
            '    return [{"type": "rocket-needs-colour", "position": [0, 0], "condition": "a colour-2 tile lands at '
            '[0, 1]", "missing": {"colour": 2, "cell": [0, 1]}, ' + fields + '}]\n')


class Guidance(unittest.TestCase):
    def test_both_author_prompts_ask_for_conditional_measurements(self):
        guidance = tool_author.CONDITIONAL_GUIDANCE
        for task in (tool_author.TASK, tool_author.EPISODE_TASK):
            self.assertIn(guidance, task)
            self.assertIn('refill colours as known facts', task)  # unsupported only when treated as a known fact
        for phrase in ('visible prerequisites', 'missing piece', '1/k', 'null', tool_author.UNKNOWN_BASIS,
                       'never of the whole plan', 'measured facts', "engine's own 'certainty'"):
            self.assertIn(phrase, guidance)
        for field in tool_author.CONDITIONAL_FIELDS:
            self.assertIn(f"'{field}'", guidance)
        self.assertIn('never reads or guesses a seeded future', tool_author.LINK_GUIDANCE)


class ProbabilityContract(unittest.TestCase):
    def test_a_number_needs_a_basis_and_unknown_is_null(self):
        ok = [{'type': 'x', 'probability': 0.2, 'probabilityBasis': BASIS},
              {'type': 'x', 'probability': None, 'probabilityBasis': 'unknown'},
              {'type': 'x', 'probabilityBasis': 'unknown'}, {'type': 'x', 'goalReach': 3}]
        self.assertEqual(activation._probability_problems(ok), [])
        bad = {'no basis': [{'probability': 0.2}],
               'unknown basis with a number': [{'probability': 0.2, 'probabilityBasis': 'unknown'}],
               'out of range': [{'probability': 1.5, 'probabilityBasis': BASIS}],
               'boolean': [{'probability': True, 'probabilityBasis': BASIS}],
               'text': [{'probability': 'likely', 'probabilityBasis': BASIS}],
               'nested chance': [{'type': 'x', 'missing': {'refillChance': 0.4}}]}
        for label, found in bad.items():
            with self.subTest(label):
                self.assertTrue(activation._probability_problems(found))


class Activation(ActivationBase):
    def decide(self, label, fields):
        with patch.object(activated, 'MAX_LINES', 5000):
            [decision] = self.review(self.draft(label, source=conditional_source(fields)))
        return decision

    def test_justified_or_unknown_chances_activate(self):
        for label, fields in (('justified', f'"probability": 0.2, "probabilityBasis": "{BASIS}"'),
                              ('unknown', '"probability": None, "probabilityBasis": "unknown"')):
            with self.subTest(label):
                decision = self.decide(label, fields)
                self.assertEqual(decision['outcome'], 'activated', decision)

    def test_an_unjustified_number_is_refused(self):
        for label, fields in (('bare', '"probability": 0.2'),
                              ('unknown_number', '"probability": 0.2, "probabilityBasis": "unknown"')):
            with self.subTest(label):
                decision = self.decide(label, fields)
                self.assertEqual((decision['outcome'], decision.get('stage')), ('refused', 'worker'), decision)


if __name__ == '__main__':
    unittest.main()
