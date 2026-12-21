"""Remaining goal work and the needed pace (``llm_v2/pace.py``) and their place in both prompts.

Offline, no model call. Edge cases run on a small stand-in board with the engine's own
fields; parity runs ``tools.collect`` on a real level and compares the gameplay prompt
with the neutral blind arms.
"""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3.llm_v2 import pace, policy, tools
from agents.match3.llm_v2 import prompt as prompt_module
import llm_v2_paired as paired


class Board:
    """The engine fields that ``pace`` and ``goal_effects._layers`` read, on a 4x4 board."""

    def __init__(self, moves=5, **goals):
        self.height = self.size = 4
        self.obstacles = [[None] * 4 for _ in range(4)]
        self.obstacle_types = [[None] * 4 for _ in range(4)]
        self.grass = [[None] * 4 for _ in range(4)]
        self.chains = [[None] * 4 for _ in range(4)]
        self.uses_ivy, self.absent, self.curtain = False, set(), None
        self.columns, self.orb_groups, self.moves = {}, {}, moves
        self.goal_targets = {kind: remaining for kind, remaining in goals.items()}
        self.goal_cleared = {kind: 0 for kind in goals}

    def put(self, kind, r, c, layers=1):
        self.obstacles[r][c], self.obstacle_types[r][c] = layers, kind
        return self

    def covered(self, r, c):
        return (r, c) in self.absent or bool(self.curtain and not self.curtain['open'] and r in self.curtain['rows'])

    def obstacle_kind(self, r, c):
        return self.obstacle_types[r][c] or 'crate'

    def goals(self):
        return [{'type': k, 'target': t, 'cleared': self.goal_cleared[k]} for k, t in self.goal_targets.items() if t]


def goal(board, kind):
    return next(g for g in pace.measure(board)['goals'] if g['type'] == kind)


class Metrics(unittest.TestCase):
    def test_exact_work_counts_layers_and_divides_by_moves(self):
        board = Board(moves=5, crate=2).put('crate', 0, 0, 1).put('crate', 1, 1, 2)
        found = pace.measure(board)
        self.assertEqual(found['goals'], [{'type': 'crate', 'remaining': 2, 'hits': 3, 'perMove': 0.6}])
        self.assertEqual(found['total'], {'hits': 3, 'perMove': 0.6})

    def test_more_visible_units_than_needed_give_the_cheapest_as_a_lower_bound(self):
        board = Board(stone=2).put('stone', 0, 0, 3).put('stone', 0, 1, 1).put('stone', 0, 2, 2)
        self.assertEqual(goal(board, 'stone')['hitsAtLeast'], 3)
        self.assertNotIn('hits', goal(board, 'stone'))

    def test_unseen_units_add_at_least_one_hit_each(self):
        board = Board(crate=4).put('crate', 0, 0).put('crate', 0, 1)
        self.assertEqual(goal(board, 'crate')['hitsAtLeast'], 4)

    def test_a_closed_curtain_makes_the_total_a_lower_bound_but_absent_cells_do_not(self):
        board = Board(crate=1).put('crate', 0, 0)
        board.absent = {(3, 3)}
        self.assertEqual(goal(board, 'crate')['hits'], 1)
        board.curtain = {'open': False, 'rows': [3]}
        self.assertEqual(goal(board, 'crate')['hitsAtLeast'], 1)
        self.assertIn('hitsAtLeast', pace.measure(board)['total'])

    def test_a_column_group_is_one_unit_that_needs_one_hit_per_cell(self):
        board = Board(column=1)
        board.columns = {'a': [[0, 0], [1, 0], [2, 0]]}
        for r in range(3):
            board.put('column', r, 0)
        self.assertEqual(goal(board, 'column'), {'type': 'column', 'remaining': 1, 'hits': 3, 'perMove': 0.6})

    def test_a_curtained_orb_group_needs_one_opening_hit_for_the_whole_group(self):
        board = Board(**{'magic-orb': 4})
        board.orb_groups = {'g': [[0, 0], [0, 1], [1, 0], [1, 1]]}
        for r, c in board.orb_groups['g']:
            board.put('magic-orb', r, c, 2)
        self.assertEqual(goal(board, 'magic-orb')['hits'], 5)

    def test_chain_and_grass_follow_their_own_rules(self):
        board = Board(chain=1, grass=1)
        board.chains[0][0], board.grass[1][1] = 2, 2
        self.assertEqual((goal(board, 'chain')['hits'], goal(board, 'grass')['hits']), (1, 2))

    def test_old_boards_without_floor_or_cabinet_fields_keep_their_overlay(self):
        board = Board(ivy=1)
        board.uses_ivy, board.grass[0][0] = True, 1
        for field in ('overlay_goal', 'floor_goal', 'cabinets', 'item_goal'):
            self.assertFalse(hasattr(board, field))
        self.assertEqual(goal(board, 'ivy')['hits'], 1)

    def test_named_floor_and_cabinet_fields_are_read_when_present(self):
        board = Board(ice=1, chalice=3).put('cabinet', 2, 2, layers=3).put('cabinet', 2, 3, layers=3)
        board.floor_goal, board.grass[0][0] = 'ice', 2
        board.cabinets = {'a': [[2, 2], [2, 3]]}
        self.assertEqual(goal(board, 'ice')['hits'], 2)
        self.assertEqual(goal(board, 'chalice'), {'type': 'chalice', 'remaining': 3, 'hits': 3, 'perMove': 0.6})

    def test_owl_credit_per_hit_on_a_visible_birdhouse(self):
        board = Board(owl=3).put('birdhouse', 0, 0)
        self.assertEqual(goal(board, 'owl')['hits'], 3)

    def test_work_the_board_does_not_show_gives_units_only_and_no_total(self):
        board = Board(moves=4, turtle=2, crate=1).put('crate', 0, 0)
        found = pace.measure(board)
        self.assertEqual(goal(board, 'turtle'), {'type': 'turtle', 'remaining': 2, 'perMove': 0.5})
        self.assertNotIn('total', found)

    def test_no_moves_left_and_finished_goals(self):
        board = Board(moves=0, crate=1).put('crate', 0, 0)
        self.assertIsNone(goal(board, 'crate')['perMove'])
        board.goal_cleared['crate'] = 1
        self.assertEqual(pace.measure(board)['goals'], [])


class Prompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Match3('pilot')
        cls.env.reset('pace-parity')
        cls.evidence = tools.collect(cls.env, policy.load_parameters())

    def test_gameplay_and_blind_arms_carry_the_same_pace(self):
        gameplay = prompt_module.payload(self.evidence, [], 'rules', rounds_left=1, items_per_round=2)
        neutral = paired.neutral_base(self.env, self.evidence)
        self.assertEqual(gameplay['PACE'], neutral['PACE'])
        self.assertEqual(gameplay['PACE']['movesLeft'], self.env.moves)
        self.assertEqual(gameplay['PACE'], {**pace.measure(self.env), 'legend': pace.LEGEND})
        for body in (gameplay, neutral):
            keys = list(body)
            self.assertLess(keys.index('PACE'), keys.index('ACTIONS'))
        restricted = paired.restricted_context({'base': neutral, 'evidence': self.evidence, 'texts': []}, [0])
        self.assertEqual(restricted['base']['PACE'], neutral['PACE'])  # board-level: no action id in it

    def test_the_legend_keeps_examples_illustrative_and_odds_grounded(self):
        for phrase in ('only as an illustration, never a threshold', 'about 3 moves', 'same horizon',
                       'share of the remaining work', 'stated probabilities', 'Do not invent the odds of a whole plan',
                       'counted once'):
            self.assertIn(phrase, pace.LEGEND)
        self.assertNotIn('guarantee', pace.LEGEND.lower())


if __name__ == '__main__':
    unittest.main()
