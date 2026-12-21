"""Tactical evidence: what a move opens, keeps, breaks and risks, for the V2 player.

Two Locked Aqueduct positions are written out here; no game log is read. In the first a
swap makes a propeller, keeps another and opens an XX.XX shape that still needs a tile.
In the second propeller+TNT carries the TNT to a random target while the TNT alone
surely breaks the stone.
"""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from agents.match3 import tactical
from agents.match3.helpers import Match3Features
from agents.match3.llm_v2 import policy, tactics, tools
from agents.match3.llm_v2 import prompt as prompt_module
import llm_v2_paired as paired

# Digits are tile colours, V a vase, S the stone, '.' no cell.
PREPARE = {'rows': ('..44240..', '.0402144.', '041404004', '122112122', 'V00102404', '..44S41..', '.021.002.',
                    '0212.041V', 'VV02.VVVV'),
           'ivy': ((4, 0), (6, 7), (7, 6), (7, 7), (8, 0), (8, 8)), 'specials': {(7, 2): 'propeller'}, 'stone': 2,
           'cleared': {'vase': 10, 'ivy': 18, 'crate': 8, 'stone': 0}, 'moves': 7}
RELOCATE = {'rows': ('..21240..', '.0142144.', '002404004', '121012122', 'V04402404', '..11S41..', '.221.002.',
                     '0204.041V', 'V041.VVVV'),
            'ivy': ((4, 0), (6, 7), (7, 6), (7, 7), (8, 8)), 'specials': {(3, 2): 'propeller', (4, 2): 'bomb'},
            'stone': 1, 'cleared': {'vase': 11, 'ivy': 19, 'crate': 8, 'stone': 0}, 'moves': 5}
OPEN_SHAPE = {'type': 'swap', 'from': [1, 3], 'to': [2, 3]}
FIRE_PROPELLER = {'type': 'activate', 'at': [7, 2]}
COMBINE = {'type': 'swap', 'from': [3, 2], 'to': [4, 2]}
FIRE_TNT = {'type': 'activate', 'at': [4, 2]}


def position(spec, seed='tactical-001'):
    env = Match3('locked-aqueduct')
    env.reset(seed)
    items = {'V': (1, 'vase'), 'S': (spec['stone'], 'stone')}
    for r, row in enumerate(spec['rows']):
        for c, code in enumerate(row):
            assert ((r, c) in env.absent) == (code == '.')
            env.board[r][c] = int(code) if code.isdigit() else None
            env.obstacles[r][c], env.obstacle_types[r][c] = items.get(code, (None, None))
            env.specials[r][c] = spec['specials'].get((r, c))
            env.chains[r][c] = None
            env.grass[r][c] = 1 if (r, c) in spec['ivy'] else None
    env.goal_cleared.update(spec['cleared'])
    env.crates_cleared, env.moves = spec['cleared']['crate'], spec['moves']
    return env


def evidence(env, action):
    return Match3Features(env).tactical_evidence(action)


def shape_at(views, gap):
    return next((view for view in views if view['gap'] == gap), None)


class OpensAndKeeps(unittest.TestCase):
    def setUp(self):
        self.env = position(PREPARE)

    def test_creation_keeps_the_ready_propeller_and_opens_a_conditional_shape(self):
        found = evidence(self.env, OPEN_SHAPE)
        self.assertEqual((found['settledBoard'], found['randomTargets']), ('known', None))
        self.assertIn({'type': 'propeller', 'at': [1, 3], 'source': 'move'}, found['specials']['creates'])
        self.assertEqual(found['specials']['keeps'], [{'type': 'propeller', 'from': [7, 2], 'at': [7, 2]}])
        self.assertEqual((found['specials']['uses'], found['specials']['atRisk']), ([], []))
        shape = shape_at(found['shapes']['opens'], [2, 5])
        self.assertEqual((shape['colour'], shape['cells']), (0, [[2, 3], [2, 4], [2, 6], [2, 7]]))
        # No colour-0 tile is beside the gap: the shape is open, the light ball is not promised.
        self.assertEqual((shape['status'], shape['needsAt'], shape['movesNeeded']), ('needsTile', [[1, 5], [3, 5]], 3))

    def test_status_is_ready_with_a_visible_donor_and_refill_with_an_unknown_one(self):
        self.env.board[1][5] = 0
        shape = shape_at(evidence(self.env, OPEN_SHAPE)['shapes']['opens'], [2, 5])
        self.assertEqual((shape['status'], shape['needsAt'], shape['movesNeeded']), ('ready', [[1, 5]], 2))
        self.env.swap([1, 3], [2, 3])
        self.env.board[1][5] = -7  # an unknown refill of the projection
        views = [shape['view'] for shape in tactical._shapes(self.env).values()]
        self.assertEqual((shape_at(views, [2, 5])['status'], shape_at(views, [2, 5])['needsAt']), ('refill', [[1, 5]]))

    def test_shape_changes_tell_opened_broken_and_moved_apart(self):
        def shape(tiles, status):
            return {'tiles': frozenset(tiles), 'view': {'status': status}}
        fallen = tactical._compare_shapes({'a': shape('wxyz', 'ready')}, {'b': shape('wxyz', 'ready')})
        self.assertEqual(fallen, ({}, {}), 'a shape that fell as a whole is kept')
        opened, broken = tactical._compare_shapes({'a': shape('wxyz', 'needsTile')}, {'a': shape('wxyz', 'ready')})
        self.assertEqual((opened['a']['was'], broken), ('needsTile', {}))
        opened, broken = tactical._compare_shapes({'a': shape('wxyz', 'ready')}, {'a': shape('wxyz', 'needsTile')})
        self.assertEqual((opened, broken['a']['now']), ({}, 'needsTile'))
        self.assertEqual(list(tactical._compare_shapes({'a': shape('wxyz', 'ready')}, {})[1]), ['a'])

    def test_firing_now_consumes_the_propeller_for_a_random_single_item(self):
        found = evidence(self.env, FIRE_PROPELLER)
        self.assertEqual(found['specials']['uses'], [{'type': 'propeller', 'from': [7, 2]}])
        self.assertEqual(found['specials']['keeps'], [])
        random = found['randomTargets']
        self.assertEqual((random['targets'], random['units']), (12, [0, 1]))
        self.assertEqual(random['creditIn'], {'vase': 5, 'ivy': 6})
        self.assertEqual(len(random['outcomes']), 12)
        stone = next(goal for goal in found['blastOnlyGoals'] if goal['type'] == 'stone')
        self.assertEqual((stone['openIn'], stone['of']), (12, 12), 'one hit does not finish a two-layer stone')


class RandomTargets(unittest.TestCase):
    def setUp(self):
        self.env = position(RELOCATE)

    def test_relocated_tnt_reports_the_complete_target_distribution(self):
        found = evidence(self.env, COMBINE)
        self.assertEqual([s['type'] for s in found['specials']['uses']], ['propeller', 'bomb'])
        random = found['randomTargets']
        self.assertEqual((random['status'], random['targets'], random['expectedIs']), ('enumerated', 11, 'average'))
        self.assertEqual(random['creditIn']['stone'], 2)
        self.assertEqual(random['units'], [1, 9])
        self.assertEqual(random['expected'], {'vase': 2.73, 'ivy': 3.0, 'stone': 0.18})
        by_target = {tuple(item['target']): item['goalDelta'] for item in random['outcomes']}
        self.assertEqual(by_target[5, 4], {'ivy': 1, 'stone': 1})
        self.assertEqual(by_target[7, 6], {'vase': 4, 'ivy': 4, 'stone': 1})
        self.assertEqual(by_target[4, 0], {'ivy': 1})

    def test_direct_tnt_surely_breaks_the_stone_and_the_combination_does_not(self):
        sensor = Match3Features(self.env)
        self.assertEqual(sensor.goal_effect(FIRE_TNT)['firstWave']['goalDelta']['stone'], 1)
        direct, combined = sensor.tactical_evidence(FIRE_TNT), sensor.tactical_evidence(COMBINE)
        self.assertEqual(direct['randomTargets']['creditIn']['stone'], direct['randomTargets']['targets'])
        self.assertEqual(direct['blastOnlyGoals'], [])
        self.assertEqual(sensor.goal_effect(COMBINE)['firstWave']['goalDelta']['stone'], 0)
        [stone] = combined['blastOnlyGoals']
        self.assertEqual((stone['type'], stone['openIn'], stone['of']), ('stone', 9, 11))
        self.assertEqual(sum(stone['means'].values()), 9)
        self.assertFalse({'ready', 'chance'} & set(stone['means']), 'both specials are gone')

    def test_several_draws_are_not_enumerated(self):
        self.env.specials[4][2] = 'propeller'
        found = evidence(self.env, COMBINE)
        self.assertEqual((found['randomTargets']['status'], found['randomTargets']['draws']), ('not-enumerated', 3))
        self.assertEqual((found['settledBoard'], found['blastOnlyGoals']), ('unknown', None))
        self.assertEqual(len(found['specials']['uses']), 2)
        self.assertEqual(tactics.compact(found)['random'], {'notMeasured': '3 random draws'})


class BlastOnlyMeans(unittest.TestCase):
    def setUp(self):
        self.env = position(RELOCATE)
        self.stone = tactical._blast_only(self.env)['stone']

    def means(self, moves_after=3):
        return tactical._means(self.env, self.stone, moves_after)[0]

    def test_ready_special_needs_a_move_and_a_clear_path_to_the_layer(self):
        self.assertEqual(self.means(), 'ready')
        self.assertEqual(self.means(moves_after=0), 'none')
        self.env.grass[5][4] = 1  # the overlay takes the first blast
        self.assertEqual(tactical._blast_only(self.env)['stone'], set())

    def test_propeller_alone_is_only_a_chance(self):
        self.env.specials[4][2] = None
        self.assertEqual(self.means(moves_after=1), 'chance')
        self.env.specials[3][2] = None
        self.assertEqual(self.means(moves_after=1), 'none')

    def test_creation_filter_finds_what_the_full_search_finds(self):
        for name in ('pilot', 'locked-aqueduct', 'royal-kingdom-48'):
            for seed in range(3):
                env = Match3(name)
                env.reset(f'tactical-creation-{seed}')
                for kind, cells in tactical._blast_only(env).items():
                    targets = {divmod(i, env.size) for i in cells}
                    found = any(targets & set(map(tuple, item['goalTargets']))
                                for item in tactical.creation_opportunities(env))
                    self.assertEqual(bool(tactical._creation_hit(env, cells)), found, (name, seed, kind))
                self.assertNotIn('legal_actions', vars(env))


class SafeAndBounded(unittest.TestCase):
    def test_game_and_rng_are_untouched_and_the_seed_never_matters(self):
        for spec, actions in ((PREPARE, (OPEN_SHAPE, FIRE_PROPELLER)), (RELOCATE, (COMBINE, FIRE_TNT))):
            one, two = position(spec, 'tactical-001'), position(spec, 'another-future')
            before, rng = one.observe(), one.rng.getstate()
            for action in actions:
                self.assertEqual(evidence(one, action), evidence(two, action))
            self.assertEqual((one.observe(), one.rng.getstate()), (before, rng))

    def test_cost_is_one_engine_step_per_target_and_nothing_is_rolled_out(self):
        sensor = Match3Features(position(PREPARE))
        step = Match3.step
        with patch.object(Match3, 'step', autospec=True, side_effect=step) as steps, \
                patch.object(Match3Features, 'rationale_transition', side_effect=AssertionError('rollout')):
            sensor.tactical_evidence(OPEN_SHAPE)
            self.assertEqual(steps.call_count, 1)
            sensor.tactical_evidence(FIRE_PROPELLER)
            self.assertEqual(steps.call_count, 1 + 1 + 12)
            sensor.tactical_evidence(FIRE_PROPELLER)
            self.assertEqual(steps.call_count, 14, 'cached')

    def test_too_many_targets_and_hidden_cells_are_explicit(self):
        with patch.object(tactical, 'MAX_TARGETS', 5):
            found = evidence(position(RELOCATE), COMBINE)
        self.assertEqual(found['randomTargets'], {'status': 'not-enumerated', 'draws': 1, 'targets': 11})
        self.assertEqual(tactics.compact(found)['random'], {'notMeasured': '11 possible targets'})
        env = Match3('curtain-garden')
        env.reset('tactical-001')
        hidden = evidence(env, env.legal_actions()[0])
        self.assertEqual((hidden['supported'], hidden['missingInput']), (False, 'hidden-curtain-cells'))
        with self.assertRaises(ValueError):
            evidence(position(PREPARE), {'type': 'swap', 'from': [0, 0], 'to': [0, 1]})


class PlayerAndReviewViews(unittest.TestCase):
    def view(self, spec):
        env = position(spec)
        payload = prompt_module.read_payload(policy.build_prompt(env)['prompt'])
        legal = env.legal_actions()
        return payload, {json.dumps(legal[item['actionId']]): item for item in payload['TACTICS']['moves']}

    def test_first_prompt_shows_the_preparation(self):
        payload, moves = self.view(PREPARE)
        self.assertLess(list(payload).index('ACTIONS'), list(payload).index('TACTICS'))
        item = moves[json.dumps(OPEN_SHAPE)]
        self.assertIn('propeller@1,3', item['creates'])
        self.assertEqual(item['keeps'], ['propeller@7,2'])
        self.assertIn({'colour': 0, 'gap': [2, 5], 'status': 'needsTile', 'needsAt': [[1, 5], [3, 5]]}, item['opens'])
        self.assertEqual(item['goalNow'], {})
        self.assertTrue(any('propeller@7,2' in other.get('fires', ()) for other in moves.values()), 'firing it now')

    def test_first_prompt_puts_the_chance_next_to_the_guarantee(self):
        _, moves = self.view(RELOCATE)
        combined, direct = moves[json.dumps(COMBINE)], moves[json.dumps(FIRE_TNT)]
        self.assertEqual((combined['goalNowAtLeast'], combined['random']['creditIn']['stone']), ({}, '2/11'))
        self.assertEqual(combined['blastOnly']['stone']['openIn'], '9/11')
        self.assertEqual((direct['goalNowAtLeast']['stone'], direct.get('blastOnly')), (1, None))

    def test_views_are_bounded_and_details_are_on_demand(self):
        for spec in (PREPARE, RELOCATE):
            env = position(spec)
            built = tools.collect(env, policy.load_parameters())
            view = tools.tactics_view(built)['TACTICS']
            self.assertLessEqual(len(view['moves']), tactics.MAX_TACTICS)
            for item in view['moves']:
                self.assertLess(len(json.dumps(item)), 900)
                self.assertNotIn('outcomes', json.dumps(item))
            ids = [item['actionId'] for item in view['moves']]
            self.assertEqual(ids, sorted(ids), 'scan order')
            short = tools.tactics_view(built, limit=2)['TACTICS']
            kept = [item['actionId'] for item in short['moves']]
            self.assertEqual((len(kept), short['omittedNote']), (2, tactics.OMITTED_NOTE))
            self.assertEqual(sorted(kept + short['omitted']), sorted(ids + view.get('omitted', [])),
                             'every consequential move is shown or named')
            for index in range(len(built['rows'])):
                detail = tools.action_detail(built, index)['tactics']
                json.dumps(detail)
                self.assertLessEqual(len((detail['randomTargets'] or {}).get('outcomes', ())), tactical.MAX_OUTCOMES)
                self.assertLessEqual(len(detail['shapes']['opens']), tactical.MAX_SHAPES)

    def test_coverage_ignores_scores_and_takes_each_kind_in_scan_order(self):
        built = tools.collect(position(RELOCATE), policy.load_parameters())
        plain = tactics.select(built, limit=4)
        for row in built['rows']:
            row['score'] = -row['score']
        built['candidateOrder'] = []
        self.assertEqual(tactics.select(built, limit=4), plain)
        combine = next(i for i, row in enumerate(built['rows']) if row['action'] == COMBINE)
        self.assertIn(combine, plain[0])
        self.assertIn(0, plain[0], 'the first use of a special in scan order')

    def test_unmeasurable_moves_are_named_not_hidden(self):
        env = Match3('curtain-garden')
        env.reset('tactical-001')
        view = tools.tactics_view(tools.collect(env, policy.load_parameters()))
        self.assertEqual(view, {'TACTICS': {'omitted': 'all', 'omittedNote': tactics.OMITTED_NOTE}})

    def test_an_opening_without_enough_moves_is_not_offered(self):
        env = position(PREPARE)
        env.moves = 3  # two moves after this one, the shape needs three
        self.assertNotIn('opens', tactics.compact(evidence(env, OPEN_SHAPE)))

    def test_collect_does_not_pay_for_it(self):
        with patch.object(Match3Features, 'tactical_evidence', side_effect=AssertionError('lazy')):
            tools.collect(position(PREPARE), policy.load_parameters())

    def test_blind_review_arms_get_the_same_facts_and_the_legend_is_no_leak(self):
        env = position(RELOCATE)
        built = tools.collect(env, policy.load_parameters())
        base = paired.neutral_base(env, built)
        self.assertEqual(base['TACTICS'], tools.tactics_view(built)['TACTICS'])
        text = paired.make_render(base)(built, [], rounds_left=0, items_per_round=0, retrieved=None)
        self.assertIn(tactics.LEGEND, text)
        self.assertEqual(paired.blinding_problems(text, [('rationale', 'random propeller target')]), [])


if __name__ == '__main__':
    unittest.main()
