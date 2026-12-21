"""User layout Chalice Terrace: layout, cabinet groups, floor overlay beneath metal boxes, evidence and UI."""
from copy import deepcopy
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from level_loader import configure, read_reference
from match3 import Match3
from recording import compact_observation
from agents.match3.helpers import Match3Features
from agents.match3.llm_v2 import pace
from agents.match3.registry import create_agent
import evaluate

LEVEL = 'chalice-terrace'
ROWS = ('...RBBYGY', '...BBGRGB', '...BGRGYY', 'CCCCCCBRG', 'CAAAACRRG', 'CAAAACRGY',
        'AAAAAA...', 'AAAAAA...', 'DAAAAD...', 'DAAAAD...', 'DDDDDD...')
ANCHORS = ((4, 1), (4, 3), (6, 0), (6, 2), (6, 4), (8, 1), (8, 3))
COLORS = {'R': 0, 'Y': 1, 'G': 2, 'B': 4}
ITEMS = {'C': ('crate', 1), 'A': ('cabinet', 10), 'D': ('stone', 1)}
GOALS = {'stone': 10, 'chalice': 70, 'crate': 10, 'ice': 10}
R, Y, G, B = 0, 1, 2, 4


def swap(a, b):
    return {'type': 'swap', 'from': a, 'to': b}


def fresh(seed, *, frozen=False, rules_version=None):
    env = Match3(LEVEL, rules_version=rules_version)
    env.reset(seed)
    if frozen:  # no gravity/refill: one deterministic wave per move
        env.gravity = lambda: None
    return env


def cabinet(env, anchor):
    """Remaining chalices of the cabinet whose top-left cell is ``anchor`` (None once removed)."""
    group = next((cells for cells in env.cabinets.values() if cells[0] == list(anchor)), None)
    if group is None:
        return None
    counts = {env.obstacles[r][c] for r, c in group}
    assert len(counts) == 1, 'every cell of a cabinet stores the same count'
    return counts.pop()


def open_row_three(env):
    """Replace the six top crates with tiles; swapping [2,3]-[3,3] then matches red at [3,1..3]."""
    for c, color in enumerate((Y, R, R, G, Y, B)):
        env.obstacles[3][c] = env.obstacle_types[3][c] = None
        env.board[3][c] = color
    env.board[2][3] = R
    return swap([2, 3], [3, 3])


def place(env, r, c, special, color=R):
    env.obstacles[r][c] = env.obstacle_types[r][c] = None
    env.board[r][c], env.specials[r][c] = color, special


class Layout(unittest.TestCase):
    def test_layout_goals_palette_and_groups(self):
        env = fresh('layout')
        self.assertEqual((env.size, env.height, env.moves, env.tile_colors), (9, 11, 25, (0, 1, 2, 4)))
        self.assertEqual(env.goal_targets, GOALS)
        self.assertEqual(list(env.goal_targets), ['stone', 'chalice', 'crate', 'ice'])
        self.assertEqual(env.metadata['levelName'], 'Chalice Terrace · user layout')
        self.assertEqual((env.metadata['version'], env.cabinet_hits), ('0.16.0', 'cell'))
        self.assertEqual((env.floor_goal, env.overlay_goal), ('ice', 'ice'))
        definition = read_reference(LEVEL)
        self.assertEqual(tuple(definition['layoutRows']), ROWS)
        self.assertEqual(sum(row.count('C') for row in ROWS), GOALS['crate'])
        self.assertEqual(sum(row.count('D') for row in ROWS), GOALS['stone'])
        self.assertEqual(sum(row.count('A') for row in ROWS), 4 * len(ANCHORS))
        for r, row in enumerate(ROWS):
            for c, code in enumerate(row):
                with self.subTest(cell=(r, c)):
                    self.assertEqual((r, c) in env.absent, code == '.')
                    self.assertEqual((env.obstacle_types[r][c], env.obstacles[r][c]), ITEMS.get(code, (None, None)))
                    self.assertEqual(env.grass[r][c], 2 if code == 'D' else None)
                    if code in COLORS:
                        self.assertEqual(env.board[r][c], COLORS[code])
        groups = sorted(env.cabinets.values())
        self.assertEqual(groups, sorted([[a[0], a[1]], [a[0], a[1] + 1], [a[0] + 1, a[1]], [a[0] + 1, a[1] + 1]]
                                        for a in ANCHORS))
        self.assertEqual(sum(cabinet(env, a) for a in ANCHORS), GOALS['chalice'])

    def test_opening_is_fixed_and_playable(self):
        openings = []
        for seed in ('terrace-001', 'terrace-002', 'other'):
            env = fresh(seed)
            self.assertFalse(env.runs(), 'no match before the first move')
            openings.append(sorted(repr(a) for a in env.legal_actions()))
        self.assertTrue(openings[0])
        self.assertEqual(openings[0], openings[1])
        self.assertEqual(openings[0], openings[2])
        self.assertIn(repr(swap([0, 3], [1, 3])), openings[0])

    def test_loader_rejects_a_cabinet_that_is_not_two_by_two(self):
        definition = deepcopy(read_reference(LEVEL))
        cell = next(cell for cell in definition['cells'] if cell['position'] == [4, 2])
        cell['group'] = 'cabinet-2'
        with self.assertRaises(ValueError):
            configure(Match3(LEVEL), definition)

    def test_other_levels_keep_legacy_overlay(self):
        for level, overlay in (('pilot', 'grass'), ('royal-kingdom-69', 'ivy'), ('owl-stairs', 'grass')):
            env = Match3(level)
            env.reset('legacy')
            self.assertEqual((env.floor_goal, env.cabinets, env.overlay_goal), (None, {}, overlay))
            self.assertNotIn('cabinets', env.observe())
            self.assertNotIn('overlayType', env.observe())


class Cabinets(unittest.TestCase):
    def test_adjacent_match_takes_one_chalice_per_contacted_cell(self):
        env = fresh('cabinet-match', frozen=True)
        action = open_row_three(env)
        self.assertFalse(env.runs())
        self.assertTrue(env.step(action)['ok'])
        # The match touches two cells of cabinet 1 and one of cabinet 2.
        self.assertEqual((cabinet(env, (4, 1)), cabinet(env, (4, 3)), cabinet(env, (6, 0))), (8, 9, 10))
        self.assertEqual(env.goal_cleared['chalice'], 3)

    def test_each_crossed_cell_takes_one_chalice_capped_and_the_group_leaves_at_zero(self):
        env = fresh('cabinet-blast', frozen=True)
        for r, c in env.cabinets['cabinet-1']:  # one chalice left in the cabinet at [4,1]
            env.obstacles[r][c] = 1
        place(env, 3, 1, 'rocket-v')
        self.assertTrue(env.step({'type': 'activate', 'at': [3, 1]})['ok'])
        # Column 1 crosses two cells each of cabinets 1, 3 and 6: 1 (capped) + 2 + 2 chalices.
        self.assertEqual((cabinet(env, (4, 1)), cabinet(env, (6, 0)), cabinet(env, (8, 1))), (None, 8, 8))
        self.assertEqual(env.goal_cleared['chalice'], 5)
        for r, c in ((4, 1), (4, 2), (5, 1), (5, 2)):
            self.assertEqual((env.obstacles[r][c], env.obstacle_types[r][c]), (None, None))
        self.assertFalse(env.locked(4, 1), 'a removed cabinet frees its cells')

    def test_removed_cabinet_cells_refill(self):
        env = fresh('cabinet-refill')
        for r, c in env.cabinets['cabinet-1']:
            env.obstacles[r][c] = 1
        place(env, 3, 1, 'rocket-v')
        self.assertTrue(env.step({'type': 'activate', 'at': [3, 1]})['ok'])
        self.assertTrue(all(env.board[r][c] is not None or env.specials[r][c] for r, c in ((4, 1), (4, 2), (5, 1), (5, 2))))


class FloorBeneathMetalBoxes(unittest.TestCase):
    def test_box_removal_does_not_damage_floor_then_each_event_does(self):
        env = fresh('floor', frozen=True)
        place(env, 3, 1, 'rocket-v')
        self.assertTrue(env.step({'type': 'activate', 'at': [3, 1]})['ok'])
        self.assertEqual((env.obstacles[10][1], env.grass[10][1]), (None, 2), 'the removing blast spares the ice')
        self.assertEqual((env.goal_cleared['stone'], env.goal_cleared['ice']), (1, 0))
        place(env, 3, 1, 'rocket-v')
        self.assertTrue(env.step({'type': 'activate', 'at': [3, 1]})['ok'])
        self.assertEqual(env.grass[10][1], 1)
        place(env, 3, 1, 'rocket-v')
        self.assertTrue(env.step({'type': 'activate', 'at': [3, 1]})['ok'])
        self.assertEqual((env.grass[10][1], env.goal_cleared['ice']), (None, 1))
        self.assertEqual(env.goal_cleared['chalice'], 18, 'three rockets x two cells of three cabinets')

    def test_later_blast_event_in_the_same_wave_hits_exposed_floor(self):
        env = fresh('floor-events', frozen=True)
        place(env, 3, 0, 'rocket-v')
        place(env, 4, 0, 'rocket-v', Y)
        self.assertTrue(env.step({'type': 'activate', 'at': [3, 0]})['ok'])
        # First rocket removes the crate, three boxes and two chalices (two cabinet cells); the chained rocket
        # is a second event and takes two more.
        self.assertEqual((env.goal_cleared['crate'], env.goal_cleared['stone']), (1, 3))
        self.assertEqual([env.grass[r][0] for r in (8, 9, 10)], [1, 1, 1])
        self.assertEqual((cabinet(env, (6, 0)), env.goal_cleared['chalice']), (6, 4))

    def test_match_on_exposed_floor_removes_one_layer(self):
        env = fresh('floor-match', frozen=True)
        for c, color in enumerate((R, R, G, R)):
            env.obstacles[10][c] = env.obstacle_types[10][c] = None
            env.board[10][c] = color
        self.assertFalse(env.runs())
        self.assertTrue(env.step(swap([10, 2], [10, 3]))['ok'])
        self.assertEqual([env.grass[10][c] for c in range(4)], [1, 1, 1, 2])
        # Cells [9,1] and [9,2] of the cabinet at [8,1] are both adjacent: two chalices.
        self.assertEqual((env.obstacles[9][0], env.goal_cleared['chalice']), (1, 2), 'matches never hit metal boxes')


class Evidence(unittest.TestCase):
    def test_observation_helpers_and_pace_name_the_new_goals(self):
        env = fresh('evidence')
        obs = env.observe()
        self.assertEqual((obs['overlayType'], len(obs['cabinets']), obs['grass'][10][0]), ('ice', 7, 2))
        compact = compact_observation(obs)
        self.assertEqual(compact['grid'][10][0], {'obstacle': 'stone', 'layers': 1, 'grass': 2})
        types = {item['type'] for item in Match3Features(env).adjacent_game_elements([9, 0])}
        self.assertTrue({'stone', 'ice', 'cabinet'} <= types, types)
        work = {goal['type']: goal for goal in pace.measure(env)['goals']}
        self.assertEqual({kind: work[kind].get('hits') for kind in GOALS},
                         {'stone': 10, 'chalice': 70, 'crate': 10, 'ice': 20})

    def test_sensors_report_chalice_credit_per_cell_but_one_obstacle_per_cabinet(self):
        env = fresh('evidence-match')
        action = env.normalize_action(open_row_three(env))
        features = Match3Features(env)
        effect = features.goal_effect(action)
        self.assertEqual(effect['firstWave']['certainty'], 'exact')
        self.assertEqual(effect['firstWave']['goalDelta']['chalice'], 3)
        self.assertEqual(features.strategic_features(action)['goalHitEstimate'], 3)
        self.assertEqual(features.rationale_features(action)['obstacleContacts'], 2, 'two distinct cabinets')
        self.assertTrue(features.structural_setup_context(action)['supported'])

    def test_a_cabinet_emptied_by_several_cells_counts_as_a_finish(self):
        env = fresh('evidence-finish')
        action = env.normalize_action(open_row_three(env))
        for r, c in env.cabinets['cabinet-1']:  # two chalices left; the match touches two of its cells
            env.obstacles[r][c] = 2
        features = Match3Features(env).rationale_features(action)
        self.assertEqual((features['obstacleContacts'], features['obstacleFinishes']), (2, 1))

    def test_default_agent_ranks_legal_moves(self):
        env = fresh('agent')
        result = create_agent('latest')(env)
        legal = [repr(a) for a in env.legal_actions()]
        self.assertTrue(result['ranking'])
        self.assertIn(repr(result['ranking'][0]['action']), legal)


class HistoricalRules(unittest.TestCase):
    """Records made under 0.15.0 (one chalice per group per event) replay with that rule, selected explicitly."""
    PILOT = ROOT / 'output' / 'evaluations' / 'chalice-terrace-100-llm-pilot'
    EPISODES = ('bf475b3e0be25ec0b9ef478c5afc167e', '54078f4e6a855852b84a67d9966e2d1f')

    def test_old_rule_set_is_explicit_and_keeps_its_counts(self):
        env = fresh('old-match', frozen=True, rules_version='0.15.0')
        self.assertEqual((env.metadata['version'], env.cabinet_hits), ('0.15.0', 'group'))
        self.assertIn('however many of its cells are reached', env.metadata['rules'])
        self.assertTrue(env.step(open_row_three(env))['ok'])
        self.assertEqual((cabinet(env, (4, 1)), cabinet(env, (4, 3)), env.goal_cleared['chalice']), (9, 9, 2))
        env = fresh('old-blast', frozen=True, rules_version='0.15.0')
        place(env, 3, 1, 'rocket-v')
        self.assertTrue(env.step({'type': 'activate', 'at': [3, 1]})['ok'])
        self.assertEqual(env.goal_cleared['chalice'], 3)

    def test_version_lookup_and_unknown_versions(self):
        from level_loader import historical_version
        self.assertEqual(historical_version(LEVEL, '0.15.0'), '0.15.0')
        self.assertIsNone(historical_version(LEVEL, '0.16.0'))
        self.assertIsNone(historical_version('owl-stairs', '0.15.0'), 'other levels have no historical rule sets')
        self.assertIsNone(historical_version('pilot', '0.15.0'))
        with self.assertRaises(ValueError):
            fresh('bad', rules_version='0.1.0')
        self.assertEqual(Match3('owl-stairs').cabinet_hits, 'cell')

    def test_old_evaluation_logs_replay_under_their_rules(self):
        import llm_v2_states as states
        for arm in ('baseline', 'v2.19'):
            root = self.PILOT / arm
            if not (root / 'config.json').exists():
                self.skipTest('pilot logs are not present in this checkout')
            last = max(int(p.stem) for p in root.glob('[0-9][0-9][0-9].json'))
            target = states.from_game_log(root, last)  # verifies every logged observation
            self.assertEqual((target.env.metadata['version'], target.env.cabinet_hits), ('0.15.0', 'group'))

    def test_old_human_episodes_restore_under_their_rules(self):
        import json
        from episode_state import restore
        folder = ROOT / 'data' / 'episodes'
        load = lambda identity: json.loads((folder / f'{identity}.json').read_text(encoding='utf8'))  # noqa: E731
        for identity in self.EPISODES:
            if not (folder / f'{identity}.json').exists():
                self.skipTest('recorded episodes are not present in this checkout')
            episode = load(identity)
            env = restore(episode, len(episode['decisions']), load)  # replays and checks every saved state
            self.assertEqual(env.cabinet_hits, 'group')

    def test_resumed_old_board_continues_under_current_rules(self):
        from level_loader import apply_rules
        env = fresh('continue', frozen=True, rules_version='0.15.0')
        apply_rules(env, '0.16.0')
        self.assertTrue(env.step(open_row_three(env))['ok'])
        self.assertEqual(env.goal_cleared['chalice'], 3)


class Reachability(unittest.TestCase):
    def test_engine_play_can_clear_every_goal(self):
        """Reachability only: the move budget is raised, so this says nothing about difficulty."""
        for seed in ('reach-1', 'reach-2'):
            env, pick = fresh(seed), random.Random(seed)
            env.moves = 5000
            while env.status == 'playing':
                self.assertTrue(env.step(pick.choice(env.legal_actions()))['ok'])
            self.assertEqual((env.status, env.goal_cleared), ('won', GOALS), seed)


class Selection(unittest.TestCase):
    def test_level_is_selectable_and_has_assets(self):
        self.assertIn(LEVEL, evaluate.LEVELS)
        html = (ROOT / 'match3' / 'index.html').read_text(encoding='utf8')
        self.assertIn('<option value="chalice-terrace">Chalice Terrace · user layout</option>', html)
        for goal in GOALS:
            self.assertTrue((ROOT / 'match3' / 'assets' / f'{goal}.svg').is_file(), goal)
        for asset in ('cabinet.svg', 'ice.svg', 'ice-thin.svg'):
            self.assertTrue((ROOT / 'match3' / 'assets' / asset).is_file(), asset)
        app, theme = ((ROOT / 'match3' / name).read_text(encoding='utf8') for name in ('app.js', 'theme.css'))
        self.assertIn("assets/cabinet.svg", app)
        for css in ('.tile.floor-cell', 'ice-thin.svg', '.tile.cabinet-cell', '.cabinet-count'):
            self.assertIn(css, theme)


if __name__ == '__main__':
    unittest.main()
