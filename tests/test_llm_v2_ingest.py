"""Offline tests for ingesting finished human-discovery runs (scripts/llm_v2_ingest.py).

No CLI model is called. Real schema-v2 episodes are recorded into a temporary
directory and a discovery run is made with scripted models; its archived rule
then goes through the normal learning stages. A new strategy or a refinement of
an existing one is registered without held-out states or model calls; runs made
before that still need the held-out comparison (``PendingEdits``). The scripted comparison model follows the human
move only when the human-derived rule is in its prompt, so these tests show that
a rule MOVES through the pipeline, not that any real rule is good.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from match3 import Match3
from recording import compact_observation
from agents.match3.llm_common import decision_memo as decision_cache
from agents.match3.llm_v2 import memory as memory_module, policy, tools
from agents.match3.llm_v2 import prompt as prompt_module
import learning_history
import llm_v2_discover as discover
import llm_v2_explore as explore
import llm_v2_ingest as ingest
import llm_v2_learn as learn
import llm_v2_states as states
import llm_v2_training as training
from test_llm_v2_discovery import ArmModel, SynthesisModel
from test_llm_v2_learning import ScriptedReviewer, _hashes, _proposal_files, legacy_gate, models

# The harder levels fix their opening tiles, so every seed offers the same first choice. The recorded decision is
# therefore the third move: two varied moves with seeded refills come first and make the boards distinct.
LEVEL = 'royal-kingdom-69'
STEP = 2
TOKEN = 'HUMANCORRIDOR'
RULE_ID = 'keep_human_corridor'
REASON = 'I keep the quiet corridor free because it decides this board later.'
RULE = (f'{TOKEN}: keep the quiet corridor untouched and spend this swap on the tiles beside it, '
        'unless another swap already ends the level.')
BOARDS = 7  # one training board, three held-out boards for a comparison, three more for a retry


def _tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob('*')) if p.is_file()}


def _board_key(payload):
    return json.dumps([payload['BOARD'], payload['ACTIONS']], sort_keys=True)


def _human_board(directory, number):
    """Record one reasoned human move whose sampled outcome is at least as good as a second, plain move."""
    seed, episode_id = f'ingest-test-{number:03d}', f'{number:02x}' * 16
    env = Match3(LEVEL)
    env.reset(seed)
    env.directional_swaps = False
    metadata = deepcopy(env.metadata)
    saved, decisions = [{'id': 's0', 'observation': compact_observation(env.observe())}], []

    def play(action, **fields):
        assert env.step(action)['ok']
        index = len(decisions)
        saved.append({'id': f's{index + 1}', 'observation': compact_observation(env.observe())})
        decisions.append({'beforeStateId': f's{index}', 'afterStateId': f's{index + 1}', 'action': action, **fields})

    for turn in range(STEP):  # quick moves carry no reason, so they are never discovery cases
        legal = env.legal_actions()
        play(legal[(number + turn) % len(legal)], actor='human-quick', rationale=None)
    evidence = tools.collect(env, policy.load_parameters())
    plain = [r for r in evidence['rows'] if training._route(r) == 'other']
    if len(plain) < 2:
        return None
    human, low = plain[0], plain[-1]
    if explore.paired_outcomes(env, low['action'], human['action'],
                               learn.DEFAULTS['pairedRollouts'])['meanPairedDelta'] < 0:
        human, low = low, human
    kind = explore.decision_profile(evidence, human)['decisionType']
    play(human['action'], actor='human', rationale=REASON, rejectedAlternatives=[],
         rationaleInput={'selectedReasons': [], 'freeText': REASON, 'mode': 'free-text'})
    (Path(directory) / f'{episode_id}.json').write_text(json.dumps({
        'schemaVersion': 2, 'episodeId': episode_id, 'environment': metadata, 'seed': seed,
        'initialStateId': 's0', 'states': saved, 'decisions': decisions}))
    target = states.from_episode(episode_id, STEP, root=directory)
    built = policy.build_prompt(target.env, model_config={'adapter': 'probe'})
    ids = {learn._key(r['action']): i for i, r in enumerate(built['evidence']['rows'])}
    return {'episode': episode_id, 'kind': kind, 'key': _board_key(prompt_module.read_payload(built['prompt'])),
            'human': ids[learn._key(human['action'])], 'low': ids[learn._key(low['action'])]}


def _synthesis(proposal, human_id):
    return {'arms': {'no-memory': {'captured': 'no', 'explanation': 'It ignored the corridor.'},
                     'memory': {'captured': 'no', 'explanation': 'It ignored the corridor.',
                                'memoryEffect': 'unclear'}},
            'humanReasonAdds': 'The corridor stays free for a later move.',
            'observedFacts': [{'fact': 'The human moved beside the corridor.', 'source': 'HUMAN.action',
                               'coordinates': [[0, 0]]}],
            'inferences': [], 'recommendation': 'propose-rule',
            'rule': {'when': 'A quiet corridor is open.', 'prefer': 'The swap beside it.', 'coordinates': [[0, 0]],
                     'alternative': {'actionId': 1 if human_id == 0 else 0, 'whyNot': 'It closes the corridor.'},
                     'boundary': 'Another swap already ends the level.'},
            'verdict': 'recorded-better', 'applicability': 'Boards with a quiet corridor.',
            'decisionImpact': 'The blind arms missed the corridor.', 'exceptions': ['The level ends this turn.'],
            'proposal': proposal}


NEW_RULE = {'kind': 'propose-strategy', 'strategy': RULE_ID, 'tag': 'supporting',
            'summary': 'Keep the quiet corridor free.', 'revisedSummary': RULE,
            'novelty': {'decision': 'new-strategy', 'closestExisting': '', 'evidence': 'One human case.',
                        'newClaim': f'{TOKEN} quiet corridor stays untouched beside tiles'}}
TARGET = 'finish_distinct_obstacles'
REWRITE = {'kind': 'refine', 'strategy': TARGET, 'tag': 'supporting', 'summary': 'Corridor first.',
           'revisedSummary': RULE, 'novelty': {**NEW_RULE['novelty'], 'decision': 'new-condition'}}


class LiveArm(ArmModel):
    """Offline, but not marked ``fake``: fake answers are never registered automatically."""

    def config(self):
        return {**super().config(), 'adapter': 'scripted-test'}


class LiveSynthesis(SynthesisModel):
    def config(self):
        return {**super().config(), 'adapter': 'scripted-test'}


class RuleFollower:
    """Picks the human move only when the human-derived rule is in its prompt (not a ``fake`` adapter)."""

    def __init__(self, boards):
        self.boards = {b['key']: b for b in boards}
        self.prompts = []

    def config(self):
        return {'adapter': 'scripted-test', 'model': 'scripted', 'timeoutSeconds': 1, 'effort': 'low'}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        payload = prompt_module.read_payload(prompt_text)
        board = self.boards[_board_key(payload)]
        knows = TOKEN in json.dumps(payload['STRATEGIES'])
        return {'text': json.dumps({'actionId': board['human' if knows else 'low'],
                                    'strategies': [RULE_ID] if knows else [], 'rationale': 'Scripted choice.',
                                    'expectation': {'observable': 'goals', 'conditions': 'none'}}),
                'model': 'scripted', 'durationMs': 1, 'cliDurationMs': None, 'costUsd': None, 'raw': {}}


class IngestBase(unittest.TestCase):
    built = False

    @classmethod
    def setUpClass(cls):
        if not IngestBase.built:  # recording the boards is slow: all classes of this module share them
            IngestBase.build()

    @classmethod
    def build(cls):
        cls.tmp = TemporaryDirectory()
        unittest.addModuleCleanup(cls.tmp.cleanup)
        cls.episodes = Path(cls.tmp.name) / 'episodes'
        cls.episodes.mkdir()
        # There are eight decision types, so 8 x 6 + 1 = 49 distinct boards always give one type BOARDS of them.
        by_kind, keys = {}, set()
        for number in range(1, 101):
            board = _human_board(cls.episodes, number)
            if board is None or board['key'] in keys:
                continue
            keys.add(board['key'])
            group = by_kind.setdefault(board['kind'], [])
            group.append(board)
            if len(group) == BOARDS:
                break
        else:
            raise AssertionError(f'No decision type reached {BOARDS} boards: '
                                 f'{ {k: len(v) for k, v in by_kind.items()} }')
        cls.boards = group
        cls.train, cls.first, cls.second = group[0], group[1:4], group[4:7]
        cls.archive = cls.discover(NEW_RULE, 'archive')
        cls.rewrite = cls.discover(REWRITE, 'archive-rewrite')
        cls.built = True

    @classmethod
    def discover(cls, proposal, name, board=None):
        """A finished discovery run over one board (default: the training board), made with scripted models."""
        board = board or cls.train
        root = Path(cls.tmp.name) / name
        root.mkdir()
        with patch.object(discover, 'DISCOVERY_ROOT', root):
            run = discover.main(['--episodes-dir', str(cls.episodes), '--case', f'{board["episode"]}:{STEP}',
                                 '--no-tool-author', '--research-only'],
                                models={'decision': ArmModel(), 'synthesis': SynthesisModel(
                                    root, reply=_synthesis(proposal, board['human']))})
        record = json.loads((run.root / 'cases' / 'h01' / 'synthesis.json').read_text())
        assert record['status'] == 'synthesized', record.get('error')
        return run.root

    def setUp(self):
        decision_cache.clear()
        self.runs = TemporaryDirectory()
        patcher = patch.object(learn, 'RUNS_ROOT', Path(self.runs.name))
        patcher.start()
        self.addCleanup(self.runs.cleanup)
        self.addCleanup(patcher.stop)
        self.baseline, self.proposals_before = _hashes(), _proposal_files()
        self.archived = _tree(self.archive)

    def tearDown(self):
        self.assertEqual(_hashes(), self.baseline, 'shipped baseline memory must never change')
        self.assertEqual(_proposal_files(), self.proposals_before, 'no detector code may be staged automatically')
        self.assertEqual(_tree(self.archive), self.archived, 'the discovery run is read-only')

    def go(self, model, *argv, boards=(), source=None):
        held = [a for b in boards for a in ('--held-out-episode', f'{b["episode"]}:{STEP}')]
        return ingest.main([*(source or ('--discovery', str(self.archive))), '--episodes-dir', str(self.episodes),
                            '--rollouts', '1', '--alternatives', '0', *held, *argv], models={'validation': model})

    def candidates(self, run):
        return json.loads(run.path('candidates.json').read_text())['candidates']


class HumanRuleReachesNextGame(IngestBase):
    def test_new_strategy_is_registered_without_held_out_states_and_reaches_the_next_game_prompt(self):
        model = RuleFollower(self.boards)
        run = self.go(model)
        activation = run.data['activation']
        self.assertEqual((activation['outcome'], activation['registeredStrategies']), ('registered', [RULE_ID]),
                         activation)
        self.assertEqual((run.data['activeMemory'], model.prompts), ('v001', []))
        self.assertIsNone(activation['measuredImprovement'])
        self.assertIn('hypothesis', activation['improvementNote'])
        meta = json.loads(run.path('memory', 'v001', 'meta.json').read_text())
        self.assertEqual((meta['changeClass'], meta['status']), ('registration', 'active'))

        [candidate] = self.candidates(run)
        self.assertEqual((candidate['status'], candidate['strategy'], candidate['mechanics']),
                         ('registered', RULE_ID, 'unverified'))
        checks = {c['check']: c for c in candidate['validation']['checks']}
        self.assertTrue(checks['provenance-recorded']['passed'] and checks['not-a-duplicate']['passed'])
        self.assertEqual({k: candidate['origin'][k] for k in ('kind', 'case', 'episode', 'step')},
                         {'kind': 'human-discovery', 'case': 'h01', 'episode': self.train['episode'], 'step': STEP})

        strategies, cases = memory_module.load(run.root)
        rule = strategies.get(RULE_ID)
        self.assertEqual((rule['summary'], rule['provenance']['origin']), (RULE, 'human'))
        case =cases.get(rule['caseRefs'][0]['id'])
        self.assertEqual((case['provenance']['episode'], case['provenance']['discoveryCase']),
                         (self.train['episode'], 'h01'))
        self.assertEqual((case['rationale']['original'], case['rationale']['originalAuthor']), (REASON, 'human'))
        view = learning_history.read_run(run.root.name, Path(self.runs.name))
        self.assertEqual(view['reviews'][0]['reviewMode'], 'archived-discovery')

        # The next game, through the normal series entry, plays with the registered strategy.
        seed = next(s for s in (f'next-game-{i}' for i in range(30)) if self.offered(strategies, s))
        data = learn.main(['--play', '--rounds', '1', '--fake', '--level', LEVEL, '--round-seeds', seed,
                           '--play-decisions', '2', '--max-cases', '1', '--held-out', '1', '--rollouts', '1',
                           '--alternatives', '0', '--no-tool-author', '--parent-memory', str(run.root)],
                          models=models(ScriptedReviewer({'kind': 'keep', 'summary': 'No change.'})))
        step = json.loads((learn._abs(data['rounds'][0]['run']) / 'game' / '000.json').read_text())
        self.assertIn(RULE, step['initialPrompt'])
        self.assertEqual(step['strategyVersions'][RULE_ID], 1)
        offered = {s['id']: s for s in prompt_module.read_payload(step['initialPrompt'])['STRATEGIES']}
        self.assertEqual(offered[RULE_ID]['verification'], 'unverified')

    def test_optional_comparison_is_reporting_only(self):
        model = RuleFollower(self.boards)
        run = self.go(model, '--compare-registered', boards=[self.train, *self.first])
        self.assertEqual(len(model.prompts), 6, 'three held-out boards, parent and registered memory')
        selection = json.loads(run.path('selection.json').read_text())
        self.assertEqual({h['episode'] for h in selection['heldOutStates']}, {b['episode'] for b in self.first},
                         'the training board itself is refused as a held-out state')
        activation = run.data['activation']
        self.assertEqual((activation['outcome'], activation['registrationComparison']['status']), ('registered', 'ran'))
        self.assertIsNone(activation['measuredImprovement'])
        worse = {'status': 'ran', 'verdict': 'regressed', 'why': 'worse', 'regressions': ['x'], 'improvements': []}
        with patch.object(learn, 'behavioral_check', return_value=worse):
            run = self.go(model, '--compare-registered', boards=self.first)
        self.assertEqual((run.data['activation']['outcome'], run.data['activeMemory']), ('registered', 'v001'))
        self.assertEqual(run.data['activation']['registrationComparison']['verdict'], 'regressed')

    def test_new_strategy_left_pending_by_an_older_run_is_registered_later(self):
        model = RuleFollower(self.boards)
        with patch.object(learn, 'registers', return_value=False):  # the gate that older runs had
            old = self.go(model)
        self.assertEqual([c['status'] for c in self.candidates(old)], ['pending-comparison'])
        run = self.go(model, source=('--retry-pending', str(old.root)))
        self.assertEqual([(c['id'], c['status']) for c in self.candidates(run)], [('p01', 'registered')])
        self.assertEqual((run.data['activeMemory'], model.prompts), ('v001', []))

    @staticmethod
    def offered(strategies, seed):
        env = Match3(LEVEL)
        env.reset(seed)
        return RULE_ID in {s['id'] for s in strategies.applicable(tools.collect(env, policy.load_parameters()))}

    def test_plan_makes_no_call_and_resume_finishes(self):
        model = RuleFollower(self.boards)
        run = self.go(model, '--plan', '--compare-registered', boards=self.first,
                      source=('--discovery', str(self.rewrite)))
        self.assertEqual((run.data['status'], model.prompts), ('paused', []))
        self.assertEqual(run.data['budgets']['validation']['limit'], 12)
        run = ingest.main(['--resume', str(run.root)], models={'validation': model})
        self.assertEqual((run.data['status'], run.data['activeMemory']), ('completed', 'v001'))


class AutomaticRegistration(IngestBase):
    """A normal finished discovery registers its new strategies by itself; ``--research-only`` does not."""

    def live(self, *extra):
        root = Path(self.runs.name) / 'discovery'
        root.mkdir(exist_ok=True)
        patcher = patch.object(discover, 'DISCOVERY_ROOT', root)
        patcher.start()
        self.addCleanup(patcher.stop)
        arm = LiveArm()
        synthesis = LiveSynthesis(root, reply=_synthesis(NEW_RULE, self.train['human']))
        run = discover.main(['--episodes-dir', str(self.episodes), '--case', f'{self.train["episode"]}:{STEP}',
                             '--no-tool-author', *extra], models={'decision': arm, 'synthesis': synthesis})
        self.assertEqual((len(arm.prompts), len(synthesis.prompts)), (2, 1), 'registration adds no model call')
        return run

    def learning_runs(self):
        return [p for p in Path(self.runs.name).iterdir() if (p / 'run.json').is_file()]

    def test_finished_discovery_registers_once(self):
        run = self.live()
        record = json.loads((run.root / discover.REGISTRATION_FILE).read_text())
        self.assertEqual((record['status'], record.get('registeredStrategies')), ('done', [RULE_ID]), record)
        [created] = self.learning_runs()
        self.assertEqual(learn._abs(record['run']).resolve(), created.resolve())
        registered = learn.Run(created)
        self.assertEqual((registered.data['calls'], registered.data['budgets']['validation']['used']), ([], 0))
        self.assertEqual(memory_module.load(created)[0].get(RULE_ID)['summary'], RULE)
        discover.main(['--resume', str(run.root)], models={'decision': LiveArm(), 'synthesis': LiveSynthesis(run.root)})
        self.assertEqual(self.learning_runs(), [created], 'the same syntheses are not registered twice')

    def test_research_only_changes_no_memory(self):
        run = self.live('--research-only')
        self.assertFalse((run.root / discover.REGISTRATION_FILE).exists())
        self.assertEqual(self.learning_runs(), [])
        self.assertIn('llm_v2_ingest.py --discovery', discover.register(run)['reason'])

    def test_failed_registration_leaves_the_finished_discovery_intact(self):
        with patch.object(ingest, 'register_discovery', side_effect=learn.RunError('disk problem.')):
            run = self.live()
        record = json.loads((run.root / discover.REGISTRATION_FILE).read_text())
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(learn.Run(run.root).data['status'], 'done')


class RefinementRegistration(IngestBase):
    """A refinement of an existing strategy becomes active without held-out evidence, as a hypothesis."""

    def rewrite_run(self, model, *argv, **kwargs):
        return self.go(model, *argv, source=('--discovery', str(self.rewrite)), **kwargs)

    def test_refinement_is_registered_without_held_out_states(self):
        model, before = RuleFollower(self.boards), memory_module.load(None)[0].get(TARGET)
        run = self.rewrite_run(model)
        activation = run.data['activation']
        self.assertEqual((activation['outcome'], run.data['activeMemory'], model.prompts), ('registered', 'v001', []),
                         activation)
        self.assertEqual((activation['refinedStrategies'], activation['measuredImprovement']), ([TARGET], None))
        [candidate] = self.candidates(run)
        self.assertEqual((candidate['status'], candidate['mechanics']), ('registered', 'unverified'))
        after = memory_module.load(run.root)[0].get(TARGET)
        self.assertEqual((after['summary'], after['version']), (RULE, before['version'] + 1))
        self.assertEqual(after['previousVersions'][-1],
                         {k: v for k, v in before.items() if k != 'previousVersions'})
        self.assertEqual(after['changeLog'][-1]['provenance']['origin'], 'human')
        self.assertNotIn('verifier', after, 'a check of the old text must not vouch for the new one')

    def test_worse_comparison_is_only_reported(self):
        worse = {'status': 'ran', 'verdict': 'regressed', 'why': 'worse', 'regressions': ['x'], 'improvements': []}
        with patch.object(learn, 'behavioral_check', return_value=worse):
            run = self.rewrite_run(RuleFollower(self.boards), '--compare-registered', boards=self.first)
        self.assertEqual((run.data['activation']['outcome'], run.data['activeMemory']), ('registered', 'v001'))
        self.assertEqual(run.data['activation']['registrationComparison']['verdict'], 'regressed')

    def test_pending_refinement_of_an_older_run_is_registered_unless_its_base_changed(self):
        model = RuleFollower(self.boards)
        with legacy_gate():
            old = self.rewrite_run(model)
        self.assertEqual([c['status'] for c in self.candidates(old)], ['pending-comparison'])
        files = _tree(old.root)
        run = self.go(model, source=('--retry-pending', str(old.root)))
        self.assertEqual([(c['id'], c['status']) for c in self.candidates(run)], [('p01', 'registered')])
        self.assertEqual(memory_module.load(run.root)[0].get(TARGET)['summary'], RULE)
        self.assertEqual((_tree(old.root), model.prompts), (files, []), 'the older run is only read')

        store, _ = memory_module.load(None)
        store.revise(TARGET, rationale='newer lesson', date='2026-01-01', summary='A newer lesson replaced the text.')
        [item] = explore.pending_edits(str(old.root))
        [stale] = learn.carried_candidates({'carriedPending': [item]}, store, run.data['settings'])
        self.assertEqual(stale['status'], 'superseded')
        self.assertIn('would undo newer wording', stale['reason'])


class PendingEdits(IngestBase):
    """The comparison gate of runs created before refinements were registered."""

    def setUp(self):
        super().setUp()
        gate = legacy_gate()
        gate.start()
        self.addCleanup(gate.stop)

    def test_too_few_held_out_states_stay_pending_then_retry_adopts(self):
        model = RuleFollower(self.boards)
        run = self.go(model, boards=self.first[:1], source=('--discovery', str(self.rewrite)))
        self.assertEqual((run.data['activation']['outcome'], run.data['activeMemory']), ('pending', 'v000'))
        [candidate] = self.candidates(run)
        self.assertEqual(candidate['status'], 'pending-comparison')
        self.assertIn('1 new held-out state(s)', candidate['reason'])
        self.assertEqual(model.prompts, [], 'no call is spent without enough evidence')

        retry = self.go(model, boards=self.second, source=('--retry-pending', str(run.root)))
        self.assertEqual(retry.data['activation']['outcome'], 'adopted', retry.data['activation'])
        [carried] = self.candidates(retry)
        self.assertEqual((carried['id'], carried['status']), ('p01', 'adopted'))
        self.assertEqual(carried['carriedFrom'], {'run': run.root.name, 'candidate': 'c01'})
        self.assertEqual(memory_module.load(retry.root)[0].get(TARGET)['summary'], RULE)
        self.assertEqual(explore.pending_edits(str(retry.root)), [], 'an adopted edit is no longer pending')

    def test_a_later_game_round_carries_the_pending_edit(self):
        run = self.go(RuleFollower(self.boards), source=('--discovery', str(self.rewrite)))
        data = learn.main(['--play', '--rounds', '1', '--fake', '--level', LEVEL, '--seed', 'carry-test',
                           '--play-decisions', '3', '--max-cases', '1', '--held-out', '1', '--rollouts', '1',
                           '--alternatives', '0', '--no-tool-author', '--parent-memory', str(run.root)],
                          models=models(ScriptedReviewer({'kind': 'keep', 'summary': 'No change.'})))
        later = learn.Run(learn._abs(data['rounds'][0]['run']))
        carried = next(c for c in self.candidates(later) if c.get('carriedFrom'))
        self.assertEqual((carried['strategy'], carried['status']), (TARGET, 'pending-comparison'),
                         'the offline fake model can never adopt it')
        [pending] = explore.pending_edits(str(later.root))
        self.assertEqual(pending['lineage'], f'{run.root.name}:c01')
        self.assertEqual(data['rounds'][0]['pendingEdits'], [f'{run.root.name}:c01'])

    def test_round_selection_adds_new_states_of_the_pending_type_only(self):
        carried = [{'attempts': [{'boards': ['b0']}], 'candidate': {'decisionType': 'finish'}}]
        rows = [{'step': i, 'boardFingerprint': f'b{i}', 'decisionType': kind, 'signals': []}
                for i, kind in enumerate(('finish', 'finish', 'setup', 'finish'))]
        run = SimpleNamespace(data={'settings': {}})
        extra = learn._held_out_for_pending(run, rows, [], carried, excluded=set(), seed='s', training_steps=[],
                                            same_game=False)
        self.assertEqual(sorted(e['step'] for e in extra), [1, 3], 'b0 was compared before; setup does not match')

    def test_imported_human_rule_is_compared_before_a_carried_rewrite_of_the_same_strategy(self):
        refine = {'kind': 'refine', 'strategy': 'finish_distinct_obstacles', 'tag': 'supporting'}
        stale = {**refine, 'summary': 'Amber pebbles first.',
                 'revisedSummary': 'Amber pebbles first: sweep violet ferns toward the northern gate whenever two '
                                   'swaps look equally quiet.',
                 'novelty': {'decision': 'new-condition', 'closestExisting': '', 'evidence': 'One human case.',
                             'newClaim': 'amber pebbles outrank violet ferns near the northern gate'}}
        human = {**refine, 'summary': 'Corridor first.', 'revisedSummary': RULE,
                 'novelty': {**NEW_RULE['novelty'], 'decision': 'new-condition'}}
        old = self.discover(stale, 'archive-stale')
        self.addCleanup(shutil.rmtree, old.parent)
        new = self.discover(human, 'archive-human', board=self.second[0])
        self.addCleanup(shutil.rmtree, new.parent)
        model = RuleFollower(self.boards)
        waiting = self.go(model, source=('--discovery', str(old)))  # no held-out states: stays pending
        self.assertEqual([c['status'] for c in self.candidates(waiting)], ['pending-comparison'])

        run = self.go(model, '--parent-memory', str(waiting.root), boards=self.first,
                      source=('--discovery', str(new)))
        by_id = {c['id']: c for c in self.candidates(run)}
        self.assertEqual(by_id['c01']['status'], 'adopted', by_id['c01']['reason'])
        self.assertEqual(by_id['p01']['status'], 'pending-comparison')
        self.assertIn('c01 already replaces the text of finish_distinct_obstacles', by_id['p01']['reason'])
        self.assertEqual(memory_module.load(run.root)[0].get('finish_distinct_obstacles')['summary'], RULE)

    def test_human_rules_go_before_older_pending_edits_from_games(self):
        held = [{'target': SimpleNamespace(env=f'b{i}'), 'decisionType': 'finish'} for i in range(2)]
        run = SimpleNamespace(data={'settings': {'behavioralValidation': True}})
        base = {'kind': 'refine', 'strategy': 's', 'revisedSummary': 'text', 'decisionType': 'finish'}
        carried = {'carriedFrom': {'run': 'r', 'candidate': 'c01'}}
        for fresh in (True, False):  # newly imported, or itself waiting since an earlier import
            game = {**base, **carried, 'id': 'game', 'origin': {'kind': 'game-log'}}
            human = {**base, **({} if fresh else carried), 'id': 'human', 'origin': {'kind': 'human-discovery'}}
            with self.subTest(fresh=fresh), patch.object(learn.policy, 'board_fingerprint', lambda env: env):
                self.assertEqual(list(learn.withhold_unsupported(run, [game, human], held, 99)), ['game'])

    def test_rewrite_of_text_that_changed_since_the_review_is_not_applied(self):
        refine = {'kind': 'refine', 'strategy': 'finish_distinct_obstacles', 'tag': 'supporting',
                  'summary': 'Corridor first.', 'revisedSummary': RULE,
                  'novelty': {**NEW_RULE['novelty'], 'decision': 'new-condition'}}
        archive = self.discover(refine, 'archive-refine')
        self.addCleanup(shutil.rmtree, archive.parent)
        store, cases = memory_module.load(None)
        store.revise('finish_distinct_obstacles', rationale='newer lesson', date='2026-01-01',
                     summary='A newer lesson replaced the text that the archived review had read.')
        parent = learn._save_memory(Path(self.runs.name) / 'newer-memory', store, cases)
        model = RuleFollower(self.boards)
        run = self.go(model, '--parent-memory', str(parent), boards=self.first, source=('--discovery', str(archive)))
        [candidate] = self.candidates(run)
        self.assertEqual(candidate['status'], 'unresolved')
        self.assertIn('would undo newer wording', candidate['reason'])
        self.assertEqual((run.data['activeMemory'], model.prompts), ('v000', []))


class HumanEvidenceIdentity(IngestBase):
    """Human cases are deduplicated by decision or lesson; held-out and self-play states by board."""

    def self_play_parent(self):
        """A memory run that reviewed the training board, and the first held-out board, in self-play only."""
        root = Path(self.runs.name) / 'self-play-parent'
        learn._save_memory(root / 'memory' / 'v001', *memory_module.load(None))
        (root / 'run.json').write_text(json.dumps({
            'runId': root.name, 'status': 'completed', 'activeMemory': 'v001', 'settings': {'parentMemory': 'baseline'}}))
        (root / 'selection.json').write_text(json.dumps({'steps': [
            {'step': number, 'status': 'training', 'decisionType': board['kind'], 'decisionSource': 'llm',
             'signals': [{'kind': 'low-progress', 'severity': 1, 'detail': 'No goal progress.'}],
             'boardFingerprint': self.fingerprint(board)}
            for number, board in enumerate((self.train, self.first[0]))]}))
        return root / 'memory' / 'v001'

    def fingerprint(self, board):
        return policy.board_fingerprint(states.from_episode(board['episode'], STEP, root=self.episodes).env)

    def test_human_reason_is_ingested_after_self_play_but_only_once(self):
        parent, model = self.self_play_parent(), RuleFollower(self.boards)
        run = self.go(model, '--parent-memory', str(parent), boards=self.first[:1])
        selection = json.loads(run.path('selection.json').read_text())
        self.assertIn(self.fingerprint(self.train), selection['priorExposure']['reviewedBoards'])
        self.assertEqual(selection['priorExposure']['humanEvidence'], {'decisions': [], 'fingerprints': []})
        self.assertEqual((selection['training'], run.data['activation']['registeredStrategies']), ([1], [RULE_ID]))
        [held] = selection['heldOutSteps']
        self.assertEqual(held['status'], 'rejected', 'a board reviewed in self-play is never a held-out state')

        with self.assertRaisesRegex(learn.RunError, 'already learned from this recorded human decision'):
            self.go(model, '--parent-memory', str(run.root))
        self.assertEqual(model.prompts, [])

    def test_same_lesson_from_another_episode_is_a_duplicate_and_a_new_reason_is_not(self):
        run = self.go(RuleFollower(self.boards))
        evidence = explore.prior_exposure(str(run.root))['humanEvidence']
        self.assertEqual(evidence['decisions'], [f'{self.train["episode"]}:{STEP}'])
        target = states.from_episode(self.train['episode'], STEP, root=self.episodes)
        board = policy.board_fingerprint(target.env)
        self.assertEqual(evidence['fingerprints'], [explore.human_fingerprint(board, target.recorded, REASON)])

        source = json.loads(run.path('source.json').read_text())
        copied = {'decisions': [], 'fingerprints': evidence['fingerprints']}  # as if recorded in another episode
        [row] = ingest._training_rows(run, source, copied)
        self.assertEqual(row['status'], 'already-reviewed')
        self.assertIn('same human move and reason', row['reason'])
        other = {'decisions': [], 'fingerprints': [explore.human_fingerprint(board, target.recorded, 'Another reason.')]}
        [row] = ingest._training_rows(run, source, other)
        self.assertEqual(row['status'], 'training')


class ExcludedLevel(IngestBase):
    def test_excluded_level_is_neither_trained_on_nor_held_out_unless_included(self):
        with patch.object(states, 'DEFAULT_EXCLUDED_LEVELS', (LEVEL,)):
            with self.assertRaisesRegex(learn.RunError, 'excluded from training by default'):
                self.go(RuleFollower(self.boards), '--plan', boards=self.first)
            run = self.go(RuleFollower(self.boards), '--plan', '--include-level', LEVEL, boards=self.first)
        self.assertEqual(json.loads(run.path('selection.json').read_text())['training'], [1])


class Refusals(IngestBase):
    def copy(self):
        target = Path(self.runs.name) / 'copied-discovery'
        shutil.copytree(self.archive, target)
        return target

    def test_unfinished_or_running_discovery_is_refused(self):
        running = self.copy()
        (running / 'run.lock').write_text('1')
        with self.assertRaises(SystemExit):
            self.go(RuleFollower(self.boards), source=('--discovery', str(running)))
        (running / 'run.lock').unlink()
        data = json.loads((running / 'run.json').read_text())
        (running / 'run.json').write_text(json.dumps({**data, 'status': 'failed'}))
        with self.assertRaises(SystemExit):
            self.go(RuleFollower(self.boards), source=('--discovery', str(running)))

    def test_changed_archive_is_not_ingested(self):
        changed = self.copy()
        with (changed / 'cases' / 'h01' / 'arm-memory.json').open('a') as stream:
            stream.write('\n')
        with self.assertRaisesRegex(learn.RunError, 'does not match the one the synthesis read'):
            self.go(RuleFollower(self.boards), boards=self.first, source=('--discovery', str(changed)))


if __name__ == '__main__':
    unittest.main()
