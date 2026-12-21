"""Read-only Human Data API (``backend/human_data.py``): listing, tags, saved round answers, id validation."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import human_data

EPISODE = 'a' * 32
OTHER = 'b' * 32
GRID = [[{'tile': 'coral'}, {'obstacle': 'cabinet', 'layers': 6}, {'obstacle': 'cabinet', 'layers': 6}],
        [{'covered': True}, {'obstacle': 'cabinet', 'layers': 6}, {'obstacle': 'cabinet', 'layers': 6}],
        [{'tile': 'blue', 'grass': 1}, {'special': 'color'}, {'obstacle': 'mystery', 'layers': 2}]]
OBS = {'grid': GRID, 'absent': [[False] * 3, [False] * 3, [True, False, False]], 'moves': 9,
       'goals': [{'type': 'chalice', 'target': 10, 'cleared': 4}], 'overlayType': 'ice',
       'cabinets': {'cabinet-1': [[0, 1], [0, 2], [1, 1], [1, 2]]}}
SWAP = {'type': 'swap', 'from': [0, 0], 'to': [1, 0]}


def episode(identity, level, decisions):
    return {'schemaVersion': 2, 'episodeId': identity, 'seed': 'seed-1',
            'environment': {'levelId': level, 'levelName': 'Test level'},
            'states': [{'id': f's{i}', 'observation': OBS, 'legalActions': [SWAP]} for i in range(len(decisions))],
            'decisions': [{'beforeStateId': f's{i}', **d} for i, d in enumerate(decisions)]}


class HumanData(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / 'episodes').mkdir()
        (root / 'obs').mkdir()
        (root / 'iter' / 'round-00').mkdir(parents=True)
        (root / 'episodes' / f'{EPISODE}.json').write_text(json.dumps(episode(EPISODE, 'chalice-terrace', [
            {'actor': 'human', 'action': SWAP, 'humanOriginal': 'Disko çok daha değerli', 'rationale': 'Expanded.'},
            {'actor': 'agent', 'action': SWAP, 'rationale': 'agent text'},
            {'actor': 'human', 'action': SWAP, 'rationale': ''},
            {'actor': 'human', 'action': SWAP, 'rationaleInput': {'freeText': 'dup text'}, 'rationale': 'dup text'}])))
        (root / 'episodes' / f'{OTHER}.json').write_text(json.dumps(episode(OTHER, 'candy-46-royal', [
            {'actor': 'human', 'action': SWAP, 'rationale': 'old <b>level</b>'}])))
        (root / 'episodes' / 'not-an-id.json').write_text('{}')
        (root / 'obs' / 'board-a.json').write_text(json.dumps({'level': 'owl-stairs', 'sourceStep': 3,
                                                              'observation': OBS, 'preferredAction': None,
                                                              'humanOriginal': 'No big chance.'}))
        (root / 'obs' / 'board-a-addendum.json').write_text(json.dumps({'level': 'owl-stairs', 'sourceStep': 3,
                                                                       'parentObservation': 'board-a.json',
                                                                       'strategy': 'Clear the board.'}))
        manifest = {'cases': [{'episode': EPISODE, 'step': 0, 'id': 'h001', 'strong': True, 'strongEvidence': 'bariz',
                               'reasonType': 'special-creation'}],
                    'duplicates': [{'episode': EPISODE, 'step': 3, 'strong': False}],
                    'invalid': [{'episode': EPISODE, 'step': 2, 'error': 'Reconstructed state differs.'}]}
        (root / 'manifest.json').write_text(json.dumps(manifest))
        payload = {'ACTIONS': [{'actionId': 0, 'action': SWAP}, {'actionId': 1, 'action': {'type': 'activate',
                                                                                           'at': [2, 1]}}]}
        answer = {'case': 'h001', 'status': 'answered', 'selected': False, 'considered': True, 'humanId': 0,
                  'chosenAction': {'type': 'activate', 'at': [2, 1]}, 'prompt': 'Task text.\n' + json.dumps(payload),
                  'candidates': [{'actionId': 1, 'reason': 'Disco now.'}, {'actionId': 0, 'reason': 'Human swap.'}],
                  'choice': {'actionId': 1, 'rationale': 'Fire the disco.', 'strategyChecks': [
                      {'id': 's', 'fit': 'holds', 'actionId': 1, 'alternativeId': 0, 'evidence': 'e'}]}}
        (root / 'iter' / 'round-00' / 'h001.json').write_text(json.dumps(answer))
        (root / 'iter' / 'final.json').write_text(json.dumps({'history': [{'round': 0, 'selected': 0, 'total': 1}],
                                                               'best': {'round': 0}}))
        self.root = root
        self.patch = mock.patch.multiple(human_data, EPISODES=root / 'episodes', OBSERVATIONS=root / 'obs',
                                         MANIFEST=root / 'manifest.json', ITERATION=root / 'iter', ROOT=root)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def digest(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.rglob('*') if p.is_file()}

    def test_listing_has_every_human_record_with_clear_tags_and_saved_round_flags(self):
        before = self.digest()
        data = human_data.listing()
        rows = {r['id']: r for r in data['records']}
        self.assertEqual(set(rows), {f'e-{EPISODE}-0', f'e-{EPISODE}-2', f'e-{EPISODE}-3', f'e-{OTHER}-0',
                                     'o-board-a', 'o-board-a-addendum'}, 'agent decisions are not human data')
        self.assertEqual(rows[f'e-{EPISODE}-0']['tags'], ['case'])
        self.assertTrue(rows[f'e-{EPISODE}-0']['strong'])
        self.assertEqual(rows[f'e-{EPISODE}-0']['rounds']['0'], {'round': 0, 'status': 'answered', 'error': None,
                                                                 'considered': True, 'selected': False})
        self.assertEqual(rows[f'e-{EPISODE}-2']['tags'], ['unmeasured', 'no-reason'])
        self.assertEqual(rows[f'e-{EPISODE}-3']['tags'], ['duplicate'])
        self.assertEqual(rows[f'e-{OTHER}-0']['tags'], ['excluded', 'not-in-dataset'])
        self.assertIn('actionless', rows['o-board-a']['tags'])
        self.assertEqual((data['bestRound'], [r['round'] for r in data['rounds']]), (0, [0]))
        self.assertEqual(self.digest(), before, 'reading never writes')

    def test_detail_returns_the_saved_board_texts_and_model_candidates_without_inventing_any(self):
        d = human_data.detail(f'e-{EPISODE}-0')
        self.assertEqual(d['observation']['grid'], GRID)
        self.assertEqual(d['observation']['cabinets'], OBS['cabinets'])
        self.assertEqual((d['humanOriginal'], d['rationale']), ('Disko çok daha değerli', 'Expanded.'))
        m = d['model']
        self.assertEqual([c['actionId'] for c in m['candidates']], [1, 0])
        self.assertEqual(m['candidates'][0]['action'], {'type': 'activate', 'at': [2, 1]})
        self.assertTrue(m['candidates'][0]['chosen'])
        self.assertTrue(m['candidates'][1]['human'])
        self.assertEqual((m['rationale'], m['strategyChecks'][0]['fit']), ('Fire the disco.', 'holds'))
        self.assertEqual(human_data.detail(f'e-{EPISODE}-0', 3)['round'], 0, 'an unknown round falls back to the best')
        self.assertNotIn('model', human_data.detail(f'e-{EPISODE}-3'), 'no answer for a non-case')
        self.assertEqual(human_data.detail(f'e-{EPISODE}-3')['humanOriginal'], 'dup text')
        self.assertEqual(human_data.detail(f'e-{OTHER}-0')['humanOriginal'], 'old <b>level</b>', 'raw text, escaped by the page')

    def test_strategic_observations_resolve_only_listed_parent_files(self):
        d = human_data.detail('o-board-a-addendum')
        self.assertEqual((d['observation']['grid'], d['observationFrom'], d['strategy']), (GRID, 'o-board-a',
                                                                                          'Clear the board.'))
        self.assertIsNone(d['action'])

    def test_unknown_or_unsafe_identifiers_are_refused(self):
        for identity in (None, '', '../x', f'e-{EPISODE}-1', f'e-{EPISODE}-99', f'e-{EPISODE[:-1]}-0',
                         'e-../../etc-0', 'o-../manifest', 'o-not-there', 'o-.hidden', f'x-{EPISODE}-0', 'h001'):
            self.assertIsNone(human_data.detail(identity), identity)


if __name__ == '__main__':
    unittest.main()
