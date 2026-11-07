import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
from scripts.inspect_candy_level import decode, diagram

ROOT=Path(__file__).resolve().parents[1]


class CandyReferenceTests(unittest.TestCase):
    def fixture(self):
        return [{'totalLevel':46,'episode':4,'level':11,'gameData':json.dumps({
            'tileMap':[['002005','006007','002004008']], 'moveLimit':15,
            'numberOfColours':5,'gameModeName':'Light up','scoreTargets':[20000,50000,90000]})}]

    def test_compound_codes_and_diagram(self):
        result=decode(self.fixture())
        self.assertEqual(result['cells'][2]['elements'],['randomCandy','doubleJelly','liquoriceLock'])
        self.assertEqual(result['elementCounts']['regularFrosting'],1)
        self.assertFalse(result['playable'])
        ET.fromstring(diagram(result))

    def test_unknown_codes_fail_without_guessing(self):
        source=self.fixture()
        game=json.loads(source[0]['gameData']);game['tileMap'][0][0]='999'
        source[0]['gameData']=game
        with self.assertRaises(ValueError):decode(source)
        with self.assertRaises(ValueError):decode([])

    def test_verified_level_geometry(self):
        result=json.loads((ROOT/'levels/reference/candy-classic-46.json').read_text())
        self.assertEqual((result['width'],result['height'],result['moves'],result['colorCount']),(9,9,15,5))
        self.assertEqual(len(result['cells']),81)
        counts=result['elementCounts']
        self.assertEqual((counts['regularFrosting'],counts['doubleJelly'],counts['liquoriceLock'],counts['candyCannon']),(16,9,9,9))
        locked=[c['position'] for c in result['cells'] if 'liquoriceLock' in c['elements']]
        self.assertEqual(locked,[[r,c] for r in range(3,6) for c in range(3,6)])
