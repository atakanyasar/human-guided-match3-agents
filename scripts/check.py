#!/usr/bin/env python3
"""One command for parameter validation, Python tests and static asset checks."""
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'backend'))
from agents.match3.config import load_parameters, parameter_hash


def main():
    try:
        parameters = load_parameters()
        for path in (ROOT / "backend/agents/match3").glob("*/parameters.json"):
            load_parameters(path)
        for asset in (ROOT / 'match3' / 'assets').glob('*.svg'):
            ET.parse(asset)
        html = (ROOT / 'match3' / 'index.html').read_text()
        for asset in ('app.js', 'theme.css'):
            if not (ROOT / 'match3' / asset).is_file() or asset not in html:
                raise ValueError(f'Missing UI asset: {asset}')
    except (OSError, ValueError, ET.ParseError) as exc:
        print(f'Check failed: {exc}', file=sys.stderr)
        return 1
    print(f'Parameters validated: {parameter_hash(parameters)[:12]}', flush=True)
    tests = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
    result = unittest.TextTestRunner(verbosity=1).run(tests)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
