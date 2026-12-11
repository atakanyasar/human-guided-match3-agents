"""Selectable strategy/case memory for the LLM strategy agent (v2).

A *memory* is one pair of ``strategies.json`` + ``cases.json``. The shipped pair
next to this module is the immutable **baseline**; it is selected by default
(``None`` or ``"baseline"``) and is never written by the learning orchestrator.

Learned memories live in learning-run directories
(``output/llm-v2-learning/<run>/memory/vNNN/``). A memory spec may be:

* ``None`` / ``"baseline"`` — the shipped files;
* a memory version directory containing ``strategies.json`` and ``cases.json``;
* a learning-run directory (contains ``run.json``) — resolves to that run's
  ACTIVE memory version (the last adopted one, or its parent copy).

Only data files are read; nothing is imported or executed from a memory.
"""
import hashlib
import json
from pathlib import Path

from .cases import CaseStore, SEED_PATH as CASES_PATH
from .strategies import StrategyStore, SEED_PATH as STRATEGIES_PATH

BASELINE = 'baseline'


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(spec=None):
    """Return ``(strategies_path, cases_path, label)`` for a memory spec."""
    if spec is None or spec == BASELINE:
        return STRATEGIES_PATH, CASES_PATH, BASELINE
    root = Path(spec)
    if (root / 'run.json').is_file():
        run = json.loads((root / 'run.json').read_text(encoding='utf8'))
        active = run.get('activeMemory')
        if not isinstance(active, str) or not active.startswith('v') or not active[1:].isdigit():
            raise ValueError(f'Learning run {root} has no active memory version yet.')
        root = root / 'memory' / active
    strategies, cases = root / 'strategies.json', root / 'cases.json'
    if not strategies.is_file() or not cases.is_file():
        raise ValueError(f'Not a V2 memory (needs strategies.json and cases.json): {root}')
    return strategies, cases, str(root)


def load(spec=None):
    """``(StrategyStore, CaseStore)`` for a memory spec (read-only use)."""
    strategies, cases, _ = resolve(spec)
    return StrategyStore.load(strategies), CaseStore.load(cases)


def describe(spec=None):
    """Provenance of a memory: label/path, store fingerprints and file hashes."""
    strategies_path, cases_path, label = resolve(spec)
    strategy_store, case_store = StrategyStore.load(strategies_path), CaseStore.load(cases_path)
    return {'memory': label, 'strategiesPath': str(strategies_path), 'casesPath': str(cases_path),
            'strategyFingerprint': strategy_store.fingerprint(),
            'caseFingerprint': case_store.fingerprint(),
            'strategyVersions': {s['id']: s['version'] for s in strategy_store.strategies()},
            'caseCount': len(case_store.cases()),
            'strategiesSha256': _file_sha(strategies_path), 'casesSha256': _file_sha(cases_path)}
