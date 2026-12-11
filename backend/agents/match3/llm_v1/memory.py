"""Deduplicated strategy memory with provenance.

Stores reusable strategies, their applicability conditions and exemplar
state/action/rationale triples drawn from verified games and strategy docs.

Contract:
  * Runtime access is strictly read-only.
  * Each entry is labelled ``verified`` (traceable to a committed demonstration
    or strategy doc) or ``hypothesis`` (a proposed strategy not yet confirmed).
  * ``append`` adds new entries only. It de-duplicates by ``id`` and refuses to
    overwrite existing content with different content, so old data is never
    rewritten. Training uses this to grow memory; evaluation freezes it.
"""
import hashlib
import json
from pathlib import Path

SEED_PATH = Path(__file__).with_name('strategy_memory.json')
LABELS = ('verified', 'hypothesis')


class StrategyMemory:
    def __init__(self, entries):
        self._by_id = {}
        for entry in entries:
            self._add(entry)

    @classmethod
    def load(cls, path=None):
        data = json.loads(Path(path or SEED_PATH).read_text(encoding='utf8'))
        if not isinstance(data, dict) or data.get('schemaVersion') != 1:
            raise ValueError('Unsupported strategy memory schema.')
        return cls(data['strategies'])

    def _validate(self, entry):
        required = {'id', 'name', 'description', 'label', 'provenance', 'applicability'}
        if not isinstance(entry, dict) or not required <= entry.keys():
            raise ValueError('Strategy entry is missing required fields.')
        if entry['label'] not in LABELS:
            raise ValueError('Strategy label must be verified or hypothesis.')
        if not isinstance(entry['applicability'], dict):
            raise ValueError('Applicability must be an object.')
        return entry

    def _add(self, entry):
        entry = self._validate(entry)
        identity = entry['id']
        if identity in self._by_id:
            if _canonical(self._by_id[identity]) != _canonical(entry):
                raise ValueError(f'Refusing to rewrite existing strategy: {identity}')
            return False
        self._by_id[identity] = json.loads(json.dumps(entry))
        return True

    def append(self, entry):
        """Add a new strategy (training only). Returns True if newly stored."""
        return self._add(entry)

    def save(self, path=None):
        """Persist the current set append-only (training only).

        Preserves the seed note and schema. Never rewrites an existing entry:
        callers reach here through ``append``, which refuses conflicting ids.
        Evaluation never calls this; it only ``load``s a frozen file.
        """
        target = Path(path or SEED_PATH)
        existing = json.loads(target.read_text(encoding='utf8')) if target.exists() else {}
        document = {
            'schemaVersion': 1,
            'note': existing.get('note', 'Strategy memory with provenance; append-only.'),
            'strategies': self.strategies(),
        }
        target.write_text(json.dumps(document, indent=2) + '\n', encoding='utf8')
        return target

    def strategies(self):
        return [json.loads(json.dumps(v)) for v in self._by_id.values()]

    def applicable(self, evidence):
        """Strategies whose applicability conditions the current evidence meets.

        A condition may require active goal types (``goalTypes``) and/or detector
        signals that are non-zero on at least one candidate (``signals``). Missing
        conditions match everything, so broadly useful strategies always appear.
        """
        active = {g['type'] for g in evidence['board']['goals'] if g['cleared'] < g['target']}
        present = _present_signals(evidence)
        matched = []
        for entry in self._by_id.values():
            conditions = entry['applicability']
            goals = conditions.get('goalTypes')
            if goals and not (set(goals) & active):
                continue
            signals = conditions.get('signals')
            if signals and not (set(signals) & present):
                continue
            matched.append(json.loads(json.dumps(entry)))
        return matched

    def fingerprint(self):
        body = json.dumps([_canonical(v) for v in sorted(self._by_id.values(), key=lambda e: e['id'])],
                          sort_keys=True)
        return hashlib.sha256(body.encode()).hexdigest()[:16]


def _canonical(entry):
    return json.dumps(entry, sort_keys=True, separators=(',', ':'))


def _present_signals(evidence):
    """Detector signal names that fire (non-zero / true) on at least one candidate."""
    present = set()
    for row in evidence['rows']:
        for name, result in row['detectors'].items():
            for signal, value in result.get('signals', {}).items():
                if value:
                    present.add(signal)
    return present
