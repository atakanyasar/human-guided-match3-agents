"""Versioned strategy store that shares case references.

A *strategy* is a reusable, named decision pattern. It is versioned and keeps a
change log (rationale for each change, applicability, expected benefit and an
optional detector reference). It does not hold evidence itself: it references
cases by id, each tagged ``supporting``, ``counterexample`` or ``uncertain``.

The initial prompt receives compact summaries (``applicable`` /
``compact_summaries``); the full case bodies are looked up on demand through the
bounded read-only tools in ``cases.py``. Evaluation freezes the file and the
recalled set; logs capture which strategies were offered and cited so recall can
later be re-weighted by usefulness, confidence or staleness (deferred).
"""
import hashlib
import json
from pathlib import Path

SEED_PATH = Path(__file__).with_name('strategies.json')
CASE_TAGS = ('supporting', 'counterexample', 'uncertain')


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)


class StrategyStore:
    def __init__(self, strategies):
        self._by_id = {}
        for entry in strategies:
            self._add(entry)

    @classmethod
    def load(cls, path=None):
        data = json.loads(Path(path or SEED_PATH).read_text(encoding='utf8'))
        if not isinstance(data, dict) or data.get('schemaVersion') != 1:
            raise ValueError('Unsupported strategy store schema.')
        return cls(data['strategies'])

    def _validate(self, entry):
        required = {'id', 'version', 'name', 'summary', 'applicability',
                    'expectedBenefit', 'caseRefs', 'changeLog'}
        if not isinstance(entry, dict) or not required <= entry.keys():
            raise ValueError('Strategy is missing required fields.')
        if type(entry['version']) is not int or entry['version'] < 1:
            raise ValueError('Strategy version must be a positive integer.')
        if not isinstance(entry['applicability'], dict):
            raise ValueError('Strategy applicability must be an object.')
        if not isinstance(entry['caseRefs'], list):
            raise ValueError('Strategy caseRefs must be a list.')
        for ref in entry['caseRefs']:
            if not isinstance(ref, dict) or ref.get('tag') not in CASE_TAGS or 'id' not in ref:
                raise ValueError('Each case ref needs an id and a supporting/counterexample/uncertain tag.')
        if not isinstance(entry['changeLog'], list) or not entry['changeLog']:
            raise ValueError('Strategy must keep a non-empty change log.')
        return entry

    def _add(self, entry):
        entry = self._validate(entry)
        identity = entry['id']
        if identity in self._by_id:
            if _canonical(self._by_id[identity]) != _canonical(entry):
                raise ValueError(f'Refusing to rewrite existing strategy without a revision: {identity}')
            return False
        self._by_id[identity] = json.loads(json.dumps(entry))
        return True

    def append(self, entry):
        """Add a new strategy (training only). Returns True if newly stored."""
        return self._add(entry)

    def revise(self, identity, *, rationale, date, summary=None, applicability=None,
               expected_benefit=None, detector_ref=None, add_case_refs=None):
        """Create the next version of an existing strategy, retaining the change log.

        The previous version's fields carry over unless overridden. The change
        rationale, applicability, expected benefit and detector reference are all
        retained in the new ``changeLog`` entry.
        """
        current = self._by_id.get(identity)
        if current is None:
            raise ValueError(f'Cannot revise unknown strategy: {identity}')
        updated = json.loads(json.dumps(current))
        # Retain the COMPLETE prior version (not just its change-log line) so every
        # version stays reviewable and an evaluation can be re-run against it.
        prior = {k: v for k, v in current.items() if k != 'previousVersions'}
        updated['previousVersions'] = list(current.get('previousVersions', [])) + [prior]
        updated['version'] = current['version'] + 1
        if summary is not None:
            updated['summary'] = summary
        if applicability is not None:
            updated['applicability'] = applicability
        if expected_benefit is not None:
            updated['expectedBenefit'] = expected_benefit
        if detector_ref is not None:
            updated['detectorRef'] = detector_ref
        for ref in add_case_refs or []:
            if ref.get('tag') not in CASE_TAGS or 'id' not in ref:
                raise ValueError('Each added case ref needs an id and a valid tag.')
            if any(r['id'] == ref['id'] for r in updated['caseRefs']):
                raise ValueError(f'Case {ref["id"]} is already referenced by {identity}; '
                                 'a re-tag needs its own reviewed revision.')
            updated['caseRefs'].append(dict(ref, addedInVersion=updated['version']))
        updated['changeLog'] = current['changeLog'] + [{
            'version': updated['version'], 'date': date, 'rationale': rationale,
            'applicability': updated['applicability'], 'expectedBenefit': updated['expectedBenefit'],
            'detectorRef': updated.get('detectorRef'),
        }]
        self._by_id[identity] = self._validate(updated)
        return updated

    def save(self, path=None):
        target = Path(path or SEED_PATH)
        existing = json.loads(target.read_text(encoding='utf8')) if target.exists() else {}
        document = {
            'schemaVersion': 1,
            'note': existing.get('note', 'Versioned strategies referencing cases by id; append/revise only.'),
            'strategies': self.strategies(),
        }
        target.write_text(json.dumps(document, indent=2) + '\n', encoding='utf8')
        return target

    def strategies(self):
        return [json.loads(json.dumps(v)) for v in self._by_id.values()]

    def version(self, identity, number):
        """A specific (current or retained prior) version of a strategy, or None."""
        current = self._by_id.get(identity)
        if current is None:
            return None
        for entry in current.get('previousVersions', []) + [current]:
            if entry['version'] == number:
                return json.loads(json.dumps({k: v for k, v in entry.items() if k != 'previousVersions'}))
        return None

    def missing_case_refs(self, case_store):
        """``[(strategy id, case id)]`` for refs that do not resolve in ``case_store``."""
        return [(entry['id'], ref['id']) for entry in self._by_id.values()
                for ref in entry['caseRefs'] if case_store.get(ref['id']) is None]

    def get(self, identity):
        value = self._by_id.get(identity)
        return json.loads(json.dumps(value)) if value is not None else None

    def applicable(self, evidence):
        """Strategies whose applicability conditions the current evidence meets.

        A condition may require active goal types (``goalTypes``) and/or detector
        signals that fire on at least one candidate (``signals``). Missing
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

    def compact_summaries(self, entries=None, *, limit=None):
        """Compact prompt-facing summaries with case-ref ids (not full bodies)."""
        entries = self.strategies() if entries is None else entries
        if limit is not None:
            entries = entries[:limit]
        out = []
        for entry in entries:
            out.append({
                'id': entry['id'], 'version': entry['version'], 'name': entry['name'],
                'summary': entry['summary'], 'expectedBenefit': entry['expectedBenefit'],
                'detectorRef': entry.get('detectorRef'),
                'caseRefs': [{'id': r['id'], 'tag': r['tag']} for r in entry['caseRefs']],
            })
        return out

    def fingerprint(self):
        body = _canonical([(_canonical(v), v['version'])
                           for v in sorted(self._by_id.values(), key=lambda e: e['id'])])
        return hashlib.sha256(body.encode()).hexdigest()[:16]


def _present_signals(evidence):
    """Detector signal names that fire (non-zero / true) on at least one candidate."""
    present = set()
    for row in evidence['rows']:
        for result in row['detectors'].values():
            for signal, value in result.get('signals', {}).items():
                if value:
                    present.add(signal)
    return present
