"""Versioned strategy store that shares case references.

A *strategy* is a reusable, named, conditional decision rule: a trigger made of
observable facts, the action it prefers over an alternative, the expected
benefit and the boundary where it stops holding. New strategies may state this
as a structured ``rule`` (``RULE_FIELDS``); entries written before it existed
have only the ``summary`` and stay valid. A strategy is versioned and keeps a
change log (rationale for each change, applicability, expected benefit and an
optional detector reference). It does not hold evidence itself: it references
cases by id, each tagged ``supporting``, ``counterexample`` or ``uncertain``.
An optional ``provenance`` says whether it came from a human or from self-play.
An optional ``verifier`` names the read-only check of its mechanics
(``verifiers.py``); an entry without one is a hypothesis and is labelled so.
An optional ``sequence`` (``SEQUENCE_FIELDS``) keeps the order of a conditional
plan: the opportunity seen, what blocks it, the preparatory move, the conditional
continuation, the eventual payoff and the opportunity cost against the competing
move. A strategy with a sequence is ``provisional``: stored without proof of the
later links, which tools check one at a time where they can measure them.
An optional ``prerequisites`` list (``prerequisites.py``) states HARD necessary
mechanical conditions on engine facts (for example two visible disco balls);
``applicability`` stays a soft hint. A strategy whose prerequisites are unmet on
this board is not offered; legal actions and scores are unaffected. Entries
written before the field existed use the audited ``prerequisites.LEGACY`` table.
An optional ``tradeoffs`` list keeps what human players actually gave up for the
rule (``TRADEOFF_FIELDS``, one per reviewed human case): the opportunity they took,
the real competing action with its measured gain, their own verdict and what they
said would change it. Like case refs it is evidence: it is appended, never replaced
by a later summary, so a refinement cannot shrink a human trade-off into a smaller
generic one. The newest ones are shown with the strategy (``humanTradeoffs``).

The initial prompt receives compact summaries (``applicable`` /
``compact_summaries``); the full case bodies are looked up on demand through the
bounded read-only tools in ``cases.py``. Evaluation freezes the file and the
recalled set; logs capture which strategies were offered and cited so recall can
later be re-weighted by usefulness, confidence or staleness (deferred).
"""
import hashlib
import json
from pathlib import Path

from ..llm_common import atomic_io
from . import prerequisites as prerequisites_module

SEED_PATH = Path(__file__).with_name('strategies.json')
CASE_TAGS = ('supporting', 'counterexample', 'uncertain')
RULE_FIELDS = ('trigger', 'preference', 'alternative', 'benefit', 'boundary')
MAX_RULE_CHARS = 240
# Order of a conditional plan; any subset of at least two steps may be stated.
SEQUENCE_FIELDS = ('opportunity', 'blocker', 'preparation', 'continuation', 'payoff', 'opportunityCost')
MIN_SEQUENCE_STEPS = 2
# A human trade-off: what was preferred, over which actual competing gain, the player's verdict, and (optional)
# what they said would change it.
TRADEOFF_FIELDS = ('opportunity', 'competing', 'judgement')
TRADEOFF_OPTIONAL = ('override',)
MAX_TRADEOFFS = 12        # stored per strategy (older ones stay in previousVersions)
SHOWN_TRADEOFFS = 2       # newest ones in the prompt
MAX_TRADEOFF_LINE = 360


def clean_rule(value):
    """The structured conditional rule, bounded; None unless every field is stated."""
    if not isinstance(value, dict) or any(
            not isinstance(value.get(k), str) or not value[k].strip() for k in RULE_FIELDS):
        return None
    return {k: value[k].strip()[:MAX_RULE_CHARS] for k in RULE_FIELDS}


def rule_text(rule):
    """One-line form of a structured rule (duplicate checks); empty without a complete rule."""
    rule = clean_rule(rule)
    return '' if rule is None else (f'When {rule["trigger"]}, prefer {rule["preference"]} over {rule["alternative"]}: '
                                    f'{rule["benefit"]}. Not when {rule["boundary"]}.')


def clean_sequence(value):
    """The bounded ordered plan (``SEQUENCE_FIELDS``), or None with fewer than two stated steps."""
    if not isinstance(value, dict):
        return None
    out = {k: value[k].strip()[:MAX_RULE_CHARS] for k in SEQUENCE_FIELDS
           if isinstance(value.get(k), str) and value[k].strip()}
    return out if len(out) >= MIN_SEQUENCE_STEPS else None


def sequence_text(sequence):
    """One-line form of a sequence (duplicate checks); empty without one."""
    sequence = clean_sequence(sequence)
    return '' if sequence is None else ' '.join(f'{k}: {v}.' for k, v in sequence.items())


def clean_tradeoff(value, *, stored=False):
    """A bounded human trade-off, or None unless opportunity, competing and judgement are stated.

    ``stored=True`` also requires the ``caseId`` it came from and keeps its ``provenance``.
    """
    if not isinstance(value, dict) or any(
            not isinstance(value.get(k), str) or not value[k].strip() for k in TRADEOFF_FIELDS):
        return None
    out = {k: value[k].strip()[:MAX_RULE_CHARS] for k in TRADEOFF_FIELDS + TRADEOFF_OPTIONAL
           if isinstance(value.get(k), str) and value[k].strip()}
    if stored:
        if not isinstance(value.get('caseId'), str) or not value['caseId']:
            return None
        out['caseId'] = value['caseId']
        if isinstance(value.get('provenance'), dict):
            out['provenance'] = value['provenance']
    return out


def tradeoff_text(tradeoff):
    """One prompt line: ``<opportunity> over <competing>: <judgement>. Would switch: <override>.``"""
    text = f'{tradeoff["opportunity"]} over {tradeoff["competing"]}: {tradeoff["judgement"]}'
    if tradeoff.get('override'):
        text += f' Would switch: {tradeoff["override"]}'
    return text[:MAX_TRADEOFF_LINE]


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
        if 'rule' in entry and clean_rule(entry['rule']) != entry['rule']:
            raise ValueError(f'A strategy rule needs {RULE_FIELDS}, each non-empty and at most {MAX_RULE_CHARS} chars.')
        # Only the form is checked: an id that this version does not know loads and shows as unverified.
        if 'verifier' in entry and not (isinstance(entry['verifier'], str) and entry['verifier'].isidentifier()):
            raise ValueError('A strategy verifier must be an identifier (leave it out when there is none).')
        if 'sequence' in entry and clean_sequence(entry['sequence']) != entry['sequence']:
            raise ValueError(f'A strategy sequence needs at least {MIN_SEQUENCE_STEPS} of {SEQUENCE_FIELDS}, '
                             f'each non-empty and at most {MAX_RULE_CHARS} chars.')
        if 'prerequisites' in entry and prerequisites_module.clean(entry['prerequisites']) != entry['prerequisites']:
            raise ValueError('Strategy prerequisites must be a list of {"fact", "min"/"max"} conditions '
                             'or {"anyOf": [...]} groups (see llm_v2/prerequisites.py).')
        if 'tradeoffs' in entry and (not isinstance(entry['tradeoffs'], list) or len(entry['tradeoffs']) > MAX_TRADEOFFS
                                     or any(clean_tradeoff(t, stored=True) != t for t in entry['tradeoffs'])):
            raise ValueError(f'Strategy tradeoffs must be at most {MAX_TRADEOFFS} items with {TRADEOFF_FIELDS} '
                             f'(optional {TRADEOFF_OPTIONAL}), a caseId and an optional provenance.')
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
               expected_benefit=None, detector_ref=None, add_case_refs=None, rule=None, provenance=None,
               verifier=None, sequence=None, prerequisites=None, add_tradeoffs=None):
        """Create the next version of an existing strategy, retaining the change log.

        ``add_tradeoffs`` appends human trade-offs (``clean_tradeoff(stored=True)``); one
        from a case that is already listed is skipped. Trade-offs survive a new summary:
        they are evidence like case refs, not text that could contradict it.

        The previous version's fields carry over unless overridden. The change
        rationale, applicability, expected benefit and detector reference are all
        retained in the new ``changeLog`` entry, with the ``provenance`` of this
        change when given. A new ``summary`` without a ``rule`` drops the earlier
        structured rule, which would otherwise contradict the new text (the prior
        version keeps it). It also drops the ``verifier`` unless one is given: a
        check of the old mechanics must not vouch for the new text, and the old
        ``sequence`` and ``prerequisites`` unless new ones are given (without stored
        prerequisites the audited legacy entry for the id, if any, applies again).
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
            updated.pop('rule', None)
            updated.pop('verifier', None)
            updated.pop('sequence', None)
            updated.pop('prerequisites', None)
        if prerequisites is not None:
            updated['prerequisites'] = prerequisites
        if rule is not None:
            updated['rule'] = rule
        if verifier is not None:
            updated['verifier'] = verifier
        if sequence is not None:
            updated['sequence'] = sequence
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
        for item in add_tradeoffs or []:
            tradeoff = clean_tradeoff(item, stored=True)
            if tradeoff is None:
                raise ValueError(f'A tradeoff needs {TRADEOFF_FIELDS} and a caseId.')
            kept = updated.get('tradeoffs', [])
            if all(t['caseId'] != tradeoff['caseId'] for t in kept):
                updated['tradeoffs'] = (kept + [tradeoff])[-MAX_TRADEOFFS:]
        updated['changeLog'] = current['changeLog'] + [{
            'version': updated['version'], 'date': date, 'rationale': rationale,
            'applicability': updated['applicability'], 'expectedBenefit': updated['expectedBenefit'],
            'detectorRef': updated.get('detectorRef'),
            **({'provenance': provenance} if provenance else {}),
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
        return atomic_io.write_text(target, json.dumps(document, indent=2) + '\n')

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
        Hard ``prerequisites`` (stored or legacy) must also hold on the engine
        facts of ``evidence['facts']``; an unmeasured fact never excludes.
        """
        return self.gate(evidence)['matched']

    def gate(self, evidence):
        """``{'matched': [...], 'excluded': [{'id', 'reason', ...}]}`` for this board.

        ``reason`` is ``goalTypes``, ``signals`` (soft relevance) or
        ``prerequisites`` (with the unmet conditions and their source).
        """
        active = {g['type'] for g in evidence['board']['goals'] if g['cleared'] < g['target']}
        present = _present_signals(evidence)
        facts = evidence.get('facts')
        matched, excluded = [], []
        for entry in self._by_id.values():
            conditions = entry['applicability']
            goals = conditions.get('goalTypes')
            if goals and not (set(goals) & active):
                excluded.append({'id': entry['id'], 'reason': 'goalTypes'})
                continue
            signals = conditions.get('signals')
            if signals and not (set(signals) & present):
                excluded.append({'id': entry['id'], 'reason': 'signals'})
                continue
            hard = prerequisites_module.check(entry, facts)
            if hard['status'] == 'unmet':
                excluded.append({'id': entry['id'], 'reason': 'prerequisites', 'source': hard['source'],
                                 'unmet': hard['unmet']})
                continue
            matched.append(json.loads(json.dumps(entry)))
        return {'matched': matched, 'excluded': excluded}

    def compact_summaries(self, entries=None, *, limit=None):
        """Compact prompt-facing summaries with case-ref ids (not full bodies)."""
        entries = self.strategies() if entries is None else entries
        if limit is not None:
            entries = entries[:limit]
        out = []
        for entry in entries:
            out.append({
                'id': entry['id'], 'version': entry['version'], 'name': entry['name'],
                'summary': entry['summary'], **({'rule': entry['rule']} if entry.get('rule') else {}),
                **({'sequence': entry['sequence'], 'certainty': 'provisional'} if entry.get('sequence') else {}),
                **({'humanTradeoffs': [tradeoff_text(t) for t in entry['tradeoffs'][-SHOWN_TRADEOFFS:][::-1]]}
                   if entry.get('tradeoffs') else {}),
                'expectedBenefit': entry['expectedBenefit'],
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
