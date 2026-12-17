"""Deduplicated, stable case store with replay provenance.

A *case* is one studied decision: where it came from (replay provenance), the
state, the action taken, the rationale (original human text kept separate from
later inference), the alternatives considered, the expectation (mechanical vs.
decision-utility) and the observed outcome (marked refill-dependent, a single
rollout interpreted as one outcome). Strategies reference cases by id.

Contract:
  * Runtime access is strictly read-only; evaluation freezes the file.
  * ``append`` adds new cases only. It de-duplicates by a content fingerprint
    (replay provenance + action + original rationale) and by id, and refuses to
    overwrite an existing id with different content, so old data is never
    rewritten. Training uses this to grow the store (append-only ``save``).
  * ``list_refs`` / ``fetch`` are the bounded read-only tools the decision and
    training paths use to look cases up on demand by id.
"""
import hashlib
import json
import re
from pathlib import Path

from ..llm_common import atomic_io

SEED_PATH = Path(__file__).with_name('cases.json')
LABELS = ('verified', 'hypothesis')
_SLUG = re.compile(r'[^a-z0-9]+')


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)


def _slug(text):
    return _SLUG.sub('-', str(text).lower()).strip('-') or 'case'


def content_fingerprint(case):
    """Identity of a case for de-duplication across ids.

    Keyed on replay provenance (state fingerprint), the canonical action and the
    original human rationale, so the same studied decision is stored once even if
    proposed under two ids.
    """
    provenance = case.get('provenance', {})
    body = _canonical({
        'stateFingerprint': provenance.get('stateFingerprint'),
        'episode': provenance.get('episode'),
        'step': provenance.get('step'),
        'level': provenance.get('level'),
        'seed': provenance.get('seed'),
        'action': case.get('action'),
        'original': (case.get('rationale') or {}).get('original'),
    })
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def make_id(case):
    """Deterministic, human-readable id from provenance + action."""
    provenance = case.get('provenance', {})
    parts = [provenance.get('source', 'case')]
    if provenance.get('episode') is not None:
        parts.append(_slug(provenance['episode']))
        parts.append(f"s{provenance.get('step')}")
    else:
        parts.append(_slug(provenance.get('level', 'level')))
        parts.append(_slug(provenance.get('seed', 'seed')))
    parts.append(content_fingerprint(case)[:8])
    return '-'.join(parts)


class CaseStore:
    def __init__(self, cases):
        self._by_id = {}
        self._by_content = {}
        for case in cases:
            self._add(case)

    @classmethod
    def load(cls, path=None):
        data = json.loads(Path(path or SEED_PATH).read_text(encoding='utf8'))
        if not isinstance(data, dict) or data.get('schemaVersion') != 1:
            raise ValueError('Unsupported case store schema.')
        return cls(data['cases'])

    def _validate(self, case):
        required = {'id', 'provenance', 'state', 'action', 'rationale', 'label'}
        if not isinstance(case, dict) or not required <= case.keys():
            raise ValueError('Case is missing required fields.')
        if case['label'] not in LABELS:
            raise ValueError('Case label must be verified or hypothesis.')
        if not isinstance(case['provenance'], dict) or not case['provenance'].get('source'):
            raise ValueError('Case provenance must name a source.')
        if not isinstance(case['rationale'], dict) or 'original' not in case['rationale']:
            raise ValueError('Case rationale must separate original from inferred.')
        return case

    def _add(self, case):
        case = self._validate(case)
        identity = case['id']
        content = content_fingerprint(case)
        if identity in self._by_id:
            if _canonical(self._by_id[identity]) != _canonical(case):
                raise ValueError(f'Refusing to rewrite existing case: {identity}')
            return False
        if content in self._by_content:
            # Same studied decision under a different id: a duplicate, skipped.
            return False
        stored = json.loads(json.dumps(case))
        self._by_id[identity] = stored
        self._by_content[content] = identity
        return True

    def append(self, case):
        """Add a new case (training only). Returns True if newly stored.

        Fills ``id`` and the content fingerprint deterministically if omitted.
        """
        case = dict(case)
        case.setdefault('id', make_id(case))
        case.setdefault('contentFingerprint', content_fingerprint(case))
        return self._add(case)

    def append_or_get(self, case):
        """Append a case; return ``(stored, id)`` where ``id`` is the stored id.

        When the same studied decision already exists under another id (content
        duplicate), returns that EXISTING id so strategy case refs never point at
        an id that was not stored.
        """
        case = dict(case)
        case.setdefault('id', make_id(case))
        case.setdefault('contentFingerprint', content_fingerprint(case))
        existing = self._by_content.get(content_fingerprint(case))
        if existing is not None:
            return False, existing
        return self._add(case), case['id']

    def save(self, path=None):
        """Persist append-only (training only). Evaluation never calls this."""
        target = Path(path or SEED_PATH)
        existing = json.loads(target.read_text(encoding='utf8')) if target.exists() else {}
        document = {
            'schemaVersion': 1,
            'note': existing.get('note', 'Deduplicated case store with replay provenance; append-only.'),
            'cases': self.cases(),
        }
        return atomic_io.write_text(target, json.dumps(document, indent=2) + '\n')

    def cases(self):
        return [json.loads(json.dumps(v)) for v in self._by_id.values()]

    def get(self, identity):
        value = self._by_id.get(identity)
        return json.loads(json.dumps(value)) if value is not None else None

    def source(self, identity):
        """The provenance source of a case (e.g. ``human-episode``) without copying it; None when unknown."""
        value = self._by_id.get(identity)
        return value['provenance'].get('source') if value is not None else None

    def list_refs(self, ids=None, *, limit=None):
        """Bounded compact references (id + one-line summary) for the prompt/tools."""
        chosen = list(self._by_id.values()) if ids is None else [
            self._by_id[i] for i in ids if i in self._by_id]
        if limit is not None:
            chosen = chosen[:limit]
        refs = []
        for case in chosen:
            rationale = case.get('rationale', {})
            summary = (rationale.get('inferred') or rationale.get('original')
                       or case.get('decisionImpact') or '').strip()
            refs.append({'id': case['id'], 'source': case['provenance'].get('source'),
                         'action': case.get('action'), 'label': case.get('label'),
                         'summary': summary[:160]})
        return refs

    def fetch(self, ids, *, limit=None):
        """Bounded full case bodies looked up by id (read-only tool)."""
        if isinstance(ids, str):
            ids = [ids]
        out = [self.get(i) for i in ids if i in self._by_id]
        return out if limit is None else out[:limit]

    def for_state(self, state_fingerprint, *, episode=None, step=None):
        """Cases recorded for this exact board state, or for the same recorded
        episode step (used to exclude the case's own evidence in blind mode).

        ``state_fingerprint`` is the config-independent board fingerprint
        (``policy.board_fingerprint``), so it still matches after the strategy or
        case store changes.
        """
        out = []
        for c in self._by_id.values():
            p = c['provenance']
            same_state = bool(state_fingerprint) and p.get('stateFingerprint') == state_fingerprint
            same_step = episode is not None and p.get('episode') == episode and p.get('step') == step
            if same_state or same_step:
                out.append(json.loads(json.dumps(c)))
        return out

    def fingerprint(self):
        body = _canonical(sorted((content_fingerprint(c) for c in self._by_id.values())))
        return hashlib.sha256(body.encode()).hexdigest()[:16]
