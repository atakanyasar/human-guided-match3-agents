#!/usr/bin/env python3
"""Derive a repaired V2 strategy memory from an existing one with a reviewed, deterministic spec.

A repair spec (``scripts/llm_v2_repairs/*.json``) names a parent memory and, per
strategy, the version it was reviewed against and the replacement text, rule,
sequence, prerequisites and human trade-offs, each traced to a stored case. This
script makes NO model call and never writes the parent: it creates a new
learning-run-like directory::

    output/llm-v2-learning/<UTC timestamp>-<spec name>/
        run.json            kind "memory-repair", activeMemory v001, parent paths and hashes
        memory/v000/        byte copy of the parent strategies.json and cases.json
        memory/v001/        repaired strategies.json (cases.json unchanged) + meta.json diff

Every edit is an ordinary ``StrategyStore.revise``: the prior version stays in
``previousVersions`` and the change log gains an entry with the repair's rationale
and provenance. Cases are never added or changed. A trade-off must come from a
human case that the strategy already references, so blind training still hides it
(``policy.derived_strategy_ids`` excludes strategies by case ref). A spec reviewed
against another strategy version, an over-long field or an unknown prerequisite
fact is refused instead of being truncated or dropped.

    python3 scripts/llm_v2_repair_memory.py scripts/llm_v2_repairs/20261221-opportunity-tradeoffs.json
    python3 scripts/play_llm_v2.py --memory output/llm-v2-learning/<run>
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import memory as memory_module, policy, prerequisites  # noqa: E402
from agents.match3.llm_v2.cases import CaseStore  # noqa: E402
from agents.match3.llm_v2.strategies import (  # noqa: E402
    StrategyStore, TRADEOFF_FIELDS, TRADEOFF_OPTIONAL, clean_rule, clean_sequence, clean_tradeoff)
import llm_v2_strategy_generator as generator  # noqa: E402

LEARNING = ROOT / 'output' / 'llm-v2-learning'
MAX_SUMMARY = 600
MAX_RATIONALE = 600
EDIT_FIELDS = {'strategy', 'expectVersion', 'rationale', 'summary', 'rule', 'sequence', 'prerequisites',
               'expectedBenefit', 'tradeoffs'}
CARRIED = ('rule', 'sequence', 'prerequisites', 'verifier')  # a new summary keeps these unless the edit replaces them
DIFF_SKIP = ('previousVersions', 'changeLog', 'version')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _strict(value, cleaned, what):
    if cleaned != value:
        raise ValueError(f'{what} is malformed or over its length limit (it would be changed when stored).')


def _tradeoff(item, current, case_store, name):
    """One stored trade-off from a spec item; the case must be a human case the strategy references."""
    if not isinstance(item, dict) or set(item) - {'caseId', *TRADEOFF_FIELDS, *TRADEOFF_OPTIONAL}:
        raise ValueError(f'{current["id"]}: a tradeoff has only caseId, {TRADEOFF_FIELDS} and {TRADEOFF_OPTIONAL}.')
    case_id = item.get('caseId')
    case = case_store.get(case_id) if isinstance(case_id, str) else None
    if case is None:
        raise ValueError(f'{current["id"]}: tradeoff case {case_id!r} is not in the memory.')
    if all(ref['id'] != case_id for ref in current['caseRefs']):
        raise ValueError(f'{current["id"]}: tradeoff case {case_id} is not one of its case refs.')
    origin = generator.provenance(case)
    if origin['origin'] != 'human':
        raise ValueError(f'{current["id"]}: tradeoff case {case_id} is not a human decision.')
    stored = {**{k: item[k] for k in TRADEOFF_FIELDS + TRADEOFF_OPTIONAL if item.get(k)}, 'caseId': case_id,
              'provenance': {**{k: origin[k] for k in ('source', 'episode', 'step', 'level') if k in origin},
                             'reason': origin['reason'], 'repair': name}}
    _strict(stored, clean_tradeoff(stored, stored=True), f'{current["id"]}: tradeoff from {case_id}')
    return stored


def apply(spec, strategy_store, case_store, *, date):
    """Apply every edit of ``spec`` in order to the in-memory store; returns the diff. Raises ``ValueError``."""
    name = spec['name']
    diff = []
    for edit in spec['edits']:
        unknown = set(edit) - EDIT_FIELDS
        if unknown:
            raise ValueError(f'Unknown edit fields {sorted(unknown)}.')
        sid = edit['strategy']
        current = strategy_store.get(sid)
        if current is None:
            raise ValueError(f'Unknown strategy {sid}.')
        if current['version'] != edit['expectVersion']:
            raise ValueError(f'{sid} is version {current["version"]}; the repair was reviewed against '
                             f'{edit["expectVersion"]}.')
        if not isinstance(edit.get('rationale'), str) or not edit['rationale'].strip() \
                or len(edit['rationale']) > MAX_RATIONALE:
            raise ValueError(f'{sid}: rationale must be a non-empty string of at most {MAX_RATIONALE} chars.')
        summary = edit.get('summary')
        if summary is not None and (not isinstance(summary, str) or not summary.strip() or len(summary) > MAX_SUMMARY):
            raise ValueError(f'{sid}: summary must be a non-empty string of at most {MAX_SUMMARY} chars.')
        for key, clean in (('rule', clean_rule), ('sequence', clean_sequence)):
            if edit.get(key) is not None:
                _strict(edit[key], clean(edit[key]), f'{sid}: {key}')
        if edit.get('prerequisites') is not None:  # only facts the engine measures
            _strict(edit['prerequisites'], prerequisites.clean(edit['prerequisites'], known_only=True),
                    f'{sid}: prerequisites')
        tradeoffs = [_tradeoff(item, current, case_store, name) for item in edit.get('tradeoffs') or []]
        before = {k: v for k, v in current.items() if k not in DIFF_SKIP}
        carried = {k: current.get(k) for k in CARRIED} if summary is not None else {}
        updated = strategy_store.revise(
            sid, rationale=edit['rationale'], date=date, summary=summary,
            rule=edit.get('rule', carried.get('rule')), sequence=edit.get('sequence', carried.get('sequence')),
            prerequisites=edit.get('prerequisites', carried.get('prerequisites')), verifier=carried.get('verifier'),
            expected_benefit=edit.get('expectedBenefit'), add_tradeoffs=tradeoffs,
            provenance={'origin': 'human', 'reason': 'stated', 'via': 'memory-repair', 'repair': name,
                        'cases': [t['caseId'] for t in tradeoffs]})
        after = {k: v for k, v in updated.items() if k not in DIFF_SKIP}
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        diff.append({'id': sid, 'oldVersion': current['version'], 'newVersion': updated['version'],
                     'changedFields': changed, 'before': {k: before.get(k) for k in changed},
                     'after': {k: after.get(k) for k in changed},
                     'effectivePrerequisites': {'before': prerequisites.effective(current),
                                                'after': prerequisites.effective(updated)}})
    missing = strategy_store.missing_case_refs(case_store)
    if missing:
        raise ValueError(f'Unresolved strategy case refs {missing}.')
    return diff


def derive(spec_path, *, out=None, now=None):
    """Write the repaired memory run; returns its directory. Nothing is written when an edit is refused."""
    spec_path = Path(spec_path)
    spec = json.loads(spec_path.read_text(encoding='utf8'))
    parent = ROOT / spec['parent'] if not Path(spec['parent']).is_absolute() else Path(spec['parent'])
    strategies_path, cases_path, _ = memory_module.resolve(parent)
    strategy_store, case_store = StrategyStore.load(strategies_path), CaseStore.load(cases_path)
    now = now or datetime.now(timezone.utc)
    diff = apply(spec, strategy_store, case_store, date=spec.get('date') or now.strftime('%Y-%m-%d'))
    root = Path(out) if out else LEARNING / f'{now.strftime("%Y%m%dT%H%M%S%fZ")}-{spec["name"]}'
    if root.exists():
        raise ValueError(f'{root} already exists; a repair never overwrites a run.')
    v000, v001 = root / 'memory' / 'v000', root / 'memory' / 'v001'
    v000.mkdir(parents=True)
    v001.mkdir(parents=True)
    for source, name in ((strategies_path, 'strategies.json'), (cases_path, 'cases.json')):
        shutil.copyfile(source, v000 / name)
    shutil.copyfile(cases_path, v001 / 'cases.json')
    strategy_store.save(v001 / 'strategies.json')
    created = now.isoformat(timespec='seconds')
    parent_record = {'memory': _rel(Path(strategies_path).parent), 'strategiesSha256': _sha(strategies_path),
                     'casesSha256': _sha(cases_path)}
    spec_record = {'path': _rel(spec_path), 'sha256': _sha(spec_path), 'name': spec['name'],
                   'reason': spec.get('reason'), 'evidenceRuns': spec.get('evidenceRuns') or []}
    (v000 / 'meta.json').write_text(json.dumps(
        {'version': 'v000', 'status': 'parent-copy', 'createdUtc': created, 'parent': parent_record},
        indent=2) + '\n', encoding='utf8')
    (v001 / 'meta.json').write_text(json.dumps(
        {'version': 'v001', 'status': 'active', 'parent': 'v000', 'createdUtc': created, 'changeClass': 'repair',
         'repair': spec_record, 'parentMemory': parent_record, 'diff': diff,
         'note': 'Derived by a reviewed repair spec; no model call. The parent memory is unchanged and every prior '
                 'strategy version is kept in previousVersions.'}, indent=2) + '\n', encoding='utf8')
    (root / 'run.json').write_text(json.dumps(
        {'schemaVersion': 1, 'runId': root.name, 'kind': 'memory-repair', 'status': 'completed',
         'createdUtc': created, 'completedUtc': created, 'activeMemory': 'v001', 'policyId': policy.POLICY_ID,
         'parentMemory': parent_record, 'repair': spec_record,
         'summary': {'memoryPath': _rel(v001), 'repairedStrategies': [d['id'] for d in diff]}},
        indent=2) + '\n', encoding='utf8')
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('spec', help='repair spec JSON (scripts/llm_v2_repairs/*.json)')
    parser.add_argument('--out', help='run directory to create (default: output/llm-v2-learning/<ts>-<name>)')
    args = parser.parse_args(argv)
    root = derive(args.spec, out=args.out)
    meta = json.loads((root / 'memory' / 'v001' / 'meta.json').read_text(encoding='utf8'))
    for item in meta['diff']:
        print(f'{item["id"]}: v{item["oldVersion"]} -> v{item["newVersion"]} ({", ".join(item["changedFields"])})')
    print(f'Repaired memory: {_rel(root / "memory" / "v001")}\nPlay with it: python3 scripts/play_llm_v2.py '
          f'--memory {_rel(root)}')


if __name__ == '__main__':
    main()
