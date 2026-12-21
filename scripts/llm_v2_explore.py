#!/usr/bin/env python3
"""Exploration, provenance, novelty and paired-outcome helpers for V2 learning.

Pure offline helpers used by ``llm_v2_learn.py``; nothing here calls a model.

* ``decision_profile`` classifies a logged decision into a materially different
  decision type (combination, finish-vs-rocket, endgame risk, rocket route,
  special activation, setup, finish, low-signal) from the replayed tool evidence.
* ``prior_exposure`` walks the parent-memory provenance chain (learning run ->
  its parent memory -> ...) and counts which decision types, boards and
  strategies earlier runs already trained on, plus retained tool proposals,
  tool specs already sent to the Tool Author and pending strategy changes.
* ``choose_training`` / ``choose_held_out`` make a bounded, seeded selection:
  human disagreement first, then exploitation of strong recorded signals with an
  exposure discount, then exploration across the least-exposed decision types
  (including informative low-signal steps). Held-out states are picked to match
  the training decision types and to be distinct from the training states.
* ``tool_catalog`` / ``assess_novelty`` describe the current evidence tools and
  decide whether a reviewed proposal is new relative to the active strategy
  memory and those tools (explicit reviewer decision + deterministic checks).
* ``paired_outcomes`` / ``summarize_paired`` measure two decisions on the same
  state with common refill samples, so arms are compared pairwise.
"""
from collections import Counter
import difflib
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from match3 import canonical_action  # noqa: E402
from agents.match3.llm_v2 import plugins, tools  # noqa: E402
from agents.match3.llm_v2.detectors import DETECTORS  # noqa: E402
from agents.match3.llm_v2.strategies import StrategyStore, rule_text, sequence_text  # noqa: E402
import llm_v2_training as training  # noqa: E402

DECISION_TYPES = ('combo', 'finish-vs-rocket', 'endgame-risk', 'rocket-route', 'activate-special', 'setup',
                  'finish', 'low-signal')
LEGACY_TYPE = 'legacy-unclassified'
NOVELTY_DECISIONS = ('no-change', 'case-only', 'new-condition', 'new-strategy', 'new-tool', 'restatement')
KIND_NOVELTY = {'keep': 'no-change', 'link': 'case-only', 'refine': 'new-condition',
                'propose-strategy': 'new-strategy', 'propose-detector': 'new-tool'}
BEHAVIORAL_FIELDS = ('summary', 'rule', 'sequence', 'verifier', 'applicability', 'name', 'expectedBenefit',
                     'detectorRef', 'prerequisites')
# Parts of a lesson that can be new even when its wording overlaps an existing strategy.
NOVEL_PARTS = ('trigger', 'condition', 'opportunity', 'blocker', 'preparation', 'continuation', 'payoff')

# Deterministic duplicate thresholds (documented in docs/LLM_AGENT_V2.md).
SUMMARY_RATIO = 0.85      # word-sequence similarity of a revised summary to any version
SUMMARY_JACCARD = 0.8     # content-stem overlap of a revised summary to any version
MIN_ADDED_STEMS = 3       # a refine must add at least this many new content stems
CLAIM_COVERAGE = 0.7      # share of a new claim's stems already in one memory/tool text
STRATEGY_RATIO = 0.75     # a "new" strategy this similar to an existing one is a duplicate
STRATEGY_JACCARD = 0.6
MIN_NOVEL_STEMS = 2       # a named novel element needs this many stems absent from the strategy it overlaps
NOVEL_GROUNDING = 0.5     # ... and this share of its stems in the proposal's own rule/sequence/summary


def _read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf8')) if path.is_file() else default


def _key(action):
    return json.dumps(canonical_action(action), sort_keys=True)


# --- decision types ------------------------------------------------------------------

def _finishes(row):
    return row['detectors']['immediate_effect']['signals']['obstacleFinishes']


def _contacts(row):
    return row['detectors']['immediate_effect']['signals']['obstacleContacts']


def decision_profile(evidence, row, *, risk_moves=3):
    """Primary decision type, present features and an informativeness score.

    The type describes what the CHOICE on this board was about, so selection can
    spread reviews over materially different decisions instead of re-reviewing
    the same rocket question. Informativeness is the gap between the chosen
    action and the best available first-wave finish/contact plus the variety of
    shortlisted action kinds (0 means every option looked alike).
    """
    rows = evidence['rows']
    moves = evidence['board']['movesLeft']
    _, best_now, best_prep = training.rule_route(evidence)
    route = training._route(row)
    tags = Counter(r['tag'] for r in rows)
    best_finish = max((_finishes(r) for r in rows), default=0)
    best_contacts = max((_contacts(r) for r in rows), default=0)
    comparison = row['rocketPlan'].get('finishNowComparison') or {}
    activations = sum(1 for r in rows if r['action'].get('type') == 'activate')
    finish_gap, contact_gap = best_finish - _finishes(row), best_contacts - _contacts(row)
    features = []
    if tags.get('combine'):
        features.append('combo-available')
    if best_now > 0 and best_prep > 0:
        features.append('rocket-route-choice')
    elif best_now > 0 or best_prep > 0:
        features.append('rocket-available')
    finish_alt = bool(comparison.get('reviewFinishNow')) or (route in ('immediate', 'prepare')
                                                              and best_finish > _finishes(row))
    if finish_alt:
        features.append('finish-alternative')
    if activations:
        features.append('activation-available')
    if row['action'].get('type') == 'activate':
        features.append('activation-chosen')
    if route == 'prepare' or row['tag'] == 'create-special':
        features.append('setup-chosen')
    if row['rocketPlan']['preparesRocket']:
        features.append('refill-risk')
    if moves <= risk_moves:
        features.append('endgame')
    if finish_gap > 0:
        features.append('finish-gap')
    if route == 'combine' or 'combo-available' in features:
        kind = 'combo'
    elif finish_alt:
        kind = 'finish-vs-rocket'
    elif moves <= risk_moves:
        kind = 'endgame-risk'
    elif 'rocket-route-choice' in features or route in ('immediate', 'prepare'):
        kind = 'rocket-route'
    elif activations:
        kind = 'activate-special'
    elif 'setup-chosen' in features:
        kind = 'setup'
    elif best_finish > 0:
        kind = 'finish'
    else:
        kind = 'low-signal'
    shortlist_tags = sorted({rows[i]['tag'] for i in evidence['candidateOrder']})
    informativeness = round(max(0, finish_gap) + 0.5 * max(0, contact_gap)
                            + 0.5 * max(0, len(shortlist_tags) - 1), 3)
    return {'decisionType': kind, 'decisionFeatures': features, 'informativeness': informativeness,
            'finishGap': finish_gap, 'contactGap': contact_gap, 'shortlistTags': shortlist_tags}


def legacy_type(entry):
    """Decision type of a selection entry, inferred for runs made before typing."""
    if entry.get('decisionType'):
        return entry['decisionType']
    kinds = {s.get('kind') for s in entry.get('signals') or []}
    if entry.get('route') == 'combine':
        return 'combo'
    if entry.get('route') in ('immediate', 'prepare') or 'rocket-route-confusion' in kinds:
        return 'rocket-route'
    return LEGACY_TYPE


# --- provenance exposure ---------------------------------------------------------------

def _run_dir_for(spec, root):
    path = Path(spec)
    path = path if path.is_absolute() else Path(root) / path
    if (path / 'run.json').is_file():
        return path
    if path.parent.name == 'memory' and (path.parent.parent / 'run.json').is_file():
        return path.parent.parent
    return None


HUMAN_REASON = 'Recorded human reason: "'  # detail prefix of a ``human-reason`` signal; the closing quote ends it


def human_fingerprint(board, action, reason):
    """Identity of one human lesson: the same move on the same board for the same reason (spacing ignored)."""
    body = json.dumps([board, _key(action), ' '.join(str(reason).split())])
    return hashlib.sha256(body.encode('utf8')).hexdigest()[:32]


def human_evidence(entry):
    """``(decision, fingerprints)`` of the human evidence in one trained selection entry.

    ``decision`` is ``episode:step`` of an ingested recorded decision (else None). A
    self-play entry has neither, unless a human note named a preferred move and a reason.
    """
    origin = entry.get('origin') or {}
    decision = f'{origin["episode"]}:{origin["step"]}' if origin.get('kind') == 'human-discovery' else None
    prints = set()
    for signal in entry.get('signals') or []:
        evidence, action, reason = signal.get('evidence') or {}, None, None
        if signal.get('kind') == 'human-reason' and str(signal.get('detail')).startswith(HUMAN_REASON):
            action, reason = evidence.get('recordedAction'), signal['detail'][len(HUMAN_REASON):-1]
        elif signal.get('kind') == 'human-disagreement':
            action, reason = evidence.get('preferredAction'), evidence.get('text')
        if action and reason and entry.get('boardFingerprint'):
            prints.add(human_fingerprint(entry['boardFingerprint'], action, reason))
    return decision, prints


def prior_exposure(parent_spec, *, root=ROOT, max_depth=None):
    """What earlier learning runs in the parent-memory chain already trained on.

    ``reviewedBoards`` covers every trained board, from self-play and from humans.
    ``humanEvidence`` names only the human decisions (``episode:step``) and lessons
    (``human_fingerprint``) among them.

    Follows ``settings.parentMemory`` from run to run through the WHOLE chain
    (cycles stop the walk). ``max_depth`` limits it only when a caller asks;
    ``truncated`` then says whether older runs were left out. Runs made before
    decision typing are classified from their stored route/signals (``legacy_type``).
    """
    types, strategies = Counter(), Counter()
    boards, chain, tool_proposals, pending, authored, episodes = set(), [], [], [], [], []
    human_decisions, human_prints = set(), set()
    spec, seen, truncated = parent_spec, set(), False
    while spec and spec != 'baseline':
        if max_depth is not None and len(chain) >= max_depth:
            truncated = True
            break
        run_dir = _run_dir_for(spec, root)
        if run_dir is None:
            chain.append({'memory': str(spec), 'note': 'Not a learning run; provenance ends here.'})
            break
        if run_dir.resolve() in seen:
            break
        seen.add(run_dir.resolve())
        data = _read(run_dir / 'run.json', {}) or {}
        selection = _read(run_dir / 'selection.json', {}) or {}
        candidates = (_read(run_dir / 'candidates.json', {}) or {}).get('candidates', [])
        for path in sorted((run_dir / 'tool-authoring').glob('*/record.json')):
            record = _read(path, {}) or {}
            finished_call = record.get('modelCalled') and record.get('outcome') not in (None, 'calling', 'author-error')
            if record.get('specFingerprint') and finished_call:
                authored.append({'run': run_dir.name, 'name': record.get('name'), 'outcome': record.get('outcome'),
                                 'specFingerprint': record['specFingerprint']})
            if record.get('episodeFingerprint') and finished_call:
                episodes.append({'run': run_dir.name, 'outcome': record.get('outcome'),
                                 'episodeFingerprint': record['episodeFingerprint']})
        trained = [e for e in selection.get('steps', []) if e.get('status') == 'training']
        run_types = Counter(legacy_type(e) for e in trained)
        types.update(run_types)
        boards.update(e['boardFingerprint'] for e in trained if e.get('boardFingerprint'))
        for entry in trained:
            decision, prints = human_evidence(entry)
            human_decisions.update([decision] if decision else [])
            human_prints.update(prints)
        for candidate in candidates:
            if candidate.get('strategy') and candidate.get('kind') in ('link', 'refine', 'propose-strategy'):
                strategies[candidate['strategy']] += 1
            if candidate.get('detector') and candidate.get('status') == 'retained-for-review':
                tool_proposals.append({'name': candidate['detector'], 'summary': candidate.get('summary'),
                                       'run': run_dir.name})
            if candidate.get('status') == 'pending-comparison':
                pending.append({'run': run_dir.name, 'candidate': candidate.get('id'),
                                'strategy': candidate.get('strategy'), 'kind': candidate.get('kind'),
                                'revisedSummary': candidate.get('revisedSummary')})
        chain.append({'run': run_dir.name, 'trainingSteps': [e.get('step') for e in trained],
                      'decisionTypes': dict(sorted(run_types.items())),
                      'outcome': (data.get('activation') or {}).get('outcome'),
                      'activeMemory': data.get('activeMemory')})
        spec = (data.get('settings') or {}).get('parentMemory')
    return {'chain': chain, 'depth': len([c for c in chain if 'run' in c]),
            'truncated': truncated, 'decisionTypes': dict(sorted(types.items())),
            'strategiesTargeted': dict(sorted(strategies.items())), 'reviewedBoards': sorted(boards),
            'humanEvidence': {'decisions': sorted(human_decisions), 'fingerprints': sorted(human_prints)},
            'toolProposals': tool_proposals, 'pendingChanges': pending, 'authoredTools': authored,
            'authoredEpisodes': episodes}


def summary_sha(strategy_store, identity):
    """Hash of a strategy's current summary (None when the strategy does not exist)."""
    entry = strategy_store.get(identity or '')
    return hashlib.sha256(entry['summary'].encode('utf8')).hexdigest() if entry else None


def pending_edits(parent_spec, *, root=ROOT):
    """Behavioral edits still pending in the WHOLE parent-memory chain, oldest first.

    An edit keeps one ``lineage`` while later runs carry it; its newest state
    decides, so an edit adopted, rejected or superseded later is not returned.
    ``attempts`` lists the real (non-fake) comparisons already made with the
    held-out boards they used. ``baseSummarySha256`` is the strategy text the
    review replaced (from the run that first proposed the edit).
    """
    out, decided, seen, spec = [], set(), set(), parent_spec
    while True:  # ends at the baseline, at a memory without a run, or on a cycle
        run_dir = _run_dir_for(spec, root) if spec and spec != 'baseline' else None
        if run_dir is None or run_dir.resolve() in seen:
            break
        seen.add(run_dir.resolve())
        settings = (_read(run_dir / 'run.json', {}) or {}).get('settings') or {}
        selection = _read(run_dir / 'selection.json', {}) or {}
        validation = _read(run_dir / 'validation.json', {}) or {}
        behavioral = validation.get('behavioral') or {}
        compared = (validation.get('behavioralEdits') or {}).get('candidates') or []
        focus = (behavioral.get('coverage') or {}).get('focusTypes') or []
        for candidate in (_read(run_dir / 'candidates.json', {}) or {}).get('candidates', []):
            lineage = candidate.get('lineage') or f'{run_dir.name}:{candidate.get("id")}'
            if lineage in decided:
                continue
            decided.add(lineage)
            if candidate.get('status') != 'pending-comparison':
                continue
            attempts = list(candidate.get('attempts') or [])
            if candidate['id'] in compared and behavioral.get('status') == 'ran' and not behavioral.get('fakeModel'):
                attempts.append({'run': run_dir.name, 'verdict': behavioral.get('verdict'),
                                 'boards': [h['boardFingerprint'] for h in selection.get('heldOutStates') or []
                                            if h.get('boardFingerprint')
                                            and (not focus or h.get('decisionType') in focus)]})
            base = candidate.get('baseSummarySha256')
            parent_copy = run_dir / 'memory' / 'v000' / 'strategies.json'
            if base is None and candidate.get('kind') == 'refine' and parent_copy.is_file():
                base = summary_sha(StrategyStore.load(parent_copy), candidate.get('strategy'))
            out.append({'run': run_dir.name, 'lineage': lineage, 'attempts': attempts, 'baseSummarySha256': base,
                        'origin': candidate.get('origin') or {'kind': 'game-log', 'gameLog': settings.get('gameLog'),
                                                              'step': candidate.get('step')},
                        'candidate': candidate})
        spec = settings.get('parentMemory')
    return out[::-1]


# --- seeded selection --------------------------------------------------------------

def _human(entry):
    return any(s['kind'] == 'human-disagreement' for s in entry.get('signals') or [])


def choose_training(rows, *, max_cases, explore_fraction, seed, exposure, reviewed_boards=()):
    """Bounded seeded selection; marks chosen rows ``training`` in place.

    Order: human disagreement (all, up to ``max_cases``); then ``exploit`` slots
    by recorded-signal score discounted by prior exposure of the decision type;
    then ``explore`` slots (``ceil(remaining * explore_fraction)``) drawn with a
    seeded RNG from the least-exposed decision type, weighting each step by
    0.5 + score + informativeness. Unflagged steps qualify for exploration only
    when informative. Boards reviewed earlier in the chain are skipped.
    Returns ``(picked, record)``.
    """
    rng = random.Random(f'llm-v2-explore|{seed}')
    picked, draws, counts = [], [], Counter()
    reviewed = set(reviewed_boards)

    def exposure_of(kind):
        return exposure.get(kind, 0) + counts[kind]

    available = []
    for entry in rows:
        if entry['boardFingerprint'] in reviewed:
            entry['status'] = 'already-reviewed'
            entry['reason'] = 'This exact board was reviewed by an earlier run in the provenance chain.'
        else:
            available.append(entry)

    def take(entry, mode, why):
        entry.update(status='training', selectionMode=mode, priorExposure=exposure_of(entry['decisionType']),
                     reason=why)
        counts[entry['decisionType']] += 1
        picked.append(entry)
        available.remove(entry)

    for entry in [e for e in available if _human(e)][:max_cases]:
        take(entry, 'human', f'Human disagreement or note on a {entry["decisionType"]} decision '
                             f'(prior exposure {exposure_of(entry["decisionType"])}).')
    remaining = max_cases - len(picked)
    explore = min(remaining, math.ceil(remaining * explore_fraction)) if remaining > 0 and explore_fraction > 0 else 0
    exploit = remaining - explore
    exploited = 0
    for _ in range(exploit):
        flagged = [e for e in available if e['score'] > 0]
        if not flagged:
            break
        best = max(flagged, key=lambda e: (e['score'] / (1 + exposure_of(e['decisionType'])), -e['step']))
        prior = exposure_of(best['decisionType'])
        take(best, 'exploit', f'Strongest recorded signal after an exposure discount: score {best["score"]} / '
                              f'(1 + {prior} earlier "{best["decisionType"]}" cases).')
        exploited += 1
    explore += exploit - exploited
    for draw in range(explore):
        pool = [e for e in available if e['signals'] or e['informativeness'] > 0]
        if not pool:
            break
        keys = {kind: (exposure_of(kind), rng.random()) for kind in sorted({e['decisionType'] for e in pool})}
        kind = min(keys, key=keys.get)
        within = sorted((e for e in pool if e['decisionType'] == kind), key=lambda e: e['step'])
        weights = [round(0.5 + e['score'] + e['informativeness'], 3) for e in within]
        chosen = rng.choices(within, weights=weights)[0]
        prior = exposure_of(kind)
        draws.append({'draw': draw, 'decisionType': kind, 'typeExposure': prior,
                      'typesConsidered': {k: v[0] for k, v in keys.items()},
                      'steps': [e['step'] for e in within], 'weights': weights, 'chosen': chosen['step']})
        low = '' if chosen['signals'] else ' (low-signal but informative)'
        take(chosen, 'explore', f'Exploration{low}: "{kind}" had the least prior exposure ({prior}) among '
                                f'{len(keys)} available decision types; seeded draw among {len(within)} steps.')
    record = {'seed': str(seed), 'exploreFraction': explore_fraction, 'maxCases': max_cases,
              'humanPicks': sum(1 for e in picked if e['selectionMode'] == 'human'),
              'exploitPicks': exploited, 'explorePicks': len(draws), 'draws': draws,
              'pickedTypes': dict(sorted(counts.items())),
              'availableTypes': dict(sorted(Counter(e['decisionType'] for e in rows
                                                    if e.get('status') != 'already-reviewed').items()))}
    return picked, record


def choose_all_moves(rows, *, exposure, reviewed_boards=(), stored_boards=(), limit=None, limit_reason=None):
    """``--all-moves``: every logged step in game order, with or without signals; marks rows in place.

    Skips only boards reviewed earlier in the chain, boards already stored as
    parent cases, and steps beyond ``limit`` (what an explicit budget or series
    cap surely pays for; human notes are kept first). Steps cut by the limit are
    not marked as reviewed, so a follow-up run selects them. Returns
    ``(picked, record)``; ``record['selectionCounts']`` adds up to the logged steps.
    """
    reviewed, stored, counts = set(reviewed_boards), set(stored_boards), Counter()
    skipped, available = [], []

    def skip(entry, status, code, reason):
        entry.update(status=status, skipCode=code, reason=reason)
        skipped.append({'step': entry['step'], 'code': code, 'reason': reason})

    for entry in rows:
        if entry['boardFingerprint'] in reviewed:
            skip(entry, 'already-reviewed', 'reviewed-in-chain',
                 'This exact board was reviewed by an earlier run in the provenance chain.')
        elif entry['boardFingerprint'] in stored:
            skip(entry, 'already-reviewed', 'stored-case', 'This exact board is already a stored case of the parent memory.')
        else:
            available.append(entry)
    chosen = {e['step'] for e in sorted(available, key=lambda e: not _human(e))[:limit]}
    picked = [e for e in available if e['step'] in chosen]
    for entry in available:
        if entry['step'] not in chosen:
            skip(entry, 'not-selected', 'budget', f'Not reviewed in this run: {limit_reason}. A follow-up run with this '
                                                  'run as --parent-memory selects it.')
            continue
        kind = entry['decisionType']
        entry.update(status='training', selectionMode='human' if _human(entry) else 'all-moves',
                     priorExposure=exposure.get(kind, 0) + counts[kind],
                     reason='All-moves review of every logged step'
                            + ('.' if entry['signals'] else ' (no recorded learning signal).'))
        counts[kind] += 1
    record = {'mode': 'all-moves', 'humanPicks': sum(1 for e in picked if e['selectionMode'] == 'human'),
              'pickedTypes': dict(sorted(counts.items())),
              'availableTypes': dict(sorted(Counter(e['decisionType'] for e in available).items())),
              'selectionCounts': {'logged': len(rows), 'selected': len(picked),
                                  'selectedWithoutSignal': sum(1 for e in picked if not e['signals']),
                                  'skipped': dict(sorted(Counter(s['code'] for s in skipped).items()))},
              'skipped': sorted(skipped, key=lambda s: s['step'])}
    return picked, record


def choose_held_out(rows, *, quota, focus_types, seed, training_steps=(), same_game=True, excluded_boards=()):
    """Decision-relevant held-out states, distinct from the training states.

    Round-robin over the training decision types; within a type a seeded draw.
    Same-game states adjacent (±1 step) to a training step are used only when no
    other state of that type remains (flagged ``adjacentToTraining``). Never
    fills with unrelated states: missing types are reported as coverage gaps.
    Marks chosen rows ``held-out`` in place and returns them.
    """
    rng = random.Random(f'llm-v2-heldout|{seed}')
    excluded = set(excluded_boards)
    held = []

    def eligible(entry, strict):
        if entry.get('status') in ('training', 'held-out') or entry['boardFingerprint'] in excluded:
            return False
        return not (same_game and strict and any(abs(entry['step'] - s) <= 1 for s in training_steps))

    types = [t for t in dict.fromkeys(focus_types)]
    for strict in (True, False):
        progress = True
        while progress and len(held) < quota:
            progress = False
            for kind in types:
                if len(held) >= quota:
                    break
                pool = sorted((e for e in rows if e['decisionType'] == kind and eligible(e, strict)),
                              key=lambda e: e['step'])
                if not pool:
                    continue
                chosen = rng.choice(pool)
                adjacent = same_game and any(abs(chosen['step'] - s) <= 1 for s in training_steps)
                chosen.update(status='held-out', focusType=kind, adjacentToTraining=adjacent,
                              reason=f'Held out: same decision type ("{kind}") as a training case'
                                     + (', adjacent to a training step (no other state of this type)'
                                        if adjacent else '') + '; never reviewed or stored.')
                held.append(chosen)
                progress = True
    return held


def coverage(training_rows, held_rows, min_focused):
    out = {}
    for entry in training_rows:
        out.setdefault(entry['decisionType'], {'training': 0, 'heldOut': 0})['training'] += 1
    for entry in held_rows:
        out.setdefault(entry['decisionType'], {'training': 0, 'heldOut': 0})['heldOut'] += 1
    for item in out.values():
        item['sufficient'] = item['training'] == 0 or item['heldOut'] >= min_focused
    return out


# --- tools and novelty ---------------------------------------------------------------

_DETECTOR_TEXT = {
    'immediate_effect': 'first-wave obstacle contacts, obstacle finishes and cleared tiles of each legal action',
    'obstacle_finish': 'counts obstacles whose last layer the action removes this turn',
    'power_up_creation': 'which specials (rockets, bombs, colour balls) an action creates and the goal reach of a '
                         'created rocket when fired later',
    'color_ball': 'colour-ball creation and colour-ball goal value',
    'combination': 'whether an action combines two adjacent power-ups and the combined effect',
    'preparation': 'one-move setups: a match next turn that creates a rocket, with prepared distinct reach and '
                   'follow-up action',
}


def tool_catalog(active_tools=None):
    """Compact description of the read-only evidence that exists.

    The entries that compare actions or name a best one serve training and the fallback
    ranking; the decision model does not see them (``tools.VERDICT_KEYS``).
    ``active_tools`` adds the automatically activated tools of the memory in use.
    """
    manifest = {p['name']: p for p in plugins.load_manifest().get('plugins', [])}
    catalog = [
        {'name': 'all-actions index', 'provides': 'every legal action with a one-word tag: combine, create-rocket, '
                                                  'create-special, prepare-rocket, finish, clear, move'},
        {'name': 'action facts', 'provides': 'per legal action: obstacle contacts, obstacle finishes, cleared '
                                             'tiles, created specials, rocket reach now and prepared reach'},
        {'name': 'rocketPlan.immediateRocketReach', 'provides': 'distinct obstacles a rocket created now reaches '
                                                                'when it is fired on a later move'},
        {'name': 'rocketPlan.prepareVsImmediate', 'provides': 'compares prepared rocket reach next turn with the best '
                                                              'immediate rocket reach: preparation-dominates, '
                                                              'immediate-matches-or-beats or no-payoff-turn-left'},
        {'name': 'rocketPlan.finishNowComparison',
         'provides': 'compares creating a rocket now (finishes now plus later activation contacts over two turns) '
                     'with the best obstacle finish available now; flags finish now when the best finish now is at '
                     'least half of creation finishes plus reach, or no move remains to fire it'},
        {'name': 'goalEffect', 'provides': 'engine-measured credit per active goal type: first wave, guaranteed '
                                           'minimum after the known fall, and what stays uncertain'},
        {'name': 'tactics', 'provides': 'for a bounded number of moves: specials created, kept or used, XX.XX '
                                        'light-ball shapes opened or broken with what the gap still needs, the credit '
                                        'distribution over every random propeller target, and visible means left for '
                                        'goals only blasts damage'},
        {'name': 'bestFinishNow', 'provides': 'the legal action with the most estimated obstacle finishes this turn, '
                                              'or nothing when none is estimated'},
        {'name': 'rocketPlan repositionable / needsCombination',
         'provides': 'whether a rocket can be shifted by one legal swap before firing and whether the value needs '
                     'a power-up combination'},
        {'name': 'board summary', 'provides': 'active goals, remaining goal counts and moves left'},
        {'name': 'case and action-detail retrieval', 'provides': 'bounded on-demand case bodies and full per-action '
                                                                 'evidence during a decision'},
    ]
    for detector in DETECTORS:
        text = _DETECTOR_TEXT.get(detector.id) or (manifest.get(detector.id) or {}).get('description')
        catalog.append({'name': f'detector:{detector.id}', 'provides': text or 'approved detector (no description)'})
    if active_tools:
        running = {detector.id for detector in active_tools.detectors}
        catalog += [{'name': f'detector:{entry["name"]}', 'provides': entry['description']}
                    for entry in active_tools.entries if entry['name'] in running]
    return {'toolsVersion': tools.TOOLS_VERSION, 'toolsFingerprint': tools.fingerprint(active_tools), 'tools': catalog}


_STOP = set('a an the and or of to in on for with when than then this that it its is are be by as at from if only '
            'not no any one each more most less can will would should over into per their there these those which '
            'while about also but so do does has have was were been being such other own same very'.split())
_SUFFIXES = ('ations', 'ation', 'ions', 'ion', 'ings', 'ing', 'ies', 'ed', 'es', 'ly', 's')


def _stem(word):
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def _words(text):
    return re.findall(r"[a-z0-9]+", str(text or '').lower())


def stems(text):
    return {_stem(w) for w in _words(text) if w not in _STOP and len(w) > 1}


def similarity(a, b):
    """``(sequence ratio, content-stem Jaccard)`` between two texts."""
    ratio = difflib.SequenceMatcher(None, _words(a), _words(b)).ratio()
    sa, sb = stems(a), stems(b)
    jaccard = len(sa & sb) / len(sa | sb) if sa | sb else 1.0
    return round(ratio, 3), round(jaccard, 3)


def claim_coverage(claim, text):
    """Share of the claim's content stems already present in ``text`` (0 for an empty claim)."""
    sc = stems(claim)
    return round(len(sc & stems(text)) / len(sc), 3) if sc else 0.0


def memory_texts(strategy_store):
    out = []
    for entry in strategy_store.strategies():
        out.append((f'{entry["id"]}@v{entry["version"]}', f'{entry["summary"]} {rule_text(entry.get("rule"))} '
                                                          f'{sequence_text(entry.get("sequence"))}'.strip()))
        for prior in entry.get('previousVersions', []):
            out.append((f'{entry["id"]}@v{prior["version"]}', prior['summary']))
    return out


def memory_history(strategy_store, *, versions=3, chars=320):
    """Compact current + recent previous summaries for the reviewer packet."""
    return [{'id': e['id'], 'version': e['version'], 'caseRefs': len(e['caseRefs']),
             'previous': [{'version': p['version'], 'summary': p['summary'][:chars]}
                          for p in e.get('previousVersions', [])[-versions:]]}
            for e in strategy_store.strategies()]


def _sanitize_stated(stated):
    if not isinstance(stated, dict):
        return None
    decision = stated.get('decision')
    if decision not in NOVELTY_DECISIONS:
        return None
    return {'decision': decision, 'closestExisting': str(stated.get('closestExisting') or '')[:120],
            'newClaim': str(stated.get('newClaim') or '')[:240], 'evidence': str(stated.get('evidence') or '')[:400],
            'novelElement': str(stated.get('novelElement') or '').strip()[:240]}


def _novel_part(text):
    """``(part, text)`` of a stated novel element ``"<part>: <what memory lacks>"``; part may be omitted."""
    head, sep, rest = text.partition(':')
    part = head.strip().lower()
    return (part, rest.strip()) if sep and part in NOVEL_PARTS else ('', text.strip())


def novel_element_check(proposal, stated, strategy_store, closest, earlier=()):
    """Is the reviewer's named novel element absent from the overlapping strategy and grounded in the proposal?

    Overlap alone does not make a lesson a restatement: a new trigger, condition,
    preparation or payoff can sit inside familiar wording. The element must add
    ``MIN_NOVEL_STEMS`` stems that the closest strategy (all its versions, rule and
    sequence; every strategy when none is named) lacks, and ``NOVEL_GROUNDING`` of its
    stems must appear in the proposal's own text, so a free-floating claim cannot
    rescue a retelling. Returns a check dict, or None when no element was named.
    """
    element = (stated or {}).get('novelElement') or ''
    if not element:
        return None
    part, text = _novel_part(element)
    base = closest.split('@')[0] if closest else ''
    entries = [strategy_store.get(base)] if strategy_store.get(base) else strategy_store.strategies()
    known = set()
    for entry in entries:
        for version in [entry] + list(entry.get('previousVersions', [])):
            known |= stems(f'{version["summary"]} {rule_text(version.get("rule"))} '
                           f'{sequence_text(version.get("sequence"))}')
    for _, prior_text in earlier:
        known |= stems(prior_text)
    own = ' '.join([proposal.get('revisedSummary') or proposal.get('summary') or '', rule_text(proposal.get('rule')),
                    sequence_text(proposal.get('sequence'))])
    added = sorted(stems(text) - known)
    grounded = claim_coverage(text, own)
    novel = len(added) >= MIN_NOVEL_STEMS and grounded >= NOVEL_GROUNDING
    return {'check': 'novel-element', 'duplicate': False, 'novel': novel, 'part': part or None,
            'detail': f'Named {part or "element"} adds {len(added)} stems absent from '
                      f'{base or "every strategy"}: {added[:12]}; {grounded} of it is in the proposal\'s own text '
                      f'(novel at >= {MIN_NOVEL_STEMS} stems and >= {NOVEL_GROUNDING}).', 'added': added[:24]}


def assess_novelty(proposal, strategy_store, catalog, *, pending_tools=(), earlier=()):
    """Explicit reviewer novelty decision + deterministic duplicate checks.

    ``earlier`` holds ``(label, text)`` summaries already proposed by earlier
    candidates of the same run, so a second retelling is caught as well.
    Returns ``{'decision', 'reviewerDecision', 'source', 'checks', ...}``. The
    final decision is ``restatement`` (or ``duplicate-tool``) when the reviewer
    says so or any deterministic check finds a duplicate; a reviewer
    ``no-change``/``case-only`` on a behavioral proposal downgrades it;
    otherwise the decision implied by the proposal kind.
    """
    earlier = list(earlier)
    kind = proposal['kind']
    stated = _sanitize_stated(proposal.get('novelty'))
    reviewer = stated['decision'] if stated else None
    claim = stated['newClaim'] if stated else ''
    checks, closest = [], stated['closestExisting'] if stated else None
    tool_texts = [(t['name'], t['provides']) for t in catalog['tools']]

    def check(name, duplicate, detail, **extra):
        checks.append({'check': name, 'duplicate': bool(duplicate), 'detail': detail, **extra})

    if kind == 'refine':
        target = strategy_store.get(proposal['strategy'])
        revised = proposal.get('revisedSummary')
        if revised:
            history = [(f'v{target["version"]}', target['summary'])] + [
                (f'v{p["version"]}', p['summary']) for p in target.get('previousVersions', [])] + earlier
            scored = [(label,) + similarity(revised, text) for label, text in history]
            label, ratio, jaccard = max(scored, key=lambda s: (s[1], s[2]))
            check('summary-similarity', ratio >= SUMMARY_RATIO or jaccard >= SUMMARY_JACCARD,
                  f'Closest earlier version {label}: sequence {ratio}, stem overlap {jaccard} '
                  f'(duplicate at >= {SUMMARY_RATIO} / {SUMMARY_JACCARD}).', closest=label)
            known = set().union(*(stems(text) for _, text in history))
            added = sorted(stems(revised) - known)
            check('added-content', len(added) < MIN_ADDED_STEMS,
                  f'{len(added)} content stems absent from every earlier version: {added[:12]}', added=added[:24])
        else:
            check('summary-unchanged', False, 'No revised summary: applicability and case refs only.')
    if kind == 'propose-strategy':
        summary = proposal.get('revisedSummary') or proposal.get('summary') or ''
        scored = [(entry['id'],) + similarity(summary, entry['summary']) for entry in strategy_store.strategies()]
        scored += [(label,) + similarity(summary, text) for label, text in earlier]
        if scored:
            sid, ratio, jaccard = max(scored, key=lambda s: (s[1], s[2]))
            closest = closest if strategy_store.get(closest or '') else sid
            check('strategy-duplicate', ratio >= STRATEGY_RATIO or jaccard >= STRATEGY_JACCARD,
                  f'Closest existing strategy {sid}: sequence {ratio}, stem overlap {jaccard}.', closest=sid)
        rule = rule_text(proposal.get('rule'))
        if rule and strategy_store.strategies():  # the structured rule may restate one under a new summary
            sid, ratio, jaccard = max(
                ((entry['id'],) + similarity(rule, rule_text(entry.get('rule')) or entry['summary'])
                 for entry in strategy_store.strategies()), key=lambda s: (s[1], s[2]))
            check('rule-duplicate', ratio >= STRATEGY_RATIO or jaccard >= STRATEGY_JACCARD,
                  f'Closest existing rule {sid}: sequence {ratio}, stem overlap {jaccard}.', closest=sid)
    if kind == 'propose-detector':
        name = str(proposal.get('name') or '')
        summary = proposal.get('summary') or ''
        names = {t['name'].split(':')[-1] for t in catalog['tools']} | {p.get('name') for p in pending_tools}
        best = max([(t, claim_coverage(summary, text)) for t, text in tool_texts]
                   + [(p.get('name'), claim_coverage(summary, p.get('summary') or '')) for p in pending_tools],
                   key=lambda s: s[1], default=(None, 0))
        check('tool-duplicate', name in names or best[1] >= CLAIM_COVERAGE,
              (f'Name {name!r} already exists. ' if name in names else '')
              + f'Closest tool/proposal {best[0]!r} covers {best[1]} of the summary (duplicate at >= '
              f'{CLAIM_COVERAGE}).', closest=best[0])
    if kind in ('refine', 'propose-strategy', 'propose-detector'):
        if claim:
            mem = max(((label, claim_coverage(claim, text))
                       for label, text in memory_texts(strategy_store) + earlier),
                      key=lambda s: s[1], default=(None, 0))
            check('claim-in-memory', mem[1] >= CLAIM_COVERAGE,
                  f'{mem[1]} of the new claim is already in {mem[0]} (duplicate at >= {CLAIM_COVERAGE}).',
                  closest=mem[0])
            if kind != 'propose-detector':
                tool = max(((label, claim_coverage(claim, text)) for label, text in tool_texts),
                           key=lambda s: s[1], default=(None, 0))
                check('claim-in-tools', tool[1] >= CLAIM_COVERAGE,
                      f'{tool[1]} of the new claim is already computed by {tool[0]!r}.', closest=tool[0])
        else:
            checks.append({'check': 'claim-stated', 'duplicate': False, 'informational': True,
                           'detail': 'The reviewer stated no new claim; deterministic checks only.'})
    duplicate = any(c['duplicate'] for c in checks)
    expected = KIND_NOVELTY.get(kind)
    behavioral = kind in ('refine', 'propose-strategy')
    novel = None
    if behavioral:
        overlapped = proposal.get('strategy') if kind == 'refine' else closest
        novel = novel_element_check(proposal, stated, strategy_store, overlapped, earlier)
        if novel:
            checks.append(novel)
    novel_ok = bool(novel and novel['novel'])
    if reviewer == 'restatement' or (duplicate and not (behavioral and novel_ok)):
        decision = 'duplicate-tool' if kind == 'propose-detector' else 'restatement'
    elif behavioral and reviewer in ('no-change', 'case-only') and not novel_ok:
        decision = reviewer
    else:
        decision = expected
    out = {'decision': decision, 'reviewerDecision': reviewer, 'expectedForKind': expected,
           'source': 'reviewer+deterministic' if reviewer else 'deterministic-only',
           'newClaim': claim, 'closestExisting': closest, 'reviewerEvidence': (stated or {}).get('evidence'),
           'checks': checks}
    if behavioral and novel_ok and decision == expected:
        # Kept as a provisional conditional strategy: it overlaps memory but adds a grounded new element.
        out.update(novelElement=stated['novelElement'], provisional=True,
                   overlapAccepted=duplicate or reviewer in ('no-change', 'case-only'))
    return out


def change_class(diff):
    """``behavioral`` if a strategy's decision text/conditions change, else ``case-only``."""
    for item in diff:
        if item['oldVersion'] is None or set(item['changedFields']) & set(BEHAVIORAL_FIELDS):
            return 'behavioral'
    return 'case-only'


# --- paired outcomes ---------------------------------------------------------------

def paired_outcomes(env, parent_action, candidate_action, samples):
    """Both arms' actions rolled out with the SAME refill samples (common seeds)."""
    parent = training._rollouts(env, parent_action, samples)
    candidate = parent if _key(parent_action) == _key(candidate_action) else \
        training._rollouts(env, candidate_action, samples)
    deltas = [c['goalsClearedDelta'] - p['goalsClearedDelta'] for p, c in zip(parent, candidate)]
    return {'samples': samples, 'parent': [p['goalsClearedDelta'] for p in parent],
            'candidate': [c['goalsClearedDelta'] for c in candidate], 'pairedDeltas': deltas,
            'meanPairedDelta': round(sum(deltas) / len(deltas), 3) if deltas else 0.0}


def summarize_paired(states, *, fake, min_effect):
    """Verdict over focused paired states: improved, regressed or inconclusive."""
    ok = [s for s in states if s.get('ok')]
    changed = [s for s in ok if s['changed']]
    wins = sum(1 for s in changed if s['paired']['meanPairedDelta'] > 0)
    losses = sum(1 for s in changed if s['paired']['meanPairedDelta'] < 0)
    mean = round(sum(s['paired']['meanPairedDelta'] for s in ok) / len(ok), 3) if ok else 0.0
    out = {'focusedStates': len(states), 'decided': len(ok), 'changedDecisions': len(changed),
           'pairedWins': wins, 'pairedLosses': losses, 'meanPairedGoalDelta': mean,
           'minEffect': min_effect}
    if fake:
        out.update(verdict='inconclusive', why='Offline fake model: the comparison exercises the pipeline only.')
    elif not changed:
        out.update(verdict='inconclusive', why='The candidate memory changed no focused decision.')
    elif mean <= -min_effect and losses > wins:
        out.update(verdict='regressed', why=f'Paired goal delta {mean} with {losses} losses vs {wins} wins.')
    elif mean >= min_effect and wins > losses:
        out.update(verdict='improved', why=f'Paired goal delta {mean} with {wins} wins vs {losses} losses.')
    else:
        out.update(verdict='inconclusive', why=f'Paired goal delta {mean} ({wins} wins, {losses} losses) is '
                                               f'below the {min_effect} effect threshold or mixed.')
    return out
