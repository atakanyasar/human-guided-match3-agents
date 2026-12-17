#!/usr/bin/env python3
"""Iterative prompt improvement after human training (LLM v2): versioned overlays, never source edits.

After a human-reason discovery run (``llm_v2_discover.py``), this asks where a
human's rationale gets lost on its way through the roles that should carry it:
Reviewer and Strategy Generator (one synthesis call), Tool Author and Player. At
most ``MAX_ITERATIONS`` (3) iterations; in each, one diagnosis call proposes ONE
small change to one role's prompt overlay (``llm_v2/overlays.py``: add, replace or
remove one bounded note), or a measurement request when the loss is not a prompt
problem, or stop. Nothing edits source code.

Scoring is recognition, not move agreement. A rubric call reads only the human's
own words and extracts the elements the human stated independently
(``ELEMENTS``: opportunity, blocker, conditional continuation, tradeoff); each must
quote the human exactly or it is dropped. A judge call, which never learns which
arm or iteration a text comes from, marks each element yes / partial / no in one
role output and must quote that output exactly (an unquoted verdict counts as no).

Fair comparison. Control (the current overlay) and candidate are run afresh on the
same development cases with identical inputs: the Player gets the shared neutral
blind view of the no-memory arm (no recorded move, no human text: the existing
blinding check runs on every prompt, overlay notes included); the synthesis gets
the discovery run's saved blind arm answers and the memory that run read; the Tool
Author gets the discovery run's saved episode packet, reduced to the evaluated
cases, without reviewer hints. A candidate is accepted when its mean recognition
on development cases rises by at least ``minGain`` and it is worse on no more cases
than it is better.

Development and holdout boards are disjoint (split by board fingerprint, seeded).
The holdout set is sealed: no holdout rubric, probe or text exists before the final
check, and every diagnosis prompt is checked against holdout texts and ids. The
final check runs ONCE, only when a change was accepted, and compares the starting
overlay with the final one on the holdout boards for the changed roles. The new
overlay is promoted (``<run>/prompt-overlays/promoted.json``) only when no changed
role regresses and the holdout mean improves; otherwise the run keeps the prior
overlay (inherited with its memory). A model or parse failure stops the run with
nothing promoted. There is no fallback move and no extra gameplay.

A measurement request is handed over, not just saved (``tools`` stage, after the
holdout check): ONE call of the existing episode Tool Author (``handoff`` pool) gets the
whole request as its first reviewer hint, evidence restored from the development
decisions only (``llm_v2_discover.author_inputs``) and this run's tool catalog, and its
exact prompt passes the holdout seal check first. A draft goes through the existing
validation and activation (``llm_v2_activation.activate_run``) into this run's own
memory, next to the inherited tools. An identical request (same text, development
decisions and tools) answered by an earlier run is not sent again; an earlier decline
for other requests on the same episode does not block a new one. Every outcome is in
``tool-handoff.json``. ``--handoff <run>`` does the same for a finished run.

The run directory (``output/llm-v2-learning/prompt-improve/<run>/``) is a normal
run with its own memory copy, so the next run uses the result without code edits:
``play_llm_v2.py --memory <run>`` or ``llm_v2_learn.py --parent-memory <run>``.
Every rubric, probe, judge and diagnosis prompt with its raw answer, every overlay
version, ``decisions.json``, ``holdout.json``, ``promotion.json`` and
``measurement-requests.json`` are saved.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import activated, overlays, policy  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module  # noqa: E402
from agents.match3.llm_v2 import prompt as prompt_module  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel, ModelError  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
import llm_v2_run as run_state  # noqa: E402

IMPROVE_ROOT = ROOT / 'output' / 'llm-v2-learning' / 'prompt-improve'
KIND = 'prompt-improvement'
STAGES = ('source', 'rubric', 'baseline', 'iterate', 'holdout', 'promote', 'tools')
ELEMENTS = ('opportunity', 'blocker', 'continuation', 'tradeoff')
RECOGNITION = {'yes': 1.0, 'partial': 0.5, 'no': 0.0}
ROLE_KIND = {'reviewer': 'synthesis', 'strategy-generator': 'synthesis', 'tool-author': 'author', 'player': 'player'}
MAX_ITERATIONS = 3
DEFAULT_HOLDOUT_FRACTION = 0.34
DEFAULT_MIN_GAIN = 0.05
DEFAULT_SEED = 'prompt-improve'
EXCERPT_CHARS = 600
MEASUREMENT_NEED_CHARS, MEASUREMENT_WHY_CHARS = 2000, 1200
HANDOFF_FILE = 'tool-handoff.json'
HANDOFF_CALLS = 1  # at most one Tool Author call per improvement run
# Author outcomes (``tool_author.CALLED``) after which the handoff is final; others may be retried.
HANDOFF_DECLINED = ('no-tool', 'declined-unsupported')
HANDOFF_FAILED = ('invalid-response', 'gate-rejected', 'author-error')
HANDOFF_RETRY = ('skipped-no-model',)  # nothing was called: ``--handoff`` may try again with a model
JUDGE_MODEL, JUDGE_EFFORT = paired.REVIEW_MODEL, paired.REVIEW_EFFORT

RUBRIC_TASK = (
    "You read ONE recorded human Match-3 decision explanation (HUMAN). Extract only what the human states in their "
    "own words: `opportunity` (what they saw could be gained), `blocker` (what stood in the way), `continuation` "
    "(what they expected to do or to happen on a later move, a conditional follow-up), `tradeoff` (what they gave up, "
    "or the competing move they weighed). Use null for anything they did not state; do not infer from a move. For "
    "each stated element give a short neutral paraphrase and an exact quote of the human's words.\n"
    'Return a single JSON object and nothing else: {"opportunity": {"text": "...", "quote": "..."} or null, '
    '"blocker": ..., "continuation": ..., "tradeoff": ...}'
)
JUDGE_TASK = (
    "You check whether ONE text recognises ideas that a human stated. ELEMENTS lists up to four ideas. For each, "
    "decide whether OUTPUT expresses the same idea (not the same wording, and not the same move): `yes` (clearly "
    "stated), `partial` (mentioned without its essential condition or consequence) or `no`. An idea only implied by "
    "a move choice is `no`. Quote the exact OUTPUT words that show it (empty for no).\n"
    'Return a single JSON object and nothing else: {"elements": {"<element>": {"recognized": "yes|partial|no", '
    '"quote": "..."}}}'
)
DIAGNOSIS_TASK = (
    "You improve the prompts of an offline Match-3 learning pipeline in small steps. A human's rationale passes "
    "through four roles: `reviewer` (reads the human move and reason and states what it adds), `strategy-generator` "
    "(turns it into a general conditional strategy, in the same reply), `tool-author` (decides whether a measurement "
    "is missing) and `player` (decides blind on a board from measured facts; it never sees a recorded move or human "
    "reason). CASES holds development boards only: the elements the human stated independently and, per role, the "
    "judge's verdict on whether its current output recognised each, with an excerpt. Find where in that chain the "
    "rationale is first lost, and why. Then choose exactly ONE action:\n"
    "- `change`: one small change to ONE role's overlay in CURRENT_OVERLAY: add a note, or replace or remove one "
    "note by index. A note is general guidance of at most " + str(overlays.MAX_NOTE_CHARS) + " characters, at most "
    + str(overlays.MAX_NOTES) + " per role: no coordinates, move or case ids, colours or quotes of a human reason, "
    "and never a recorded move for the player.\n"
    "- `measurement`: the loss comes from a fact that no tool measures, so wording cannot fix it.\n"
    "- `stop`: prompts have nothing more to gain.\n"
    "HISTORY lists earlier iterations and whether their change was accepted; do not repeat a rejected change.\n"
    'Return a single JSON object and nothing else: {"diagnosis": "...", "lossRole": "<role or null>", '
    '"action": "change|measurement|stop", "change": {"role": "...", "op": "add|replace|remove", '
    '"index": <int for replace/remove>, "text": "<note for add/replace>"}, "measurement": {"need": "...", '
    '"why": "..."}, "expectedEffect": "..."}'
)


class ImproveError(RuntimeError):
    """The run cannot start or continue (bad input, sealed-set violation)."""


class OperationalFailure(ImproveError):
    """A model call failed or returned an unusable answer; nothing is accepted or promoted."""


utc = paired.utc
write_json = paired.write_json
read_json = paired.read_json


def _norm(text):
    return ' '.join(str(text or '').lower().split())


def grounded(quote, text):
    """An exact (whitespace- and case-normalised) quote of at least three characters."""
    quote = _norm(quote)
    return len(quote) >= 3 and quote in _norm(text)


LEAK_WORDS = 6  # a note sharing this many consecutive words with a human text repeats it


def shared_words(note, texts, n=LEAK_WORDS):
    """Labels of human texts that share ``n`` consecutive words with ``note`` (a partial quote)."""
    def words(text):
        return re.findall(r'[a-z0-9]+', str(text or '').lower())

    def grams(tokens):
        return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}

    mine = grams(words(note))
    return sorted({f'{label} words repeated' for label, text in texts if mine & grams(words(text))})


def _sha(text):
    return hashlib.sha256(str(text).encode('utf8')).hexdigest()


# --- development / holdout split --------------------------------------------------------

def split_by_board(cases, seed, fraction):
    """``{'dev': [...], 'holdout': [...]}`` case ids; every board is wholly on one side."""
    boards = sorted({c['board'] for c in cases})
    if len(boards) < 2:
        raise ImproveError(f'Need cases on at least two distinct boards for a development/holdout split; '
                           f'found {len(boards)}.')
    order = sorted(boards, key=lambda b: _sha(f'{seed}:{b}'))
    held = set(order[:min(len(boards) - 1, max(1, round(len(boards) * fraction)))])
    split = {'dev': [c['id'] for c in cases if c['board'] not in held],
             'holdout': [c['id'] for c in cases if c['board'] in held],
             'holdoutBoards': sorted(held), 'devBoards': sorted(set(boards) - held), 'seed': seed,
             'fraction': fraction}
    assert not set(split['holdoutBoards']) & set(split['devBoards'])
    return split


# --- model replies ----------------------------------------------------------------------

def _call(model, text):
    """``(completion, parsed JSON)``; ``ModelError`` / unusable JSON become ``OperationalFailure``."""
    try:
        completion = model.decide(text)
    except ModelError as exc:
        raise OperationalFailure(f'{model.config().get("role", "model")} call failed: {exc}') from exc
    try:
        return completion, prompt_module._extract_json(completion.get('text') or '')
    except (ValueError, json.JSONDecodeError) as exc:
        raise OperationalFailure(f'Unusable model answer: {exc}') from exc


def parse_rubric(choice, human_text):
    """Elements the human stated, each grounded by an exact quote of the human's words."""
    if not isinstance(choice, dict):
        raise OperationalFailure('Rubric answer is not a JSON object.')
    out, dropped = {}, []
    for element in ELEMENTS:
        item = choice.get(element)
        if item is None:
            continue
        if isinstance(item, dict) and isinstance(item.get('text'), str) and item['text'].strip() \
                and grounded(item.get('quote'), human_text):
            out[element] = {'text': item['text'].strip()[:300], 'quote': str(item['quote']).strip()[:300]}
        else:
            dropped.append(element)
    return out, dropped


def parse_judge(choice, rubric, output_text):
    """Per element ``recognized`` and score; a verdict without an exact quote of the output counts as no."""
    elements = choice.get('elements') if isinstance(choice, dict) else None
    if not isinstance(elements, dict):
        raise OperationalFailure('Judge answer has no "elements" object.')
    verdicts = {}
    for element in rubric:
        item = elements.get(element) if isinstance(elements.get(element), dict) else {}
        recognized = item.get('recognized') if item.get('recognized') in RECOGNITION else 'no'
        quote = str(item.get('quote') or '')[:300]
        note = None
        if recognized != 'no' and not grounded(quote, output_text):
            recognized, note = 'no', 'quote not found in the output'
        verdicts[element] = {'recognized': recognized, 'quote': quote, **({'note': note} if note else {})}
    score = sum(RECOGNITION[v['recognized']] for v in verdicts.values()) / len(verdicts) if verdicts else None
    return verdicts, score


def parse_diagnosis(choice):
    if not isinstance(choice, dict) or choice.get('action') not in ('change', 'measurement', 'stop'):
        raise OperationalFailure('Diagnosis needs "action": change, measurement or stop.')
    out = {'diagnosis': str(choice.get('diagnosis') or '')[:1200], 'action': choice['action'],
           'lossRole': choice.get('lossRole') if choice.get('lossRole') in overlays.ROLES else None,
           'expectedEffect': str(choice.get('expectedEffect') or '')[:600]}
    if choice['action'] == 'change':
        out['change'] = choice.get('change')  # validated by overlays.clean_change when applied
    if choice['action'] == 'measurement':
        m = choice.get('measurement') if isinstance(choice.get('measurement'), dict) else {}
        # A request can list several items; it is handed to the Tool Author whole, so the bounds are generous.
        out['measurement'] = {'need': str(m.get('need') or '').strip()[:MEASUREMENT_NEED_CHARS],
                              'why': str(m.get('why') or '').strip()[:MEASUREMENT_WHY_CHARS]}
        if len(out['measurement']['need']) < 8:
            raise OperationalFailure('A measurement request needs "need".')
    return out


# --- evaluation -------------------------------------------------------------------------

class Improver:
    """One improvement run: rubric, evaluation, diagnosis, acceptance, the sealed final check.

    ``probes`` produces role outputs for given cases and an overlay (``DiscoveryProbes``
    over a discovery run; tests pass a scripted one). ``models`` holds budgeted
    ``rubric``, ``judge`` and ``diagnosis`` models.
    """

    def __init__(self, run, probes, models):
        self.run, self.probes, self.models = run, probes, models
        self.settings = run.data['settings']

    def path(self, *parts):
        return self.run.path(*parts)

    # rubric ---------------------------------------------------------------------------
    def rubric(self, case_id):
        path = self.path('rubric', f'{case_id}.json')
        saved = read_json(path)
        if saved and saved.get('status') == 'done':
            return saved['elements']
        human = self.probes.human(case_id)
        text = RUBRIC_TASK + '\n\n' + json.dumps({'HUMAN': human['reveal']}, separators=(',', ':'), default=str)
        record = {'case': case_id, 'startedUtc': utc(), 'prompt': text, 'status': 'calling'}
        write_json(path, record)
        try:
            completion, choice = _call(self.models['rubric'], text)
            elements, dropped = parse_rubric(choice, human['text'])
        except OperationalFailure as exc:
            record.update(status='failed', error=str(exc)[:600], finishedUtc=utc())
            write_json(path, record)
            raise
        record.update(status='done', rawText=completion.get('text'), elements=elements, droppedUngrounded=dropped,
                      finishedUtc=utc())
        write_json(path, record)
        return elements

    # probes and judging ---------------------------------------------------------------
    def evaluate(self, label, arm, case_ids, overlay, roles, rubrics):
        """Scores per role on ``case_ids`` with ``overlay``. ``blinding`` lists prompts that leaked human text."""
        directory = self.path('probes', label, arm)
        outputs = {kind: self.probes.outputs(kind, case_ids, overlay, directory / kind)
                   for kind in dict.fromkeys(ROLE_KIND[r] for r in roles)}
        result, blinding, failures = {}, [], []
        for role in roles:
            for case_id in case_ids:
                out = outputs[ROLE_KIND[role]].get(case_id) or {'status': 'not-evaluable'}
                if out['status'] == 'blinding-failed':
                    blinding.append(f'{role}:{case_id}')
                elif out['status'] not in ('answered', 'not-evaluable'):
                    failures.append(f'{role}:{case_id}:{out["status"]}')
        if failures:
            raise OperationalFailure(f'{label}/{arm}: probe failures {failures[:8]}')
        if blinding:
            return {'blinding': blinding, 'roles': {}}
        for role in roles:
            cases = {}
            for case_id in case_ids:
                out = outputs[ROLE_KIND[role]].get(case_id) or {'status': 'not-evaluable'}
                if out['status'] != 'answered' or not rubrics.get(case_id):
                    continue
                cases[case_id] = self.judge(label, arm, role, case_id, rubrics[case_id], out['texts'].get(role) or '')
            scored = [c['score'] for c in cases.values() if c['score'] is not None]
            result[role] = {'mean': round(sum(scored) / len(scored), 4) if scored else None, 'cases': cases}
        return {'blinding': [], 'roles': result}

    def judge(self, label, arm, role, case_id, rubric, output_text):
        path = self.path('judge', label, arm, role, f'{case_id}.json')
        rubric_view = {k: v['text'] for k, v in rubric.items()}
        if not output_text.strip():
            record = {'case': case_id, 'role': role, 'status': 'empty-output', 'score': 0.0,
                      'verdicts': {k: {'recognized': 'no', 'quote': ''} for k in rubric}}
            write_json(path, record)
            return {'score': 0.0, 'verdicts': record['verdicts'], 'excerpt': ''}
        text = JUDGE_TASK + '\n\n' + json.dumps({'ELEMENTS': rubric_view, 'OUTPUT': output_text},
                                                separators=(',', ':'), default=str)
        record = {'case': case_id, 'role': role, 'startedUtc': utc(), 'prompt': text, 'status': 'calling'}
        write_json(path, record)
        try:
            completion, choice = _call(self.models['judge'], text)
            verdicts, score = parse_judge(choice, rubric, output_text)
        except OperationalFailure as exc:
            record.update(status='failed', error=str(exc)[:600], finishedUtc=utc())
            write_json(path, record)
            raise
        record.update(status='done', rawText=completion.get('text'), verdicts=verdicts, score=score,
                      finishedUtc=utc())
        write_json(path, record)
        return {'score': score, 'verdicts': verdicts, 'excerpt': output_text[:EXCERPT_CHARS]}

    # diagnosis ------------------------------------------------------------------------
    def diagnose(self, iteration, current, baseline, rubrics, history, sealed):
        cases = [{'case': case_id, 'humanElements': {k: v['text'] for k, v in rubrics[case_id].items()},
                  'roles': {role: {k: baseline['roles'][role]['cases'][case_id][k] for k in ('score', 'verdicts',
                                                                                              'excerpt')}
                            for role in baseline['roles'] if case_id in baseline['roles'][role]['cases']}}
                 for case_id in rubrics]
        packet = {'CURRENT_OVERLAY': {role: list(current.notes.get(role, ())) for role in overlays.ROLES},
                  'ROLE_MEANS': {role: baseline['roles'][role]['mean'] for role in baseline['roles']},
                  'CASES': cases, 'HISTORY': history,
                  'LIMITS': {'maxNotesPerRole': overlays.MAX_NOTES, 'maxNoteChars': overlays.MAX_NOTE_CHARS}}
        text = DIAGNOSIS_TASK + '\n\n' + json.dumps({'DIAGNOSIS': packet}, separators=(',', ':'), default=str)
        problems = paired.blinding_problems(text, sealed['texts'], sealed['identifiers'])
        if problems:  # a holdout text or id would reach the optimizer: a bug, never a model decision
            raise ImproveError(f'Holdout seal violated in the diagnosis prompt: {problems}')
        path = self.path('diagnosis', f'iter-{iteration}.json')
        record = {'iteration': iteration, 'startedUtc': utc(), 'prompt': text, 'status': 'calling',
                  'sealCheck': 'passed'}
        write_json(path, record)
        try:
            completion, choice = _call(self.models['diagnosis'], text)
            parsed = parse_diagnosis(choice)
        except OperationalFailure as exc:
            record.update(status='failed', error=str(exc)[:600], finishedUtc=utc())
            write_json(path, record)
            raise
        record.update(status='done', rawText=completion.get('text'), parsed=parsed, finishedUtc=utc())
        write_json(path, record)
        return parsed, path


def acceptance(control, candidate, role, min_gain):
    """Accept when the candidate's mean recognition rises by ``min_gain`` and it is worse on no more cases."""
    ctrl, cand = control['roles'][role]['cases'], candidate['roles'][role]['cases']
    shared = [c for c in ctrl if c in cand and ctrl[c]['score'] is not None and cand[c]['score'] is not None]
    if not shared:
        return {'accepted': False, 'reason': f'No development case could score role {role}.', 'cases': 0}
    k = sum(ctrl[c]['score'] for c in shared) / len(shared)
    n = sum(cand[c]['score'] for c in shared) / len(shared)
    better = sum(1 for c in shared if cand[c]['score'] > ctrl[c]['score'])
    worse = sum(1 for c in shared if cand[c]['score'] < ctrl[c]['score'])
    delta = round(n - k, 4)
    accepted = delta >= min_gain and worse <= better
    return {'accepted': accepted, 'control': round(k, 4), 'candidate': round(n, 4), 'delta': delta,
            'better': better, 'worse': worse, 'cases': len(shared), 'minGain': min_gain,
            'reason': (f'Mean recognition {k:.3f} -> {n:.3f} ({better} better, {worse} worse).'
                       + ('' if accepted else f' Needs a gain of at least {min_gain} and no more worse than better.'))}


def promotion_decision(holdout, changed_roles):
    """Promote only when every changed role was scored, none regressed and the holdout mean improved."""
    deltas = {}
    for role in changed_roles:
        check = holdout['roles'].get(role) or {}
        if check.get('cases', 0) == 0 or check.get('delta') is None:
            return {'promote': False, 'reason': f'Role {role} could not be scored on any holdout board.',
                    'deltas': deltas}
        deltas[role] = check['delta']
    if any(d < 0 for d in deltas.values()):
        return {'promote': False, 'reason': f'Holdout regression {deltas}; the prior overlay is kept.', 'deltas': deltas}
    if sum(deltas.values()) <= 0:
        return {'promote': False, 'reason': f'No holdout improvement {deltas}; the prior overlay is kept.',
                'deltas': deltas}
    return {'promote': True, 'reason': f'Holdout improved {deltas} without regression.', 'deltas': deltas}


def changed_roles(start, final):
    return [r for r in overlays.ROLES if start.notes.get(r, ()) != final.notes.get(r, ())]


def iterate_once(imp, entry, diagnosis, current, roles, cases, rubrics, dev_texts, versions):
    """Apply one diagnosis to ``entry``; returns a stop reason or None. An accepted candidate is in ``_candidate``."""
    iteration, run = entry['iteration'], imp.run
    if diagnosis['action'] == 'measurement':
        requests = read_json(run.path('measurement-requests.json')) or []
        requests.append({**diagnosis['measurement'], 'iteration': iteration, 'lossRole': diagnosis['lossRole'],
                         'source': 'prompt-improvement', 'diagnosisFile': entry.get('diagnosisFile'),
                         'createdUtc': utc()})
        write_json(run.path('measurement-requests.json'), requests)
        entry.update(accepted=False, reason='Not a prompt problem: measurement requested.',
                     measurement=diagnosis['measurement'])
        return 'measurement-requested'
    if diagnosis['action'] == 'stop':
        entry.update(accepted=False, reason='The diagnosis found nothing more to gain from prompts.')
        return 'diagnosis-stop'
    try:
        change = overlays.clean_change(diagnosis.get('change'))
        candidate = overlays.apply_change(current, change)
    except overlays.OverlayError as exc:
        entry.update(accepted=False, reason=f'Invalid change: {exc}')
        return None
    entry['change'] = change
    overlays.save(versions, f'candidate-iter-{iteration}.json', candidate, iteration=iteration)
    leak = paired.blinding_problems(change.get('text') or '', dev_texts) + shared_words(change.get('text'), dev_texts)
    role = change['role']
    if leak:
        entry.update(accepted=False, reason=f'The note repeats human text ({leak}); not evaluated.')
        return None
    if role not in roles:
        entry.update(accepted=False, reason=f'Role {role} cannot be evaluated on this run; not evaluated.')
        return None
    control = imp.evaluate(f'iter-{iteration}', 'control', cases, current, [role], rubrics)
    trial = imp.evaluate(f'iter-{iteration}', 'candidate', cases, candidate, [role], rubrics)
    if control['blinding']:
        raise ImproveError(f'The current prompts leak human text: {control["blinding"]}')
    if trial['blinding']:
        entry.update(accepted=False, reason=f'Candidate prompts leak human text: {trial["blinding"]}')
        return None
    verdict = acceptance(control, trial, role, imp.settings['minGain'])
    entry.update(accepted=verdict['accepted'], reason=verdict['reason'], dev=verdict,
                 candidate=candidate.describe())
    if verdict['accepted']:
        entry['_candidate'] = candidate
    return None


def sealed_set(probes, split):
    """Holdout texts and ids that must never reach the optimizer or the Tool Author.

    A reusable reason text that a development decision also carries is not holdout
    information, so it is left out of the check (as are episode ids shared with dev).
    """
    dev, holdout = split['dev'], split['holdout']
    shared = ' | '.join(_norm(t) for case_id in dev for _, t in probes.human(case_id)['texts'])
    dev_ids = {probes.case_identifier(d) for d in dev}
    return {'texts': [(label, t) for case_id in holdout for label, t in probes.human(case_id)['texts']
                      if _norm(t) not in shared],
            'identifiers': [f'"{c}"' for c in holdout] + split['holdoutBoards']
            + [probes.case_identifier(c) for c in holdout if probes.case_identifier(c) not in dev_ids]}


def run_improvement(run, probes, models, *, activate=None):
    """Every stage of one run; returns the summary. Any failure leaves the prior overlay in place."""
    imp = Improver(run, probes, models)
    settings = run.data['settings']
    start = overlays.load(run.root)  # inherited with the memory copy (EMPTY without one)
    versions = run.path('overlay-versions')
    overlays.save(versions, 'start.json', start)
    split = read_json(run.path('split.json'))
    dev, holdout = split['dev'], split['holdout']
    dev_texts = [t for case_id in dev for t in probes.human(case_id)['texts']]
    sealed = sealed_set(probes, split)
    decisions = []

    def save_decisions(status, **extra):
        write_json(run.path('decisions.json'), {'status': status, 'start': start.describe(),
                                                'iterations': decisions, **extra})

    with run.stage('rubric'):
        rubrics = {c: imp.rubric(c) for c in dev}
        rubrics = {c: r for c, r in rubrics.items() if r}
        if not rubrics:
            raise ImproveError('No development case has an element the human stated; nothing can be scored.')
        run.data['stages']['rubric']['summary'] = {'scoredCases': len(rubrics), 'devCases': len(dev)}
    roles = [r for r in overlays.ROLES if probes.available(r)]
    scored_dev = list(rubrics)
    with run.stage('baseline'):
        baseline = imp.evaluate('baseline', 'control', scored_dev, start, roles, rubrics)
        if baseline['blinding']:
            raise ImproveError(f'The starting prompts leak human text: {baseline["blinding"]}')
        write_json(run.path('baseline.json'), baseline)
    current, history, stop, state = start, [], None, baseline
    with run.stage('iterate'):
        try:
            for iteration in range(1, settings['iterations'] + 1):
                if state is None:  # the overlay changed: diagnose the outputs of the accepted version
                    state = imp.evaluate(f'iter-{iteration}', 'current', scored_dev, current, roles, rubrics)
                diagnosis, diagnosis_path = imp.diagnose(iteration, current, state, rubrics, history, sealed)
                entry = {'iteration': iteration, 'diagnosisFile': run_state.rel(diagnosis_path),
                         'diagnosis': diagnosis['diagnosis'], 'lossRole': diagnosis['lossRole'],
                         'action': diagnosis['action'], 'from': current.describe()}
                decisions.append(entry)
                stop = iterate_once(imp, entry, diagnosis, current, roles, scored_dev, rubrics, dev_texts, versions)
                if entry.get('accepted'):
                    current, state = entry.pop('_candidate'), None
                entry.pop('_candidate', None)
                if entry.get('change') is not None or diagnosis['action'] == 'change':
                    history.append({'iteration': iteration, 'change': entry.get('change', diagnosis.get('change')),
                                    'accepted': entry['accepted'], 'reason': entry['reason'],
                                    **({'dev': entry['dev']} if 'dev' in entry else {})})
                save_decisions('running')
                if stop:
                    break
        except OperationalFailure as exc:
            save_decisions('failed-operational', error=str(exc))
            raise
        overlays.save(versions, 'final.json', current)
        save_decisions('done', final=current.describe(), stop=stop)
    with run.stage('holdout'):
        changed = changed_roles(start, current)
        if not changed:
            outcome = {'status': 'not-run', 'reason': 'No change was accepted; the holdout stays sealed.'}
        elif run.path('holdout.json').exists():
            raise ImproveError('The holdout was already checked once; it is never checked again.')
        else:
            write_json(run.path('holdout.json'), {'status': 'running', 'startedUtc': utc(), 'roles': changed})
            held = {c: imp.rubric(c) for c in holdout}
            held = {c: r for c, r in held.items() if r}
            control = imp.evaluate('holdout', 'control', list(held), start, changed, held)
            trial = imp.evaluate('holdout', 'candidate', list(held), current, changed, held)
            roles_out = {}
            for role in changed:
                if trial['blinding'] or control['blinding']:
                    roles_out[role] = {'cases': 0, 'delta': None, 'reason': 'blinding failed'}
                    continue
                verdict = acceptance(control, trial, role, 0.0)
                roles_out[role] = {k: verdict.get(k) for k in ('control', 'candidate', 'delta', 'better', 'worse',
                                                                'cases', 'reason')}
            outcome = {'status': 'done', 'roles': roles_out, 'holdoutCases': list(held),
                       'blinding': control['blinding'] + trial['blinding']}
        write_json(run.path('holdout.json'), {**outcome, 'finishedUtc': utc()})
    with run.stage('promote'):
        if outcome['status'] != 'done':
            decision = {'promote': False, 'reason': outcome['reason']}
        else:
            decision = promotion_decision(outcome, changed)
        if decision['promote']:
            promoted = overlays.save(run.path(overlays.DIRECTORY), overlays.PROMOTED, current,
                                     promotedUtc=utc(), fromRun=run.root.name, holdout=decision['deltas'])
            decision['overlay'] = promoted.describe()
        decision['activeOverlay'] = overlays.load(run.root).describe()
        write_json(run.path('promotion.json'), {**decision, 'createdUtc': utc()})
    handoff = None
    if 'tools' in run.data['stages']:  # after the holdout check, so a new tool cannot affect it
        with run.stage('tools'):
            handoff = (tool_handoff(run, probes, models, split, sealed, activate=activate)
                       if stop == 'measurement-requested' else None)
            run.data['stages']['tools']['summary'] = handoff_summary(handoff)
    summary = {'stop': stop, 'accepted': [d['iteration'] for d in decisions if d.get('accepted')],
               'promoted': decision['promote'], 'reason': decision['reason'],
               'activeOverlay': decision['activeOverlay']['fingerprint'] or 'none',
               'toolHandoff': handoff_summary(handoff),
               'modelCalls': {k: v['used'] for k, v in run.data['budgets'].items()}}
    run.data['summary'] = summary
    run.data['status'] = 'done'
    run.save()
    return summary


# --- measurement request -> Tool Author handoff -----------------------------------------

def measurement_request_of(run):
    """The run's latest measurement request, whole, or None.

    It is re-read from the saved raw diagnosis answer, so a request saved by an older
    version with a shorter bound is still handed over in full.
    """
    iterations = (read_json(run.path('decisions.json')) or {}).get('iterations') or []
    entry = next((d for d in reversed(iterations) if d.get('action') == 'measurement'), None)
    if entry is None:
        return None
    request = dict(entry.get('measurement') or {})
    saved = read_json(run_state.abs_path(entry['diagnosisFile'])) if entry.get('diagnosisFile') else None
    if saved and saved.get('rawText'):
        try:
            request = parse_diagnosis(prompt_module._extract_json(saved['rawText']))['measurement']
        except (OperationalFailure, ValueError, json.JSONDecodeError):
            pass  # keep the request as recorded in decisions.json
    if len(str(request.get('need') or '')) < 8:
        return None
    return {'need': request['need'], 'why': request.get('why') or '', 'iteration': entry['iteration'],
            'lossRole': entry.get('lossRole'), 'diagnosisFile': entry.get('diagnosisFile')}


def handoff_fingerprint(request, decisions, active):
    """Identity of one request: its normalised text, the development decisions and the active tools."""
    body = json.dumps([_norm(request['need']), sorted(decisions.items()), active.fingerprint or None])
    return 'request:' + _sha(body)[:24]


def earlier_handoff(run, fingerprint, adapter):
    """``(path, record)`` of another run's answered handoff of the identical request, or None.

    Only the identical request counts. An earlier decline of the same episode for a
    different request never suppresses a new one, and a transient author error is retried.
    """
    for path in sorted(run.root.parent.glob(f'*/{HANDOFF_FILE}')):
        if path.parent.resolve() == run.root.resolve():
            continue
        record = read_json(path) or {}
        author = record.get('author') or {}
        if record.get('requestFingerprint') == fingerprint and author.get('adapter') == adapter \
                and author.get('outcome') not in (None, 'calling', 'author-error'):
            return path, record
    return None


def handoff_summary(record):
    if record is None:
        return {'outcome': 'no-request'}
    out = {k: record.get(k) for k in ('outcome', 'reason', 'requestFingerprint') if record.get(k)}
    if record.get('author'):
        out['author'] = {k: record['author'].get(k) for k in ('outcome', 'name', 'record', 'reusedFrom')
                         if record['author'].get(k)}
    if record.get('activation'):
        out['activated'] = record['activation'].get('activated') or []
    return out


def tool_handoff(run, probes, models, split, sealed, *, activate=None):
    """Hand the run's measurement request to the episode Tool Author, then validate and activate a draft.

    At most one Tool Author call per run (``handoff`` pool, ``HANDOFF_CALLS``). The
    author sees development decisions only (``probes.handoff_inputs``), the run's
    current tool catalog and existing tools, and the full request as the first reviewer
    hint; the exact prompt passes the holdout seal check before any call. A draft is
    validated and activated for this run's own memory (``llm_v2_activation.activate_run``),
    on top of the inherited tools, which stay active. Every outcome is saved in
    ``tool-handoff.json``. Nothing here plays a game or claims that a number is right.
    """
    import llm_v2_activation as tool_activation
    import llm_v2_explore as explore
    import llm_v2_learn as learn
    import llm_v2_tool_author as tool_author
    import llm_v2_tool_spec as tool_spec
    path = run.path(HANDOFF_FILE)
    saved = read_json(path)
    if saved and saved.get('outcome') not in HANDOFF_RETRY:
        run.event('tool-handoff', f'Reusing the saved handoff ({saved.get("outcome")}); at most one per run.')
        return saved
    request = measurement_request_of(run)
    record = {'schemaVersion': 1, 'source': 'prompt-improvement', 'run': run.root.name, 'createdUtc': utc(),
              'request': request, 'modelCalled': False}

    def finish(outcome, reason, **fields):
        record.update(outcome=outcome, reason=reason, finishedUtc=utc(), **fields)
        write_json(path, record)
        run.event('tool-handoff', f'{outcome} - {reason}')
        return record

    if request is None:
        return finish('no-request', 'The diagnosis requested no measurement.')
    author = models.get('handoff')
    if author is None:
        return finish('skipped-no-model', 'This run has no Tool Author model; nothing was called. Retry with: '
                                          f'python3 scripts/llm_v2_prompt_improve.py --handoff {run_state.rel(run.root)}')
    dev = list(split['dev'])
    inputs = probes.handoff_inputs(dev)
    steps, contexts = inputs['steps'], inputs['contexts']
    if inputs.get('episodesDir') and not run.data['settings'].get('episodesDir'):
        run.data['settings']['episodesDir'] = inputs['episodesDir']  # validation restores the source decisions
        run.save()
    active = activated.load(run.root)  # this run's memory: the inherited tools (and any activated here)
    fingerprint = handoff_fingerprint(request, inputs['decisions'], active)
    adapter = author.config().get('adapter')
    record.update(requestFingerprint=fingerprint, toolsBefore={'fingerprint': active.fingerprint or None,
                                                               'names': [e['name'] for e in active.entries]},
                  provenance={**inputs['provenance'], 'devCases': dev, 'devBoards': split['devBoards'],
                              'holdoutCases': len(split['holdout']),
                              'holdout': 'sealed: no holdout case, board or human text reaches the Tool Author'})
    if not steps:
        return finish('no-evidence', 'No development decision could be restored for the Tool Author.')
    stray = sorted({str(s.get('case')) for s in steps} - set(dev))
    if stray:
        return finish('seal-violation', f'Evidence outside the development cases: {stray}; nothing was called.')
    earlier = earlier_handoff(run, fingerprint, adapter)
    if earlier is not None and earlier[1]['author'].get('outcome') != 'authored':
        return finish('skipped-duplicate-request', 'The identical request on the same development decisions and '
                      f'tools was already answered in run {earlier[0].parent.name} '
                      f'({earlier[1]["author"]["outcome"]}); no new call.', duplicateOf=run_state.rel(earlier[0]))
    if earlier is not None:  # the identical request produced a draft: validate it here, no new call
        draft = run_state.abs_path(earlier[1]['author']['record'])
        record['author'] = {**earlier[1]['author'], 'reusedFrom': run_state.rel(earlier[0])}
    else:
        if author.remaining() < 1:
            return finish('skipped-budget', 'The handoff call pool is exhausted; at most one call per run.')
        existing = learn._existing_tools({}, [], active)
        hint = {**tool_spec.measurement_hints([tool_spec.measurement_request(
            {'need': request['need'], 'why': request['why']}, 'prompt-improvement', step=None)])[0],
                'candidate': 'prompt-improvement', 'lossRole': request['lossRole'],
                'note': 'Fresh request from the prompt improver: one fact no current tool measures. Measure what '
                        'is measurable, report each missing link; no tool is also an answer.'}
        directory = tool_author.episode_directory(run.root, fingerprint)
        episode = {'source': 'prompt-improvement-handoff', 'steps': len(steps), 'decisionSources': ['human'],
                   'episodes': sorted({s['episode'] for s in steps if s.get('episode')}), 'fingerprint': fingerprint}
        call = dict(steps=steps, contexts=contexts, episode=episode, catalog=explore.tool_catalog(active),
                    existing_tools=existing, hints=[hint] + list(inputs['hints']))
        with overlays.use(overlays.load(run.root)):  # the Tool Author notes of this run's active overlay
            prompt = tool_author.build_episode_prompt(reviewer_hints=call['hints'],
                                                      **{k: v for k, v in call.items() if k != 'hints'})
            problems = paired.blinding_problems(prompt, sealed['texts'], sealed['identifiers'])
            if problems:
                return finish('seal-violation', f'Holdout information in the Tool Author prompt: {problems}; '
                                                'nothing was called.')
            author_record = {'schemaVersion': tool_author.RECORD_SCHEMA, 'kind': tool_author.EPISODE_KIND,
                             'run': run.root.name, 'candidate': None, 'step': None, 'name': 'episode',
                             'createdUtc': utc(), 'episodeFingerprint': fingerprint, 'specFingerprint': None,
                             'episode': {k: v for k, v in episode.items() if k != 'fingerprint'},
                             'measurementRequest': request, 'modelCalled': False, 'executed': False,
                             'promoted': False, 'missingInputs': []}
            record['modelCalled'] = True
            write_json(path, {**record, 'outcome': 'calling'})
            authored = tool_author.run_episode_author(
                directory, author_record, record_path=run_state.rel(directory / 'record.json'), author=author,
                existing_names={t['name'].split(':', 1)[-1] for t in existing}, event=run.event, **call)
        record['author'] = {'record': run_state.rel(directory / 'record.json'), 'outcome': authored['outcome'],
                            'reason': authored['reason'], 'name': authored.get('name'), 'adapter': adapter,
                            'model': author.config().get('model')}
        if authored['outcome'] in HANDOFF_DECLINED:
            return finish('declined', authored['reason'])
        if authored['outcome'] != 'authored':
            return finish('author-failed', authored['reason'])
        draft = directory / 'record.json'
    try:
        audit = (activate or tool_activation.activate_run)(run.root, [draft], timeout=inputs['activationTimeout'],
                                                           event=run.event)
    except (run_state.RunError, ValueError, OSError) as exc:
        return finish('activation-failed', f'{type(exc).__name__}: {exc}'[:600])
    result = tool_activation.summary(run.root, audit)
    if result['activated']:
        return finish('activated', f'Validated and active in this run\'s memory: {result["activated"]} (with '
                                   f'{len(active.entries)} inherited tools).', activation=result)
    if result['decisions'] and all(d['outcome'] == 'already-active' for d in result['decisions']):
        return finish('already-active', 'Exactly this tool is active in this memory already.', activation=result)
    return finish('draft-refused', '; '.join(f'{d["name"]}: {d["outcome"]} ({d.get("reason")})'
                                             for d in result['decisions']) or 'No draft passed.', activation=result)


# --- probes over a finished discovery run ----------------------------------------------

def _output_texts(kind, value):
    """Role texts scored by the judge, from one probe answer."""
    if kind == 'player':
        expectation = value.get('expectation') or {}
        return {'player': ' '.join(str(x) for x in (value.get('rationale'), expectation.get('observable'),
                                                    expectation.get('conditions')) if x)}
    if kind == 'synthesis':
        generated = value.get('strategyGenerator') or {}
        sequence = value.get('humanSequence') or {}
        rule = value.get('rule') or {}
        reviewer = [value.get('humanReasonAdds'), *[sequence.get(k) for k in sequence if k != 'links'],
                    *[rule.get(k) for k in ('when', 'prefer', 'boundary')],
                    (rule.get('alternative') or {}).get('whyNot'),
                    *[i.get('claim') for i in value.get('inferences') or []]]
        generator_texts = [generated.get(k) for k in ('trigger', 'preference', 'alternative', 'benefit', 'boundary',
                                                      'hypothesis')]
        generator_texts += list((generated.get('sequence') or {}).values())
        return {'reviewer': ' '.join(str(x) for x in reviewer if x),
                'strategy-generator': ' '.join(str(x) for x in generator_texts if x)}
    texts = [value.get(k) for k in ('reason', 'description', 'applicability', 'missingMeasurement')]
    texts += [f'{g.get("gap")}: {g.get("why")}' for g in value.get('consideredGaps') or [] if isinstance(g, dict)]
    return {'tool-author': ' '.join(str(x) for x in texts if isinstance(x, str) and x)}


class DiscoveryProbes:
    """Role outputs over the cases of one finished discovery run (identical inputs for every arm)."""

    def __init__(self, discovery_root, models):
        import llm_v2_discover as discover
        import llm_v2_learn as learn
        import llm_v2_activation as tool_activation
        import llm_v2_tool_author as tool_author
        import llm_v2_tool_spec as tool_spec
        self.discover, self.learn, self.tool_author = discover, learn, tool_author
        self.tool_activation, self.tool_spec = tool_activation, tool_spec
        self.run = learn.Run(discovery_root)
        self.models = models
        self.entries = {e['id']: e for e in learn._read_json(self.run.path('selection.json'))['cases']}
        self.stores = memory_module.load(discover.memory_spec(self.run.data['settings']))
        self._ctx = {}
        self.author_packet = self._author_packet()

    def cases(self):
        """Cases with a finished synthesis (so every role has the same inputs), with their board."""
        out = []
        for case_id, entry in self.entries.items():
            record = self.learn._read_json(self.discover._synthesis_path(self.run, entry)) or {}
            if record.get('status') in self.discover.SYNTHESIS_FINAL:
                out.append({'id': case_id, 'board': entry['boardFingerprint']})
        return out

    def ctx(self, case_id):
        if case_id not in self._ctx:
            self._ctx[case_id] = self.discover.case_context(self.run, self.entries[case_id])
        return self._ctx[case_id]

    def case_identifier(self, case_id):
        return self.entries[case_id]['episode']

    def human(self, case_id):
        ctx = self.ctx(case_id)
        reveal = self.discover.human_reveal(ctx['decision'], ctx['evidence'])
        view = {k: reveal[k] for k in ('rationale', 'selectedReasons', 'freeText')}
        view['rejectedAlternatives'] = [{k: a.get(k) for k in ('reasons', 'note')} for a in
                                        reveal['rejectedAlternatives']]
        texts = paired.human_texts(ctx['decision'])
        return {'reveal': view, 'texts': texts, 'text': ' '.join(t for _, t in texts)}

    def available(self, role):
        return ROLE_KIND[role] != 'author' or bool(self.author_packet and self.models.get('author'))

    def handoff_inputs(self, case_ids):
        """Tool Author evidence from ``case_ids`` only (the development cases), via the discovery author's code."""
        cases = [self.entries[c] for c in case_ids]
        picks, steps, contexts, measurements = self.discover.author_inputs(self.run, cases)
        shown = {entry['ref'] for entry, _ in picks}
        settings = self.run.data['settings']
        return {'steps': steps, 'contexts': contexts,
                'hints': self.discover.synthesis_hints(self.run, cases, shown)
                + self.tool_spec.measurement_hints(measurements),
                'decisions': {f'{c["episode"]}:{c["step"]}': f'{c["episodeSha256"]}:{c["boardFingerprint"]}'
                              for c in cases},
                'activationTimeout': (settings.get('toolActivation') or {}).get('timeoutSeconds')
                or self.tool_activation.TIMEOUT,
                'episodesDir': settings.get('episodesDir'),
                'provenance': {'discovery': run_state.rel(self.run.root),
                               'shownCases': [entry['id'] for entry, _ in picks],
                               'stepRefs': [s['ref'] for s in steps], 'contextIds': [c['id'] for c in contexts],
                               'boards': sorted({c['boardFingerprint'] for c in cases})}}

    def _author_packet(self):
        directory = self.tool_author.episode_directory(
            self.run.root, self.discover.author_fingerprint(self.learn._read_json(self.run.path('selection.json'))))
        prompt_file = directory / 'prompt.txt'
        return self.tool_author.read_packet(prompt_file.read_text(encoding='utf8')) if prompt_file.is_file() else None

    def outputs(self, kind, case_ids, overlay, directory):
        directory = Path(directory)
        with overlays.use(overlay):
            if kind == 'author':
                return self._author(case_ids, directory)
            return {case_id: getattr(self, f'_{kind}')(case_id, directory / f'{case_id}.json') for case_id in case_ids}

    def _player(self, case_id, path):
        ctx = self.ctx(case_id)
        strategy_store, case_store = self.stores
        record = paired.run_arm(path, 'no-memory', ctx, self.models['player'], strategy_store, case_store,
                                case_label=case_id)  # the shared neutral renderer appends the selected overlay
        status = record['status']
        return {'status': status, 'texts': _output_texts('player', record.get('choice') or {}) if status == 'answered'
                else {}}

    def _synthesis(self, case_id, path):
        ctx, entry = self.ctx(case_id), self.entries[case_id]
        arm_records = {arm: self.learn._read_json(self.discover._arm_path(self.run, entry, arm))
                       for arm in self.discover.ARMS}
        packet = self.discover.synthesis_packet(entry, ctx, arm_records, self.stores[0])
        text = self.discover.synthesis_prompt(packet)
        record = {'case': case_id, 'startedUtc': utc(), 'prompt': text, 'status': 'calling'}
        write_json(path, record)
        try:
            completion = self.models['synthesis'].decide(text)
            choice = prompt_module._extract_json(completion['text'])
            board = ctx['evidence']['board']
            validated = self.discover.validate_synthesis(
                choice, height=board['height'], width=board['width'], legal_ids=set(range(len(ctx['evidence']['rows']))),
                human_id=packet['HUMAN']['actionId'], strategy_ids={s['id'] for s in self.stores[0].strategies()})
            record.update(status='answered', rawText=completion.get('text'), synthesis=validated)
        except ModelError as exc:
            record.update(status='model-error', error=str(exc)[:600])
        except (ValueError, json.JSONDecodeError) as exc:
            record.update(status='invalid-output', error=str(exc)[:600])
        record['finishedUtc'] = utc()
        write_json(path, record)
        return {'status': record['status'],
                'texts': _output_texts('synthesis', record.get('synthesis') or {}) if record['status'] == 'answered'
                else {}}

    def _author(self, case_ids, directory):
        refs = {self.tool_author.case_ref(self.entries[c]['episode'], self.entries[c]['step']): c for c in case_ids}
        packet = json.loads(json.dumps(self.author_packet))
        packet['EPISODE_EVIDENCE'] = [s for s in packet['EPISODE_EVIDENCE'] if s.get('ref') in refs]
        packet['CONTEXTS'] = [c for c in packet['CONTEXTS'] if c.get('ref') in refs]
        packet['REQUEST']['stepRefs'] = [s['ref'] for s in packet['EPISODE_EVIDENCE']]
        packet['REQUEST']['contextIds'] = [c['id'] for c in packet['CONTEXTS']]
        packet['REVIEWER_HINTS'] = []  # hints of other cases would cross the development/holdout split
        covered = {refs[s['ref']] for s in packet['EPISODE_EVIDENCE']}
        out = {c: {'status': 'not-evaluable'} for c in case_ids}
        if not covered:
            return out
        text = self.tool_author.episode_prompt_from_packet(packet)
        record = {'cases': sorted(covered), 'startedUtc': utc(), 'prompt': text, 'status': 'calling'}
        path = directory / 'author.json'
        write_json(path, record)
        try:
            completion = self.models['author'].decide(text)
            choice = prompt_module._extract_json(completion['text'])
            if not isinstance(choice, dict) or choice.get('decision') not in ('no-tool', 'unsupported', 'tool'):
                raise ValueError('Tool Author reply has no valid "decision".')
            record.update(status='answered', rawText=completion.get('text'))  # the reply is read, never executed
        except ModelError as exc:
            record.update(status='model-error', error=str(exc)[:600])
        except (ValueError, json.JSONDecodeError) as exc:
            record.update(status='invalid-output', error=str(exc)[:600])
        record['finishedUtc'] = utc()
        write_json(path, record)
        texts = _output_texts('author', choice) if record['status'] == 'answered' else {}
        out.update({c: {'status': record['status'], 'texts': texts} for c in covered})
        return out


# --- run creation and entry points ------------------------------------------------------

def default_memory(discovery_root, discovery_data):
    """The memory registered from the discovery run, else the memory it read."""
    registration = read_json(Path(discovery_root) / 'registration.json') or {}
    if registration.get('status') == 'done' and registration.get('run'):
        return str(run_state.abs_path(registration['run']))
    pinned = discovery_data['settings']['memory'].get('memorySpec')
    return str(run_state.abs_path(pinned)) if pinned else memory_module.BASELINE


def budgets(dev, holdout, iterations, decision_calls, author):
    """Call limits from the case counts (every probe of every arm counts)."""
    kinds = 2 + int(author)
    probe_dev = dev * (1 + decision_calls) + int(author)  # synthesis + player (several rounds) + one author call
    return {'rubric': dev + holdout,
            'probe': probe_dev * (1 + 3 * iterations) + 2 * (holdout * (1 + decision_calls) + int(author)),
            'judge': dev * (kinds + 1) * (1 + 3 * iterations) + 2 * holdout * (kinds + 1),
            'diagnosis': iterations}


def model_settings(discovery_settings, args=None):
    """The discovery run's own role models; rubric, judge and diagnosis use the review model (or ``--judge-*``)."""
    review = run_state.model_spec(getattr(args, 'judge_model', JUDGE_MODEL), getattr(args, 'judge_effort', JUDGE_EFFORT),
                                  getattr(args, 'judge_timeout', 300))
    models = discovery_settings['models']
    return {'player': models['decision'], 'synthesis': models['synthesis'],
            **({'author': models['author']} if 'author' in models else {}),
            'rubric': review, 'judge': review, 'diagnosis': review}


def make_models(settings):
    return {role: ClaudeModel(model=spec['model'], timeout=spec['timeoutSeconds'], effort=spec['effort'])
            for role, spec in settings['models'].items()}


def budgeted(run, models):
    pools = {'player': 'probe', 'synthesis': 'probe', 'author': 'probe', 'rubric': 'rubric', 'judge': 'judge',
             'diagnosis': 'diagnosis'}
    out = {role: run_state.BudgetedModel(model, run, pools[role], f'prompt-improve-{role}')
           for role, model in models.items() if role in pools}
    if models.get('author') is not None and run.data['budgets'].get('handoff', {}).get('limit'):
        # The measurement handoff: the same author model, its own one-call pool.
        out['handoff'] = run_state.BudgetedModel(models['author'], run, 'handoff', 'prompt-improve-tool-handoff')
    return out


def create(discovery, *, memory=None, iterations=MAX_ITERATIONS, seed=DEFAULT_SEED,
           holdout_fraction=DEFAULT_HOLDOUT_FRACTION, min_gain=DEFAULT_MIN_GAIN, run_name=None, args=None,
           plan=False):
    """Create the run (memory copy with its overlay, split and budgets); ``plan`` only returns the plan."""
    import llm_v2_ingest as ingest
    if not 1 <= iterations <= MAX_ITERATIONS:
        raise ImproveError(f'Iterations must be between 1 and {MAX_ITERATIONS}.')
    root, data = ingest.open_discovery(discovery)
    probes = DiscoveryProbes(root, {})
    split = split_by_board(probes.cases(), seed, holdout_fraction)
    memory = memory or default_memory(root, data)
    parameters = policy.load_parameters()
    settings = {'kind': KIND, 'discovery': run_state.rel(root), 'memory': memory, 'iterations': iterations,
                'minGain': min_gain, 'seed': seed, 'holdoutFraction': holdout_fraction,
                'models': model_settings(data['settings'], args),
                **({'episodesDir': data['settings']['episodesDir']} if data['settings'].get('episodesDir') else {})}
    settings['budgets'] = budgets(len(split['dev']), len(split['holdout']), iterations,
                                  paired.needed_calls(parameters), bool(probes.author_packet))
    settings['budgets']['handoff'] = HANDOFF_CALLS if 'author' in settings['models'] else 0
    if plan:
        return {'settings': settings, 'split': split}
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + (f'-{run_name}' if run_name else '')
    run = run_state.Run.create(IMPROVE_ROOT / run_id, settings, stages=STAGES)
    with run.stage('source'):
        run_state.copy_parent_memory(run, memory_module.describe(None if memory == memory_module.BASELINE
                                                                 else memory))
        write_json(run.path('split.json'), split)
        run.data['stages']['source']['summary'] = {'dev': len(split['dev']), 'holdout': len(split['holdout']),
                                                   'startOverlay': overlays.load(run.root).fingerprint or 'none'}
    return run


def execute(run, models=None):
    """Run every stage after ``source`` with real (or given) models."""
    models = budgeted(run, models or make_models(run.data['settings']))
    probes = DiscoveryProbes(run_state.abs_path(run.data['settings']['discovery']), models)
    with run_state.run_lock(run):
        try:
            return run_improvement(run, probes, models)
        except ImproveError:
            run.data['status'] = 'failed'
            run.save()
            raise


def handoff_run(run_dir, models=None, *, activate=None):
    """Hand a finished run's measurement request to the Tool Author (also runs made before the ``tools`` stage).

    The same bound applies: one Tool Author call per run, development decisions only.
    """
    root = Path(run_dir)
    root = root if root.is_dir() else IMPROVE_ROOT / str(run_dir)
    run = run_state.Run(root)
    if run.data['settings'].get('kind') != KIND:
        raise ImproveError(f'{run_state.rel(root)} is not a prompt-improvement run.')
    if run.data.get('status') != 'done':
        raise ImproveError(f'The run is {run.data.get("status")}; only a finished run hands over its request.')
    run.data['stages'].setdefault('tools', {'status': 'pending'})
    if 'author' in run.data['settings']['models']:
        run.data['budgets'].setdefault('handoff', {'limit': HANDOFF_CALLS, 'used': 0})
    run.save()
    models = budgeted(run, models or make_models(run.data['settings']))
    probes = DiscoveryProbes(run_state.abs_path(run.data['settings']['discovery']), models)
    split = read_json(run.path('split.json'))
    with run_state.run_lock(run):
        with run.stage('tools'):
            record = tool_handoff(run, probes, models, split, sealed_set(probes, split), activate=activate)
            run.data['stages']['tools']['summary'] = handoff_summary(record)
        run.data['summary']['toolHandoff'] = handoff_summary(record)
        run.data['status'] = 'done'
        run.save()
    return record


def build_parser():
    p = argparse.ArgumentParser(description='Iterative prompt-overlay improvement after human discovery.')
    p.add_argument('--discovery', help='Finished discovery run (directory or run id).')
    p.add_argument('--handoff', metavar='RUN',
                   help='Hand the measurement request of a finished prompt-improvement run to the Tool Author '
                        '(one call at most), then validate and activate a draft for that run\'s memory.')
    p.add_argument('--memory', help='Memory to start from (default: the one registered from the discovery run).')
    p.add_argument('--iterations', type=int, default=MAX_ITERATIONS, help=f'1..{MAX_ITERATIONS}.')
    p.add_argument('--seed', default=DEFAULT_SEED, help='Seed of the board-level development/holdout split.')
    p.add_argument('--holdout-fraction', type=float, default=DEFAULT_HOLDOUT_FRACTION)
    p.add_argument('--min-gain', type=float, default=DEFAULT_MIN_GAIN, help='Least development gain to accept.')
    p.add_argument('--judge-model', default=JUDGE_MODEL, help='Rubric, judge and diagnosis model.')
    p.add_argument('--judge-effort', default=JUDGE_EFFORT)
    p.add_argument('--judge-timeout', type=int, default=300)
    p.add_argument('--run-name')
    p.add_argument('--plan', action='store_true', help='Print the split and call budgets; no run, no calls.')
    return p


def main(argv=None, models=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.run_name and not re.fullmatch(r'[a-z0-9-]{1,40}', args.run_name):
        parser.error('--run-name may contain lowercase letters, digits and dashes only.')
    if not 0 < args.holdout_fraction < 1:
        parser.error('--holdout-fraction must be between 0 and 1.')
    if bool(args.handoff) == bool(args.discovery):
        parser.error('Give exactly one of --discovery or --handoff.')
    if args.handoff:
        try:
            record = handoff_run(args.handoff, models)
        except (ImproveError, run_state.RunError, ValueError, OSError, KeyError) as exc:
            print(f'Tool handoff stopped: {exc}', file=sys.stderr)
            if models is None:
                sys.exit(1)
            raise
        print(json.dumps(handoff_summary(record), indent=2))
        return record
    try:
        made = create(args.discovery, memory=args.memory, iterations=args.iterations, seed=args.seed,
                      holdout_fraction=args.holdout_fraction, min_gain=args.min_gain, run_name=args.run_name,
                      args=args, plan=args.plan)
        if args.plan:
            print(json.dumps(made, indent=2))
            return made
        summary = execute(made, models)
    except (ImproveError, run_state.RunError, ValueError, OSError, KeyError) as exc:
        print(f'Prompt improvement stopped: {exc}', file=sys.stderr)
        if models is None:
            sys.exit(1)
        raise
    print(json.dumps(summary, indent=2))
    print(f'Run: {run_state.rel(made.root)}. Next run with its overlay: python3 scripts/play_llm_v2.py --memory '
          f'{run_state.rel(made.root)}  or  python3 scripts/llm_v2_learn.py --play --parent-memory '
          f'{run_state.rel(made.root)}')
    return made


if __name__ == '__main__':
    main()
