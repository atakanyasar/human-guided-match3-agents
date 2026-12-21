#!/usr/bin/env python3
"""Paired blind review arms for the LLM strategy agent (v2), shared by every review flow.

One reviewed decision = two fresh, independent decision calls with the SAME
model, board, legal actions, goals and factual measurements, rendered by ONE
shared neutral prompt. Only ``STRATEGY_MEMORY`` differs:

  ``no-memory``  no strategy summaries, case refs or strategy-derived hints;
  ``memory``     the active strategy memory, with cases of this very decision
                 and of the same source (episode or game log) excluded, and
                 strategies linked to a case of this decision excluded.

Both arms are blind to the recorded move, its reason and its outcome and to the
other arm's answer. Each arm record is written atomically BEFORE any synthesis
or review call is made; the reviewer then sees both answers next to the
revealed move. Used by:

  * ``llm_v2_learn.py``    normal automated / series learning (self-play logs,
                           optional human notes),
  * ``llm_v2_training.py`` ``--review`` (human episodes, recorded self-play,
                           game logs or fresh states),
  * ``llm_v2_discover.py`` the standalone, read-only human-reason experiment.

This module imports no other review script, so none of them import each other
through it. Arm states: ``answered`` and ``blinding-failed`` are final;
``invalid-output`` is final unless a caller asks to retry it; ``model-error``,
``skipped-budget`` and an interrupted ``calling`` are retried on resume.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from match3 import canonical_action  # noqa: E402
from agents.match3.llm_v2 import overlays, policy, tactics, tools, verifiers  # noqa: E402
from agents.match3.llm_v2.cases import CaseStore  # noqa: E402
from agents.match3.llm_v2.claims import GOAL_TASK, MEASUREMENT_TASK, withheld  # noqa: E402
from agents.match3.llm_v2.prompt import (  # noqa: E402
    COMPARE_TASK, OWNER_TASK, STRATEGY_CHECKS, TACTICS_TASK, TIE_TASK, strategy_task)
from agents.match3.llm_common import atomic_io  # noqa: E402
from agents.match3.llm_common.model import ModelError  # noqa: E402

ARMS = ('no-memory', 'memory')
ARM_FINAL = ('answered', 'blinding-failed')
ARM_RETRY = ('model-error', 'skipped-budget', 'calling')
REVIEW_MODEL = 'claude-opus-5-5'
REVIEW_EFFORT = 'medium'
LEAK_MIN_CHARS = 12
ASSESSMENTS = ('better', 'worse', 'equivalent', 'uncertain')
MEMORY_EFFECTS = ('helped', 'hurt', 'none', 'unclear')
MISSED_BY = ('no-memory', 'memory', 'recorded')
# Keys that carry a strategy-derived verdict or a weighted ranking rather than a
# measurement; they are removed from every view either arm can see.
HINT_KEYS = tools.VERDICT_KEYS | {'reviewFinishNow', 'considerFinishNow', 'vs', 'shortlisted',
                                  'score', 'contributions', 'evidenceRank'}

NEUTRAL_TASK = (
    "Choose the Match-3 move that best helps finish all GOALS within the moves left. Read-only tools have already "
    "measured the board; do not use any tools, files, simulation or other agents. Coordinates are zero-based "
    "[row, column].\n"
    "BOARD.grid has one string per row, one token per cell: an integer is a tile colour, '*<type>' a special, "
    "'<obstacle>:<layers>' an obstacle, '+g<n>'/'+c<n>' grass/chain layers, '?' covered, 'x' absent, '.' empty. "
    + OWNER_TASK + " contacts damage an obstacle, finishes "
    "remove one; `rocketNow`/`rocketPrep` count the distinct targets a rocket would reach when fired on a later turn "
    "(created by this move / after one more move). " + TACTICS_TASK + "\n"
    "1. " + strategy_task('STRATEGY_MEMORY') + verifiers.VERIFICATION_TASK + "\n"
    "2. " + COMPARE_TASK + "\n"
    "3. If a fact about an action that could change the choice is missing, reply instead with "
    '{"request": {"actions": [<actionId>, ...], "cases": ["<case id>", ...]}} '
    "to get full measurements (RETRIEVAL shows the budget; at 0 you must decide).\n"
    "4. " + TIE_TASK + " Cite only the ids that decided the choice; cite none if none did.\n"
    + GOAL_TASK + "\n" + MEASUREMENT_TASK + "\n"
    "To decide, return a single JSON object and nothing else:\n"
    '{"strategyChecks": [<see STRATEGY_CHECKS>], "actionId": <integer from ACTIONS>, '
    '"strategies": ["<STRATEGY_MEMORY id>", ...], '
    '"rationale": "<one or two sentences: why this move over the alternatives, or that they are tied, with coordinates>", '
    '"goalClaims": [<see GOAL CLAIMS>], '
    '"expectation": {"observable": "<what to watch for>", "conditions": "<when it holds>"}}'
)

PAIRED_REVIEW_TASK = (
    'PAIRED BLIND ARMS. `paired.arms` holds two fresh, independent decisions on this exact board, made BEFORE '
    'anything was revealed, by the same model with the same legal actions, goals and factual measurements '
    '(`paired.board`, `paired.actions`; actionIds refer to `paired.actions`) and one shared neutral prompt: '
    '`no-memory` had no strategy memory; `memory` also saw `paired.memoryOffered`. Neither saw the other answer, '
    'the recorded move, its reason or its outcome. `blindDecision` is the memory arm. `revealed.recordedAction` is '
    'the move under review (the agent\'s recorded move, or a human move); `revealed.recordedRationale` is its '
    'stated reason when one exists (a human reason is optional and often absent: judge from the evidence). '
    'Compare the three moves with `candidates` (training rollouts, each a single refill-dependent outcome) and any '
    '`observedEvidence`. Name missed opportunities: legal actions a move overlooked that the evidence shows were '
    'better, citing coordinates. Say what the memory changed. Add to the same JSON object '
    '"arms": {"no-memory": {"assessment": "better|worse|equivalent|uncertain", "explanation": "..."}, '
    '"memory": {"assessment": "better|worse|equivalent|uncertain", "explanation": "...", '
    '"memoryEffect": "helped|hurt|none|unclear"}} (assessment of each arm move relative to the recorded move) and '
    '"missedOpportunities": [{"actionId": <int>, "missedBy": ["no-memory"|"memory"|"recorded", ...], '
    '"why": "..."}] (may be empty). The proposal, novelty and rule/tool request rules above still apply; '
    '`verdict` compares the recorded move with the memory arm move.'
)

# Synthesis-only reviewer guidance, shared by training/learning reviews and human
# discovery. NEVER part of the blind arm prompts (those stay NEUTRAL_TASK only).
EXPLORATION_GUIDANCE = (
    'EXPLORATION (search directions, not conclusions and not a complete list; rockets are only one of them). '
    'Compare the reviewed move with the strongest legal alternatives using concrete packet evidence (coordinates '
    'and measured values). Ask whether a move keeps or destroys an existing opportunity (a nearby special, combo '
    'pair or match setup); prepares a disco ball through visible gravity rather than relying on unknown refill; '
    'forms or preserves a combo by clearing or repositioning blockers between specials; times or places a special '
    'well (activate now, wait, or let it fall to reach more obstacles); opens access to obstacles or trades '
    'finishing one obstacle against removing layers from several; opens the board productively; and fits goal '
    'urgency (moves left vs goals remaining). Use only facts in the packet; label an unmeasured effect as a '
    'hypothesis.\n'
    'Keep discovering an opportunity apart from proving it: a plan may run over several turns (opportunity seen, '
    'blocker, preparatory move, conditional continuation, eventual payoff, and what the competing move would have '
    'gained instead). State which links the packet measures and which it does not; a refill- or later-turn-'
    'dependent link is unmeasured, not false and not zero.\n'
    'A rule or tool proposal needs an ACTUAL legal alternative from the packet it is compared with, the evidence '
    'for each measured link, a TRIGGER (the board condition where it applies) and a NEAR-NEGATIVE (a similar board '
    'where it must not apply). It may be conditional and unproven; it is then stored as a provisional hypothesis. '
    'Without these, or when the lesson only rewords an existing strategy or tool, propose no change (keep) or link '
    'the case; no change is a valid outcome. Overlap with an existing strategy is not a restatement when the lesson '
    'adds a trigger, condition, preparation or payoff that memory lacks: name it in novelty.novelElement.'
)


# --- persistence ------------------------------------------------------------------------

def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def ms(started):
    return round((time.monotonic() - started) * 1000)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_text(text):
    return hashlib.sha256(str(text).encode('utf8')).hexdigest()


def write_json(path, value):
    """Atomic JSON write (temp file + replace) so a crash never leaves half a record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return atomic_io.write_text(path, json.dumps(value, indent=2, default=str) + '\n')


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else default


def _key(action):
    return json.dumps(canonical_action(action), sort_keys=True)


def _norm(text):
    return ' '.join(str(text or '').lower().split())


class LimitedModel:
    """Bounds calls for callers without a run budget (``llm_v2_training.py --review``)."""

    def __init__(self, inner, limit):
        self.inner, self.limit, self.used = inner, int(limit), 0

    def config(self):
        return self.inner.config()

    def remaining(self):
        return self.limit - self.used

    def decide(self, prompt_text):
        if self.used >= self.limit:
            raise ModelError(f'Model-call budget exhausted ({self.limit} calls).')
        self.used += 1
        return self.inner.decide(prompt_text)


# --- neutral, hint-free views ------------------------------------------------------------

def strip_hints(value):
    if isinstance(value, dict):
        return {k: strip_hints(v) for k, v in value.items() if k not in HINT_KEYS}
    if isinstance(value, list):
        return [strip_hints(v) for v in value]
    return value


def _cell(obs, r, c):
    if obs['absent'][r][c]:
        return 'x'
    if obs['covered'][r][c]:
        return '?'
    turtles = obs.get('turtles')
    if obs['obstacles'][r][c]:
        token = f'{obs["obstacleTypes"][r][c] or "crate"}:{obs["obstacles"][r][c]}'
    elif isinstance(turtles, list) and turtles and isinstance(turtles[r], list) and turtles[r][c]:
        token = 'turtle'
    elif obs['specials'][r][c]:
        token = f'*{obs["specials"][r][c]}'
    elif obs['board'][r][c] is not None:
        token = str(obs['board'][r][c])
    else:
        token = '.'
    if obs['grass'][r][c]:
        token += f'+g{obs["grass"][r][c]}'
    if obs['chains'][r][c]:
        token += f'+c{obs["chains"][r][c]}'
    return token


def board_grid(observation):
    """One space-separated token string per row (see ``NEUTRAL_TASK``)."""
    return [' '.join(_cell(observation, r, c) for c in range(observation['width']))
            for r in range(observation['height'])]


def factual_actions(evidence):
    """Every legal action with measurements only (no scores, shortlist or rule verdicts)."""
    out, conditional = [], tools.conditional_summaries(evidence)
    for index, row in enumerate(evidence['rows']):
        imm = row['detectors']['immediate_effect']['signals']
        plan = row['rocketPlan']
        item = {'actionId': index, 'action': row['action'], 'tag': row['tag'],
                'contacts': imm['obstacleContacts'], 'finishes': imm['obstacleFinishes'],
                'cleared': imm['immediateClearCount'], **tools.goal_view(evidence, index)}
        creates = row['detectors']['power_up_creation']['signals'].get('createdSpecials')
        if creates:
            item['creates'] = creates
        item.update(tools.special_use_view(row))  # combines / fires, as in the gameplay prompt
        if plan['createsRocketNow']:
            item['rocketNow'] = plan['immediateRocketReach']
        if plan['preparesRocket']:
            item['rocketPrep'] = plan['preparedRocketReach']
        if plan['needsCombination']:
            item['combination'] = True
        item.update(tools.detector_findings(row))
        item.update(conditional.get(index, {}))  # the same bounded summaries as the gameplay prompt
        out.append(item)
    return out


def neutral_details(evidence, ids, *, limit):
    """``tools.action_details`` with every strategy-derived hint removed."""
    details, rejected = tools.action_details(evidence, ids, limit=limit)
    return [strip_hints(d) for d in details], rejected


def neutral_base(env, evidence):
    board = evidence['board']
    actions = factual_actions(evidence)
    return {
        'RULES': policy.RULES_DIGEST,
        'GOALS': board['goals'],
        'BOARD': {**{k: board[k] for k in ('width', 'height', 'movesLeft', 'activeGoals', 'paletteIndices',
                                         'coveredCells', 'obstacleCells', 'legalActionCount')},
                  'grid': board_grid(env.observe())},
        **tools.pace_view(evidence),  # the same board-level PACE as the gameplay prompt
        'ACTIONS': actions,
        **tools.special_legend(actions),  # the same SPECIALS legend as the gameplay prompt
        **tools.tactics_view(evidence),
        **tools.detector_glossary(evidence),
        **tools.conditional_legend(actions),
        'STRATEGY_CHECKS': STRATEGY_CHECKS,  # the same legend in both arms; only STRATEGY_MEMORY differs
    }


def make_render(base, overlay=None):
    """Shared neutral renderer: the payload differs between arms ONLY in STRATEGY_MEMORY.

    Both arms append the same Player prompt overlay: ``overlay``, else the one the entry
    point selected with ``overlays.use`` (none by default).
    """
    player_notes = overlays.block('player', overlay)

    def render(evidence, strategies, *, rounds_left, items_per_round, retrieved):
        body = dict(base)
        body['STRATEGY_MEMORY'] = strategies
        body['RETRIEVAL'] = {'remainingRounds': rounds_left, 'maxItemsPerRound': items_per_round}
        if retrieved:
            body['RETRIEVED'] = retrieved
        return NEUTRAL_TASK + player_notes + '\n\n' + json.dumps(strip_hints(body), separators=(',', ':'),
                                                                 default=str)
    return render


# --- arm inputs (memory isolation) and blinding ------------------------------------------

def _same_path(a, b):
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (TypeError, OSError):
        return False


def arm_inputs(arm, evidence, env, meta, strategy_store, case_store, parameters):
    """Memory given to one arm, plus a record of what was excluded and why.

    ``meta`` is the target's provenance (``episode``/``step`` for recorded
    episodes, ``log``/``step`` for game logs). The memory arm never sees a case
    of this decision (same board, or same episode/log step), a case from the
    same episode or game log, or a strategy linked to a case of this decision.
    """
    if arm == 'no-memory':
        return {'strategies': [], 'offered': [], 'caseStore': CaseStore([]), 'strategyIds': set(),
                'isolation': {'memory': None, 'excludedCaseIds': [], 'excludedStrategies': []}}
    board = policy.board_fingerprint(env)
    episode, step, log = meta.get('episode'), meta.get('step'), meta.get('log')
    same_decision = {c['id'] for c in case_store.for_state(board, episode=episode, step=step)}
    same_source = set()
    for case in case_store.cases():
        provenance = case['provenance']
        if episode and provenance.get('episode') == episode:
            same_source.add(case['id'])
        if log and provenance.get('log') and _same_path(provenance['log'], log):
            same_source.add(case['id'])
            if provenance.get('step') == step:
                same_decision.add(case['id'])
    excluded = same_decision | same_source
    # Excluded before the places are filled, so a rule learned from this decision costs no other rule its place.
    derived = policy.derived_strategy_ids(strategy_store, same_decision, board=board, episode=episode, step=step,
                                          log=log)
    summaries, offered = policy.strategy_context(evidence, strategy_store, case_store, parameters,
                                                 exclude_ids=excluded, exclude_strategies=derived)
    return {'strategies': summaries, 'offered': offered, 'caseStore': case_store,
            'strategyIds': {s['id'] for s in summaries},
            'isolation': {'memory': 'active', 'excludedCaseIds': sorted(excluded),
                          'excludedSameDecisionCaseIds': sorted(same_decision),
                          'excludedStrategies': derived,
                          'excludedStrategiesReason': 'learned from this very decision (a linked case or its '
                                                      'provenance)' if derived else None}}


def human_texts(decision):
    """Every piece of human-authored text attached to a recorded episode decision."""
    texts = [('rationale', decision.get('rationale'))]
    rationale_input = decision.get('rationaleInput') or {}
    texts.append(('freeText', rationale_input.get('freeText')))
    texts += [('selectedReason', o.get('text')) for o in rationale_input.get('selectedReasons') or []
              if isinstance(o, dict)]
    texts += [('rationaleLine', line) for line in str(decision.get('rationale') or '').split('\n')]
    texts += [('rejectedAlternativeNote', a.get('note')) for a in decision.get('rejectedAlternatives') or []
              if isinstance(a, dict)]
    return [(label, text) for label, text in texts if isinstance(text, str) and text.strip()]


def recorded_texts(target, *, logged=None, human_note=None, decision=None):
    """Texts tied to the recorded move that neither arm may see.

    ``logged``: a game-log step record (agent rationale and expectation);
    ``human_note``: an optional learning-run note; ``decision``: the recorded
    episode decision (human-authored texts).

    When the recorded explanation was replaced by engine evidence, the text to
    hide is what the model wrote. The replacement only repeats measurements that
    both arms see anyway, so finding it in a prompt is not a leak.
    """
    texts = []
    given = target.recorded_rationale or {}
    rationale = (given.get('discardedExplanation') or {'rationale': given.get('text')}).get('rationale')
    if rationale:
        texts.append(('recordedRationale', rationale))
        texts += [('recordedRationaleLine', line) for line in str(rationale).split('\n')]
    if logged:
        logged = logged.get('discardedExplanation') or logged
        texts.append(('loggedRationale', logged.get('rationale')))
        expectation = logged.get('expectation') or {}
        texts += [('loggedExpectation', expectation.get('observable')),
                  ('loggedExpectation', expectation.get('conditions'))]
    if human_note:
        texts.append(('humanNote', human_note.get('text')))
    if decision:
        texts += human_texts(decision)
    return [(label, text) for label, text in texts if isinstance(text, str) and text.strip()]


def blinding_problems(prompt_text, texts, identifiers=()):
    """Recorded-move text (>= 12 normalised chars) or a source identifier found in a prompt.

    The shared neutral task text and the fixed ``TACTICS`` texts are identical
    for every case, so only the rest of the prompt is searched.
    """
    variable = prompt_text[len(NEUTRAL_TASK):] if prompt_text.startswith(NEUTRAL_TASK) else prompt_text
    for fixed in tactics.FIXED_TEXTS + (json.dumps(STRATEGY_CHECKS)[1:-1],):  # as it appears inside the payload
        variable = variable.replace(fixed, '')
    haystack = _norm(variable)
    problems = []
    for label, text in texts:
        needle = _norm(text)
        if len(needle) >= LEAK_MIN_CHARS and needle in haystack:
            problems.append(f'{label} text appears in the prompt')
    if any(identifier and str(identifier) in variable for identifier in identifiers):
        problems.append('source id appears in the prompt')
    return sorted(set(problems))


# --- running the arms ------------------------------------------------------------------

def case_context(target, *, texts, identifiers=(), parameters=None, active_tools=None):
    """Everything the two arms share for one restored decision (``active_tools``: the memory's activated tools)."""
    parameters = parameters or policy.load_parameters()
    evidence = tools.collect(target.env, parameters, active_tools=active_tools)
    return {'target': target, 'parameters': parameters, 'evidence': evidence, 'activeTools': active_tools,
            'base': neutral_base(target.env, evidence), 'texts': list(texts),
            'identifiers': [i for i in identifiers if i]}


def _without(items, blocked):
    """A list of action ids or of entries with an ``actionId``, without the blocked ones."""
    return [i for i in items if (i.get('actionId') if isinstance(i, dict) else i) not in blocked]


def restricted_context(ctx, blocked, *, texts=()):
    """``ctx`` for a decision on the same board in which the ``blocked`` action ids do not exist.

    Nothing is renumbered or measured again: the blocked actions leave every list and are
    named once, without a reason, under ``UNAVAILABLE``. ``texts`` are further ``(label, text)``
    pairs that the prompt must not contain.
    """
    blocked = sorted(set(blocked))
    base = dict(ctx['base'])
    base['UNAVAILABLE'] = {
        'actions': [{'actionId': i, 'action': ctx['evidence']['rows'][i]['action']} for i in blocked],
        'note': 'These actions do not exist for this decision and cannot be chosen or requested. That says nothing '
                'about their value. All other actionIds keep their numbers.'}
    # Conditional findings leave with their action; the prompt-wide bound is spent on the remaining ones only.
    conditional = tools.conditional_summaries(ctx['evidence'], skip=blocked)
    base['ACTIONS'] = [{**{k: v for k, v in a.items() if k not in ('conditional', 'conditionalMore')},
                        **conditional.get(a['actionId'], {})} for a in _without(base['ACTIONS'], blocked)]
    base['BOARD'] = {**base['BOARD'], 'legalActionCount': len(base['ACTIONS'])}
    base.pop('CONDITIONAL', None)
    base.update(tools.conditional_legend(base['ACTIONS']))
    if 'TACTICS' in base:
        found = {k: _without(v, blocked) if isinstance(v, list) else v for k, v in base['TACTICS'].items()}
        for entries, text in (('moves', 'legend'), ('omitted', 'omittedNote')):
            if not found.get(entries):
                found.pop(entries, None)
                found.pop(text, None)
        base.pop('TACTICS')
        if found:
            base['TACTICS'] = found
    return {**ctx, 'base': base, 'blocked': blocked, 'texts': ctx['texts'] + list(texts)}


def _available_strategies(strategies, blocked):
    """Strategy summaries whose per-action ``verification`` does not mention a blocked action."""
    return [{**s, 'verification': {k: _without(v, blocked) if isinstance(v, list) else v
                                   for k, v in s['verification'].items()}}
            if isinstance(s.get('verification'), dict) else s for s in strategies]


def needed_calls(parameters):
    return int(parameters['thresholds']['retrieval_rounds']) + 1


def run_arm(path, arm, ctx, model, strategy_store, case_store, *, case_label=None):
    """One fresh, blind decision; persisted before and after the call. Returns the arm record.

    With a ``restricted_context`` the blocked actions are neither shown nor accepted.
    """
    parameters, evidence, target = ctx['parameters'], ctx['evidence'], ctx['target']
    blocked = ctx.get('blocked') or []
    inputs = arm_inputs(arm, evidence, target.env, target.meta, strategy_store, case_store, parameters)
    if blocked:
        inputs['strategies'] = _available_strategies(inputs['strategies'], blocked)
    render = make_render(ctx['base'])
    t = parameters['thresholds']
    initial = render(evidence, inputs['strategies'], rounds_left=int(t['retrieval_rounds']),
                     items_per_round=int(t['retrieval_items']), retrieved=None)
    record = {'case': case_label, 'arm': arm, 'startedUtc': utc(), 'modelConfig': model.config(),
              'initialPrompt': initial, 'initialPromptSha256': sha_text(initial),
              'isolation': inputs['isolation'],
              'strategiesOffered': [f'{s["id"]}@v{s["version"]}' for s in inputs['strategies']],
              'strategyOrigins': {s['id']: s.get('origin') for s in inputs['strategies']},
              'caseRefsOffered': inputs['offered'],
              **({'blockedActionIds': blocked, 'boardFingerprint': policy.board_fingerprint(target.env)}
                 if blocked else {})}
    problems = blinding_problems(initial, ctx['texts'], ctx['identifiers'])
    if problems:
        record.update(status='blinding-failed', blindingProblems=problems, finishedUtc=utc(),
                      note='No call was made: the prompt would have revealed recorded-move text.')
        write_json(path, record)
        return record
    if model.remaining() < needed_calls(parameters):
        record.update(status='skipped-budget', finishedUtc=utc(),
                      note=f'Needs up to {needed_calls(parameters)} decision calls; '
                           f'{model.remaining()} left. Resume with a larger arm/decision budget.')
        write_json(path, record)
        return record
    record['status'] = 'calling'
    write_json(path, record)
    started = time.monotonic()
    try:
        loop = policy.run_decision(evidence, inputs['strategies'], inputs['offered'], inputs['caseStore'],
                                   inputs['strategyIds'], parameters, model, render=render,
                                   details=neutral_details, **({'blocked_ids': blocked} if blocked else {}))
    except ModelError as exc:
        record.update(status='model-error', error=str(exc)[:600], **getattr(exc, 'decisionRecord', {}))
    except ValueError as exc:  # keep every raw answer and why it was refused
        record.update(status='invalid-output', error=str(exc)[:600], **getattr(exc, 'decisionRecord', {}))
    else:
        choice = loop['choice']
        row = evidence['rows'][choice['actionId']]
        late = blinding_problems(loop['prompt'], ctx['texts'], ctx['identifiers'])
        record.update(status='blinding-failed' if late else 'answered', blindingProblems=late,
                      choice={'actionId': choice['actionId'], 'action': row['action'], 'tag': row['tag'],
                              'rationale': choice['rationale'], 'expectation': choice['expectation'],
                              'explanationSource': choice['explanationSource'],
                              'discardedExplanation': choice['discardedExplanation'],
                              'goalClaims': choice['goalClaims'], 'strategies': choice['strategies'],
                              'proposedStrategies': choice['proposedStrategies'],
                              'strategyChecks': verifiers.for_checks(
                                  evidence, {i: strategy_store.get(i) for i in inputs['strategyIds']},
                                  choice.get('strategyChecks') or []),
                              'missingMeasurement': policy.link_measurement(
                                  choice['missingMeasurement'], evidence, policy.board_fingerprint(target.env))},
                      strategyVerification=verifiers.for_choice(
                          evidence, [strategy_store.get(i) for i in dict.fromkeys(choice['strategies'])],
                          choice['actionId']),
                      goalSummary=loop['claimVerification']['goalSummary'],
                      claimVerification=loop['claimVerification'],
                      finalPrompt=loop['prompt'], rawTexts=[c['rawText'] for c in loop['calls']],
                      invalidAnswers=loop['invalidAnswers'],
                      retrieval=loop['retrieval'], caseRefsFetched=loop['caseRefsFetched'],
                      actionDetailsFetched=loop['actionDetailsFetched'], model=loop['model'],
                      modelCalls=len(loop['calls']), costUsd=loop['costUsd'],
                      timing={'modelMs': loop['modelMs'], 'loopMs': loop['loopMs']})
    record.update(finishedUtc=utc(), durationMs=ms(started))
    write_json(path, record)
    return record


def reusable(record, retry_invalid=False):
    return bool(record) and (record.get('status') in ARM_FINAL
                             or (record.get('status') == 'invalid-output' and not retry_invalid))


def run_arms(paths, ctx, model, strategy_store, case_store, *, retry_invalid=False, case_label=None, event=None):
    """Both arms, in a fixed order, each persisted on its own; finished arms are reused.

    ``paths`` maps arm name -> record path. Returns ``{arm: record}``.
    """
    event = event or (lambda kind, message: None)
    arms = {}
    for arm in ARMS:
        saved = read_json(paths[arm])
        if reusable(saved, retry_invalid):
            arms[arm] = saved
            event('arm-skip', f'{case_label} {arm}: reusing saved answer ({saved["status"]}).')
            continue
        event('arm', f'{case_label} {arm}: blind decision.')
        arms[arm] = run_arm(paths[arm], arm, ctx, model, strategy_store, case_store, case_label=case_label)
        event('arm-done', f'{case_label} {arm}: {arms[arm]["status"]}'
              + (f' ({arms[arm].get("error")})' if arms[arm].get('error') else ''))
    return arms


def arms_state(arms):
    """``complete`` (both answered), ``retry`` (a resumable failure) or ``incomplete`` (final failure)."""
    statuses = [arms[a].get('status') for a in ARMS]
    if all(s == 'answered' for s in statuses):
        return 'complete'
    if any(s in ARM_RETRY for s in statuses):
        return 'retry'
    return 'incomplete'


def arms_problem(arms):
    return '; '.join(f'{a}: {arms[a].get("status")}' + (f' ({arms[a].get("error")})' if arms[a].get('error') else '')
                     for a in ARMS if arms[a].get('status') != 'answered')


# --- handing the persisted answers to a reviewer ----------------------------------------

def arm_summary(record, recorded=None, path=None):
    """Compact, history-friendly view of one persisted arm record."""
    choice = record.get('choice') or {}
    out = {'status': record.get('status'), 'actionId': choice.get('actionId'), 'action': choice.get('action'),
           'tag': choice.get('tag'), 'rationale': choice.get('rationale'), 'expectation': choice.get('expectation'),
           'explanationSource': choice.get('explanationSource'),
           'discardedExplanation': choice.get('discardedExplanation'),
           'goalClaims': choice.get('goalClaims'), 'claimVerification': record.get('claimVerification'),
           'goalSummary': record.get('goalSummary'), 'strategyVerification': record.get('strategyVerification'),
           'missingMeasurement': choice.get('missingMeasurement'),
           'strategiesCited': choice.get('strategies') or [], 'strategiesOffered': record.get('strategiesOffered'),
           'caseRefsOffered': record.get('caseRefsOffered'), 'caseRefsFetched': record.get('caseRefsFetched'),
           'actionDetailsFetched': record.get('actionDetailsFetched'), 'modelCalls': record.get('modelCalls'),
           'model': (record.get('modelConfig') or {}).get('model'),
           'effort': (record.get('modelConfig') or {}).get('effort'),
           'isolation': record.get('isolation'), 'error': record.get('error'),
           'blindingProblems': record.get('blindingProblems'), 'timing': record.get('timing')}
    if recorded is not None and choice.get('action') is not None:
        out['matchesRecorded'] = _key(choice['action']) == _key(recorded)
    if path is not None:
        out['record'] = str(path)
        out['recordSha256'] = sha_file(path) if Path(path).exists() else None
    return out


def blind_from_arm(record, env):
    """The memory arm as the review's blind decision record."""
    choice = record['choice']
    return {'action': choice['action'], 'rationale': choice['rationale'], 'strategies': choice['strategies'],
            'expectation': choice['expectation'], 'decisionSource': 'paired-memory-arm', **withheld(choice),
            'excludedCaseIds': (record.get('isolation') or {}).get('excludedCaseIds') or [],
            'caseRefsAvailable': record.get('caseRefsOffered') or [],
            'caseRefsFetched': record.get('caseRefsFetched') or [],
            'actionDetailsFetched': record.get('actionDetailsFetched') or [],
            'timing': record.get('timing'), 'boardFingerprint': policy.board_fingerprint(env)}


def review_section(arms, ctx, recorded, strategy_store):
    """``paired`` packet section for the reviewer, built from the PERSISTED arm records."""
    answers = {}
    for arm in ARMS:
        summary = arm_summary(arms[arm], recorded)
        answers[arm] = {k: summary[k] for k in ('actionId', 'action', 'tag', 'rationale', 'expectation',
                                                'claimVerification', 'strategyVerification',
                                                'missingMeasurement', 'strategiesCited',
                                                'caseRefsFetched', 'actionDetailsFetched')}
        answers[arm].update(withheld(summary))
        if 'matchesRecorded' in summary:
            answers[arm]['matchesRecorded'] = summary['matchesRecorded']
    offered = set(arms['memory'].get('strategiesOffered') or [])
    ids = {_key(row['action']): index for index, row in enumerate(ctx['evidence']['rows'])}
    return {'arms': answers,
            'memoryOffered': [{'id': s['id'], 'version': s['version'], 'summary': s['summary'],
                               **({'rule': s['rule']} if s.get('rule') else {}),
                               **({'sequence': s['sequence']} if s.get('sequence') else {})}
                              for s in strategy_store.strategies() if f'{s["id"]}@v{s["version"]}' in offered],
            'comparison': {'armsAgree': answers['no-memory']['actionId'] == answers['memory']['actionId'],
                           'recordedActionId': ids.get(_key(recorded)) if recorded is not None else None,
                           'matchesRecorded': {a: answers[a].get('matchesRecorded') for a in ARMS}},
            'board': ctx['base']['BOARD'], 'actions': ctx['base']['ACTIONS']}


def _text(value, name, limit=600):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a non-empty string.')
    return value.strip()[:limit]


def validate_review_part(choice, legal_ids):
    """Validate the paired part of a review answer (``arms`` + ``missedOpportunities``)."""
    arms = choice.get('arms') if isinstance(choice, dict) else None
    if not isinstance(arms, dict) or set(arms) != set(ARMS):
        raise ValueError(f'Paired review needs arms with exactly {list(ARMS)}.')
    out = {}
    for arm in ARMS:
        item = arms[arm]
        if not isinstance(item, dict) or item.get('assessment') not in ASSESSMENTS:
            raise ValueError(f'arms.{arm}.assessment must be one of {ASSESSMENTS}.')
        out[arm] = {'assessment': item['assessment'],
                    'explanation': _text(item.get('explanation'), f'arms.{arm}.explanation')}
    effect = arms['memory'].get('memoryEffect')
    if effect not in MEMORY_EFFECTS:
        raise ValueError(f'arms.memory.memoryEffect must be one of {MEMORY_EFFECTS}.')
    out['memory']['memoryEffect'] = effect
    missed = choice.get('missedOpportunities')
    if not isinstance(missed, list) or len(missed) > 6:
        raise ValueError('missedOpportunities must be a list of at most 6 items (it may be empty).')
    out_missed = []
    for item in missed:
        if not isinstance(item, dict) or type(item.get('actionId')) is not int or item['actionId'] not in legal_ids:
            raise ValueError('Each missed opportunity needs a legal actionId.')
        by = item.get('missedBy')
        if isinstance(by, str):
            by = [by]
        if not isinstance(by, list) or not by or any(b not in MISSED_BY for b in by):
            raise ValueError(f'missedBy must list some of {MISSED_BY}.')
        out_missed.append({'actionId': item['actionId'], 'missedBy': sorted(set(by)),
                           'why': _text(item.get('why'), 'missedOpportunities.why', 300)})
    return {'arms': out, 'missedOpportunities': out_missed}
