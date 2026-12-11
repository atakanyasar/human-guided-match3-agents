#!/usr/bin/env python3
"""Human-reason discovery experiment for the LLM strategy agent (v2).

A focused, bounded, resumable experiment over RECORDED human decisions
(``data/episodes``). It asks what a human's stated reason adds beyond what the
decision model already sees, with and without strategy memory:

  select  Human decisions with a non-empty reason are grouped by a transparent
          keyword *reason type* (``reason_types``). Cases are either given
          explicitly (``--case EPISODE:STEP``) or drawn reproducibly
          (``--seed``) round-robin across reason types. Every case is restored
          with the verified episode restoration (``llm_v2_states.from_episode``
          -> ``episode_state.restore``); the episode file hash and the board
          fingerprint are recorded and re-checked on resume.
  cases   Per case, two independent fresh decision calls with the SAME model,
          board, legal actions, goals and factual tools, both blind to the
          human action, reason and outcome:
            ``no-memory``  no strategy summaries, case refs or strategy-derived
                           hints;
            ``memory``     the active strategy memory (cases from the same
                           episode excluded; strategies linked to a case of this
                           very decision excluded).
          Neither arm sees the other's output. The V2 prompt bakes in strategic
          guidance and tools add rule verdicts (``prepareVsImmediate``,
          ``considerFinishNow``, the score-ordered shortlist), so BOTH arms use
          one shared neutral task text and hint-free factual views; only the
          ``STRATEGY_MEMORY`` field differs. Both answers are persisted before a
          third synthesis call reveals the human action, original reason,
          selected reasons and annotated alternatives (not the outcome). The
          synthesis classifies what each arm captured, what the human reason
          adds and recommends keep-example / propose-rule / request-tool with
          coordinates, an alternative, a boundary (near-negative), and
          observed facts kept apart from inferences.
  report  ``report.md`` (human-readable per-case comparison), ``comparison.json``
          and ``candidates.json`` (learning-compatible candidate records with a
          deterministic novelty check). Tool requests are also written to
          ``proposals/<name>.json`` in the learning run's format.

Nothing is adopted, activated, staged or authored: no memory is written, no
detector is drafted and no Tool Author is called. Budgets are per pool
(``decision``, ``synthesis``) and persisted; ``--resume`` reuses every finished
call and retries only transport failures, interrupted or budget-skipped calls
(``--retry-invalid`` also retries invalid model answers).

Artifacts: ``output/llm-v2-learning/discovery/<run>/``.

The neutral payload, arm isolation, blinding checks and per-arm persistence are
the shared ``llm_v2_paired`` implementation that the normal learning and
training reviews also use; this experiment adds selection, the human-reason
synthesis and the report, and stays read-only.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from match3 import canonical_action  # noqa: E402
from agents.match3.llm_v2 import policy  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module  # noqa: E402
from agents.match3.llm_v2 import prompt as prompt_module  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel, ModelError, DEFAULT_MODEL, DEFAULT_EFFORT  # noqa: E402
import llm_v2_explore as explore  # noqa: E402
import llm_v2_learn as learn  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
import llm_v2_states as states  # noqa: E402
import llm_v2_tool_author as tool_author  # noqa: E402
import llm_v2_training as training  # noqa: E402
# Shared neutral views and arm helpers (re-exported under their historical names).
from llm_v2_paired import (ARMS, ARM_FINAL, HINT_KEYS, LEAK_MIN_CHARS, MEMORY_EFFECTS, NEUTRAL_TASK,  # noqa: E402,F401
                           arm_inputs, board_grid, factual_actions, human_texts, make_render, neutral_base,
                           neutral_details)

DISCOVERY_ROOT = learn.RUNS_ROOT / 'discovery'
STAGES = ('select', 'cases', 'report')
SYNTHESIS_MODEL = paired.REVIEW_MODEL
SYNTHESIS_EFFORT = paired.REVIEW_EFFORT
MAX_CASES = 12
DEFAULT_SEED = 'human-reason-discovery'
RECOMMENDATIONS = {'keep-example': ('keep', 'link'), 'propose-rule': ('refine', 'propose-strategy'),
                   'request-tool': ('propose-detector',)}
CAPTURE = ('yes', 'partial', 'no')
# Synthesis record states reused on resume (arm states: ``llm_v2_paired``).
SYNTHESIS_FINAL = ('synthesized',)

# Transparent reason types (first match = primary type). Heuristic keyword
# patterns over the human's recorded text, used only to diversify selection.
REASON_TYPES = (
    ('combination', r'combin|combo|disco|colou?r[\s-]?ball|light[\s-]?ball|merge|together'),
    ('endgame', r'last move|final move|moves? left|remaining moves|run out|end ?game'),
    ('setup', r'next (?:turn|move)|set\s?up|prepar|later|future|follow-?up|position(?:ing)? for|so that'),
    ('gravity-cascade', r'\bfall|\bdrop|gravity|cascade|chain reaction'),
    ('special-creation', r'rocket|tnt|bomb|propeller|power-?up|special|\bmake\b|\bcreat'),
    ('obstacle-goal', r'crate|obstacle|lantern|vase|ivy|stone|grass|turtle|owl|goal|objective|break|finish|layer'),
)
OTHER_REASON = 'other'

SYNTHESIS_TASK = (
    "You are analysing ONE recorded human Match-3 decision for a discovery experiment. Use only the SYNTHESIS "
    "packet; do not use tools, files or simulation. Two independent decision calls answered BEFORE anything was "
    "revealed, with the same model, board, legal actions, goals and factual measurements: `no-memory` had no "
    "strategy memory; `memory` also saw ARM_ANSWERS.memory.memoryOffered. Neither saw the other's answer, the "
    "human move, the human reason or the outcome. HUMAN is now revealed (the outcome is not given).\n"
    "Decide what each arm captured of the human's reason, what the human reason adds beyond both, and recommend "
    "exactly ONE: `keep-example` (store as an example only: already captured, or too specific to generalise; "
    "proposal kind keep or link), `propose-rule` (a decision rule the memory lacks; proposal kind refine or "
    "propose-strategy, with revisedSummary <= 600 chars) or `request-tool` (the decision depends on a fact no "
    "current tool in AVAILABLE_TOOLS measures; proposal kind propose-detector with a `name` identifier and "
    "toolSpec {inputs, output, whyToolsLack}; DETECTOR_CONTEXT_INPUTS lists what a detector can read). Keep "
    "OBSERVED facts (values present in BOARD, ACTIONS or DETAILS, with coordinates) separate from INFERENCES "
    "(your interpretation, e.g. of the human's intent). Give the coordinates the rule is about, one concrete "
    "legal alternative actionId (not the human's) and why it is worse or equal, and a BOUNDARY: a near-negative, "
    "similar board where the rule must NOT fire. Add to the proposal \"novelty\": {\"decision\": "
    "\"no-change|case-only|new-condition|new-strategy|new-tool|restatement\", \"closestExisting\": \"...\", "
    "\"newClaim\": \"<= 240 chars\", \"evidence\": \"...\"}. `verdict` compares the HUMAN move (recorded) with "
    "the `memory` arm move (agent). Nothing you propose is adopted automatically.\n"
    "Return a single JSON object and nothing else:\n"
    '{"arms": {"no-memory": {"captured": "yes|partial|no", "explanation": "..."}, '
    '"memory": {"captured": "yes|partial|no", "explanation": "...", "memoryEffect": "helped|hurt|none|unclear"}}, '
    '"humanReasonAdds": "...", '
    '"observedFacts": [{"fact": "...", "source": "<packet field>", "coordinates": [[r, c], ...]}], '
    '"inferences": [{"claim": "...", "basis": "..."}], '
    '"recommendation": "keep-example|propose-rule|request-tool", '
    '"rule": {"when": "...", "prefer": "...", "coordinates": [[r, c], ...], '
    '"alternative": {"actionId": <int>, "whyNot": "..."}, "boundary": "..."}, '
    '"verdict": "agent-better|recorded-better|equivalent|uncertain", "applicability": "...", '
    '"decisionImpact": "...", "exceptions": ["..."], '
    '"proposal": {"kind": "keep|link|refine|propose-strategy|propose-detector", "strategy": "<id>", '
    '"tag": "supporting|counterexample|uncertain", "summary": "<one sentence>", "novelty": {...}}}'
)


_utc = paired.utc
_sha_text = paired.sha_text


def _key(action):
    return json.dumps(canonical_action(action), sort_keys=True)


# --- selection -------------------------------------------------------------------------

def reason_types(text):
    """All matching reason types in priority order (``['other']`` when none match)."""
    matched = [name for name, pattern in REASON_TYPES if re.search(pattern, str(text or ''), re.I)]
    return matched or [OTHER_REASON]


def _episode_paths(root):
    for path in sorted(Path(root).glob('*.json')):
        if path.is_symlink() or not re.fullmatch(r'[0-9a-f]{32}', path.stem):
            continue
        yield path


def scan_pool(episodes_dir):
    """Recorded human decisions with a non-empty reason (schema-v2 episodes only).

    Reason text is not stored in the pool; only its hash, length and types.
    """
    pool = []
    for path in _episode_paths(episodes_dir):
        try:
            episode = json.loads(path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            continue
        if not isinstance(episode, dict) or episode.get('schemaVersion') != 2:
            continue
        for step, decision in enumerate(episode.get('decisions') or []):
            if decision.get('actor', 'human') not in states.HUMAN_ACTORS:
                continue
            text = (decision.get('rationale') or '').strip()
            if not text:
                continue
            types = reason_types(text)
            pool.append({'episode': path.stem, 'step': step,
                         'level': (episode.get('environment') or {}).get('levelId'),
                         'reasonType': types[0], 'reasonTypes': types, 'reasonChars': len(text),
                         'reasonSha256': _sha_text(text)[:16]})
    return pool


def diverse_order(pool, seed):
    """Reproducible round-robin over reason types (types sorted, seeded shuffle within a type)."""
    rng = random.Random(f'discovery:{seed}')
    groups = {}
    for entry in sorted(pool, key=lambda e: (e['episode'], e['step'])):
        groups.setdefault(entry['reasonType'], []).append(entry)
    for name in sorted(groups):
        rng.shuffle(groups[name])
    order, index = [], 0
    while any(index < len(groups[name]) for name in groups):
        for name in sorted(groups):
            if index < len(groups[name]):
                order.append(groups[name][index])
        index += 1
    return order


def parse_case_spec(text):
    match = re.fullmatch(r'([0-9a-f]{32}):(\d+)', str(text or '').strip())
    if not match:
        raise ValueError(f'--case must be EPISODE_ID:STEP (32 lowercase hex, step >= 0), got {text!r}.')
    return match.group(1), int(match.group(2))


def _episode_file(episodes_dir, episode):
    return Path(episodes_dir) / f'{episode}.json'


def stage_select(run):
    settings = run.data['settings']
    episodes_dir = learn._abs(settings['episodesDir'])
    pool = scan_pool(episodes_dir)
    by_key = {(e['episode'], e['step']): e for e in pool}
    explicit = [parse_case_spec(c) for c in settings.get('cases') or []]
    if explicit:
        missing = [f'{e}:{s}' for e, s in explicit if (e, s) not in by_key]
        if missing:
            raise learn.RunError(f'Not a recorded human decision with a reason: {missing}.')
        order, mode = [by_key[k] for k in dict.fromkeys(explicit)], 'explicit'
    else:
        order, mode = diverse_order(pool, settings['seed']), 'diverse'
    chosen, skipped, boards = [], [], set()
    attempts = 0
    for entry in order:
        if len(chosen) >= settings['maxCases'] or attempts >= 5 * settings['maxCases']:
            break
        attempts += 1
        try:
            target = states.from_episode(entry['episode'], entry['step'], root=episodes_dir)
        except (ValueError, KeyError, OSError) as exc:
            skipped.append({**entry, 'reason': f'restoration failed: {exc}'})
            if mode == 'explicit':
                raise learn.RunError(f'{entry["episode"]}:{entry["step"]} cannot be restored: {exc}')
            continue
        board = policy.board_fingerprint(target.env)
        if board in boards:
            skipped.append({**entry, 'reason': 'same board as an earlier selected case'})
            continue
        boards.add(board)
        chosen.append({**entry, 'id': f'h{len(chosen) + 1:02d}', 'boardFingerprint': board,
                       'episodeSha256': learn._sha(_episode_file(episodes_dir, entry['episode'])),
                       'movesLeft': target.env.moves, 'selectionMode': mode})
    if not chosen:
        raise learn.RunError('No restorable human decision with a reason was found.')
    counts = {}
    for entry in pool:
        counts[entry['reasonType']] = counts.get(entry['reasonType'], 0) + 1
    selection = {'createdUtc': _utc(), 'mode': mode, 'seed': settings['seed'], 'poolSize': len(pool),
                 'poolReasonTypes': counts, 'cases': chosen, 'skipped': skipped,
                 'reasonTypesCovered': sorted({c['reasonType'] for c in chosen}),
                 'note': 'Reason types are keyword heuristics over the human text; reason text is not stored here.'}
    learn._write_json(run.path('selection.json'), selection)
    run.data['stages']['select']['summary'] = {'cases': len(chosen), 'mode': mode,
                                                'reasonTypes': selection['reasonTypesCovered']}
    run.event('select', f'{len(chosen)} cases ({mode}) across {selection["reasonTypesCovered"]}.')


# --- per-case context (shared neutral views and arms: ``llm_v2_paired``) -----------------

def blinding_problems(prompt_text, decision, episode_id):
    """Human text (>= 12 normalised chars) or the episode id found in a prompt."""
    return paired.blinding_problems(prompt_text, human_texts(decision), [episode_id])


def case_context(run, entry):
    """Restore the case (verified) and re-check the recorded source identity."""
    settings = run.data['settings']
    episodes_dir = learn._abs(settings['episodesDir'])
    path = _episode_file(episodes_dir, entry['episode'])
    if learn._sha(path) != entry['episodeSha256']:
        raise learn.RunError(f'{entry["id"]}: episode file changed since selection ({path.name}).')
    target = states.from_episode(entry['episode'], entry['step'], root=episodes_dir)
    if policy.board_fingerprint(target.env) != entry['boardFingerprint']:
        raise learn.RunError(f'{entry["id"]}: restored board differs from the selected board.')
    episode = states.read_episode(entry['episode'], episodes_dir)
    decision = episode['decisions'][entry['step']]
    ctx = paired.case_context(target, texts=human_texts(decision), identifiers=[entry['episode']])
    ctx['decision'] = decision
    return ctx


def _arm_path(run, entry, arm):
    return run.path('cases', entry['id'], f'arm-{arm}.json')


def _synthesis_path(run, entry):
    return run.path('cases', entry['id'], 'synthesis.json')


def run_arm(run, entry, arm, ctx, model, strategy_store, case_store):
    """One fresh, blind decision; persisted immediately. Returns the arm record."""
    return paired.run_arm(_arm_path(run, entry, arm), arm, ctx, model, strategy_store, case_store,
                          case_label=entry['id'])


# --- synthesis ---------------------------------------------------------------------------

def _in_bounds(coords, height, width):
    if not isinstance(coords, list):
        return False
    return all(isinstance(p, list) and len(p) == 2 and all(type(v) is int for v in p)
               and 0 <= p[0] < height and 0 <= p[1] < width for p in coords)


def _text(value, name, limit=600):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a non-empty string.')
    return value.strip()[:limit]


def validate_synthesis(choice, *, height, width, legal_ids, human_id, strategy_ids):
    """Strict synthesis validation; reuses the review contract for the proposal part."""
    if not isinstance(choice, dict):
        raise ValueError('Synthesis is not a JSON object.')
    review = training._validate_review(choice, strategy_ids)
    arms = choice.get('arms')
    if not isinstance(arms, dict) or set(arms) != set(ARMS):
        raise ValueError(f'arms must have exactly {list(ARMS)}.')
    out_arms = {}
    for arm in ARMS:
        item = arms[arm]
        if not isinstance(item, dict) or item.get('captured') not in CAPTURE:
            raise ValueError(f'arms.{arm}.captured must be one of {CAPTURE}.')
        out_arms[arm] = {'captured': item['captured'], 'explanation': _text(item.get('explanation'),
                                                                            f'arms.{arm}.explanation')}
    effect = arms['memory'].get('memoryEffect')
    if effect not in MEMORY_EFFECTS:
        raise ValueError(f'arms.memory.memoryEffect must be one of {MEMORY_EFFECTS}.')
    out_arms['memory']['memoryEffect'] = effect
    facts = choice.get('observedFacts')
    if not isinstance(facts, list) or not 1 <= len(facts) <= 10:
        raise ValueError('observedFacts must list 1..10 facts.')
    out_facts = []
    for fact in facts:
        if not isinstance(fact, dict):
            raise ValueError('Each observed fact must be an object.')
        coords = fact.get('coordinates') or []
        if not _in_bounds(coords, height, width):
            raise ValueError('Observed-fact coordinates must be in-bounds [row, column] pairs.')
        out_facts.append({'fact': _text(fact.get('fact'), 'observedFacts.fact', 300),
                          'source': str(fact.get('source') or '')[:120], 'coordinates': coords[:12]})
    inferences = choice.get('inferences') or []
    if not isinstance(inferences, list) or len(inferences) > 10:
        raise ValueError('inferences must be a list of at most 10 items.')
    out_inferences = [{'claim': _text(i.get('claim') if isinstance(i, dict) else None, 'inferences.claim', 300),
                       'basis': str((i or {}).get('basis') or '')[:300]} for i in inferences]
    recommendation = choice.get('recommendation')
    if recommendation not in RECOMMENDATIONS:
        raise ValueError(f'recommendation must be one of {list(RECOMMENDATIONS)}.')
    proposal = review['proposal']
    if proposal['kind'] not in RECOMMENDATIONS[recommendation]:
        raise ValueError(f'Proposal kind {proposal["kind"]!r} does not match recommendation {recommendation!r}.')
    if recommendation == 'request-tool':
        spec = proposal.get('toolSpec') or {}
        bad = [k for k in tool_author.SPEC_FIELDS if not isinstance(spec.get(k), str)
               or len(spec[k].strip()) < tool_author.MIN_SPEC_CHARS]
        if bad or not str(proposal.get('name') or '').isidentifier():
            raise ValueError('request-tool needs proposal.name (identifier) and toolSpec inputs/output/whyToolsLack.')
    rule = choice.get('rule')
    if not isinstance(rule, dict):
        raise ValueError('rule must be an object.')
    coords = rule.get('coordinates')
    if not coords or not _in_bounds(coords, height, width):
        raise ValueError('rule.coordinates must be a non-empty list of in-bounds [row, column] pairs.')
    alternative = rule.get('alternative')
    if not isinstance(alternative, dict) or type(alternative.get('actionId')) is not int \
            or alternative['actionId'] not in legal_ids or alternative['actionId'] == human_id:
        raise ValueError('rule.alternative.actionId must be a legal action other than the human action.')
    out_rule = {'when': _text(rule.get('when'), 'rule.when'), 'prefer': _text(rule.get('prefer'), 'rule.prefer'),
                'coordinates': coords[:16],
                'alternative': {'actionId': alternative['actionId'],
                                'whyNot': _text(alternative.get('whyNot'), 'rule.alternative.whyNot')},
                'boundary': _text(rule.get('boundary'), 'rule.boundary')}
    return {**review, 'arms': out_arms, 'humanReasonAdds': _text(choice.get('humanReasonAdds'), 'humanReasonAdds'),
            'observedFacts': out_facts, 'inferences': out_inferences, 'recommendation': recommendation,
            'rule': out_rule}


def human_reveal(decision, evidence):
    ids = {_key(row['action']): index for index, row in enumerate(evidence['rows'])}
    rationale_input = decision.get('rationaleInput') or {}
    return {'actionId': ids.get(_key(decision['action'])), 'action': decision['action'],
            'rationale': decision.get('rationale'),
            'selectedReasons': [o.get('text') for o in rationale_input.get('selectedReasons') or []
                                if isinstance(o, dict)],
            'freeText': rationale_input.get('freeText'), 'inputMode': rationale_input.get('mode'),
            'rejectedAlternatives': [{'actionId': ids.get(_key(a['action'])), 'action': a['action'],
                                      'reasons': a.get('reasons'), 'note': a.get('note')}
                                     for a in decision.get('rejectedAlternatives') or []
                                     if isinstance(a, dict) and a.get('action')]}


def synthesis_packet(entry, ctx, arm_records, strategy_store):
    """Packet built from the PERSISTED arm records (read back from disk by the caller)."""
    evidence = ctx['evidence']
    human = human_reveal(ctx['decision'], evidence)
    detail_ids = [human['actionId']] + [arm_records[a]['choice']['actionId'] for a in ARMS] + [
        a['actionId'] for a in human['rejectedAlternatives']]
    detail_ids = [i for i in dict.fromkeys(detail_ids) if i is not None][:6]
    details, _ = neutral_details(evidence, detail_ids, limit=6)
    answers = {}
    for arm in ARMS:
        record = arm_records[arm]
        answers[arm] = {**record['choice'], 'caseRefsFetched': record.get('caseRefsFetched'),
                        'actionDetailsFetched': record.get('actionDetailsFetched'),
                        'matchesHuman': record['choice']['actionId'] == human['actionId']}
    memory_record = arm_records['memory']
    answers['memory']['memoryOffered'] = [
        {'id': s['id'], 'version': s['version'], 'summary': s['summary']}
        for s in strategy_store.strategies() if f'{s["id"]}@v{s["version"]}' in memory_record['strategiesOffered']]
    base = ctx['base']
    return {'CASE': {'id': entry['id'], 'level': entry.get('level'), 'reasonType': entry['reasonType']},
            'GOALS': base['GOALS'], 'BOARD': base['BOARD'], 'ACTIONS': base['ACTIONS'],
            'ARM_ANSWERS': answers,
            'COMPARISON': {'armsAgree': answers['no-memory']['actionId'] == answers['memory']['actionId'],
                           'matchesHuman': {a: answers[a]['matchesHuman'] for a in ARMS}},
            'HUMAN': human, 'DETAILS': details,
            'ACTIVE_MEMORY': [{'id': s['id'], 'version': s['version'], 'summary': s['summary']}
                              for s in strategy_store.strategies()],
            'AVAILABLE_TOOLS': explore.tool_catalog()['tools'],
            'DETECTOR_CONTEXT_INPUTS': {'provided': sorted(tool_author.SUPPORTED_INPUTS),
                                        'notProvided': [u[0] for u in tool_author.UNSUPPORTED_INPUTS]}}


def annotate(synthesis_record, strategy_store, known_tools, earlier):
    """Deterministic checks layered on the synthesis (novelty, tool inputs); no adoption."""
    validated = synthesis_record['synthesis']
    proposal = validated['proposal']
    novelty = explore.assess_novelty(proposal, strategy_store, explore.tool_catalog(),
                                     pending_tools=known_tools, earlier=earlier)
    rejected = {a['actionId'] for a in synthesis_record['human']['rejectedAlternatives']}
    out = {'novelty': novelty,
           'alternativeWasHumanRejected': validated['rule']['alternative']['actionId'] in rejected}
    if proposal['kind'] == 'propose-detector':
        spec = proposal.get('toolSpec') or {}
        supported, missing = tool_author.map_inputs(spec.get('inputs'))
        out['toolInputs'] = {'supported': supported, 'missing': missing,
                             'specFingerprint': tool_author.spec_fingerprint(proposal.get('summary'), spec)}
    return out


def run_synthesis(run, entry, ctx, model, strategy_store, retry_invalid):
    path = _synthesis_path(run, entry)
    saved = learn._read_json(path)
    if saved and (saved.get('status') in SYNTHESIS_FINAL
                  or (saved.get('status') == 'invalid-output' and not retry_invalid)):
        return saved
    # The reveal is built only from arm answers already on disk.
    arm_records, arm_hashes = {}, {}
    for arm in ARMS:
        arm_path = _arm_path(run, entry, arm)
        record = learn._read_json(arm_path)
        if not record or record.get('status') != 'answered':
            raise learn.RunError(f'{entry["id"]}: arm {arm} has no persisted answer; synthesis refused.')
        arm_records[arm], arm_hashes[arm] = record, learn._sha(arm_path)
    packet = synthesis_packet(entry, ctx, arm_records, strategy_store)
    text = SYNTHESIS_TASK + '\n\n' + json.dumps({'SYNTHESIS': packet}, separators=(',', ':'), default=str)
    record = {'case': entry['id'], 'startedUtc': _utc(), 'modelConfig': model.config(), 'prompt': text,
              'promptSha256': _sha_text(text), 'armRecordSha256': arm_hashes, 'human': packet['HUMAN'],
              'comparison': packet['COMPARISON']}
    if model.remaining() < 1:
        record.update(status='skipped-budget', finishedUtc=_utc())
        learn._write_json(path, record)
        return record
    record['status'] = 'calling'
    learn._write_json(path, record)
    completion = None
    try:
        completion = model.decide(text)
        choice = prompt_module._extract_json(completion['text'])
        legal = set(range(len(ctx['evidence']['rows'])))
        board = ctx['evidence']['board']
        validated = validate_synthesis(choice, height=board['height'], width=board['width'], legal_ids=legal,
                                       human_id=packet['HUMAN']['actionId'],
                                       strategy_ids={s['id'] for s in strategy_store.strategies()})
        record.update(status='synthesized', synthesis=validated)
    except ModelError as exc:
        record.update(status='model-error', error=str(exc)[:600])
    except (ValueError, json.JSONDecodeError) as exc:
        record.update(status='invalid-output', error=str(exc)[:600])
    if completion is not None:
        record.update(rawText=completion.get('text'), model=completion.get('model'),
                      durationMs=completion.get('durationMs'), costUsd=completion.get('costUsd'))
    record['finishedUtc'] = _utc()
    learn._write_json(path, record)
    return record


# --- stage: cases ------------------------------------------------------------------------

def memory_spec(settings):
    """The memory version pinned at run creation (``None`` = shipped baseline)."""
    pinned = settings['memory'].get('memorySpec')
    return learn._abs(pinned) if pinned else None


def stage_cases(run, models):
    settings = run.data['settings']
    selection = learn._read_json(run.path('selection.json'))
    strategy_store, case_store = memory_module.load(memory_spec(settings))
    decider = learn.BudgetedModel(models['decision'], run, 'decision', 'blind-arm')
    synthesizer = learn.BudgetedModel(models['synthesis'], run, 'synthesis', 'synthesis')
    retry_invalid = bool(settings.get('retryInvalid'))
    pending = []
    for entry in selection['cases']:
        try:
            ctx = case_context(run, entry)
        except (ValueError, KeyError, OSError) as exc:
            raise learn.RunError(f'{entry["id"]}: cannot restore the case: {exc}')
        arms = paired.run_arms({arm: _arm_path(run, entry, arm) for arm in ARMS}, ctx, decider, strategy_store,
                               case_store, retry_invalid=retry_invalid, case_label=entry['id'], event=run.event)
        if all(arms[a]['status'] == 'answered' for a in ARMS):
            result = run_synthesis(run, entry, ctx, synthesizer, strategy_store, retry_invalid)
            run.event('synthesis-done', f'{entry["id"]}: {result["status"]}'
                      + (f' ({result.get("error")})' if result.get('error') else ''))
            if result['status'] not in SYNTHESIS_FINAL + ('invalid-output',):
                pending.append(f'{entry["id"]}:synthesis:{result["status"]}')
        else:
            for arm in ARMS:
                if arms[arm]['status'] not in ARM_FINAL + ('invalid-output',):
                    pending.append(f'{entry["id"]}:{arm}:{arms[arm]["status"]}')
    run.data['stages']['cases']['summary'] = {'cases': len(selection['cases']), 'pending': pending,
                                               'budgets': run.data['budgets']}
    if pending:
        raise learn.RunError(f'Unfinished calls {pending}; resume with --resume (raise budgets if needed).')


# --- stage: report -----------------------------------------------------------------------

def candidate_for(entry, synthesis_record, annotations):
    s = synthesis_record['synthesis']
    proposal = s['proposal']
    candidate = {'id': f'd-{entry["id"]}', 'episode': entry['episode'], 'step': entry['step'],
                 'kind': proposal['kind'], 'strategy': proposal.get('strategy'), 'tag': proposal.get('tag'),
                 'summary': proposal.get('summary'), 'revisedSummary': proposal.get('revisedSummary'),
                 'recommendation': s['recommendation'], 'reasonType': entry['reasonType'],
                 'reviewSource': 'discovery-synthesis', 'novelty': annotations['novelty'],
                 'rule': s['rule'], 'adopted': False,
                 'evidence': {'verdict': s['verdict'], 'applicability': s['applicability'],
                              'decisionImpact': s['decisionImpact'], 'exceptions': s['exceptions'],
                              'recordedAction': synthesis_record['human']['action']}}
    decision = annotations['novelty']['decision']
    if proposal['kind'] == 'keep':
        candidate.update(status='no-edit', reason='Synthesis kept the decision as an example only.')
    elif proposal['kind'] == 'propose-detector' and decision == 'duplicate-tool':
        candidate.update(status='rejected-duplicate', detector=proposal.get('name'),
                         reason='Tool request duplicates an existing tool or retained proposal.')
    else:
        candidate.update(status='retained-for-review', detector=proposal.get('name'),
                         reason='Discovery experiment: nothing is adopted or activated automatically.')
    if 'toolInputs' in annotations:
        candidate['toolInputs'] = annotations['toolInputs']
    return candidate


def _fmt_action(action):
    if not action:
        return '—'
    if action.get('type') == 'swap':
        return f'swap {action["from"]}↔{action["to"]}'
    return f'{action.get("type")} {action.get("position") or ""}'.strip()


def _cell_text(value):
    return str(value if value not in (None, '') else '—').replace('|', '\\|').replace('\n', ' ')


def case_markdown(entry, arms, synthesis):
    lines = [f'## {entry["id"]} · {entry.get("level")} · reason type `{entry["reasonType"]}`',
             f'Episode `{entry["episode"]}` step {entry["step"]}; moves left {entry.get("movesLeft")}.', '']
    human = (synthesis or {}).get('human')
    if human:
        lines += [f'**Human** (revealed after both arms): #{human["actionId"]} {_fmt_action(human["action"])} — '
                  f'“{_cell_text(human["rationale"])}”', '']
    rows = [('status', lambda a: a.get('status')),
            ('action', lambda a: (f'#{a["choice"]["actionId"]} {_fmt_action(a["choice"]["action"])}'
                                  if a.get('choice') else None)),
            ('matches human', lambda a: ((('yes' if a['choice']['actionId'] == human['actionId'] else 'no')
                                         if human and a.get('choice') else None))),
            ('rationale', lambda a: (a.get('choice') or {}).get('rationale')),
            ('strategies offered', lambda a: ', '.join(a.get('strategiesOffered') or []) or 'none'),
            ('strategies cited', lambda a: ', '.join((a.get('choice') or {}).get('strategies') or []) or 'none'),
            ('cases fetched', lambda a: ', '.join(a.get('caseRefsFetched') or []) or 'none'),
            ('error', lambda a: a.get('error') or ', '.join(a.get('blindingProblems') or []) or None)]
    validated = (synthesis or {}).get('synthesis')
    lines += ['| | no-memory | memory |', '| --- | --- | --- |']
    for label, getter in rows:
        cells = [getter(arms.get(a) or {}) for a in ARMS]
        lines.append(f'| {label} | ' + ' | '.join(_cell_text(c) for c in cells) + ' |')
    if validated:
        cells = [f'{validated["arms"][a]["captured"]}: {validated["arms"][a]["explanation"]}' for a in ARMS]
        lines.append('| captured human reason | ' + ' | '.join(_cell_text(c) for c in cells) + ' |')
    lines.append('')
    if not synthesis:
        lines += ['_No synthesis yet (both arms must be answered first)._', '']
        return '\n'.join(lines)
    if not validated:
        lines += [f'_Synthesis {synthesis.get("status")}: {_cell_text(synthesis.get("error"))}_', '']
        return '\n'.join(lines)
    rule = validated['rule']
    annotations = synthesis.get('annotations') or {}
    novelty = (annotations.get('novelty') or {}).get('decision')
    lines += [f'**Memory effect:** {validated["arms"]["memory"]["memoryEffect"]}',
              f'**What the human reason adds:** {validated["humanReasonAdds"]}', '',
              '**Observed facts**'] + [
        f'- {f["fact"]} ({f["source"] or "packet"}{"; " + str(f["coordinates"]) if f["coordinates"] else ""})'
        for f in validated['observedFacts']] + ['', '**Inferences**'] + (
        [f'- {i["claim"]}' + (f' — basis: {i["basis"]}' if i['basis'] else '') for i in validated['inferences']]
        or ['- none stated']) + [
        '', f'**Recommendation:** `{validated["recommendation"]}` → proposal `{validated["proposal"]["kind"]}`'
            + (f' on `{validated["proposal"].get("strategy")}`' if validated['proposal'].get('strategy') else '')
            + (f' (`{validated["proposal"].get("name")}`)' if validated['proposal'].get('name') else '')
            + f' — novelty `{novelty}`; not adopted (pending human review).',
        f'- Rule: when {rule["when"]} → prefer {rule["prefer"]} at {rule["coordinates"]}',
        f'- Alternative: #{rule["alternative"]["actionId"]} — {rule["alternative"]["whyNot"]}',
        f'- Boundary (near-negative): {rule["boundary"]}',
        f'- Verdict (human vs memory arm): {validated["verdict"]}', '']
    tool = annotations.get('toolInputs')
    if annotations.get('alternativeWasHumanRejected'):
        lines += ['- The alternative is one the human explicitly rejected.', '']
    if tool:
        lines += [f'- Tool inputs: supported {tool["supported"]}; missing '
                  f'{[m["input"] for m in tool["missing"]] or "none"}', '']
    return '\n'.join(lines)


def stage_report(run):
    settings = run.data['settings']
    selection = learn._read_json(run.path('selection.json'))
    strategy_store, _ = memory_module.load(memory_spec(settings))
    known_tools = [{'name': p.stem, 'summary': ''} for p in sorted(training.PROPOSALS_DIR.glob('*.py'))
                   if p.stem != '__init__']
    earlier, candidates, sections, comparison = [], [], [], []
    for entry in selection['cases']:
        arms = {a: learn._read_json(_arm_path(run, entry, a)) or {} for a in ARMS}
        synthesis = learn._read_json(_synthesis_path(run, entry))
        if synthesis and synthesis.get('status') == 'synthesized':
            annotations = annotate(synthesis, strategy_store, known_tools, earlier)
            synthesis['annotations'] = annotations
            learn._write_json(_synthesis_path(run, entry), synthesis)
            candidate = candidate_for(entry, synthesis, annotations)
            proposal = synthesis['synthesis']['proposal']
            text = proposal.get('revisedSummary') or proposal.get('summary')
            if proposal['kind'] in ('refine', 'propose-strategy') and text:
                earlier.append((f'{candidate["id"]} (this experiment)', text))
            if candidate['status'] == 'retained-for-review' and proposal['kind'] == 'propose-detector':
                name = proposal['name']
                learn._write_json(run.path('proposals', f'{name}.json'), {
                    'name': name, 'summary': proposal.get('summary'),
                    'applicability': synthesis['synthesis']['applicability'], 'toolSpec': proposal.get('toolSpec'),
                    'novelty': annotations['novelty'], 'toolInputs': annotations.get('toolInputs'),
                    'fromCandidate': candidate['id'], 'episode': entry['episode'], 'step': entry['step'],
                    'review': learn._rel(_synthesis_path(run, entry)), 'status': 'pending-human-review',
                    'nextSteps': [f'python3 scripts/llm_v2_training.py --draft {name}',
                                  f'implement detect() + FIXTURES, then --validate {name}',
                                  f'--promote {name} --weight-key <key> --reviewer <name> --yes'],
                    'note': 'Discovery experiment: no code was generated, executed or staged.'})
                known_tools.append({'name': name, 'summary': proposal.get('summary') or ''})
            candidates.append(candidate)
        sections.append(case_markdown(entry, arms, synthesis))
        human_id = ((synthesis or {}).get('human') or {}).get('actionId')
        comparison.append({
            'case': entry['id'], 'episode': entry['episode'], 'step': entry['step'],
            'reasonType': entry['reasonType'],
            'arms': {a: {'status': arms[a].get('status'), 'actionId': (arms[a].get('choice') or {}).get('actionId'),
                         'matchesHuman': (None if human_id is None or not arms[a].get('choice')
                                          else arms[a]['choice']['actionId'] == human_id)} for a in ARMS},
            'synthesis': (synthesis or {}).get('status'),
            'recommendation': ((synthesis or {}).get('synthesis') or {}).get('recommendation'),
            'captured': {a: (((synthesis or {}).get('synthesis') or {}).get('arms') or {}).get(a, {}).get('captured')
                         for a in ARMS}})
    matches = {a: sum(1 for c in comparison if c['arms'][a]['matchesHuman']) for a in ARMS}
    recommendations = {}
    for item in comparison:
        if item['recommendation']:
            recommendations[item['recommendation']] = recommendations.get(item['recommendation'], 0) + 1
    memory_now = memory_module.describe(memory_spec(settings))
    unchanged = all(memory_now[k] == settings['memory'][k] for k in ('strategiesSha256', 'casesSha256'))
    summary = {'cases': len(comparison), 'synthesized': sum(1 for c in comparison if c['synthesis'] == 'synthesized'),
               'matchesHuman': matches, 'recommendations': recommendations,
               'reasonTypes': sorted({c['reasonType'] for c in comparison}), 'memoryUnchanged': unchanged,
               'adopted': 0, 'calls': {pool: dict(b) for pool, b in run.data['budgets'].items()}}
    header = [f'# Human-reason discovery · {run.root.name}', '',
              f'Memory arm: `{settings["memory"]["memory"]}` (strategy fingerprint '
              f'`{settings["memory"]["strategyFingerprint"]}`). Decision model '
              f'`{settings["models"]["decision"]["model"]}` ({settings["models"]["decision"]["effort"]}), '
              f'synthesis `{settings["models"]["synthesis"]["model"]}` '
              f'({settings["models"]["synthesis"]["effort"]})' + (' — OFFLINE FAKE MODELS' if settings.get('fake')
                                                                  else '') + '.',
              f'Selection: {selection["mode"]} (seed `{selection["seed"]}`), reason types '
              f'{selection["reasonTypesCovered"]}. Matches with the human move: no-memory {matches["no-memory"]}, '
              f'memory {matches["memory"]} of {len(comparison)}. Recommendations: {recommendations or "none"}.',
              'Both arms used the same neutral prompt and factual views; only STRATEGY_MEMORY differed. One answer '
              'per arm is not a performance estimate. Nothing was adopted.', '']
    (run.root / 'report.md').write_text('\n'.join(header + sections) + '\n', encoding='utf8')
    for entry, section in zip(selection['cases'], sections):
        (run.path('cases', entry['id'])).mkdir(parents=True, exist_ok=True)
        (run.path('cases', entry['id'], 'comparison.md')).write_text(section + '\n', encoding='utf8')
    learn._write_json(run.path('comparison.json'), {'createdUtc': _utc(), 'summary': summary, 'cases': comparison})
    learn._write_json(run.path('candidates.json'), {'createdUtc': _utc(), 'candidates': candidates,
                                                    'note': 'Discovery candidates; none adopted.'})
    run.data['summary'] = summary
    run.data['stages']['report']['summary'] = {'cases': len(comparison), 'candidates': len(candidates)}
    if not unchanged:
        raise learn.RunError('The memory files changed during the experiment; results are not attributable.')


# --- run orchestration -------------------------------------------------------------------

class FakeDiscoveryModel:
    """Deterministic offline stand-in for the arms and the synthesis (pipeline checks only)."""

    def __init__(self, model='fake-discovery'):
        self._model = model
        self.prompts = []

    def config(self):
        return {'adapter': 'fake', 'model': self._model, 'timeoutSeconds': 1, 'effort': 'low'}

    def _reply(self, value):
        return {'text': json.dumps(value), 'model': self._model, 'durationMs': 1, 'cliDurationMs': None,
                'costUsd': None, 'raw': {}}

    def decide(self, prompt_text):
        self.prompts.append(prompt_text)
        payload = prompt_module.read_payload(prompt_text)
        if 'SYNTHESIS' in payload:
            return self._reply(self._synthesis(payload['SYNTHESIS']))
        actions = payload['ACTIONS']
        best = max(actions, key=lambda a: (a['finishes'], a['contacts'], -a['actionId']))
        memory = payload.get('STRATEGY_MEMORY') or []
        return self._reply({'actionId': best['actionId'], 'strategies': [s['id'] for s in memory][:1],
                            'rationale': f'Offline fake: most finishes at {best["action"]}.',
                            'expectation': {'observable': 'obstacle finishes', 'conditions': 'none'}})

    @staticmethod
    def _synthesis(packet):
        human = packet['HUMAN']
        alternative = next(a['actionId'] for a in packet['ACTIONS'] if a['actionId'] != human['actionId'])
        both = all(packet['COMPARISON']['matchesHuman'].values())
        cell = (human['action'].get('from') or human['action'].get('position') or [0, 0])
        proposal = ({'kind': 'keep', 'summary': 'Both arms already chose the human move.',
                     'novelty': {'decision': 'no-change'}} if both else
                    {'kind': 'propose-strategy', 'strategy': f'discovered_{packet["CASE"]["id"]}',
                     'tag': 'uncertain', 'summary': 'Offline fake rule.',
                     'revisedSummary': f'Offline fake rule for reason type {packet["CASE"]["reasonType"]}.',
                     'novelty': {'decision': 'new-strategy', 'closestExisting': '', 'newClaim': 'offline fake',
                                 'evidence': 'fake'}})
        return {'arms': {'no-memory': {'captured': 'partial', 'explanation': 'Offline fake.'},
                         'memory': {'captured': 'partial', 'explanation': 'Offline fake.', 'memoryEffect': 'unclear'}},
                'humanReasonAdds': 'Offline fake: nothing is claimed.',
                'observedFacts': [{'fact': 'Human action endpoint.', 'source': 'HUMAN.action', 'coordinates': [cell]}],
                'inferences': [], 'recommendation': 'keep-example' if both else 'propose-rule',
                'rule': {'when': 'offline fake', 'prefer': 'offline fake', 'coordinates': [cell],
                         'alternative': {'actionId': alternative, 'whyNot': 'offline fake'},
                         'boundary': 'offline fake'},
                'verdict': 'uncertain', 'applicability': 'Offline fake.', 'decisionImpact': 'Offline fake.',
                'exceptions': ['Offline fake.'], 'proposal': proposal}


def make_models(settings):
    if settings.get('fake'):
        return {'decision': FakeDiscoveryModel('fake-decision'), 'synthesis': FakeDiscoveryModel('fake-synthesis')}
    out = {}
    for role in ('decision', 'synthesis'):
        spec = settings['models'][role]
        out[role] = ClaudeModel(model=spec['model'], timeout=spec['timeoutSeconds'], effort=spec['effort'])
    return out


def run_pipeline(run, models=None):
    models = models or make_models(run.data['settings'])
    with learn.run_lock(run):
        if not run.done('select'):
            with run.stage('select'):
                stage_select(run)
        failure = None
        if not run.done('cases'):
            try:
                with run.stage('cases'):
                    stage_cases(run, models)
            except (learn.RunError, ModelError, ValueError, OSError) as exc:
                failure = exc
        with run.stage('report'):
            stage_report(run)  # always rendered, so partial results stay reviewable
        if failure is not None:
            run.data['status'] = 'failed'
            run.save()
            raise failure
        run.data['status'] = 'done'
        run.data.pop('currentStage', None)
        run.save()
    return run


def settings_from_args(args, parameters):
    episodes_dir = Path(args.episodes_dir) if args.episodes_dir else states.EPISODES
    requested = args.memory if args.memory not in (None, 'baseline') else None
    described = memory_module.describe(learn._abs(requested) if requested else None)
    # Pin the resolved version directory: a learning run's active memory may move on later.
    described['memorySpec'] = learn._rel(Path(described['strategiesPath']).parent) if requested else None
    described['strategiesPath'] = learn._rel(described['strategiesPath'])
    described['casesPath'] = learn._rel(described['casesPath'])
    if requested:
        described['memory'] = learn._rel(described['memory'])
    per_arm = int(parameters['thresholds']['retrieval_rounds']) + 1
    return {'kind': 'human-reason-discovery', 'episodesDir': learn._rel(episodes_dir),
            'cases': list(args.case or []), 'maxCases': len(args.case) if args.case else args.max_cases,
            'seed': args.seed, 'fake': bool(args.fake), 'memory': described,
            'parameterHash': policy.parameter_hash(parameters),
            'retryInvalid': False,
            'models': {'decision': learn._model_spec(args.model, args.effort, args.timeout),
                       'synthesis': learn._model_spec(args.synthesis_model, args.synthesis_effort,
                                                      args.synthesis_timeout)},
            'budgets': {'decision': args.max_decision_calls if args.max_decision_calls is not None
                        else len(ARMS) * per_arm * (len(args.case) if args.case else args.max_cases),
                        'synthesis': args.max_synthesis_calls if args.max_synthesis_calls is not None
                        else (len(args.case) if args.case else args.max_cases)}}


def build_parser():
    p = argparse.ArgumentParser(description='Blind two-arm human-reason discovery over recorded human decisions.')
    p.add_argument('--case', action='append', metavar='EPISODE:STEP',
                   help='Explicit recorded human decision (repeatable; overrides diverse selection).')
    p.add_argument('--max-cases', type=int, default=4, help=f'Diverse selection size (1..{MAX_CASES}).')
    p.add_argument('--seed', default=DEFAULT_SEED, help='Seed of the reproducible diverse selection.')
    p.add_argument('--memory', default='baseline',
                   help='Memory for the memory arm: baseline, a memory/vNNN directory or a learning run.')
    p.add_argument('--episodes-dir', help='Episode directory (default data/episodes).')
    p.add_argument('--model', default=DEFAULT_MODEL, help='Decision model used by BOTH arms.')
    p.add_argument('--effort', default=DEFAULT_EFFORT)
    p.add_argument('--timeout', type=int, default=120)
    p.add_argument('--synthesis-model', default=SYNTHESIS_MODEL)
    p.add_argument('--synthesis-effort', default=SYNTHESIS_EFFORT)
    p.add_argument('--synthesis-timeout', type=int, default=300)
    p.add_argument('--max-decision-calls', type=int)
    p.add_argument('--max-synthesis-calls', type=int)
    p.add_argument('--run-name')
    p.add_argument('--fake', action='store_true', help='Offline deterministic models (pipeline check only).')
    p.add_argument('--list-pool', action='store_true', help='Print the eligible pool and reason types; no calls.')
    p.add_argument('--resume', help='Resume a discovery run (directory or run id).')
    p.add_argument('--retry-invalid', action='store_true', help='On resume, also retry invalid model answers.')
    return p


def main(argv=None, models=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_pool:
        pool = scan_pool(Path(args.episodes_dir) if args.episodes_dir else states.EPISODES)
        order = diverse_order(pool, args.seed)
        print(json.dumps({'poolSize': len(pool), 'order': [
            {k: e[k] for k in ('episode', 'step', 'level', 'reasonType', 'reasonTypes')} for e in order]}, indent=2))
        return None
    if args.resume:
        root = Path(args.resume)
        root = root if root.exists() else DISCOVERY_ROOT / args.resume
        run = learn.Run(root)
        if run.data['settings'].get('kind') != 'human-reason-discovery':
            parser.error(f'{root} is not a discovery run.')
        for option, pool in (('max_decision_calls', 'decision'), ('max_synthesis_calls', 'synthesis')):
            value = getattr(args, option)
            if value is not None:
                if value < 0:
                    parser.error('Budgets must be non-negative.')
                run.data['budgets'][pool]['limit'] = value
                run.event('budget', f'{pool} call budget set to {value} on resume.')
        run.data['settings']['retryInvalid'] = bool(args.retry_invalid)
        if args.retry_invalid:
            run.data['stages']['cases']['status'] = 'pending'
        run.event('resume', f'Resuming discovery run {run.root.name} (was {run.data["status"]}).')
    else:
        if args.case:
            try:
                [parse_case_spec(c) for c in args.case]
            except ValueError as exc:
                parser.error(str(exc))
            if len(args.case) > MAX_CASES:
                parser.error(f'At most {MAX_CASES} explicit cases.')
        elif not 1 <= args.max_cases <= MAX_CASES:
            parser.error(f'--max-cases must be between 1 and {MAX_CASES}.')
        if min(args.timeout, args.synthesis_timeout) < 1 or any(
                v is not None and v < 0 for v in (args.max_decision_calls, args.max_synthesis_calls)):
            parser.error('Timeouts must be positive and budgets non-negative.')
        if args.run_name and not re.fullmatch(r'[a-z0-9-]{1,40}', args.run_name):
            parser.error('--run-name may contain lowercase letters, digits and dashes only.')
        try:
            settings = settings_from_args(args, policy.load_parameters())
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + (f'-{args.run_name}' if args.run_name else '')
        run = learn.Run.create(DISCOVERY_ROOT / run_id, settings, stages=STAGES)
        run.event('create', f'Created discovery run {run_id}; budgets {settings["budgets"]}.')
    try:
        run_pipeline(run, models)
    except (learn.RunError, ModelError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'Discovery run {run.root.name} stopped: {exc}\nResume with: python3 scripts/llm_v2_discover.py '
              f'--resume {learn._rel(run.root)}', file=sys.stderr)
        if models is None:
            sys.exit(1)
        raise
    print(f'Report: {learn._rel(run.root / "report.md")}')
    print(json.dumps(run.data['summary'], indent=2))
    return run


if __name__ == '__main__':
    main()
