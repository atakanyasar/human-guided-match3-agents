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
          fingerprint are recorded and re-checked on resume. ``--all-cases``
          (opt-in) selects EVERY unique, replayable human decision with a reason
          and derives the call budgets from the count; selection.json and the
          report account for every rejected and duplicate decision.
          ``--all-cases --list-pool`` previews this without a run or any call.
          Levels in ``states.DEFAULT_EXCLUDED_LEVELS`` (Candy 46) are counted
          but not selected unless ``--include-level`` names them.
  cases  Per case, two independent fresh decision calls with the SAME model,
          board, legal actions, goals and factual tools, both blind to the
          human action, reason and outcome:
            ``no-memory``  no strategy summaries, case refs or strategy-derived
                           hints;
            ``memory``     the active strategy memory (cases from the same
                           episode excluded; strategies linked to a case of this
                           very decision excluded).
          Neither arm sees the other's output. The V2 prompt explains strategies,
          and the internal tools hold rule verdicts and a score order that no
          player sees (``tools.VERDICT_KEYS``), so BOTH arms use
          one shared neutral task text and hint-free factual views; only the
          ``STRATEGY_MEMORY`` field differs. Both answers are persisted before a
          third synthesis call reveals the human action, original reason,
          selected reasons and annotated alternatives (not the outcome). The
          synthesis classifies what each arm captured, what the human reason
          adds and recommends keep-example / propose-rule / request-tool with
          coordinates, an alternative, a boundary (near-negative), and
          observed facts kept apart from inferences.
  author  ONE independent Tool Author call per run (``author`` pool, default 1;
          ``--no-tool-author`` disables it), after every case is finished and
          also when syntheses were invalid or requested no tool. It is the
          learning run's episode author (``llm_v2_tool_author``: same prompt,
          reply validation, AST gate, artifacts and handoff) over restored human
          boards. Each decision has a stable ref (``<episode prefix>-s<step>``),
          so equal step numbers of different episodes stay apart. The same set
          of decisions is not sent twice. This stage never executes or stages code.
  report  ``report.md`` (human-readable per-case comparison), ``comparison.json``
          and ``candidates.json`` (learning-compatible candidate records with a
          deterministic novelty check). Tool requests are also written to
          ``proposals/<name>.json`` in the learning run's format, and every input
          the detector context lacks to ``missing-sensors.json``.

The stages change no memory. After they finish, the command REGISTERS the new
strategies: ``llm_v2_ingest.register_discovery`` feeds the saved syntheses through
the normal learning stages (structural, provenance and duplicate checks; no model
call) into a new versioned memory under ``output/llm-v2-learning/``, based on the
memory this run read. ``registration.json`` names it. Registered strategies are
hypotheses, not measured results; refinements of existing strategies too.
``--research-only`` skips this, e.g. for historical comparisons; offline fake runs
and runs created before registration existed are never registered automatically.
A saved tool draft is validated in a separate process and, when sound, activated for
the registered memory only (``llm_v2_activation``; ``--no-tool-activation`` turns it
off). It never reaches ``llm_v2/proposals`` or the approved manifest without the explicit
``llm_v2_training.py --stage-authored`` handoff. Budgets are per pool
(``decision``, ``synthesis``, ``author``) and persisted; ``--resume`` reuses
every finished call and retries only transport failures, interrupted or
budget-skipped calls (``--retry-invalid`` also retries invalid model answers).
Runs created before the ``author`` stage never make the author call.

Artifacts: ``output/llm-v2-learning/discovery/<run>/``.

The neutral payload, arm isolation, blinding checks and per-arm persistence are
the shared ``llm_v2_paired`` implementation that the normal learning and
training reviews also use; this experiment adds selection, the human-reason
synthesis and the report, and never changes an existing memory or a detector.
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
from agents.match3.llm_v2 import activated, overlays, policy, verifiers  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module  # noqa: E402
from agents.match3.llm_v2 import prompt as prompt_module  # noqa: E402
from agents.match3.llm_v2.strategies import RULE_FIELDS, clean_sequence  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel, ModelError, DEFAULT_MODEL, DEFAULT_EFFORT  # noqa: E402
import llm_v2_activation as tool_activation  # noqa: E402
import llm_v2_explore as explore  # noqa: E402
import llm_v2_learn as learn  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
import llm_v2_states as states  # noqa: E402
import llm_v2_strategy_generator as generator  # noqa: E402
import llm_v2_tool_author as tool_author  # noqa: E402
import llm_v2_tool_spec as tool_spec  # noqa: E402
import llm_v2_training as training  # noqa: E402
# Shared neutral views and arm helpers (re-exported under their historical names).
from llm_v2_paired import (ARMS, ARM_FINAL, HINT_KEYS, LEAK_MIN_CHARS, MEMORY_EFFECTS, NEUTRAL_TASK,  # noqa: E402,F401
                           arm_inputs, board_grid, factual_actions, human_texts, make_render, neutral_base,
                           neutral_details)

DISCOVERY_ROOT = learn.RUNS_ROOT / 'discovery'
STAGES = ('select', 'cases', 'author', 'report')
AUTHOR_DEFAULT_CALLS = 1  # one independent Tool Author call per run
SYNTHESIS_MODEL = paired.REVIEW_MODEL
SYNTHESIS_EFFORT = paired.REVIEW_EFFORT
MAX_CASES = 12
DEFAULT_MAX_CASES = 4
MAX_HINTS = 8
MAX_REPORT_SKIPS = 20
MODEL_ERROR_STOP = 3  # --all-cases: stop after this many consecutive cases with a failed model call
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
    "proposal kind keep or link), `propose-rule` (a decision rule the memory lacks, including a conditional one "
    "that is not proven; proposal kind refine or "
    "propose-strategy, with revisedSummary <= 600 chars) or `request-tool` (the decision depends on a fact no "
    "current tool in AVAILABLE_TOOLS measures; proposal kind propose-detector with \"name\": \"<new snake_case "
    "identifier>\" and " + tool_spec.TOOL_SPEC_FORMAT + "; DETECTOR_CONTEXT_INPUTS lists what a detector can and "
    "cannot read). Keep OBSERVED facts (values present in BOARD, ACTIONS or DETAILS, with coordinates) separate from INFERENCES "
    "(your interpretation, e.g. of the human's intent). Give the coordinates the rule is about, one concrete "
    "legal alternative actionId (not the human's) and how it compares (it may gain more now but give up the plan), "
    "and a BOUNDARY: a near-negative, "
    "similar board where the rule must NOT fire. Add to the proposal \"novelty\": {\"decision\": "
    "\"no-change|case-only|new-condition|new-strategy|new-tool|restatement\", \"closestExisting\": \"...\", "
    "\"newClaim\": \"<= 240 chars\", \"evidence\": \"...\", \"novelElement\": \"<part>: <what memory lacks, or "
    "empty>\"}. `verdict` compares the HUMAN move (recorded) with "
    "the `memory` arm move (agent). A new or refined strategy is stored as a hypothesis for later games, never as a "
    "proven rule; a tool request waits for human review.\n"
    "HUMAN SEQUENCE. Before judging, reconstruct the human's plan in order in \"humanSequence\": the opportunity "
    "they saw, the blocker in its way, the preparatory action (this move), the conditional continuation, the "
    "eventual payoff, and the opportunity cost against the strongest competing action; leave out steps the reason "
    "does not imply. In \"links\" say for each step-to-step link whether the packet measures it (`measured`, with the "
    "field), shows it false (`contradicted`), or not (`unmeasured`, with what would measure it). A link that needs a "
    "refill, a random target or a later turn is unmeasured, not false. Unmeasured links do not make the plan "
    "case-only: when it adds a trigger, condition, preparation or payoff that ACTIVE_MEMORY lacks, recommend "
    "propose-rule even if a strategy overlaps it; keep-example is for plans memory already states in full.\n"
    + paired.EXPLORATION_GUIDANCE + "\n"
    "Here the overlooked move is usually the HUMAN move as seen from the arms: ground it against the concrete "
    "competing alternative (`rule.alternative`), with `rule.when` as the trigger and `rule.boundary` as the "
    "near-negative; when these cannot be grounded on the board, recommend keep-example. A payoff that is only "
    "conditional does not count as ungrounded.\n"
    + generator.GENERATOR_TASK + "\n"
    "Here the reasoning to generalise is the one in HUMAN. `rule` stays the grounded statement about THIS board; "
    "\"strategyGenerator\" is the general strategy.\n"
    "Return a single JSON object and nothing else:\n"
    '{"arms": {"no-memory": {"captured": "yes|partial|no", "explanation": "..."}, '
    '"memory": {"captured": "yes|partial|no", "explanation": "...", "memoryEffect": "helped|hurt|none|unclear"}}, '
    '"humanReasonAdds": "...", '
    '"humanSequence": {"opportunity": "...", "blocker": "...", "preparation": "...", "continuation": "...", '
    '"payoff": "...", "opportunityCost": "...", "links": [{"from": "<step>", "to": "<step>", '
    '"status": "measured|unmeasured|contradicted", "source": "<packet field>", "need": "<if unmeasured>"}]}, '
    '"observedFacts": [{"fact": "...", "source": "<packet field>", "coordinates": [[r, c], ...]}], '
    '"inferences": [{"claim": "...", "basis": "..."}], '
    '"recommendation": "keep-example|propose-rule|request-tool", '
    '"rule": {"when": "...", "prefer": "...", "coordinates": [[r, c], ...], '
    '"alternative": {"actionId": <int>, "whyNot": "..."}, "boundary": "..."}, '
    '"strategyGenerator": <as described above, or leave it out>, '
    '"verdict": "agent-better|recorded-better|equivalent|uncertain", "applicability": "...", '
    '"decisionImpact": "...", "exceptions": ["..."], '
    '"proposal": {"kind": "keep|link|refine|propose-strategy|propose-detector", "strategy": "<id>", '
    '"tag": "supporting|counterexample|uncertain", "summary": "<one sentence>", "novelty": {...}, '
    '"name": "<request-tool only>", "toolSpec": {"inputs": ["<exact input name>", ...], "output": "...", '
    '"whyToolsLack": "..."} (request-tool only)}}'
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


def scan_pool(episodes_dir, excluded=states.DEFAULT_EXCLUDED_LEVELS):
    """Recorded human decisions with a non-empty reason (schema-v2 episodes only).

    Reason text is not stored in the pool; only its hash, length and types.
    """
    return scan_episodes(episodes_dir, excluded)[0]


def scan_episodes(episodes_dir, excluded=states.DEFAULT_EXCLUDED_LEVELS):
    """``(pool, counts)``: the eligible decisions plus what was left out of the pool and why.

    Decisions on an ``excluded`` level are counted (``excludedLevel``), not selected.
    """
    pool = []
    episodes = {'scanned': 0, 'usable': 0, 'unreadable': 0, 'unsupportedSchema': 0}
    decisions = {'total': 0, 'notHuman': 0, 'humanWithoutReason': 0, 'eligible': 0}
    for path in _episode_paths(episodes_dir):
        episodes['scanned'] += 1
        try:
            episode = json.loads(path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            episodes['unreadable'] += 1
            continue
        if not isinstance(episode, dict) or episode.get('schemaVersion') != 2:
            episodes['unsupportedSchema'] += 1
            continue
        episodes['usable'] += 1
        for step, decision in enumerate(episode.get('decisions') or []):
            decisions['total'] += 1
            if decision.get('actor', 'human') not in states.HUMAN_ACTORS:
                decisions['notHuman'] += 1
                continue
            text = (decision.get('rationale') or '').strip()
            if not text:
                decisions['humanWithoutReason'] += 1
                continue
            if (episode.get('environment') or {}).get('levelId') in excluded:
                decisions['excludedLevel'] = decisions.get('excludedLevel', 0) + 1
                continue
            decisions['eligible'] += 1
            types = reason_types(text)
            pool.append({'episode': path.stem, 'step': step,
                         'level': (episode.get('environment') or {}).get('levelId'),
                         'reasonType': types[0], 'reasonTypes': types, 'reasonChars': len(text),
                         'reasonSha256': _sha_text(text)[:16]})
    return pool, {'episodes': episodes, 'decisions': decisions}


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


def _on_level(episodes_dir, episode, levels):
    path = _episode_file(episodes_dir, episode)
    return path.is_file() and (states.read_episode(episode, episodes_dir).get('environment') or {}) \
        .get('levelId') in levels


def case_budgets(cases, parameters):
    """Worst-case calls for a number of cases: two arms with retrieval rounds, one synthesis each."""
    return {'decision': len(ARMS) * paired.needed_calls(parameters) * cases, 'synthesis': cases}


def select_cases(settings):
    """The selection record (no run state, no model call).

    Default and explicit selection keep one case per board. ``allCases`` keeps
    every unique decision: only the same board, action AND reason is a duplicate,
    so two different reasons or moves on one board are both reviewed.
    """
    episodes_dir = learn._abs(settings['episodesDir'])
    everything = bool(settings.get('allCases'))
    excluded = settings.get('excludedLevels') or []  # absent in runs created before levels could be excluded
    pool, scanned = scan_episodes(episodes_dir, excluded)
    by_key = {(e['episode'], e['step']): e for e in pool}
    explicit = [parse_case_spec(c) for c in settings.get('cases') or []]
    if explicit:
        blocked = [f'{e}:{s}' for e, s in explicit if _on_level(episodes_dir, e, excluded)]
        if blocked:
            raise learn.RunError(f'{blocked} are on a level excluded by default ({", ".join(excluded)}); '
                                 'add --include-level to use them.')
        missing = [f'{e}:{s}' for e, s in explicit if (e, s) not in by_key]
        if missing:
            raise learn.RunError(f'Not a recorded human decision with a reason: {missing}.')
        order, mode = [by_key[k] for k in dict.fromkeys(explicit)], 'explicit'
    else:
        order, mode = diverse_order(pool, settings['seed']), 'all' if everything else 'diverse'
    chosen, skipped, seen, boards = [], [], {}, set()
    attempts = 0
    for entry in order:
        if not everything and (len(chosen) >= settings['maxCases'] or attempts >= 5 * settings['maxCases']):
            break
        attempts += 1
        try:
            target = states.from_episode(entry['episode'], entry['step'], root=episodes_dir)
        except (ValueError, KeyError, OSError, TypeError, IndexError, AttributeError) as exc:
            detail = str(exc) or type(exc).__name__
            skipped.append({**entry, 'category': 'rejected', 'reason': f'restoration failed: {detail}'})
            if mode == 'explicit':
                raise learn.RunError(f'{entry["episode"]}:{entry["step"]} cannot be restored: {detail}')
            continue
        if everything and len(target.env.legal_actions()) < 2:
            skipped.append({**entry, 'category': 'rejected',
                            'reason': 'only one legal action: there is no alternative to compare'})
            continue
        board = policy.board_fingerprint(target.env)
        identity = (board, _key(target.recorded), entry['reasonSha256']) if everything else board
        if identity in seen:
            skipped.append({**entry, 'category': 'duplicate', 'duplicateOf': seen[identity],
                            'reason': 'same board, action and reason as an earlier selected case' if everything
                            else 'same board as an earlier selected case'})
            continue
        seen[identity] = f'h{len(chosen) + 1:02d}'
        boards.add(board)
        chosen.append({**entry, 'id': f'h{len(chosen) + 1:02d}', 'boardFingerprint': board,
                       'episodeSha256': learn._sha(_episode_file(episodes_dir, entry['episode'])),
                       'movesLeft': target.env.moves, 'selectionMode': mode})
    if not chosen:
        raise learn.RunError('No restorable human decision with a reason was found.')
    counts = {}
    for entry in pool:
        counts[entry['reasonType']] = counts.get(entry['reasonType'], 0) + 1
    reasons = {}
    for item in skipped:
        group = reasons.setdefault(item['category'], {})
        group[item['reason']] = group.get(item['reason'], 0) + 1
    # eligible = selected + rejected + duplicates + notAttempted
    accounting = {'eligible': len(pool), 'selected': len(chosen),
                  'rejected': sum(reasons.get('rejected', {}).values()),
                  'duplicates': sum(reasons.get('duplicate', {}).values()),
                  'notAttempted': len(pool) - len(chosen) - len(skipped), 'uniqueBoards': len(boards),
                  'rejectedReasons': reasons.get('rejected', {}), 'duplicateReasons': reasons.get('duplicate', {}),
                  'outsidePool': scanned}
    return {'createdUtc': _utc(), 'mode': mode, 'seed': settings['seed'], 'poolSize': len(pool),
            'excludedLevels': list(excluded),
            'counts': accounting, 'poolReasonTypes': counts, 'cases': chosen, 'skipped': skipped,
            'reasonTypesCovered': sorted({c['reasonType'] for c in chosen}),
            'note':'Reason types are keyword heuristics over the human text; reason text is not stored here.'}


def stage_select(run):
    settings = run.data['settings']
    selection = select_cases(settings)
    learn._write_json(run.path('selection.json'), selection)
    counts = selection['counts']
    run.data['stages']['select']['summary'] = {'cases': counts['selected'], 'mode': selection['mode'],
                                                'reasonTypes': selection['reasonTypesCovered'], 'counts': counts}
    run.event('select', f'{counts["selected"]} cases ({selection["mode"]}) across '
                        f'{selection["reasonTypesCovered"]}; of {counts["eligible"]} eligible: '
                        f'{counts["rejected"]} rejected, {counts["duplicates"]} duplicate, '
                        f'{counts["notAttempted"]} not attempted.')
    derived = settings.get('derivedBudgets') or []  # --all-cases: the case count is known only now
    if derived:
        limits = case_budgets(counts['selected'], policy.load_parameters())
        for pool in derived:
            settings['budgets'][pool] = run.data['budgets'][pool]['limit'] = limits[pool]
        run.event('budget', f'Derived from {counts["selected"]} cases: {({p: limits[p] for p in derived})}.')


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
    ctx = paired.case_context(target, texts=human_texts(decision), identifiers=[entry['episode']],
                              active_tools=activated.load(memory_spec(settings)))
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


LINK_STATUSES = ('measured', 'unmeasured', 'contradicted')
MAX_LINKS = 6


def clean_human_sequence(value):
    """The optional ordered human plan with per-link measurement status, or None. Never raises.

    Steps follow ``SEQUENCE_FIELDS`` (at least two); a malformed link is dropped, so
    an older or partial reply keeps its meaning. ``unmeasured`` is not ``false``.
    """
    steps = clean_sequence(value)
    if steps is None:
        return None
    links, raw = [], value.get('links')
    for link in raw[:MAX_LINKS] if isinstance(raw, list) else []:
        if not isinstance(link, dict) or link.get('status') not in LINK_STATUSES:
            continue
        links.append({'from': str(link.get('from') or '')[:40], 'to': str(link.get('to') or '')[:40],
                      'status': link['status'], 'source': str(link.get('source') or '')[:120],
                      **({'need': str(link['need'])[:300]} if link['status'] == 'unmeasured'
                         and isinstance(link.get('need'), str) and link['need'].strip() else {})})
    return {**steps, 'links': links}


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
        spec = proposal.get('toolSpec') or {}  # already normalized by the review contract
        bad = tool_spec.spec_problems(spec)
        if bad or not str(proposal.get('name') or '').isidentifier():
            raise ValueError('request-tool needs proposal.name (identifier) and toolSpec inputs (list of names or '
                             f'text)/output/whyToolsLack; invalid: {bad or ["name"]}.'
                             + (f' {spec["inputsProblem"]}' if spec.get('inputsProblem') else ''))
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
    sequence = clean_human_sequence(choice.get('humanSequence'))
    return {**review, 'arms': out_arms, 'humanReasonAdds': _text(choice.get('humanReasonAdds'), 'humanReasonAdds'),
            'observedFacts': out_facts, 'inferences': out_inferences, 'recommendation': recommendation,
            'rule': out_rule, **({'humanSequence': sequence} if sequence else {})}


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
        answers[arm] = {**record['choice'], 'claimVerification': record.get('claimVerification'),
                        'strategyVerification': record.get('strategyVerification'),
                        'caseRefsFetched': record.get('caseRefsFetched'),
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
            'ACTIVE_MEMORY': [{'id': s['id'], 'version': s['version'], 'summary': s['summary'],
                               **({'rule': s['rule']} if s.get('rule') else {}),
                               **({'sequence': s['sequence']} if s.get('sequence') else {})}
                              for s in strategy_store.strategies()],
            'verifierChecks': verifiers.review_view(evidence, strategy_store.strategies(), detail_ids),
            'AVAILABLE_TOOLS': explore.tool_catalog(ctx['activeTools'])['tools'],
            'DETECTOR_CONTEXT_INPUTS': {'provided': sorted(tool_spec.SUPPORTED_INPUTS),
                                        'notProvided': [u[0] for u in tool_spec.UNSUPPORTED_INPUTS]}}


def annotate(synthesis_record, strategy_store, known_tools, earlier, active_tools=None):
    """Deterministic checks layered on the synthesis (novelty, tool inputs); no adoption."""
    validated = synthesis_record['synthesis']
    proposal = validated['proposal']
    novelty = explore.assess_novelty(proposal, strategy_store, explore.tool_catalog(active_tools),
                                     pending_tools=known_tools, earlier=earlier)
    rejected = {a['actionId'] for a in synthesis_record['human']['rejectedAlternatives']}
    out = {'novelty': novelty,
           'alternativeWasHumanRejected': validated['rule']['alternative']['actionId'] in rejected}
    if proposal['kind'] == 'propose-detector':
        spec = proposal.get('toolSpec') or {}
        supported, missing = tool_spec.map_inputs(tool_spec.spec_inputs(spec))
        out['toolInputs'] = {'supported': supported, 'missing': missing,
                             'specFingerprint': tool_spec.spec_fingerprint(proposal.get('summary'), spec)}
    return out


def synthesis_prompt(packet):
    """The synthesis task (with the selected overlay's Reviewer/Strategy Generator notes) and its packet."""
    return SYNTHESIS_TASK + training.review_notes() + '\n\n' + json.dumps({'SYNTHESIS': packet},
                                                                          separators=(',', ':'), default=str)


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
    text = synthesis_prompt(packet)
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
        record.update(status='synthesized',
                      synthesis=generator.link(validated, ctx['evidence'], ctx['target'].env))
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
    pending, failures, stopped = [], 0, ''
    for number, entry in enumerate(selection['cases']):
        if settings.get('allCases') and failures >= MODEL_ERROR_STOP:
            # An outage must not burn one failed call per remaining case; resume continues here.
            left = len(selection['cases']) - number
            stopped = f'Stopped after {failures} consecutive cases with model errors; {left} cases not reached. '
            break
        before = len(pending)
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
        failures = failures + 1 if any(p.endswith(':model-error') for p in pending[before:]) else 0
    run.data['stages']['cases']['summary'] = {'cases': len(selection['cases']), 'pending': pending,
                                               'stopped': stopped or None, 'budgets': run.data['budgets']}
    if pending:
        shown = f'{pending[:24]}' + (f' and {len(pending) - 24} more' if len(pending) > 24 else '')
        raise learn.RunError(f'{stopped}Unfinished calls {shown}; resume with --resume (raise budgets if needed).')


# --- stage: author -----------------------------------------------------------------------

def author_configured(run):
    """Runs created before the author stage have no setting, pool or stage: never called."""
    return bool((run.data['settings'].get('toolAuthor') or {}).get('episode')) and 'author' in run.data['budgets'] \
        and 'author' in run.data['stages']


def author_fingerprint(selection):
    """Identity of the decision set: episode file hash, step and board of every case."""
    return tool_author.episode_fingerprint({
        f'{c["episode"]}:{c["step"]}': f'{c["episodeSha256"]}:{c["boardFingerprint"]}' for c in selection['cases']})


def _earlier_authoring(run, fingerprint, adapter):
    """A finished author call for the same decisions in another discovery run (same kind of adapter)."""
    for path in sorted(run.root.parent.glob(f'*/tool-authoring/{tool_author.episode_directory("", fingerprint).name}'
                                            '/record.json')):
        record = learn._read_json(path) or {}
        if path.parents[2] != run.root and record.get('episodeFingerprint') == fingerprint \
                and record.get('outcome') in tool_author.CALLED and record['outcome'] != 'author-error' \
                and (record.get('model') or {}).get('adapter') == adapter:
            return record
    return None


def measurement_requests(run, cases):
    """``missingMeasurement`` requests saved by the blind arms and the Strategy Generator (files only)."""
    out = []
    for entry in cases:
        where = {'step': entry['step'], 'ref': tool_author.case_ref(entry['episode'], entry['step'])}
        for arm in ARMS:
            choice = (learn._read_json(_arm_path(run, entry, arm)) or {}).get('choice') or {}
            out.append(tool_spec.measurement_request(choice.get('missingMeasurement'), f'blind-arm:{arm}', **where))
        record = learn._read_json(_synthesis_path(run, entry)) or {}
        synthesis = record.get('synthesis') or {}
        out.append(tool_spec.measurement_request((synthesis.get(generator.KEY) or {}).get('missingMeasurement'),
                                                 'strategy-generator', **where))
        for link in (synthesis.get('humanSequence') or {}).get('links') or []:  # one unmeasured link, not the plan
            if link['status'] == 'unmeasured' and len(link.get('need') or '') >= 8:
                out.append(tool_spec.measurement_request(
                    {'need': link['need'], 'why': f'Unmeasured link {link["from"]} -> {link["to"]} of the human plan.',
                     'actionId': (record.get('human') or {}).get('actionId')}, 'synthesis-link', **where))
    return [request for request in out if request]


def synthesis_hints(run, cases, shown=()):
    """Compact, optional synthesis output for the author (only valid syntheses; may be empty).

    At most ``MAX_HINTS``. When more exist, hints about the ``shown`` refs (the
    author's evidence) come first, then tool requests, then the rest.
    """
    hints = []
    for entry in cases:
        synthesis = (learn._read_json(_synthesis_path(run, entry)) or {}).get('synthesis')
        if not synthesis:
            continue
        proposal = synthesis['proposal']
        hint = {'candidate': f'd-{entry["id"]}', 'ref': tool_author.case_ref(entry['episode'], entry['step']),
                'step': entry['step'], 'kind': proposal['kind'], 'recommendation': synthesis['recommendation'],
                'decisionType': entry['reasonType'], 'summary': (proposal.get('summary') or '')[:300] or None,
                'humanReasonAdds': synthesis['humanReasonAdds'][:300]}
        if proposal.get('toolSpec'):
            hint.update(name=proposal.get('name'), toolSpec=proposal['toolSpec'])
        links = (synthesis.get('humanSequence') or {}).get('links')
        if links:  # which links of the human plan the packet measured and which it did not
            hint['planLinks'] = [{k: link[k] for k in ('from', 'to', 'status', 'need') if link.get(k)} for link in links]
        hints.append(hint)
    if len(hints) > MAX_HINTS:
        hints.sort(key=lambda h: (h['ref'] not in shown, h['recommendation'] != 'request-tool'))
    return hints[:MAX_HINTS]


def _author_record(run, selection, author, directory, fingerprint):
    """Skip with a recorded reason, or make the ONE call through the shared episode executor."""
    cases = selection['cases']
    record = {'schemaVersion': tool_author.RECORD_SCHEMA, 'kind': tool_author.EPISODE_KIND, 'run': run.root.name,
              'candidate': None, 'step': None, 'name': 'episode', 'createdUtc': _utc(),
              'episodeFingerprint': fingerprint, 'specFingerprint': None,
              'episode': {'source': 'human-discovery', 'steps': len(cases),
                          'episodes': sorted({c['episode'] for c in cases}),
                          'levels': sorted({str(c.get('level')) for c in cases}), 'decisionSources': ['human']},
              'modelCalled': False, 'executed': False, 'promoted': False, 'missingInputs': []}

    def skip(outcome, reason):
        return tool_author.finish_record(directory, record, outcome, reason)

    if not run.data['settings']['toolAuthor'].get('enabled', True):
        return skip('skipped-disabled', 'The Tool Author is disabled (--no-tool-author); no call.')
    if author is None:
        return skip('skipped-no-model', 'No author model was provided to this run.')
    earlier = _earlier_authoring(run, fingerprint, author.config().get('adapter'))
    if earlier is not None:
        return skip('skipped-duplicate-episode', 'The same human decisions were already sent to the Tool Author in '
                                                 f'run {earlier["run"]} ({earlier["outcome"]}).')
    if author.remaining() < 1:
        budget = run.data['budgets']['author']
        return skip('skipped-budget', f'Author call pool exhausted ({budget["used"]}/{budget["limit"]}).')
    picks, steps, contexts, measurements = author_inputs(run, cases)
    record['episode']['shownDecisions'] = len(picks)
    # Tools requested by this run's syntheses are hints, not existing tools: the author may implement one.
    active_tools = activated.load(memory_spec(run.data['settings']))
    existing = learn._existing_tools({}, [], active_tools)
    return tool_author.run_episode_author(
        directory, record, record_path=learn._rel(directory / 'record.json'), author=author, steps=steps,
        contexts=contexts, episode={**record['episode'], 'fingerprint': fingerprint},
        catalog=explore.tool_catalog(active_tools), existing_tools=existing,
        existing_names={t['name'].split(':', 1)[-1] for t in existing},
        hints=synthesis_hints(run, cases, {entry['ref'] for entry, _ in picks})
        + tool_spec.measurement_hints(measurements), event=run.event)


def author_inputs(run, cases):
    """The episode Tool Author's evidence for ``cases`` only: ``(picks, steps, contexts, measurements)``.

    Shared by this run's author stage and the prompt improver's measurement handoff,
    which passes development cases only.
    """
    entries = [{**c, 'case': c['id'], 'ref': tool_author.case_ref(c['episode'], c['step']),
                'decisionType': c['reasonType'], 'decisionFeatures': c.get('reasonTypes')} for c in cases]
    measurements = measurement_requests(run, cases)
    asked = {m['ref'] for m in measurements}
    for entry in entries:
        entry['measurementRequested'] = entry['ref'] in asked
    if run.data['settings'].get('allCases'):
        # Few of many decisions fit: within a reason type, prefer one whose synthesis asked for a tool.
        for entry in entries:
            synthesis = (learn._read_json(_synthesis_path(run, entry)) or {}).get('synthesis') or {}
            entry['score'] = int(synthesis.get('recommendation') == 'request-tool')
    picks = tool_author.pick_episode_steps(entries)
    restored = []
    for entry, why in picks:
        ctx = case_context(run, entry)  # re-verifies the episode hash and the board
        arms = {a: learn._read_json(_arm_path(run, entry, a)) or {} for a in ARMS}
        restored.append({'entry': entry, 'why': why, 'env': ctx['target'].env, 'evidence': ctx['evidence'],
                         'humanAction': ctx['decision']['action'], 'reason': ctx['decision'].get('rationale'),
                         'arms': {a: r['choice'] for a, r in arms.items() if r.get('choice')}})
    steps, contexts = tool_author.human_case_evidence(restored)
    return picks, steps, contexts, measurements


def stage_author(run, models):
    selection = learn._read_json(run.path('selection.json'))
    fingerprint = author_fingerprint(selection)
    directory = tool_author.episode_directory(run.root, fingerprint)
    record = learn._read_json(directory / 'record.json')
    if record and record.get('outcome') not in tool_author.RETRY_ON_RESUME:
        run.event('author-skip', f'Reusing the saved Tool Author record ({record["outcome"]}).')
    else:
        author = (learn.BudgetedModel(models['author'], run, 'author', 'tool-author-episode')
                  if models.get('author') else None)
        record = _author_record(run, selection, author, directory, fingerprint)
        run.event('author-done', f'{record["outcome"]} - {record["reason"]}')
    run.data['stages']['author']['summary'] = {
        'status': 'ran', 'enabled': run.data['settings']['toolAuthor'].get('enabled', True),
        'episode': {'outcome': record['outcome'], 'reason': record['reason'], 'name': record.get('name'),
                    'record': learn._rel(directory / 'record.json'), 'episodeFingerprint': fingerprint,
                    'sourceFingerprint': record.get('sourceFingerprint')},
        'budget': run.data['budgets']['author']}


def author_outcome(run):
    """``(outcome, record)`` for the report; legacy and unfinished runs are explicit."""
    if not author_configured(run):
        return 'not-configured', None
    record = learn._read_json(tool_author.episode_directory(run.root, author_fingerprint(
        learn._read_json(run.path('selection.json')))) / 'record.json')
    return (record.get('outcome') or 'calling', record) if record else ('not-reached', None)


def author_markdown(outcome, record, sensors):
    lines = ['## Tool Author (independent)', '']
    if record is None:
        lines += [{'not-configured': 'Run created before the author stage; no call.',
                   'not-reached': 'Not reached yet: the cases must finish first.'}[outcome], '']
    else:
        lines += [f'**{outcome}**' + (f' · `{record["name"]}`' if record.get('parsed') else '')
                  + f' — {_cell_text(record.get("reason"))}', '']
        evidence = record.get('evidence') or {}
        if evidence:
            lines += [f'Evidence: {len(evidence["steps"])} of {record["episode"]["steps"]} human decisions, '
                      f'{evidence["supportedContexts"]} of {evidence["contexts"]} structural contexts supported.', '']
        lines += [f'- `{r.get("ref") or r["step"]}` {r.get("contextRef") or ""}: {_cell_text(r.get("why"))}'
                  for r in (record.get('answer') or {}).get('evidenceRefs') or []]
        if record.get('runtimeDependency'):
            lines += ['', f'Runtime dependency: {record["runtimeDependency"]["note"]}']
        if record.get('handoff'):
            lines += ['', 'Review the saved source, then hand it off explicitly:', '', '```sh',
                      record['handoff']['command'], *record['handoff']['then'], '```']
        lines.append('')
    lines += ['## Missing sensors', '']
    for sensor in sensors:
        refs = list(dict.fromkeys(str(r.get('contextRef') or r.get('ref') or r.get('step'))
                                  for s in sensor['requestedBy'] for r in s['evidenceRefs']))
        if len(refs) > MAX_CASES:
            refs = refs[:MAX_CASES] + [f'and {len(refs) - MAX_CASES} more']
        lines.append(f'- **{sensor["sensor"]}** ({sensor["status"]}): {sensor["why"]} Next step: {sensor["nextStep"]} '
                     f'Needed by {", ".join(sorted({s["source"] for s in sensor["requestedBy"]}))}'
                     + (f' at {", ".join(refs)}' if refs else '') + '.')
    return '\n'.join(lines + ([] if sensors else ['None recorded.']) + [''])


# --- stage: report -----------------------------------------------------------------------

def candidate_for(entry, synthesis_record, annotations):
    s = synthesis_record['synthesis']
    proposal = s['proposal']
    candidate = {'id': f'd-{entry["id"]}', 'episode': entry['episode'], 'step': entry['step'],
                 'kind': proposal['kind'], 'strategy': proposal.get('strategy'), 'tag': proposal.get('tag'),
                 'summary': proposal.get('summary'), 'revisedSummary': proposal.get('revisedSummary'),
                 'recommendation': s['recommendation'], 'reasonType': entry['reasonType'],
                 'reviewSource': 'discovery-synthesis', 'novelty': annotations['novelty'],
                 'rule': s['rule'], 'adopted': False, 'provenance': {'origin': 'human', 'reason': 'stated'},
                 **({'strategyGenerator': s['strategyGenerator']} if s.get('strategyGenerator') else {}),
                 **({'humanSequence': s['humanSequence']} if s.get('humanSequence') else {}),
                 **({'provisional': True} if annotations['novelty'].get('provisional') else {}),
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
                         reason='New or refined strategy: the registration step (registration.json) registers it as a '
                                'hypothesis after its checks, unless the run is research-only.'
                         if proposal['kind'] in ('propose-strategy', 'refine') else
                         'Discovery changes no existing strategy and adopts no tool.')
    if 'toolInputs' in annotations:
        candidate['toolInputs'] = annotations['toolInputs']
    return candidate


def _fmt_action(action):
    if not action:
        return '—'
    if action.get('type') == 'swap':
        return f'swap {action["from"]}↔{action["to"]}'
    return f'{action.get("type")} {action.get("at") or action.get("position") or ""}'.strip()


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
            + f' — novelty `{novelty}`; a proposal, not a measured result.',
        f'- Rule: when {rule["when"]} → prefer {rule["prefer"]} at {rule["coordinates"]}',
        f'- Alternative: #{rule["alternative"]["actionId"]} — {rule["alternative"]["whyNot"]}',
        f'- Boundary (near-negative): {rule["boundary"]}',
        f'- Verdict (human vs memory arm): {validated["verdict"]}', '']
    generated = validated.get(generator.KEY)
    if generated:
        lines += [f'**Generated strategy (from human reasoning):** {_cell_text(generated.get("name"))}'
                  + (f' — {_cell_text(generated["problem"])}' if generated.get('problem') else '')]
        lines += [f'- {k}: {_cell_text(generated[k])}' for k in RULE_FIELDS if generated.get(k)]
        lines += [f'- hypothesis: {_cell_text(generated.get("hypothesis"))}',
                  f'- other explanations: {_cell_text("; ".join(generated.get("otherExplanations") or []) or "none")}']
        if validated['proposal']['kind'] == 'propose-strategy':
            lines.append(f'- mechanics check: {generated.get("verifier") or verifiers.UNVERIFIED}')
        if generated.get('missingMeasurement'):
            lines.append(f'- missing measurement: {_cell_text(generated["missingMeasurement"]["need"])}')
        lines.append('')
    tool =annotations.get('toolInputs')
    if annotations.get('alternativeWasHumanRejected'):
        lines += ['- The alternative is one the human explicitly rejected.', '']
    if tool:
        lines += [f'- Tool inputs: supported {tool["supported"]}; missing '
                  f'{[m["input"] for m in tool["missing"]] or "none"}', '']
    return '\n'.join(lines)


def selection_markdown(selection):
    """Exact accounting of the pool (empty for runs created before it was recorded)."""
    counts = selection.get('counts')
    if not counts:
        return ''
    outside = counts['outsidePool']
    lines = ['## Selection', '',
             f'{counts["eligible"]} eligible human decisions with a reason = {counts["selected"]} selected + '
             f'{counts["rejected"]} rejected + {counts["duplicates"]} duplicate + {counts["notAttempted"]} not '
             f'attempted (selection limit). The selected cases cover {counts["uniqueBoards"]} different boards.',
             f'Not eligible: {outside["decisions"]["humanWithoutReason"]} human moves without a reason, '
             f'{outside["decisions"]["notHuman"]} agent moves; {outside["episodes"]["unsupportedSchema"]} episodes '
             f'with another schema and {outside["episodes"]["unreadable"]} unreadable episodes were not read further.',
             '']
    if outside['decisions'].get('excludedLevel'):
        lines += [f'Excluded by default: {outside["decisions"]["excludedLevel"]} human decisions with a reason on '
                  f'{", ".join(selection.get("excludedLevels") or [])} (`--include-level` selects them).', '']
    for label, key in (('Rejected', 'rejectedReasons'), ('Duplicate', 'duplicateReasons')):
        lines += [f'- {label} ×{number}: {_cell_text(reason)}' for reason, number in counts[key].items()]
    skipped = selection['skipped']
    if skipped:
        lines += ['', 'Skipped decisions' + (f' (first {MAX_REPORT_SKIPS} of {len(skipped)}; all are in '
                                             '`selection.json`)' if len(skipped) > MAX_REPORT_SKIPS else '') + ':', '']
        lines += [f'- `{s["episode"]}:{s["step"]}` {s["category"]}'
                  + (f' of {s["duplicateOf"]}' if s.get('duplicateOf') else '') for s in skipped[:MAX_REPORT_SKIPS]]
    return '\n'.join(lines + [''])


def overview_markdown(comparison):
    """One row per case, for runs too large to inline every section."""
    lines = ['## Cases', '', 'The full comparison of each case is linked in the first column.', '',
             '| case | level | reason type | human move | reason | no-memory | memory | synthesis | proposal |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for c in comparison:
        arms = [{True: 'same move', False: 'other move'}.get(c['arms'][a]['matchesHuman'], c['arms'][a]['status'])
                for a in ARMS]
        reason = str(c['reason'] or '')
        cells = [c['level'], c['reasonType'], _fmt_action(c['humanAction']),
                 reason if len(reason) <= 140 else reason[:139] + '…', *arms, c['recommendation'] or c['synthesis'],
                 c['proposal']]
        lines.append(f'| [{c["case"]}](cases/{c["case"]}/comparison.md) | '
                     + ' | '.join(_cell_text(v) for v in cells) + ' |')
    return '\n'.join(lines + [''])


def stage_report(run):
    settings = run.data['settings']
    selection = learn._read_json(run.path('selection.json'))
    strategy_store, _ = memory_module.load(memory_spec(settings))
    known_tools = [{'name': p.stem, 'summary': ''} for p in sorted(training.PROPOSALS_DIR.glob('*.py'))
                   if p.stem != '__init__']
    earlier, candidates, sections, comparison, requests = [], [], [], [], []
    for entry in selection['cases']:
        arms = {a: learn._read_json(_arm_path(run, entry, a)) or {} for a in ARMS}
        synthesis = learn._read_json(_synthesis_path(run, entry))
        if synthesis and synthesis.get('status') == 'synthesized':
            annotations = annotate(synthesis, strategy_store, known_tools, earlier,
                                   activated.load(memory_spec(settings)))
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
                    'note': 'Reviewer request only: no code belongs to this file and nothing was executed or '
                            'staged. The independent Tool Author result is in tool-authoring/.'})
                known_tools.append({'name': name, 'summary': proposal.get('summary') or ''})
            candidates.append(candidate)
            requests += [{**missing, 'requestedBy': 'synthesis-tool-request',
                          'detail': f'{candidate["id"]} {proposal.get("name")}: {candidate["status"]}',
                          'refs': [{'ref': tool_author.case_ref(entry['episode'], entry['step']),
                                    'step': entry['step']}]}
                         for missing in (annotations.get('toolInputs') or {}).get('missing') or []]
        sections.append(case_markdown(entry, arms, synthesis))
        human = (synthesis or {}).get('human') or {}
        human_id = human.get('actionId')
        proposed = ((synthesis or {}).get('synthesis') or {}).get('proposal') or {}
        comparison.append({
            'case': entry['id'], 'episode': entry['episode'], 'step': entry['step'], 'level': entry.get('level'),
            'reasonType': entry['reasonType'], 'humanAction': human.get('action'), 'reason': human.get('rationale'),
            'proposal': ' '.join(str(proposed[k]) for k in ('kind', 'strategy', 'name') if proposed.get(k)) or None,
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
    outcome, author_record = author_outcome(run)
    measurements = measurement_requests(run, selection['cases'])
    sensors = tool_spec.write_missing_sensors(run.root, extra=requests + tool_spec.measurement_sensors(measurements))
    memory_now = memory_module.describe(memory_spec(settings))
    unchanged = all(memory_now[k] == settings['memory'][k] for k in ('strategiesSha256', 'casesSha256'))
    summary = {'cases': len(comparison), 'synthesized': sum(1 for c in comparison if c['synthesis'] == 'synthesized'),
               'matchesHuman': matches, 'recommendations': recommendations,
               'reasonTypes': sorted({c['reasonType'] for c in comparison}), 'memoryUnchanged': unchanged,
               'selection': selection.get('counts'), 'adopted': 0, 'toolAuthor': outcome,
               'missingSensors': [s['sensor'] for s in sensors], 'measurementRequests': measurements,
               'calls': {pool: dict(b) for pool, b in run.data['budgets'].items()}}
    header = [f'# Human-reason discovery · {run.root.name}', '',
              f'Memory arm: `{settings["memory"]["memory"]}` (strategy fingerprint '
              f'`{settings["memory"]["strategyFingerprint"]}`). Decision model '
              f'`{settings["models"]["decision"]["model"]}` ({settings["models"]["decision"]["effort"]}), '
              f'synthesis `{settings["models"]["synthesis"]["model"]}` '
              f'({settings["models"]["synthesis"]["effort"]})' + (' — OFFLINE FAKE MODELS' if settings.get('fake')
                                                                  else '') + '.',
              f'Selection: {selection["mode"]} (seed `{selection["seed"]}`), reason types '
              f'{selection["reasonTypesCovered"]}. Matches with the human move: no-memory {matches["no-memory"]}, '
              f'memory {matches["memory"]} of {len(comparison)}. Recommendations: {recommendations or "none"}. '
              f'Tool Author: {outcome}.',
              'Both arms used the same neutral prompt and factual views; only STRATEGY_MEMORY differed. One answer '
              'per arm is not a performance estimate. These stages change no memory; `registration.json` (if present) '
              'names the memory version that new and refined strategies were registered in as hypotheses.', '']
    body = sections if len(sections) <= MAX_CASES else [overview_markdown(comparison)]
    (run.root / 'report.md').write_text(
        '\n'.join(header + [selection_markdown(selection)] + body
                  + [author_markdown(outcome, author_record, sensors)]) + '\n', encoding='utf8')
    for entry, section in zip(selection['cases'], sections):
        (run.path('cases', entry['id'])).mkdir(parents=True, exist_ok=True)
        (run.path('cases', entry['id'], 'comparison.md')).write_text(section + '\n', encoding='utf8')
    learn._write_json(run.path('comparison.json'), {'createdUtc': _utc(), 'summary': summary, 'cases': comparison})
    learn._write_json(run.path('candidates.json'), {'createdUtc': _utc(), 'candidates': candidates,
                                                    'note': 'Discovery candidates. This file records proposals only; '
                                                            'see registration.json for registered strategies.'})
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
    roles = ('decision', 'synthesis') + (('author',) if 'author' in settings['models'] else ())
    if settings.get('fake'):
        return {role: tool_author.FakeToolAuthor() if role == 'author' else FakeDiscoveryModel(f'fake-{role}')
                for role in roles}
    out = {}
    for role in roles:
        spec = settings['models'][role]
        out[role] = ClaudeModel(model=spec['model'], timeout=spec['timeoutSeconds'], effort=spec['effort'])
    return out


def run_pipeline(run, models=None, *, allow_code_change=False):
    models = models or make_models(run.data['settings'])
    # Every role uses the prompt overlay of the memory this run reads (none for the baseline).
    with learn.run_lock(run), overlays.use(overlays.load(memory_spec(run.data['settings']))):
        # A finished run is only rendered again (a disabled author stage stays pending for ever).
        if not all(run.done(s) for s in ('select', 'cases', *(['author'] if author_configured(run) else []))):
            run.check_identity(allow=allow_code_change)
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
        # Re-entered on every resume: a finished record is reused, only retryable outcomes call again.
        if failure is None and author_configured(run):
            try:
                with run.stage('author'):
                    stage_author(run, models)
            except (learn.RunError, ModelError, ValueError, OSError, KeyError) as exc:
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


# --- registration (after the finished run; no model call) ---------------------------------

REGISTRATION_FILE = 'registration.json'


def ingest_command(run):
    return f'python3 scripts/llm_v2_ingest.py --discovery {learn._rel(run.root)}'


def authored_draft(run):
    """The saved Tool Author draft that may be activated automatically, or None."""
    if not (run.data['settings'].get('toolActivation') or {}).get('enabled'):  # also runs made before the setting
        return None
    return next(iter(tool_activation.authored_records(run.root)), None)


def _activate_draft(run, draft, parent):
    """Activate a draft without an ingest run (nothing to register, or the strategies are registered already)."""
    try:
        result = tool_activation.derive_run(
            [draft], parent or memory_spec(run.data['settings']), runs_root=learn.RUNS_ROOT, event=run.event,
            timeout=run.data['settings']['toolActivation']['timeoutSeconds'])
    except (learn.RunError, ValueError, OSError) as exc:
        return {'toolActivation': {'status': 'failed', 'reason': str(exc) or type(exc).__name__}}
    if result['run'] is None:
        return {'toolSource': learn._sha(draft), 'toolActivation': {
            'status': 'ran', 'activated': [], 'decisions': result['decisions']}}
    derived = result['run']
    return {'status': 'done', 'run': learn._rel(derived.root), 'activeMemory': derived.data['summary']['memoryPath'],
            'toolSource': learn._sha(draft), 'toolActivation': derived.data['toolActivation']}


def register(run):
    """Register this finished run's strategies in a new versioned memory; returns the registration record.

    Uses only the saved syntheses. The result goes to its own file, because an ingest run pins the hash of
    ``run.json``. A failure is recorded and never changes the finished discovery run. A saved tool draft is
    validated and, when sound, activated for the same memory (``llm_v2_activation``).
    """
    settings = run.data['settings']
    if 'registration' not in settings:
        return {'status': 'skipped', 'reason': 'This run was created before automatic registration. Register it with: '
                                               + ingest_command(run)}
    if not settings['registration']['enabled']:
        return {'status': 'skipped', 'reason': 'Research only. Register it later with: ' + ingest_command(run)}
    used = {}
    for entry in learn._read_json(run.path('selection.json'))['cases']:
        record = learn._read_json(_synthesis_path(run, entry)) or {}
        if record.get('status') in SYNTHESIS_FINAL:
            used[entry['id']] = record
    if settings.get('fake') or any((r.get('modelConfig') or {}).get('adapter') == 'fake' for r in used.values()):
        return {'status': 'skipped', 'reason': 'Offline fake answers are never registered.'}
    edits = any(r['synthesis']['proposal']['kind'] in learn.EDIT_KINDS for r in used.values())
    draft = authored_draft(run)
    nothing = 'No synthesis proposed a strategy or a strategy example.'
    if not edits and draft is None:
        return {'status': 'skipped', 'reason': nothing}
    source = _sha_text(json.dumps({case: _sha_text(r.get('rawText') or '') for case, r in used.items()},
                                  sort_keys=True))
    earlier = learn._read_json(run.path(REGISTRATION_FILE)) or {}
    registered = earlier.get('status') == 'done' and earlier.get('source') == source
    if (registered or not edits) and (draft is None or earlier.get('toolSource') == learn._sha(draft)):
        return earlier
    record = {'createdUtc': _utc(), 'source': source,
              'note': 'Registered strategies are hypotheses: structural, provenance and duplicate checks only.'}
    parent = earlier.get('run')  # a resume that added syntheses continues the memory registered before
    if registered or not edits:  # only the tool draft is new
        record = {**(earlier if registered else {**record, 'status': 'skipped', 'run': parent, 'reason': nothing}),
                  **_activate_draft(run, draft, parent)}
        learn._write_json(run.path(REGISTRATION_FILE), record)
        return record
    import llm_v2_ingest  # it imports this pipeline's shared modules; needed only here
    try:
        result = llm_v2_ingest.register_discovery(run.root, parent=parent)
        activation = result.data['activation']
        candidates = learn._read_json(result.path('candidates.json'))['candidates']
        record.update(status='done', run=learn._rel(result.root), activeMemory=result.data['summary']['memoryPath'],
                      registeredStrategies=activation.get('registeredStrategies') or [],
                      candidates=[{k: c.get(k) for k in ('id', 'kind', 'strategy', 'status', 'mechanics', 'reason')}
                                  for c in candidates])
        if draft is not None:  # the ingest run processed the archived draft in its last stage
            record.update(toolSource=learn._sha(draft), toolActivation=result.data.get('toolActivation'))
    except (learn.RunError, ModelError, ValueError, OSError, KeyError, TypeError) as exc:
        record.update(status='failed', run=parent, reason=f'{exc or type(exc).__name__} Retry with: '
                                                          f'{ingest_command(run)}')
    learn._write_json(run.path(REGISTRATION_FILE), record)
    return record


def registration_line(record):
    tool = record.get('toolActivation') or {}
    notes = [f'{d["name"]}: {d["outcome"]}' + (f' ({d["reason"]})' if d['outcome'] == 'refused' else '')
             for d in tool.get('decisions') or []] or ([f'{tool["status"]}: {tool.get("reason")}'] if tool else [])
    tool_note = f' Tool draft {"; ".join(notes)}.' if notes else ''
    if record['status'] != 'done':
        return f'Registration {record["status"]}: {record["reason"]}{tool_note}'
    names = ', '.join(record.get('registeredStrategies') or []) or 'no new or refined strategy'
    return (f'Registered as hypotheses: {names}.{tool_note} Active memory: {record["activeMemory"]}. Play with it: '
            f'python3 scripts/play_llm_v2.py --memory {record["run"]}')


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
    requested_limits = {'decision': args.max_decision_calls, 'synthesis': args.max_synthesis_calls}
    max_cases = len(args.case) if args.case else (DEFAULT_MAX_CASES if args.max_cases is None else args.max_cases)
    # --all-cases: unset limits stay 0 until the select stage knows the case count.
    limits = case_budgets(0 if args.all_cases else max_cases, parameters)
    return {'kind': 'human-reason-discovery', 'episodesDir': learn._rel(episodes_dir),
            'excludedLevels': states.excluded_levels(args.include_level),
            'cases': list(args.case or []), 'maxCases': None if args.all_cases else max_cases,
            'allCases': bool(args.all_cases),
            'derivedBudgets': [p for p, v in requested_limits.items() if v is None] if args.all_cases else [],
            'seed': args.seed, 'fake': bool(args.fake), 'memory': described,
            'parameterHash': policy.parameter_hash(parameters),
            'retryInvalid': False,
            'registration': {'enabled': not args.research_only},
            'toolAuthor': {'enabled': not args.no_tool_author, 'episode': True},
            'toolActivation': {'enabled': not args.no_tool_activation, 'timeoutSeconds': args.tool_activation_timeout},
            'models': {'decision': learn._model_spec(args.model, args.effort, args.timeout),
                       'synthesis': learn._model_spec(args.synthesis_model, args.synthesis_effort,
                                                      args.synthesis_timeout),
                       'author': learn._model_spec(args.author_model, args.author_effort, args.author_timeout)},
            'budgets': {**{p: limits[p] if v is None else v for p, v in requested_limits.items()},
                        'author': 0 if args.no_tool_author else (
                            AUTHOR_DEFAULT_CALLS if args.max_author_calls is None else args.max_author_calls)}}


def build_parser():
    p = argparse.ArgumentParser(description='Blind two-arm human-reason discovery over recorded human decisions.')
    p.add_argument('--case', action='append', metavar='EPISODE:STEP',
                   help='Explicit recorded human decision (repeatable; overrides diverse selection).')
    p.add_argument('--max-cases', type=int,
                   help=f'Diverse selection size (1..{MAX_CASES}, default {DEFAULT_MAX_CASES}).')
    p.add_argument('--all-cases', action='store_true',
                   help='Review every unique, replayable human decision with a reason (no case limit; call budgets '
                        'follow the count). With --list-pool: preview counts and budgets, no run and no calls.')
    p.add_argument('--seed', default=DEFAULT_SEED, help='Seed of the reproducible diverse selection.')
    p.add_argument('--memory', default='baseline',
                   help='Memory for the memory arm: baseline, a memory/vNNN directory or a learning run.')
    p.add_argument('--episodes-dir', help='Episode directory (default data/episodes).')
    states.add_include_level(p)
    p.add_argument('--model', default=DEFAULT_MODEL, help='Decision model used by BOTH arms.')
    p.add_argument('--effort', default=DEFAULT_EFFORT)
    p.add_argument('--timeout', type=int, default=120)
    p.add_argument('--synthesis-model', default=SYNTHESIS_MODEL)
    p.add_argument('--synthesis-effort', default=SYNTHESIS_EFFORT)
    p.add_argument('--synthesis-timeout', type=int, default=300)
    p.add_argument('--max-decision-calls', type=int)
    p.add_argument('--max-synthesis-calls', type=int)
    p.add_argument('--author-model', default=tool_author.AUTHOR_MODEL, help='Independent Tool Author model.')
    p.add_argument('--author-effort', default=tool_author.AUTHOR_EFFORT)
    p.add_argument('--author-timeout', type=int, default=tool_author.AUTHOR_TIMEOUT)
    p.add_argument('--max-author-calls', type=int,
                   help=f'Tool Author call pool (default {AUTHOR_DEFAULT_CALLS}: one independent call per run).')
    p.add_argument('--no-tool-author', action='store_true', help='Record the author stage as disabled; no call.')
    p.add_argument('--no-tool-activation', action='store_true',
                   help='Only save the authored draft; by default registration also validates and activates it.')
    p.add_argument('--tool-activation-timeout', type=int, default=tool_activation.TIMEOUT,
                   help=f'Seconds per validation process ({tool_activation.TIMEOUT}).')
    p.add_argument('--research-only', action='store_true',
                   help='Do not register the new strategies in a versioned memory afterwards (also on --resume).')
    p.add_argument('--improve-prompts', action='store_true',
                   help='After registration, run the prompt-overlay improvement (llm_v2_prompt_improve.py) on this '
                        'run; makes further model calls. Off by default.')
    p.add_argument('--improve-iterations', type=int, default=3, choices=(1, 2, 3),
                   help='Improvement iterations with --improve-prompts (default 3).')
    p.add_argument('--run-name')
    p.add_argument('--fake', action='store_true', help='Offline deterministic models (pipeline check only).')
    p.add_argument('--list-pool', action='store_true', help='Print the eligible pool and reason types; no calls.')
    p.add_argument('--resume', help='Resume a discovery run (directory or run id).')
    p.add_argument('--allow-code-change', action='store_true',
                   help='Resume although code, tools or parameters changed since the run started (recorded).')
    p.add_argument('--retry-invalid', action='store_true', help='On resume, also retry invalid model answers.')
    return p


def main(argv=None, models=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all_cases and (args.case or args.max_cases is not None or args.resume):
        parser.error('--all-cases cannot be combined with --case, --max-cases or --resume (a resumed run keeps its '
                     'own selection).')
    if args.list_pool and args.all_cases:
        parameters = policy.load_parameters()
        try:
            settings = settings_from_args(args, parameters)
            selection = select_cases(settings)
        except (learn.RunError, ValueError, OSError) as exc:
            parser.error(str(exc))
        derived = case_budgets(selection['counts']['selected'], parameters)
        print(json.dumps({
            'counts': selection['counts'], 'reasonTypes': selection['poolReasonTypes'],
            'maxCalls': {**settings['budgets'], **{p: derived[p] for p in settings['derivedBudgets']}},
            'skipped': [{k: s.get(k) for k in ('episode', 'step', 'category', 'duplicateOf', 'reason')}
                        for s in selection['skipped']]}, indent=2))
        return None
    if args.list_pool:
        pool = scan_pool(Path(args.episodes_dir) if args.episodes_dir else states.EPISODES,
                         states.excluded_levels(args.include_level))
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
        for option, pool in (('max_decision_calls', 'decision'), ('max_synthesis_calls', 'synthesis'),
                             ('max_author_calls', 'author')):
            value = getattr(args, option)
            if value is not None:
                if value < 0:
                    parser.error('Budgets must be non-negative.')
                if pool not in run.data['budgets']:
                    run.event('budget', f'{pool} budget ignored: the run was created without that stage.')
                    continue
                run.data['budgets'][pool]['limit'] = value
                if pool in (run.data['settings'].get('derivedBudgets') or []):
                    run.data['settings']['derivedBudgets'].remove(pool)  # an explicit limit wins over the derived one
                run.event('budget', f'{pool} call budget set to {value} on resume.')
        if args.no_tool_author and run.data['settings'].get('toolAuthor'):
            run.data['settings']['toolAuthor']['enabled'] = False
        if args.research_only:
            run.data['settings']['registration'] = {'enabled': False}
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
        elif args.max_cases is not None and not 1 <= args.max_cases <= MAX_CASES:
            parser.error(f'--max-cases must be between 1 and {MAX_CASES}.')
        if min(args.timeout, args.synthesis_timeout, args.author_timeout, args.tool_activation_timeout) < 1 or any(
                v is not None and v < 0 for v in (args.max_decision_calls, args.max_synthesis_calls,
                                                  args.max_author_calls)):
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
        run_pipeline(run, models, allow_code_change=args.allow_code_change)
    except (learn.RunError, ModelError, ValueError, OSError, KeyboardInterrupt) as exc:
        print(f'Discovery run {run.root.name} stopped: {exc}\nResume with: python3 scripts/llm_v2_discover.py '
              f'--resume {learn._rel(run.root)}', file=sys.stderr)
        if models is None:
            sys.exit(1)
        raise
    print(f'Report: {learn._rel(run.root / "report.md")}')
    print(json.dumps(run.data['summary'], indent=2))
    print(registration_line(register(run)))
    if args.improve_prompts and run.data['settings'].get('fake'):
        print('Prompt improvement skipped: offline fake answers carry no evidence.')
    elif args.improve_prompts:  # opt-in: prompt-overlay improvement over these human decisions (paid calls)
        import llm_v2_prompt_improve as improve
        improve.main(['--discovery', str(run.root), '--iterations', str(args.improve_iterations)])
    return run


if __name__ == '__main__':
    main()
