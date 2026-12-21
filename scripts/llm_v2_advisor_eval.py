#!/usr/bin/env python3
"""Opt-in evaluation of the experimental advisor flow (``llm-strategy-v2.22``) on human cases.

For every case of the human-opportunity manifest (default
``output/human-opportunity-all-cases-20261221.json``, 77 cases) the recorded human decision is
restored with the verified episode restoration (``llm_v2_states.from_episode``) and its board
fingerprint is checked against the manifest. Then, blind to the human move and reason:

  1. the short-term advisor and 2. the long-term advisor each propose candidate actions
     (``advisors.run_advisor``), independently, from the same measured board;
  3. the Player sees both candidate sets, the measured evidence and the strategy memory and
     chooses any legal action through the verified v2 decision loop.

Blindness uses the existing safeguards of the paired memory arm (``llm_v2_paired.arm_inputs``):
cases of this decision and of the same episode and strategies learned from this decision are
excluded. In addition (``blind_inputs``), memory cases of OTHER decisions and strategies whose
text contains a human text of this decision are left out for this decision only (h046's reason
is word for word the reason of another decision in the memory). Every prompt (both advisors,
the Player's initial and final prompt) is still searched for the human texts and the episode id
before and after the calls (``blinding_problems``). The human action id is computed only after
the decision, for scoring.

Metrics: ``considered`` is comparable with the earlier v2.21 runner. It counts the human action
when it is chosen, in the Player's ``consideredActions``, or linked by its ``strategyChecks``
(``actionId`` / ``alternativeId``). ``consideredStrict`` counts only the chosen action and the
explicit ``consideredActions``. Also ``selected`` (chosen) and ``strongSelected`` (selected on a
case the manifest marks strong). Extra: whether either advisor proposed the human action and
which advisor proposed the chosen one. ``summary.json`` and ``report.md`` compare the run, case
by case, with the saved rounds of the earlier evaluation (default: every ``round-NN`` next to
``--progress``).

Memory: by default the ``best.memory`` of ``--progress``
(``output/llm-v2-learning/all-human-opportunity-high-20261221/progress.json``).
All roles default to ``claude-opus-5-5`` at ``high`` effort.

Resumable: run the same command again. Finished cases are reused; a case whose model call failed
or was interrupted is retried, reusing its finished advisor answers; ``--retry-invalid`` also
retries invalid answers. The run stops after ``MODEL_ERROR_STOP`` consecutive model failures.
``--dry-run`` builds and checks every advisor prompt without any model call or file write.
``--report`` only rebuilds ``summary.json`` / ``report.md`` from saved files.

Artifacts (``--out``): ``config.json``, ``cases/<id>.json``, ``run.log``, ``summary.json``,
``report.md``. Nothing else is written; no memory, manifest or earlier round is changed.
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

from match3 import canonical_action  # noqa: E402
from agents.match3.config import parameter_hash  # noqa: E402
from agents.match3.llm_common.model import ClaudeModel, ModelError  # noqa: E402
from agents.match3.llm_v2 import activated, advisors, overlays, policy, tactics, tools  # noqa: E402
from agents.match3.llm_v2 import memory as memory_module  # noqa: E402
from agents.match3.llm_v2.prompt import STRATEGY_CHECKS  # noqa: E402
import llm_v2_paired as paired  # noqa: E402
import llm_v2_states as states  # noqa: E402

DEFAULT_MANIFEST = ROOT / 'output' / 'human-opportunity-all-cases-20261221.json'
DEFAULT_PROGRESS = ROOT / 'output' / 'llm-v2-learning' / 'all-human-opportunity-high-20261221' / 'progress.json'
DEFAULT_OUT = ROOT / 'output' / 'llm-v2-learning' / 'advisor-v222-high-20261221'
DEFAULT_MODEL = 'claude-opus-5-5'
DEFAULT_EFFORT = 'high'
DEFAULT_TIMEOUT = 300
MODEL_ROLES = (*advisors.ROLES, 'player')
CASE_FINAL = ('answered', 'blinding-failed', 'restore-failed')
MODEL_ERROR_STOP = 3
MAX_TEXT_PASSES = 4  # rounds of same-text strategy exclusion (a removed strategy frees a place for another)
CASE_ID = re.compile(r'^h\d{3,4}$')
ROUND_DIR = re.compile(r'^round-(\d{2})$')
IDENTITY_KEYS = ('policyId', 'manifestSha256', 'memory', 'memoryFingerprint', 'models', 'parameterHash')
# The fixed task texts open every prompt and contain no case text; blinding checks search the rest.
TASK_TEXTS = advisors.TASK_TEXTS


class EvalError(RuntimeError):
    pass


def use_flow(module, default_out):
    """Run a later opt-in advisor version through this runner (``llm_v2_advisor_eval_v223.py``).

    ``module`` offers the API of ``advisors`` (POLICY_ID, BASE_POLICY_ID, ROLES, advisor_prompt,
    decide_case, player_record, FIXED_TEXTS, TASK_TEXTS). Only the calling process is affected; without
    a call this runner is the v2.22 runner, unchanged.
    """
    global advisors, DEFAULT_OUT, MODEL_ROLES, TASK_TEXTS
    advisors, DEFAULT_OUT = module, Path(default_out)
    MODEL_ROLES, TASK_TEXTS = (*module.ROLES, 'player'), module.TASK_TEXTS


def version_label():
    return advisors.POLICY_ID.replace('llm-strategy-', '')


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _abs(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


# --- inputs -------------------------------------------------------------------------------

def load_manifest(path):
    data = json.loads(Path(path).read_text(encoding='utf8'))
    cases = [c for c in data.get('cases') or [] if isinstance(c, dict) and CASE_ID.match(str(c.get('id')))]
    if not cases:
        raise EvalError(f'No cases in manifest {path}.')
    return cases


def best_memory(progress_path):
    data = json.loads(Path(progress_path).read_text(encoding='utf8'))
    best = data.get('best') or {}
    if not isinstance(best.get('memory'), str):
        raise EvalError(f'{progress_path} names no best memory.')
    return best['memory'], best


def make_models(args):
    return {role: ClaudeModel(model=args.model, timeout=args.timeout, effort=args.effort) for role in MODEL_ROLES}


def select_cases(cases, wanted=(), limit=None):
    if wanted:
        known = {c['id'] for c in cases}
        missing = [w for w in wanted if w not in known]
        if missing:
            raise EvalError(f'Unknown case ids: {", ".join(missing)}.')
        cases = [c for c in cases if c['id'] in set(wanted)]
    return cases[:limit] if limit else cases


# --- run directory ------------------------------------------------------------------------

def run_config(args, memory, models, parameters):
    described = memory_module.describe(memory if memory == memory_module.BASELINE else _abs(memory))
    return {'policyId': advisors.POLICY_ID, 'basePolicyId': advisors.BASE_POLICY_ID,
            'manifest': _rel(args.manifest), 'manifestSha256': sha_file(args.manifest),
            'progress': _rel(args.progress) if args.progress else None, 'memory': memory,
            'memoryFingerprint': described['strategyFingerprint'] + ':' + described['caseFingerprint'],
            'models': {role: models[role].config() for role in MODEL_ROLES},
            'parameterHash': parameter_hash(parameters), 'createdUtc': utc(),
            'blinding': 'paired memory-arm exclusions (same decision and same episode cases, derived strategies) and '
                        'human-text / episode-id search of every prompt'}


def open_run(out, config):
    """Create the run directory, or check that an existing one has the same identity."""
    path = out / 'config.json'
    if path.is_file():
        saved = json.loads(path.read_text(encoding='utf8'))
        changed = [k for k in IDENTITY_KEYS if saved.get(k) != config.get(k)]
        if changed:
            raise EvalError(f'{out} was created with a different {", ".join(changed)}; use another --out.')
        return saved
    paired.write_json(path, config)
    return config


def log(out, line):
    print(line, flush=True)
    if out is not None:
        with open(out / 'run.log', 'a', encoding='utf8') as handle:
            handle.write(line + '\n')


# --- one case -----------------------------------------------------------------------------

class Context:
    """Memory, tools and parameters shared by every case of one run."""

    def __init__(self, memory, parameters=None):
        self.memory = str(_abs(memory)) if memory not in (None, memory_module.BASELINE) else memory
        self.parameters = parameters or policy.load_parameters()
        self.strategy_store, self.case_store = memory_module.load(self.memory)
        self.active_tools = activated.load(self.memory)
        self.overlay = overlays.load(self.memory)


def restore(entry):
    target = states.from_episode(entry['episode'], entry['step'])
    if policy.board_fingerprint(target.env) != entry.get('boardFingerprint'):
        raise EvalError('restored board differs from the manifest board')
    decision = states.read_episode(entry['episode'])['decisions'][entry['step']]
    return target, decision


def prompt_problems(text, texts, identifiers):
    """``paired.blinding_problems`` without the fixed advisor/v2 legend texts that every prompt contains."""
    for fixed in TASK_TEXTS + advisors.FIXED_TEXTS + tactics.FIXED_TEXTS + (STRATEGY_CHECKS,):
        text = text.replace(json.dumps(fixed)[1:-1], '').replace(fixed, '')
    return paired.blinding_problems(text, texts, identifiers)


class Blinded(Exception):
    def __init__(self, problems):
        super().__init__(', '.join(problems))
        self.problems = problems


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _needles(texts):
    """The human texts as the blinding check matches them (normalised, at least ``LEAK_MIN_CHARS``)."""
    return sorted({n for n in (paired._norm(t) for _, t in texts) if len(n) >= paired.LEAK_MIN_CHARS})


def _contains(value, needles):
    haystack = paired._norm(' \n '.join(_strings(value)))
    return any(needle in haystack for needle in needles)


def same_text_case_ids(case_store, needles):
    """Cases of OTHER decisions whose shown or served text contains a human text of this decision.

    A player can type the same short reason in several games (h046: "Activate disco combo item" is
    also the reason of a royal-kingdom-64 decision in the memory). Such a case would put this
    decision's exact reason into the prompt, so it is excluded for this decision only.
    """
    if not needles:
        return set()
    return {case['id'] for case in case_store.cases()
            if _contains([policy.case_line(case), policy._case_for_model(case)], needles)}


def blind_inputs(evidence, target, ctx, texts):
    """``paired.arm_inputs`` (memory arm) plus per-decision exclusion of memory text equal to the human texts.

    The existing exclusions stay as they are; cases and strategies whose text contains a human text
    of this decision are removed in addition, and the blinding check still runs on every prompt.
    Nothing is rewritten: a strategy whose own rendered text contains it is left out for this
    decision, never edited.
    """
    inputs = paired.arm_inputs('memory', evidence, target.env, target.meta, ctx.strategy_store, ctx.case_store,
                               ctx.parameters)
    needles = _needles(texts)
    isolation = inputs['isolation']
    base_cases, base_strategies = set(isolation['excludedCaseIds']), list(isolation['excludedStrategies'])
    cases = sorted(same_text_case_ids(ctx.case_store, needles) - base_cases)
    strategies, summaries, offered = [], inputs['strategies'], inputs['offered']
    for _ in range(MAX_TEXT_PASSES):
        if cases or strategies:
            summaries, offered = policy.strategy_context(evidence, ctx.strategy_store, ctx.case_store, ctx.parameters,
                                                         exclude_ids=base_cases | set(cases),
                                                         exclude_strategies=base_strategies + strategies)
        found = [s['id'] for s in summaries if s['id'] not in strategies
                 and _contains({k: v for k, v in s.items() if k != 'caseRefs'}, needles)]
        if not found:
            break
        strategies += found
    else:
        raise EvalError('strategy texts still contain a human text after exclusion')
    if not cases and not strategies:
        return inputs
    isolation = {**isolation, 'excludedSameTextCaseIds': cases, 'excludedSameTextStrategies': strategies,
                 'excludedSameTextReason': 'their text contains a human text of this decision (another decision '
                                           'with the same words, or a quotation)'}
    return {**inputs, 'strategies': summaries, 'offered': offered, 'strategyIds': {s['id'] for s in summaries},
            'isolation': isolation}


def case_inputs(ctx, entry):
    target, decision = restore(entry)
    texts = paired.human_texts(decision)
    evidence = tools.collect(target.env, ctx.parameters, active_tools=ctx.active_tools)
    return target, decision, evidence, blind_inputs(evidence, target, ctx, texts), texts


def human_action_id(evidence, recorded):
    key = canonical_action(recorded)
    return next((i for i, row in enumerate(evidence['rows']) if canonical_action(row['action']) == key), None)


def score(record, entry, human_id):
    """Scoring fields of an answered case (the human id is used only here).

    ``considered`` is comparable with the earlier v2.21 rounds: the chosen action, the Player's
    ``consideredActions`` and every ``actionId`` / ``alternativeId`` its ``strategyChecks`` link.
    ``consideredStrict`` counts only the chosen action and the explicit ``consideredActions``.
    """
    choice = record['player']['choice']
    chosen = choice['actionId']
    strict = {c['actionId'] for c in record['player']['consideredActions']} | {chosen}
    linked = {c.get(k) for c in choice.get('strategyChecks') or [] for k in ('actionId', 'alternativeId')
              if type(c.get(k)) is int}
    considered = strict | linked
    proposed = {role: [c['actionId'] for c in (record['advisors'].get(role) or {}).get('candidates') or []]
                for role in advisors.ROLES}
    return {'humanId': human_id, 'strong': entry.get('strong') is True, 'selected': chosen == human_id,
            'considered': human_id in considered, 'consideredStrict': human_id in strict,
            'consideredAny': human_id in considered or any(human_id in ids for ids in proposed.values()),
            'advisorProposed': {role: human_id in ids for role, ids in proposed.items()},
            'chosenActionId': chosen, 'candidateIds': sorted(strict), 'strategyCheckIds': sorted(linked),
            'advisorCandidateIds': proposed}


def strict_considered(record):
    """``consideredStrict`` of a v2.22 record, or recomputed for an earlier round from its saved fields
    (``candidateIds`` = its explicit consideredActions, plus the chosen action); None when unknown."""
    if 'consideredStrict' in record:
        return record['consideredStrict'] is True
    human = record.get('humanId')
    if type(human) is not int:
        return None
    chosen = (record.get('choice') or {}).get('actionId')
    return human in (record.get('candidateIds') or []) or chosen == human or record.get('selected') is True


def run_case(out, ctx, entry, models, *, retry_invalid=False):
    """Decide one case (resumable); returns its record."""
    path = out / 'cases' / f'{entry["id"]}.json'
    old = paired.read_json(path) or {}
    if old.get('status') in CASE_FINAL or old.get('status') == 'invalid-output' and not retry_invalid:
        return {**old, 'reused': True}
    record = {'case': entry['id'], 'episode': entry['episode'], 'step': entry['step'], 'level': entry.get('level'),
              'strong': entry.get('strong') is True, 'policyId': advisors.POLICY_ID, 'startedUtc': utc()}
    try:
        target, _, evidence, inputs, texts = case_inputs(ctx, entry)
    except (EvalError, ValueError, OSError, KeyError, IndexError) as exc:
        record.update(status='restore-failed', error=str(exc)[:600], finishedUtc=utc())
        paired.write_json(path, record)
        return record
    identifiers = [entry['episode']]
    board = policy.board_fingerprint(target.env)
    record.update(boardFingerprint=board, legalActionCount=len(evidence['rows']), isolation=inputs['isolation'],
                  strategiesOffered=[f'{s["id"]}@v{s["version"]}' for s in inputs['strategies']],
                  caseRefsOffered=inputs['offered'], advisors=old.get('advisors') or {}, status='calling')
    problems = sorted({p for role in advisors.ROLES for p in prompt_problems(
        advisors.advisor_prompt(role, evidence, inputs['strategies']), texts, identifiers)})
    if problems:
        record.update(status='blinding-failed', blindingProblems=problems, finishedUtc=utc(),
                      note='No call was made: an advisor prompt would have revealed human text.')
        paired.write_json(path, record)
        return record
    paired.write_json(path, record)

    def progress(part):
        record.update(part)
        paired.write_json(path, record)

    def check_player(text):
        found = prompt_problems(text, texts, identifiers)
        if found:
            raise Blinded(found)

    try:
        result = advisors.decide_case(evidence, inputs['strategies'], inputs['offered'], inputs['caseStore'],
                                      inputs['strategyIds'], ctx.parameters, models, overlay=ctx.overlay,
                                      previous=old.get('advisors'), on_progress=progress, before_player=check_player)
    except Blinded as exc:
        record.update(status='blinding-failed', blindingProblems=exc.problems,
                      note='No Player call was made: its prompt would have revealed human text.')
    except ModelError as exc:
        record.update(status='model-error', error=str(exc)[:600],
                      advisors={k: v for k, v in (getattr(exc, 'advisors', None) or record['advisors']).items() if v},
                      player=getattr(exc, 'decisionRecord', None))
    except ValueError as exc:
        record.update(status='invalid-output', error=str(exc)[:600], advisors=getattr(exc, 'advisors', {}),
                      advice=getattr(exc, 'advice', None), player=getattr(exc, 'decisionRecord', None))
    else:
        part = advisors.player_record(evidence, result['player'], ctx.strategy_store, inputs['strategyIds'], board)
        late = prompt_problems(part['finalPrompt'], texts, identifiers)
        record.update(status='blinding-failed' if late else 'answered', blindingProblems=late,
                      advisors=result['advisors'], advice=result['advice'], chosenFrom=result['chosenFrom'],
                      playerInitialPrompt=result['playerInitialPrompt'], player=part)
        if not late:
            record.update(score(record, entry, human_action_id(evidence, target.recorded)))
            record['humanAction'] = target.recorded
    costs = [c for c in [(record.get('player') or {}).get('costUsd')] +
             [(a or {}).get('costUsd') for a in (record.get('advisors') or {}).values()] if c is not None]
    record.update(costUsd=sum(costs) if costs else None, finishedUtc=utc())
    paired.write_json(path, record)
    return record


def case_line(record):
    if record.get('status') != 'answered':
        return f'{version_label()} {record["case"]} status {record.get("status")} {record.get("error") or ""}'.rstrip()
    proposed = record.get('advisorProposed') or {}
    return (f'{version_label()} {record["case"]} strong {record["strong"]} considered {record["considered"]} '
            f'strict {record.get("consideredStrict")} selected {record["selected"]} short {proposed.get("shortTerm")} long {proposed.get("longTerm")} '
            f'chosenFrom {record.get("chosenFrom")}')


# --- summary and comparison ---------------------------------------------------------------

def metrics(records, strong_ids):
    answered = [r for r in records if r.get('status') == 'answered']
    statuses = {}
    for r in records:
        status = str(r.get('status') or 'unknown')
        statuses[status] = statuses.get(status, 0) + 1
    out = {'total': len(records), 'answered': len(answered),
           'considered': sum(1 for r in answered if r.get('considered')),
           'selected': sum(1 for r in answered if r.get('selected')),
           'strongSelected': sum(1 for r in answered if r.get('selected') and r.get('case') in strong_ids),
           'strongTotal': len(strong_ids), 'statuses': statuses}
    strict = [strict_considered(r) for r in answered]
    out['consideredStrict'] = sum(1 for s in strict if s is True)
    if any(s is None for s in strict):
        out['consideredStrictUnknown'] = sum(1 for s in strict if s is None)
    if any('consideredAny' in r for r in answered):
        out['consideredAny'] = sum(1 for r in answered if r.get('consideredAny'))
        for role in advisors.ROLES:
            out[f'{role}Proposed'] = sum(1 for r in answered if (r.get('advisorProposed') or {}).get(role))
        out['chosenFrom'] = {}
        for r in answered:
            source = str(r.get('chosenFrom') or 'unknown')
            out['chosenFrom'][source] = out['chosenFrom'].get(source, 0) + 1
        costs = [r['costUsd'] for r in records if r.get('costUsd') is not None]
        out['costUsd'] = round(sum(costs), 4) if costs else None
    coverage = [(r.get('player') or {}).get('reviewCoverage') for r in answered]
    if any(isinstance(c, dict) for c in coverage):  # v2.23 and later: the Player's suggestionReview
        out['reviewComplete'] = sum(1 for c in coverage if isinstance(c, dict) and not c.get('missing'))
    return out


def load_records(directory, ids):
    found = []
    for case_id in ids:
        data = paired.read_json(Path(directory) / f'{case_id}.json')
        found.append({**data, 'case': case_id} if isinstance(data, dict) else {'case': case_id, 'status': 'missing'})
    return found


def previous_rounds(progress):
    """``[(label, directory)]`` of the saved earlier rounds next to ``progress``."""
    if not progress:
        return []
    root = _abs(progress).parent
    return [(path.name, path) for path in sorted(root.iterdir()) if path.is_dir() and ROUND_DIR.match(path.name)] \
        if root.is_dir() else []


def compare(current, earlier):
    """Paired case-by-case change against one earlier round (cases answered in both)."""
    by_case = {r['case']: r for r in earlier if r.get('status') == 'answered'}
    both = [r for r in current if r.get('status') == 'answered' and r['case'] in by_case]
    def moved(value, gained):
        return sorted(r['case'] for r in both if value(r) is gained and value(by_case[r['case']]) is (not gained))
    selected, considered = (lambda r: r.get('selected') is True), (lambda r: r.get('considered') is True)
    return {'paired': len(both),
            'selectedGained': moved(selected, True), 'selectedLost': moved(selected, False),
            'consideredGained': moved(considered, True), 'consideredLost': moved(considered, False),
            'consideredStrictGained': moved(strict_considered, True),
            'consideredStrictLost': moved(strict_considered, False)}


def build_summary(out, cases, progress):
    ids = [c['id'] for c in cases]
    strong = {c['id'] for c in cases if c.get('strong') is True}
    current = load_records(out / 'cases', ids)
    summary = {'policyId': advisors.POLICY_ID, 'updatedUtc': utc(), 'metrics': metrics(current, strong),
               'previous': {}}
    best = None
    if progress and _abs(progress).is_file():
        best = (json.loads(_abs(progress).read_text(encoding='utf8')).get('best') or {}).get('round')
    for label, directory in previous_rounds(progress):
        earlier = load_records(directory, ids)
        summary['previous'][label] = {'directory': _rel(directory), 'best': best is not None and
                                      label == f'round-{best:02d}', 'metrics': metrics(earlier, strong),
                                      'change': compare(current, earlier)}
    paired.write_json(out / 'summary.json', summary)
    (out / 'report.md').write_text(report_markdown(summary), encoding='utf8')
    return summary


def report_markdown(summary):
    keys = ('answered', 'considered', 'consideredStrict', 'selected', 'strongSelected')
    lines = [f'# {summary["policyId"]} advisor evaluation', '', f'Updated {summary["updatedUtc"]}.', '',
             '| run | ' + ' | '.join(keys) + ' |', '|' + '---|' * (len(keys) + 1)]
    m = summary['metrics']
    lines.append(f'| {version_label()} (this run) | ' + ' | '.join(
        f'{m[k]}/{m["strongTotal"] if k == "strongSelected" else m["total"]}' for k in keys) + ' |')
    for label, item in summary['previous'].items():
        p = item['metrics']
        lines.append(f'| {label}{" (best)" if item["best"] else ""} | ' + ' | '.join(
            f'{p[k]}/{p["strongTotal"] if k == "strongSelected" else p["total"]}' for k in keys) + ' |')
    if 'consideredAny' in m:
        lines += ['', f'Human action proposed by an advisor or considered by the Player: {m["consideredAny"]}; '
                      f'short-term advisor {m["shortTermProposed"]}, long-term advisor {m["longTermProposed"]}.',
                  f'Chosen action proposed by: {json.dumps(m["chosenFrom"], sort_keys=True)}.',
                  f'Statuses: {json.dumps(m["statuses"], sort_keys=True)}. Cost (USD, reported by the CLI): '
                  f'{m.get("costUsd")}.']
    if 'reviewComplete' in m:
        lines += [f'Player reviewed every suggestion in suggestionReview: {m["reviewComplete"]}/{m["answered"]}.']
    for label, item in summary['previous'].items():
        c = item['change']
        lines += ['', f'## Against {label} ({c["paired"]} cases answered in both)', '',
                  f'- selected gained: {", ".join(c["selectedGained"]) or "none"}',
                  f'- selected lost: {", ".join(c["selectedLost"]) or "none"}',
                  f'- considered gained: {", ".join(c["consideredGained"]) or "none"}',
                  f'- considered lost: {", ".join(c["consideredLost"]) or "none"}',
                  f'- strictly considered gained: {", ".join(c["consideredStrictGained"]) or "none"}',
                  f'- strictly considered lost: {", ".join(c["consideredStrictLost"]) or "none"}']
    lines += ['', '`considered` matches the earlier rounds: the chosen action, the explicit consideredActions and the '
                  'actionId / alternativeId of every strategyChecks entry. `consideredStrict` counts only the chosen '
                  'action and the explicit consideredActions (recomputed for earlier rounds from their saved '
                  'candidateIds and choice).',
              'Agreement with the human move is a proxy, not proof of stronger play; one decision per case.', '']
    return '\n'.join(lines)


# --- CLI ----------------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0].replace('llm-strategy-v2.22', advisors.POLICY_ID))
    parser.add_argument('--manifest', type=_abs, default=DEFAULT_MANIFEST)
    parser.add_argument('--progress', type=_abs, default=DEFAULT_PROGRESS,
                        help='Earlier evaluation progress.json: its best memory is used and its rounds compared.')
    parser.add_argument('--memory', help='Memory spec instead of the best memory of --progress.')
    parser.add_argument('--out', type=_abs, default=DEFAULT_OUT)
    parser.add_argument('--case', action='append', default=[], help='Only this manifest case id (repeatable).')
    parser.add_argument('--limit', type=int, help='Only the first N selected cases.')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Model of all three roles.')
    parser.add_argument('--effort', default=DEFAULT_EFFORT)
    parser.add_argument('--timeout', type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument('--retry-invalid', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Build and check prompts only; no call, no file.')
    parser.add_argument('--report', action='store_true', help='Only rebuild summary.json and report.md.')
    return parser


def main(argv=None, models=None):
    args = build_parser().parse_args(argv)
    try:
        cases = load_manifest(args.manifest)
        selected = select_cases(cases, args.case, args.limit)
        if args.report:
            summary = build_summary(args.out, cases, args.progress)
            print(json.dumps(summary['metrics'], sort_keys=True))
            return 0
        memory = args.memory or best_memory(args.progress)[0]
        ctx = Context(memory)
        if args.dry_run:
            problems = 0
            for entry in selected:
                try:
                    _, _, evidence, inputs, texts = case_inputs(ctx, entry)
                except (EvalError, ValueError, OSError, KeyError, IndexError) as exc:
                    print(f'{entry["id"]} restore-failed: {exc}')
                    problems += 1
                    continue
                found = sorted({p for role in advisors.ROLES for p in prompt_problems(
                    advisors.advisor_prompt(role, evidence, inputs['strategies']), texts, [entry['episode']])})
                problems += bool(found)
                isolation = inputs['isolation']
                same = isolation.get('excludedSameTextCaseIds', []) + isolation.get('excludedSameTextStrategies', [])
                print(f'{entry["id"]} legal {len(evidence["rows"])} strategies {len(inputs["strategies"])} '
                      f'{"BLINDING " + ", ".join(found) if found else "ok"}'
                      f'{" same-text excluded: " + ", ".join(same) if same else ""}')
            print(f'dry run: {len(selected)} cases, {problems} with problems; memory {memory}; no call made.')
            return 1 if problems else 0
        models = models or make_models(args)
        args.out.mkdir(parents=True, exist_ok=True)
        open_run(args.out, run_config(args, memory, models, ctx.parameters))
        log(args.out, f'[start] {advisors.POLICY_ID} {len(selected)} cases, memory {memory}, '
                      f'models {json.dumps({r: models[r].config()["model"] for r in MODEL_ROLES})}')
        failures = 0
        for entry in selected:
            record = run_case(args.out, ctx, entry, models, retry_invalid=args.retry_invalid)
            if not record.get('reused'):
                log(args.out, case_line(record))
            failures = failures + 1 if record.get('status') == 'model-error' else 0
            if failures >= MODEL_ERROR_STOP:
                log(args.out, f'[stop] {failures} consecutive model errors; run the same command to resume.')
                break
        summary = build_summary(args.out, cases, args.progress)
        log(args.out, 'SUMMARY ' + json.dumps({k: summary['metrics'][k] for k in (
            'answered', 'considered', 'consideredStrict', 'selected', 'strongSelected', 'strongTotal', 'total')}))
        return 0
    except (EvalError, ValueError, OSError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
