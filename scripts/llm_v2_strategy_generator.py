#!/usr/bin/env python3
"""Strategy Generator: the training role that turns reviewed reasoning into named strategies.

It is a distinct, structured part (``strategyGenerator``) of the review/synthesis
call that training already makes for one decision (``llm_v2_training.py``,
``llm_v2_learn.py``, ``llm_v2_discover.py``). It therefore adds NO model call,
budget pool or stage, and it never runs during play.

From a human reason or from self-play it infers one conditional decision rule
(trigger, preference, alternative, benefit, boundary) and keeps the observed
facts apart from the hypothesis and from other explanations. The part is
optional: replies, archives and runs without it keep their old meaning. A
malformed part is recorded with its problem and ignored; it never invalidates a
review. The rule only travels with a ``refine`` or ``propose-strategy`` proposal
through the existing novelty, validation and activation steps. Provenance is set
here from the reviewed case, not by the model.

The part may also name the ``verifier`` (``llm_v2/verifiers.py``) that checks the
strategy's mechanics on each board; unknown names are dropped. A new strategy
without one is still registered, as a hypothesis, and ``link`` turns the gap into
an ordinary missing-measurement request for the Tool Author (no extra call, and
nothing generated runs without the existing review and promotion).

This module makes no model call and imports no review script.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agents.match3.llm_v2 import policy, prerequisites, verifiers  # noqa: E402
from agents.match3.llm_v2.prompt import clean_measurement  # noqa: E402
from agents.match3.llm_v2.strategies import RULE_FIELDS, clean_rule, clean_sequence, clean_tradeoff  # noqa: E402
import llm_v2_states as states  # noqa: E402

KEY = 'strategyGenerator'
MAX_ITEMS = 6
MAX_ITEM_CHARS = 300

# Appended to the existing review and synthesis prompts (never to play or blind-arm prompts).
GENERATOR_TASK = (
    'STRATEGY GENERATOR. In the same reply, also act as the Strategy Generator: infer the reusable strategy behind '
    'the reviewed reasoning (a human reason when one is given, otherwise the self-play decision and its evidence). '
    'A strategy is a NAMED conditional decision rule for finishing level goals: a trigger made of facts observable '
    'before the move, the kind of action it prefers over which alternative, the expected benefit, and the boundary '
    'where it stops holding. State it without this board\'s coordinates, and do not assume that it is about a '
    'power-up. Add to the same JSON object "strategyGenerator": {"name": "<short name>", "trigger": "...", '
    '"preference": "...", "alternative": "...", "benefit": "...", "boundary": "...", '
    '"observedFacts": ["<packet value and the field it comes from>", ...], "hypothesis": "<what you infer, including '
    'the intent behind a human reason>", "otherExplanations": ["<another reading of the same facts>", ...], '
    '"sequence": null, "missingMeasurement": null}. Each rule field has at most 240 characters. Never list an '
    'inference as an observed fact. When the reasoning is a plan over more than one move, keep its order in '
    '"sequence": {"opportunity": "...", "blocker": "...", "preparation": "...", "continuation": "...", "payoff": '
    '"...", "opportunityCost": "<what the competing move gains instead>"}, each in general terms; leave out a step '
    'that is not part of it. A conditional, unproven sequence is still a valid strategy: it is stored as provisional. '
    'Compare the rule with the existing strategies first: when one of them already says all of it, use novelty '
    'restatement and link the case; when it adds a trigger, condition, preparation or payoff that they lack, say '
    'which in novelty.novelElement. The rule is stored only with a propose-strategy or a refine that also gives '
    '"revisedSummary". If a fact that no current tool measures decides whether one link of the rule holds, set '
    '"missingMeasurement" to {"need": "<what to measure>", "why": "<how it decides the rule>", "actionId": <int or '
    'null>}; it goes to the Tool Author as a request for that link, not for proof of the whole plan. '
    '`verifierChecks` in the packet lists the engine checks of '
    'strategy mechanics with their result for the compared moves. Add "verifier": "<its id>" only when that claim IS '
    'the mechanics of this strategy, otherwise "verifier": null: the strategy is then kept as a hypothesis. Never '
    'describe unverified, conditional or contradicted mechanics as established. Leave "strategyGenerator" out when '
    'nothing general follows.'
)
# Hard prerequisites: only necessary conditions on engine facts. Kept in its own constant so the fact list
# follows ``prerequisites.FACTS``.
PREREQUISITE_TASK = (
    'Add "prerequisites": [{"fact": "<name>", "min": <int>} or {"fact": "<name>", "max": <int>}, ...] only for '
    'conditions WITHOUT which the trigger cannot hold on any board (for example a rule about two disco balls needs '
    '{"fact": "discoBalls", "min": 2}); use {"anyOf": [...]} for alternatives, and [] when there are none. Never '
    'put an uncertain opportunity, refill or pace judgement here: those stay in the rule. Facts: '
    + prerequisites.fact_guide() + '.'
)
GENERATOR_TASK += ' ' + PREREQUISITE_TASK
# A human's explicit trade-off is the strategy's evidence: it is kept verbatim in size (stored with the case,
# ``strategies.clean_tradeoff``) and the rule must cover it, never be narrowed to a safe-credit boundary it crosses.
TRADEOFF_TASK = (
    'When a human reason prefers its move over a competing one, add "tradeoff": {"opportunity": "<what the chosen '
    'move makes, opens or keeps>", "competing": "<the actual rejected action and its measured gain from the '
    'packet>", "judgement": "<the human\'s stated reason, close to their words>", "override": "<what they say would '
    'change the choice, or null>"}. The rule must cover that case: never state the alternative as smaller or weaker '
    'than the one the human rejected, and never add a boundary their own case crosses. A refine keeps the existing '
    'rule\'s triggers and human trade-offs and adds the new one; its prerequisites are only those every trigger needs.'
)
GENERATOR_TASK += ' ' + TRADEOFF_TASK


def _texts(value):
    value = [value] if isinstance(value, str) else value if isinstance(value, list) else []
    return [v.strip()[:MAX_ITEM_CHARS] for v in value if isinstance(v, str) and v.strip()][:MAX_ITEMS]


def parse(value):
    """The bounded generator part, or None when the reply has none. Idempotent; never raises.

    ``problem`` is set (and no rule is used) when the rule is incomplete or has no
    observed facts or hypothesis to keep apart.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        return {'problem': 'strategyGenerator must be an object.'}
    name, hypothesis = value.get('name'), value.get('hypothesis')
    out = {k: value[k].strip()[:MAX_ITEM_CHARS] for k in RULE_FIELDS if isinstance(value.get(k), str)}
    out.update(name=name.strip()[:80] if isinstance(name, str) else '',
               observedFacts=_texts(value.get('observedFacts')),
               hypothesis=hypothesis.strip()[:600] if isinstance(hypothesis, str) else '',
               otherExplanations=_texts(value.get('otherExplanations')),
               verifier=verifiers.known(value.get('verifier')),
               sequence=clean_sequence(value.get('sequence')),
               missingMeasurement=clean_measurement(value.get('missingMeasurement')))
    hard, hard_problem = prerequisites.from_generator(value.get('prerequisites'))
    if hard_problem is None and isinstance(value.get('prerequisiteProblem'), str):  # keeps parse idempotent
        hard_problem = value['prerequisiteProblem'][:MAX_ITEM_CHARS]
    if hard is not None:
        out['prerequisites'] = hard
    if hard_problem:
        out['prerequisiteProblem'] = hard_problem
    tradeoff = clean_tradeoff(value.get('tradeoff'))
    if tradeoff:
        out['tradeoff'] = tradeoff
    missing =[k for k in RULE_FIELDS if not out.get(k)] + [k for k in ('name', 'observedFacts', 'hypothesis')
                                                            if not out[k]]
    if missing:
        out['problem'] = f'Incomplete strategy: {", ".join(missing)} missing. Kept as a note; no rule is used.'
    return out


def apply_to_proposal(proposal, generated):
    """Attach a complete rule to a proposal whose own text will be stored; anything else is unchanged.

    A human ``tradeoff`` is evidence, not rule text: it is attached for any edit kind
    (training stores it only for human cases), even when the rule part is incomplete.
    """
    if generated and generated.get('tradeoff'):
        proposal['tradeoff'] = generated['tradeoff']
    if not generated or generated.get('problem'):
        return proposal
    if proposal['kind'] == 'propose-strategy' or (proposal['kind'] == 'refine' and proposal.get('revisedSummary')):
        proposal.update(rule=clean_rule(generated), strategyName=generated['name'])
        if generated['verifier']:
            proposal['verifier'] = generated['verifier']
        if generated.get('sequence'):  # parts parsed before sequences existed have none
            proposal['sequence'] = generated['sequence']
        if generated.get('prerequisites') is not None:  # parts parsed before prerequisites existed have none
            proposal['prerequisites'] = generated['prerequisites']
    return proposal


def link(review, evidence, env):
    """Tie the generator's measurement request to the reviewed board and action (in place).

    A complete new strategy that names neither a verifier nor a measurement gets a
    request for one, so the Tool Author hears about every unverified mechanic.
    """
    generated = review.get(KEY)
    if generated and not generated.get('problem') and review['proposal']['kind'] == 'propose-strategy' \
            and not generated.get('verifier') and not generated.get('missingMeasurement'):
        sequence = generated.get('sequence') or {}
        first = next((sequence[k] for k in ('blocker', 'preparation', 'continuation') if sequence.get(k)), None)
        need = (f'Whether a move achieves the measurable step "{first}" of the strategy (one link, not the whole plan)'
                if first else
                f'Whether a move meets "{generated["trigger"]}" and then has the effect "{generated["benefit"]}"')
        generated['missingMeasurement'] = clean_measurement({
            'need': need,
            'why': f'No engine check covers the strategy "{generated["name"]}", so it stays an unverified hypothesis.'})
    if generated and generated.get('missingMeasurement'):
        generated['missingMeasurement'] = policy.link_measurement(generated['missingMeasurement'], evidence,
                                                                  policy.board_fingerprint(env))
    return review


def provenance(case):
    """Where a strategy change came from, read from the reviewed case record."""
    source = case.get('provenance') or {}
    human = source.get('actor') in states.HUMAN_ACTORS or 'human' in str(source.get('source') or '')
    original = case.get('rationale') or {}
    return {'origin': 'human' if human else 'self-play',
            'reason': 'stated' if human and original.get('original') else 'inferred',
            **{k: source[k] for k in ('source', 'episode', 'log', 'step', 'level', 'stateFingerprint')
               if source.get(k) is not None}}
