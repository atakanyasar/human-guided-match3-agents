"""LLM strategy agent (v1) policy.

Two clearly separated paths:

``recommend_llm_v1`` (evaluation / snapshot path)
    Deterministic and cheap. Runs the read-only tools, ranks candidates by a
    transparent evidence score and returns a recommendation. It consults the
    explicit-decision cache READ-ONLY: if a model decision already exists for
    this exact state/config it is surfaced; otherwise the top evidence candidate
    is the fallback and ``llmDecisionPending`` is true. This path NEVER calls the
    model and NEVER simulates, so frequent server snapshots stay free and safe.

``decide`` (explicit invocation path)
    Builds the prompt, calls the Codex CLI once, validates the chosen move is a
    legal offered candidate, records the decision in the cache and returns a full
    decision record with timings and provenance. Used by the CLI runner and the
    explicit server endpoint, not by snapshots.
"""
import random
from pathlib import Path

from ..helpers import Match3Features, HELPER_API_VERSION
from ..config import load_parameters as _load_parameters, parameter_hash
from . import tools, detectors, decision_cache
from .memory import StrategyMemory
from .model import CodexModel

POLICY_ID = 'llm-strategy-v1'
DESCRIPTION = ('LLM selects among read-only tool evidence; strategy memory and '
               'detectors expose opportunities. Evaluation is deterministic and '
               'cache-backed with no model call per snapshot and no simulation.')

RULES_DIGEST = (
    'Match-3. Match 3+ to clear tiles; 4-line makes a rocket, 2x2 a propeller, '
    'T/L a TNT, 5-line a disco ball. Specials are colourless. Swapping/tapping a '
    'special activates it; swapping two specials combines them (disco+special is '
    'strongest). A direct blast damages obstacles on covered cells; matches damage '
    'adjacent obstacles. Finish obstacle layers to score obstacle goals. Refills '
    'and random propeller targets are unknown.'
)


def load_parameters():
    detectors.require_ready()  # selecting this agent with a broken approved detector fails here, not at import
    return _load_parameters(Path(__file__).with_name('parameters.json'))


def _memory():
    return StrategyMemory.load()


def _ranking(evidence, parameters):
    """Deterministic evidence ranking with reproducible seeded tie-breaking."""
    rng = random.Random(evidence['tieBreakSeed'])
    rows = []
    for index, row in enumerate(evidence['rows']):
        rows.append({'action': row['action'], 'score': row['score'],
                     'contributions': row['contributions'],
                     'features': {'detectors': row['detectors']},
                     'randomScore': rng.random(), 'candidate': index in set(evidence['candidateOrder'])})
    rows.sort(key=lambda r: (r['score'], r['randomScore']), reverse=True)
    return rows


def _fingerprints(environment, parameters, model_config, memory):
    tool_fp, memory_fp = tools.fingerprint(), memory.fingerprint()
    key = decision_cache.state_fingerprint(environment, parameters, model_config, tool_fp, memory_fp)
    return tool_fp, memory_fp, detectors.fingerprint(), key


def recommend_llm_v1(environment, parameters=None, *, model_config=None):
    parameters = load_parameters() if parameters is None else parameters
    evidence = tools.collect(environment, parameters)
    memory = _memory()
    model_config = model_config or CodexModel().config()
    tool_fp, memory_fp, detector_fp, key = _fingerprints(environment, parameters, model_config, memory)
    rows = _ranking(evidence, parameters)
    legal = evidence['_legalActions']
    cached = decision_cache.get(key)
    decision_source = 'evidence-fallback'
    pending = True
    preferred = rows[0]['action'] if rows else None
    llm = None
    if cached and cached['action'] in legal:
        preferred = cached['action']
        decision_source = 'llm'
        pending = False
        llm = {'strategy': cached['strategy'], 'rationale': cached['rationale'],
               'model': cached['model'], 'proposedStrategy': cached.get('proposedStrategy')}
    return {
        'id': POLICY_ID,
        'description': DESCRIPTION,
        'parameters': parameters,
        'parameterHash': parameter_hash(parameters),
        'helperApiVersion': HELPER_API_VERSION,
        'strategyIds': [term['id'] for term in rows[0]['contributions']] if rows else [],
        'board': evidence['board'],
        'setupAnalysis': evidence['setupStatistics'],
        'modelConfig': model_config,
        'toolFingerprint': tool_fp,
        'detectorFingerprint': detector_fp,
        'memoryFingerprint': memory_fp,
        'stateFingerprint': key,
        'decisionSource': decision_source,
        'llmDecisionPending': pending,
        'llmDecision': llm,
        'ranking': rows,
        'preferredAction': preferred,
    }


def build_prompt(environment, parameters=None, *, model_config=None):
    """Expose the exact evidence, applicable strategies and prompt without a call."""
    from . import prompt as prompt_module
    parameters = load_parameters() if parameters is None else parameters
    evidence = tools.collect(environment, parameters)
    memory = _memory()
    strategies = memory.applicable(evidence)
    text = prompt_module.build(evidence, strategies, RULES_DIGEST)
    return {'evidence': evidence, 'strategies': strategies, 'prompt': text, 'memory': memory}


def decide(environment, parameters=None, *, model=None, model_config=None, record=True):
    """Call the model once and return a validated, cached decision record.

    Raises ``model.ModelError`` (recoverable) on transport/model failure and
    ``ValueError`` on malformed/illegal model output; the game is not advanced.
    """
    from . import prompt as prompt_module
    parameters = load_parameters() if parameters is None else parameters
    model = model or CodexModel()
    model_config = model_config or model.config()
    built = build_prompt(environment, parameters, model_config=model_config)
    evidence, strategies, text, memory = (built['evidence'], built['strategies'],
                                          built['prompt'], built['memory'])
    candidate_indices = set(evidence['candidateOrder'])
    if not candidate_indices:
        raise ValueError('No legal candidate move to decide.')
    strategy_ids = {s['id'] for s in strategies} | {'other'}
    completion = model.decide(text)
    choice = prompt_module.parse(completion['text'], candidate_indices, strategy_ids)
    action = evidence['rows'][choice['actionIndex']]['action']
    if action not in evidence['_legalActions']:
        raise ValueError('Model chose an action that is not legal.')
    tool_fp, memory_fp, detector_fp, key = _fingerprints(environment, parameters, model_config, memory)
    decision = {
        'action': action, 'decisionSource': 'llm', 'strategy': choice['strategy'],
        'proposedStrategy': choice['proposedStrategy'], 'rationale': choice['rationale'],
        'model': completion['model'], 'modelConfig': model_config,
        'durationMs': completion['durationMs'], 'cliDurationMs': completion.get('cliDurationMs'),
        'costUsd': completion.get('costUsd'), 'policyId': POLICY_ID,
        'toolFingerprint': tool_fp, 'memoryFingerprint': memory_fp,
        'detectorFingerprint': detector_fp, 'stateFingerprint': key,
        'candidateCount': len(candidate_indices), 'board': evidence['board'],
        'prompt': text, 'rawText': completion['text'],
    }
    if record:
        decision_cache.put(key, decision)
    return decision
