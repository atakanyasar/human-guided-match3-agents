"""Version-neutral process-local memo of explicit LLM decisions.

The expensive CLI call happens only through an agent's ``decide``. Frequent
snapshot/render paths consult this memo read-only and never trigger a model
call. The key is a fingerprint of the board state, the frozen parameters, the
tool and memory surfaces and the model configuration, so an identical decision
context reuses the identical decision and a changed board or configuration
misses deliberately. This is a narrow LLM-decision memo, not a feature cache.
"""
import hashlib
import json

_CACHE = {}


def state_fingerprint(environment, parameters, model_config, tool_fp, memory_fp):
    body = json.dumps({
        'level': environment.metadata.get('levelId') or environment.metadata.get('id'),
        'version': environment.metadata.get('version'),
        'seed': environment.seed,
        'observation': environment.observe(),
        'parameters': parameters,
        'model': model_config,
        'tools': tool_fp,
        'memory': memory_fp,
    }, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def get(key):
    value = _CACHE.get(key)
    return json.loads(json.dumps(value)) if value is not None else None


def put(key, decision):
    _CACHE[key] = json.loads(json.dumps(decision))


def clear():
    _CACHE.clear()
