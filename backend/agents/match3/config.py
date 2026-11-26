"""Load and validate policy parameters. No gameplay or scoring rules here."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

PARAMETERS_PATH = Path(__file__).parent / 'prior_v1' / 'parameters.json'
REQUIRED_WEIGHTS = {'immediate_clear', 'create_special', 'combine_specials', 'adjacent_crates'}


def validate_parameters(value):
    """Allow new named weights/thresholds; reject malformed or nonfinite values."""
    if not isinstance(value, dict) or set(value) != {'schemaVersion', 'weights', 'thresholds'}:
        raise ValueError('Parameters require schemaVersion, weights and thresholds only.')
    if type(value['schemaVersion']) is not int or value['schemaVersion'] != 1:
        raise ValueError('Unsupported parameter schema version.')
    for section in ('weights', 'thresholds'):
        fields = value[section]
        if not isinstance(fields, dict):
            raise ValueError(f'{section} must be an object.')
        for name, number in fields.items():
            if not isinstance(name, str) or not name or type(number) not in (int, float) or not math.isfinite(number):
                raise ValueError(f'{section}.{name} must be a finite number.')
    missing = REQUIRED_WEIGHTS - value['weights'].keys()
    if missing:
        raise ValueError('Missing weights: ' + ', '.join(sorted(missing)))
    return deepcopy(value)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate parameter key: {key}')
        result[key] = value
    return result


def load_parameters(path=None):
    value = json.loads(Path(path or PARAMETERS_PATH).read_text(encoding='utf8'), object_pairs_hook=_unique_keys)
    return validate_parameters(value)


def parameter_hash(parameters):
    encoded = json.dumps(parameters, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def with_weights(parameters, weights):
    """Validated ephemeral weight overrides for decision inspection."""
    result=validate_parameters(parameters)
    if not isinstance(weights,dict) or any(key not in result['weights'] for key in weights):
        raise ValueError('Expected known weight names.')
    result['weights'].update(weights)
    return validate_parameters(result)
