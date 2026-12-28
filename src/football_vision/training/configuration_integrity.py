"""Strict comparisons across JSON save/load without confusing numeric object keys."""

import json


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Configuration contains colliding JSON object key: {key}")
        result[key] = value
    return result


def canonical_json_configuration(value):
    """Normalize only JSON representation; preserve scalar types, values and list order."""
    normalized = json.loads(json.dumps(value, allow_nan=False), object_pairs_hook=_unique_object)
    return json.dumps(normalized, allow_nan=False, sort_keys=True, separators=(",", ":"))


def json_configuration_matches(actual, saved):
    return canonical_json_configuration(actual) == canonical_json_configuration(saved)
