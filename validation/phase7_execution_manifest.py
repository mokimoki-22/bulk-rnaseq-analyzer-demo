"""Validate declared Phase 7 manifest hashes without reading any files.

This checks declaration syntax and association, not file existence or contents.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import re

from validation.phase7_protocol import (
    Phase7ProtocolValidationError,
    ProtocolIssue,
    ValidatedPhase7Protocol,
    validate_phase7_protocol,
)

_ID = re.compile(r'^[A-Za-z][A-Za-z0-9_.-]{0,63}$')
_SHA = re.compile(r'^[0-9a-f]{64}$')
_VERSION = 'phase7_execution_manifest_v1'


class Phase7ExecutionManifestValidationError(ValueError):
    def __init__(self, issues):
        self.issues = tuple(sorted(set(issues), key=lambda item: (item.path, item.code, item.message)))
        super().__init__('Invalid Phase 7 execution manifest')


@dataclass(frozen=True)
class ValidatedPhase7ExecutionManifest:
    canonical_json: str
    sha256: str
    protocol_sha256: str

    def as_dict(self):
        return json.loads(self.canonical_json)


def _issue(code, path):
    return ProtocolIssue(code, path, 'Field does not satisfy the execution manifest contract.')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError('Non-JSON numeric constant')


def _revalidate_protocol(protocol):
    if isinstance(protocol, ValidatedPhase7Protocol):
        if type(protocol) is not ValidatedPhase7Protocol or not isinstance(protocol.canonical_json, str):
            raise Phase7ExecutionManifestValidationError([_issue('invalid_protocol_representation', '/protocol')])
        try:
            protocol = json.loads(protocol.canonical_json, object_pairs_hook=_unique_object,
                                  parse_constant=_invalid_constant)
        except (ValueError, TypeError, RecursionError):
            raise Phase7ExecutionManifestValidationError([_issue('invalid_protocol_representation', '/protocol')]) from None
        if not isinstance(protocol, Mapping):
            raise Phase7ExecutionManifestValidationError([_issue('invalid_protocol_representation', '/protocol')])
    # JSON object keys must be strings. Guard P7.3's error-path construction
    # before passing arbitrary Mapping implementations to its validator.
    pending = [(protocol, '')]
    visited = set()
    while pending:
        value, path = pending.pop()
        if isinstance(value, (Mapping, list)):
            if id(value) in visited:
                continue
            visited.add(id(value))
        if isinstance(value, Mapping):
            for key, child in value.items():
                if not isinstance(key, str):
                    raise Phase7ProtocolValidationError([_issue('invalid_type', path)])
                escaped = key.replace('~', '~0').replace('/', '~1')
                pending.append((child, path + '/' + escaped))
        elif isinstance(value, list):
            pending.extend((child, path + '/' + str(index)) for index, child in enumerate(value))
    return validate_phase7_protocol(protocol)


def validate_phase7_execution_manifest(manifest: Mapping[str, object],
                                       protocol: Mapping[str, object] | ValidatedPhase7Protocol) -> ValidatedPhase7ExecutionManifest:
    """Revalidate protocol and compare the manifest's declared hashes and IDs.

    No artifact data is read or verified. Invalid protocols raise the P7.3
    exception; invalid manifests raise Phase7ExecutionManifestValidationError.
    """
    validated = _revalidate_protocol(protocol)
    expected_ids = [item['logical_id'] for item in validated.as_dict()['expected_outputs']]
    issues = []

    def add(code, path):
        issues.append(_issue(code, path))

    def field_path(path, key):
        return path + '/' + str(key).replace('~', '~0').replace('/', '~1')

    def object_fields(value, keys, path):
        if not isinstance(value, Mapping):
            add('invalid_root_type' if not path else 'invalid_type', path)
            return {}
        string_keys = {key for key in value if isinstance(key, str)}
        if len(string_keys) != len(value):
            add('invalid_type', path)
        for key in sorted(keys - string_keys):
            add('missing_key', field_path(path, key))
        for key in sorted(string_keys - keys):
            add('unknown_key', field_path(path, key))
        return value

    def sha(value, path):
        if not isinstance(value, str):
            add('invalid_type', path)
            return False
        if not _SHA.fullmatch(value):
            add('invalid_sha256', path)
            return False
        return True

    protocol_v2 = validated.as_dict()['schema_version'] == 2
    keys = {'schema_version', 'protocol_sha256', 'outputs'}
    if protocol_v2:
        keys.add('replicate_warnings')
    root = object_fields(manifest, keys, '')
    if not isinstance(root.get('schema_version'), str):
        add('invalid_type', '/schema_version')
    elif root['schema_version'] != ('phase7_execution_manifest_v2' if protocol_v2 else _VERSION):
        add('invalid_value', '/schema_version')
    if protocol_v2:
        try:
            warnings_json = json.dumps(root.get('replicate_warnings'), sort_keys=True, separators=(',', ':'), allow_nan=False)
            expected_warnings_json = json.dumps(validated.replicate_warnings, sort_keys=True, separators=(',', ':'), allow_nan=False)
        except (TypeError, ValueError, RecursionError):
            warnings_json, expected_warnings_json = None, ''
        if warnings_json != expected_warnings_json:
            add('replicate_warnings_mismatch', '/replicate_warnings')
    digest = root.get('protocol_sha256')
    if sha(digest, '/protocol_sha256') and digest != validated.sha256:
        add('protocol_sha256_mismatch', '/protocol_sha256')
    outputs = root.get('outputs')
    if not isinstance(outputs, list):
        add('invalid_type', '/outputs')
        outputs = []
    output_ids = []
    plain_outputs = []
    for index, value in enumerate(outputs):
        path = f'/outputs/{index}'
        output = object_fields(value, {'logical_id', 'sha256'}, path)
        output_id = output.get('logical_id')
        if not isinstance(output_id, str):
            add('invalid_type', path + '/logical_id')
        elif not _ID.fullmatch(output_id):
            add('invalid_output_id', path + '/logical_id')
        else:
            output_ids.append(output_id)
            if output_id not in expected_ids:
                add('unexpected_output', path + '/logical_id')
        sha(output.get('sha256'), path + '/sha256')
        plain_outputs.append({'logical_id': output_id, 'sha256': output.get('sha256')})
    if len(output_ids) != len(set(output_ids)):
        add('duplicate_value', '/outputs')
    if set(expected_ids) - set(output_ids):
        add('missing_expected_output', '/outputs')
    if len(output_ids) == len(expected_ids) and set(output_ids) == set(expected_ids) and output_ids != expected_ids:
        add('not_canonical_order', '/outputs')
    if issues:
        raise Phase7ExecutionManifestValidationError(issues)
    clean = {'schema_version': root['schema_version'], 'protocol_sha256': digest, 'outputs': plain_outputs}
    if protocol_v2:
        clean['replicate_warnings'] = validated.replicate_warnings
    canonical = json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return ValidatedPhase7ExecutionManifest(canonical, hashlib.sha256(canonical.encode('utf-8')).hexdigest(), validated.sha256)
