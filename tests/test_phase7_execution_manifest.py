from collections import UserDict
import copy
from dataclasses import replace
import hashlib
import json

import pytest

from test_phase7_protocol import synthetic_protocol
from validation.phase7_execution_manifest import (
    Phase7ExecutionManifestValidationError,
    validate_phase7_execution_manifest,
)
from validation.phase7_protocol import Phase7ProtocolValidationError, validate_phase7_protocol


def make_manifest(protocol):
    return {'schema_version': 'phase7_execution_manifest_v1', 'protocol_sha256': protocol.sha256,
            'outputs': [{'logical_id': item['logical_id'], 'sha256': 'b' * 64}
                        for item in protocol.as_dict()['expected_outputs']]}


def codes(manifest, protocol):
    with pytest.raises(Phase7ExecutionManifestValidationError) as error:
        validate_phase7_execution_manifest(manifest, protocol)
    issues = error.value.issues
    assert [(issue.path, issue.code) for issue in issues] == sorted((issue.path, issue.code) for issue in issues)
    return {(issue.path, issue.code) for issue in issues}


def test_valid_deterministic_and_nonmutating():
    raw = synthetic_protocol()
    protocol = validate_phase7_protocol(raw)
    manifest = make_manifest(protocol)
    original = copy.deepcopy(manifest)
    raw_original = copy.deepcopy(raw)
    first = validate_phase7_execution_manifest(manifest, protocol)
    assert first == validate_phase7_execution_manifest(copy.deepcopy(manifest), UserDict(raw))
    assert first.sha256 == hashlib.sha256(first.canonical_json.encode('utf-8')).hexdigest()
    assert first.protocol_sha256 == protocol.sha256
    first.as_dict()['outputs'][0]['sha256'] = 'modified'
    assert first.as_dict() == original
    assert manifest == original and raw == raw_original


def test_userdict_manifest_and_outputs_are_supported():
    protocol = validate_phase7_protocol(synthetic_protocol())
    manifest = make_manifest(protocol)
    manifest['outputs'] = [UserDict(item) for item in manifest['outputs']]
    validate_phase7_execution_manifest(UserDict(manifest), protocol)


@pytest.mark.parametrize('mutate,expected', [
    (lambda m: m.update(schema_version='v2'), ('/schema_version', 'invalid_value')),
    (lambda m: m.pop('schema_version'), ('/schema_version', 'missing_key')),
    (lambda m: m.update(timestamp='today'), ('/timestamp', 'unknown_key')),
    (lambda m: m.update(path='local'), ('/path', 'unknown_key')),
    (lambda m: m.update(host='host'), ('/host', 'unknown_key')),
    (lambda m: m.update(sha256='b' * 64), ('/sha256', 'unknown_key')),
    (lambda m: m.update(protocol_sha256='0' * 64), ('/protocol_sha256', 'protocol_sha256_mismatch')),
    (lambda m: m.update(protocol_sha256='A' * 64), ('/protocol_sha256', 'invalid_sha256')),
    (lambda m: m['outputs'].pop(), ('/outputs', 'missing_expected_output')),
    (lambda m: m['outputs'].append({'logical_id': 'extra', 'sha256': 'b' * 64}), ('/outputs/14/logical_id', 'unexpected_output')),
    (lambda m: m['outputs'][1].update(logical_id=m['outputs'][0]['logical_id']), ('/outputs', 'duplicate_value')),
    (lambda m: m['outputs'].reverse(), ('/outputs', 'not_canonical_order')),
    (lambda m: m['outputs'][0].update(sha256='ABC'), ('/outputs/0/sha256', 'invalid_sha256')),
    (lambda m: m['outputs'][0].update(logical_id='../foo'), ('/outputs/0/logical_id', 'invalid_output_id')),
    (lambda m: m['outputs'][0].update(path='local'), ('/outputs/0/path', 'unknown_key')),
])
def test_rejects_invalid_manifests(mutate, expected):
    protocol = validate_phase7_protocol(synthetic_protocol())
    manifest = make_manifest(protocol)
    mutate(manifest)
    assert expected in codes(manifest, protocol)


@pytest.mark.parametrize('bad', [None, [], 42, True, 'text', pytest.param(10 ** 10000, id='huge_integer')])
def test_non_mapping_manifest_uses_dedicated_error(bad):
    protocol = validate_phase7_protocol(synthetic_protocol())
    assert ('', 'invalid_root_type') in codes(bad, protocol)


@pytest.mark.parametrize('bad', [None, [], {}, 42, True, pytest.param(10 ** 10000, id='huge_integer')])
def test_non_string_hash_rejected(bad):
    protocol = validate_phase7_protocol(synthetic_protocol())
    manifest = make_manifest(protocol)
    manifest['outputs'][0]['sha256'] = bad
    assert ('/outputs/0/sha256', 'invalid_type') in codes(manifest, protocol)


def test_forged_hash_is_ignored_and_valid_noncanonical_json_is_revalidated():
    protocol = validate_phase7_protocol(synthetic_protocol())
    manifest = make_manifest(protocol)
    forged = replace(protocol, sha256='0' * 64, canonical_json=json.dumps(protocol.as_dict(), indent=2))
    assert validate_phase7_execution_manifest(manifest, forged).protocol_sha256 == protocol.sha256
    manifest['protocol_sha256'] = '0' * 64
    assert ('/protocol_sha256', 'protocol_sha256_mismatch') in codes(manifest, forged)


@pytest.mark.parametrize('bad', [None, 5, '{bad', '{"x":1,"x":2}', '[]', '{"x": NaN}'])
def test_invalid_protocol_container_is_rejected(bad):
    protocol = validate_phase7_protocol(synthetic_protocol())
    manifest = make_manifest(protocol)
    assert ('/protocol', 'invalid_protocol_representation') in codes(manifest, replace(protocol, canonical_json=bad))


def test_semantically_invalid_forged_protocol_raises_protocol_error():
    protocol = validate_phase7_protocol(synthetic_protocol())
    value = protocol.as_dict()
    value['rights']['source_use_status'] = 'unverified'
    with pytest.raises(Phase7ProtocolValidationError):
        validate_phase7_execution_manifest(make_manifest(protocol), replace(protocol, canonical_json=json.dumps(value)))


def test_protocol_subclass_is_not_trusted():
    protocol = validate_phase7_protocol(synthetic_protocol())
    class Forged(type(protocol)):
        pass
    forged = Forged(protocol.canonical_json, protocol.sha256)
    assert ('/protocol', 'invalid_protocol_representation') in codes(make_manifest(protocol), forged)


def test_non_string_mapping_keys_use_stable_validation_error():
    protocol = validate_phase7_protocol(synthetic_protocol())
    manifest = make_manifest(protocol)
    manifest[10 ** 10000] = 'invalid key'
    assert ('', 'invalid_type') in codes(manifest, protocol)


def test_protocol_non_string_keys_use_protocol_validation_error():
    protocol = synthetic_protocol()
    valid = validate_phase7_protocol(protocol)
    protocol[10 ** 10000] = 'invalid key'
    with pytest.raises(Phase7ProtocolValidationError) as error:
        validate_phase7_execution_manifest(make_manifest(valid), protocol)
    assert ('', 'invalid_type') in {(item.path, item.code) for item in error.value.issues}
