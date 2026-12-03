import copy
from dataclasses import replace
import json

import pytest
from test_phase7_protocol import synthetic_protocol
from validation.phase7_protocol import Phase7ProtocolValidationError, validate_phase7_protocol
from validation.phase7_execution_manifest import Phase7ExecutionManifestValidationError, validate_phase7_execution_manifest


def make_case(nref, ntest, allowed=True, acknowledged=True):
    p = synthetic_protocol()
    p['schema_version'] = 2
    p['replicate_policy'] = {'allow_low_replicates': allowed, 'uncertainty_acknowledged': acknowledged,
                             'reason': 'user_chosen_small_sample'}
    p['sample_pairs'] = [{'pair_id': f'p{i:02}', 'rna_input_id': 'rna_counts', 'rna_sample_id': f'r{i}',
                          'atac_input_id': 'atac_counts', 'atac_sample_id': f'a{i}',
                          'group': 'control' if i < nref else 'treated'} for i in range(nref + ntest)]
    p['fixture_selection']['sample_pair_ids'] = [x['pair_id'] for x in p['sample_pairs']]
    return p


def manifest(protocol):
    return {'schema_version': 'phase7_execution_manifest_v2', 'protocol_sha256': protocol.sha256,
            'replicate_warnings': protocol.replicate_warnings,
            'outputs': [{'logical_id': item['logical_id'], 'sha256': 'b' * 64}
                        for item in protocol.as_dict()['expected_outputs']]}


@pytest.mark.parametrize('nref,ntest,count', [(1, 1, 4), (1, 3, 2), (2, 2, 4), (2, 4, 2), (3, 3, 0)])
def test_v2_low_counts_are_accepted_and_warn(nref, ntest, count):
    original = make_case(nref, ntest)
    p = validate_phase7_protocol(original)
    assert len(p.replicate_warnings) == count
    assert p == validate_phase7_protocol(copy.deepcopy(original))
    assert {w['count'] for w in p.replicate_warnings} <= {1, 2}
    for warning in p.replicate_warnings:
        assert '3 are recommended' in warning['message']
        if warning['count'] == 1:
            assert 'variability' in warning['message'] and 'impossible' in warning['message']
    result = validate_phase7_execution_manifest(manifest(p), p)
    assert result.as_dict()['replicate_warnings'] == p.replicate_warnings


@pytest.mark.parametrize('nref,ntest', [(0, 1), (1, 0), (0, 3)])
def test_zero_group_rejected(nref, ntest):
    with pytest.raises(Phase7ProtocolValidationError):
        validate_phase7_protocol(make_case(nref, ntest))


def test_v1_still_rejects_less_than_three():
    p = make_case(2, 3)
    p['schema_version'] = 1
    del p['replicate_policy']
    with pytest.raises(Phase7ProtocolValidationError) as e:
        validate_phase7_protocol(p)
    assert any(i.code == 'insufficient_group_replicates' for i in e.value.issues)


@pytest.mark.parametrize('changes', [{'allow_low_replicates': False}, {'uncertainty_acknowledged': False},
                                      {'allow_low_replicates': 1}, {'uncertainty_acknowledged': 1},
                                      {'reason': 'invented'}, {'unexpected': True}])
def test_invalid_optin_cannot_enable_low_counts(changes):
    p = make_case(1, 3)
    p['replicate_policy'].update(changes)
    with pytest.raises(Phase7ProtocolValidationError):
        validate_phase7_protocol(p)


def test_false_policy_preserves_three_sample_minimum():
    p = make_case(3, 3, allowed=False, acknowledged=False)
    assert validate_phase7_protocol(p).replicate_warnings == []
    with pytest.raises(Phase7ProtocolValidationError):
        validate_phase7_protocol(make_case(2, 3, allowed=False, acknowledged=False))


def test_fixture_count_has_separate_warning():
    p = make_case(3, 3)
    p['fixture_selection']['sample_pair_ids'].remove('p00')
    warnings = validate_phase7_protocol(p).replicate_warnings
    assert [(w['scope'], w['group'], w['count']) for w in warnings] == [('fixture', 'control', 2)]


@pytest.mark.parametrize('mutation', ['missing', 'modified', 'extra', 'boolean_count', 'wrong_version'])
def test_manifest_rejects_missing_or_forged_warning(mutation):
    p = validate_phase7_protocol(make_case(1, 3))
    m = manifest(p)
    if mutation == 'missing': del m['replicate_warnings']
    elif mutation == 'modified': m['replicate_warnings'][0]['message'] = 'everything is fine'
    elif mutation == 'extra': m['replicate_warnings'].append(copy.deepcopy(m['replicate_warnings'][0]))
    elif mutation == 'boolean_count': m['replicate_warnings'][0]['count'] = True
    else: m['schema_version'] = 'phase7_execution_manifest_v1'
    with pytest.raises(Phase7ExecutionManifestValidationError):
        validate_phase7_execution_manifest(m, p)


def test_forged_protocol_is_revalidated():
    p = validate_phase7_protocol(make_case(1, 3))
    raw = p.as_dict()
    raw['replicate_policy']['uncertainty_acknowledged'] = False
    forged = replace(p, canonical_json=json.dumps(raw))
    with pytest.raises(Phase7ProtocolValidationError):
        validate_phase7_execution_manifest(manifest(p), forged)
