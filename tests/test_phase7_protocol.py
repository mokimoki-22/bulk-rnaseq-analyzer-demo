import copy
from collections import UserDict
import json
from pathlib import Path

import pytest

from validation.phase7_protocol import Phase7ProtocolValidationError, validate_phase7_protocol


KINDS = ('nearest_peak_candidates_csv', 'nearest_only_edges_csv', 'full_brim_gene_summary_csv',
         'nearest_only_gene_summary_csv', 'peak_mapping_comparison_csv', 'gene_comparison_csv',
         'all_class_crosstab_csv', 'tested_class_crosstab_csv', 'not_tested_involved_crosstab_csv',
         'not_in_rna_results_involved_crosstab_csv', 'class_jaccard_csv', 'comparison_summary_json',
         'fixture_manifest_json', 'anchor_evidence_csv')


def synthetic_protocol():
    contrast = {'reference': 'control', 'test': 'treated'}
    roles = ('rna_counts', 'rna_metadata', 'atac_counts', 'atac_metadata', 'reference_annotation')
    inputs = [{'logical_id': role, 'role': role, 'format': 'csv', 'sha256': 'a' * 64} for role in roles]
    pairs = [{'pair_id': f'p{i}', 'rna_input_id': 'rna_counts', 'rna_sample_id': f'r{i}',
              'atac_input_id': 'atac_counts', 'atac_sample_id': f'a{i}',
              'group': 'control' if i < 3 else 'treated'} for i in range(6)]
    outputs = [{'logical_id': f'output{i:02}', 'artifact_kind': kind,
                'contract_version': ('phase7_fixture_manifest_v1' if i == 12 else
                                     'phase7_anchor_evidence_v1' if i == 13 else
                                     'phase7_nearest_comparison_v1')} for i, kind in enumerate(KINDS)]
    return {'schema_version': 1, 'case_id': 'synthetic_case',
            'study': {'paper_identifiers': {'doi': '10.1234/synthetic', 'pmid': None}, 'accession': 'synthetic',
                      'dataset_version': 'v1', 'source_url': 'https://example.org/source'},
            'rights': {'source_use_status': 'verified', 'redistribution_status': 'not_authorized',
                       'metadata_human_review': 'confirmed', 'license_human_review': 'confirmed',
                       'user_local_processing_authorization': 'authorized', 'license_label': 'synthetic',
                       'license_url': 'https://example.org/license'},
            'inputs': inputs, 'genome': {'species': 'human', 'build': 'hg38', 'reference_release': 'v1', 'reference_sha256': 'a' * 64},
            'gene_id_contract': {'rna_gene_id_type': 'gene_id', 'reference_gene_id_type': 'gene_id', 'matching_rule': 'exact', 'transform': 'none'},
            'coordinate_contract': {'input_coordinate_system': 'zero_based_half_open', 'analysis_coordinate_system': 'zero_based_half_open',
                                    'input_chromosome_style': 'chr_prefixed', 'analysis_chromosome_style': 'chr_prefixed',
                                    'coordinate_transform': 'none', 'chromosome_transform': 'none'},
            'analysis': {'primary_contrast': dict(contrast), 'rna_contrast': dict(contrast), 'atac_contrast': dict(contrast),
                         'rna_lfc_inverted': False, 'atac_lfc_inverted': False,
                         'transform_log': {'rna': [{'operation': 'none'}], 'atac': [{'operation': 'none'}]},
                         'thresholds': {'rna_padj': 0.05, 'rna_lfc': 1, 'atac_padj': 0.05, 'atac_lfc': 1},
                         'mapping': {'promoter_upstream': 2000, 'promoter_downstream': 500, 'nearest_max_distance': 100000}},
            'sample_pairs': pairs, 'fixture_selection': {'selection_rule': 'explicit_predeclared_ids', 'selection_uses_results': False,
                    'sample_pair_ids': [p['pair_id'] for p in pairs], 'rna_gene_ids': ['gene1'], 'atac_peak_ids': ['peak1']},
            'anchors': [{'anchor_id': 'a1', 'kind': 'rna_gene', 'gene_id': 'gene1', 'peak_id': None, 'expected_direction': 'up',
                         'evidence_location': {'figure_or_table': 'Figure 1', 'locator': 'Panel A'}, 'directly_reported': True},
                        {'anchor_id': 'a2', 'kind': 'atac_peak_gene', 'gene_id': 'gene1', 'peak_id': 'peak1', 'expected_direction': 'opening',
                         'evidence_location': {'figure_or_table': 'Figure 2', 'locator': 'Panel B'}, 'directly_reported': True}],
            'expected_outputs': outputs}


def issues(value):
    with pytest.raises(Phase7ProtocolValidationError) as result:
        validate_phase7_protocol(value)
    return result.value.issues


def test_valid_is_deterministic_and_does_not_mutate():
    value = synthetic_protocol()
    original = copy.deepcopy(value)
    result = validate_phase7_protocol(value)
    assert result == validate_phase7_protocol(copy.deepcopy(value))
    assert value == original
    result.as_dict()['case_id'] = 'changed'
    assert result.as_dict() == original


def test_actual_template_is_not_a_valid_case():
    path = Path(__file__).resolve().parents[1] / 'docs' / 'phase7_case_protocol_template.json'
    assert 'placeholder_value' in {i.code for i in issues(json.loads(path.read_text(encoding='utf-8')))}


@pytest.mark.parametrize('mutate,code', [
    (lambda p: p.update(schema_version=2), 'invalid_value'),
    (lambda p: p.update(extra='bad'), 'unknown_key'),
    (lambda p: p['rights'].update(source_use_status='unverified'), 'rights_unverified'),
    (lambda p: p['study'].update(source_url='https://name:secret@example.org/a'), 'invalid_https_url'),
    (lambda p: p['genome'].update(reference_sha256='b' * 64), 'invalid_reference_contract'),
    (lambda p: p['analysis']['rna_contrast'].update(reference='treated', test='control'), 'contrast_mismatch'),
    (lambda p: p['analysis']['mapping'].update(nearest_max_distance=4), 'invalid_mapping_contract'),
    (lambda p: p['sample_pairs'][1].update(rna_sample_id='r0'), 'duplicate_value'),
    (lambda p: p['fixture_selection'].update(selection_uses_results=True), 'invalid_selection'),
    (lambda p: p['anchors'].pop(), 'invalid_anchor'),
    (lambda p: p['expected_outputs'][0].update(sha256='a' * 64), 'forbidden_output_hash'),
    (lambda p: p['coordinate_contract'].update(chromosome_transform='add_chr_prefix'), 'invalid_coordinate_contract'),
])
def test_rejects_contract_violations(mutate, code):
    value = synthetic_protocol()
    mutate(value)
    found = issues(value)
    assert code in {i.code for i in found}
    assert [(i.path, i.code) for i in found] == sorted((i.path, i.code) for i in found)


def test_non_mapping_root_uses_public_exception():
    assert 'invalid_root_type' in {i.code for i in issues([])}


@pytest.mark.parametrize('section,key', [
    ('coordinate_contract', 'input_coordinate_system'),
    ('coordinate_contract', 'input_chromosome_style'),
    ('analysis', 'primary_contrast'),
    ('rights', 'source_use_status'),
    ('study', 'source_url'),
])
@pytest.mark.parametrize('bad', [None, [], {}, 42])
def test_invalid_field_types_use_public_exception(section, key, bad):
    value = synthetic_protocol()
    value[section][key] = bad
    assert issues(value)


def test_anchor_invalid_kind_uses_public_exception():
    value = synthetic_protocol()
    value['anchors'][0]['kind'] = []
    assert issues(value)


def test_explicit_combined_coordinate_transforms_are_accepted():
    value = synthetic_protocol()
    value['coordinate_contract'].update(input_coordinate_system='one_based_closed',
        input_chromosome_style='unprefixed', coordinate_transform='one_based_closed_to_zero_based_half_open',
        chromosome_transform='add_chr_prefix')
    validate_phase7_protocol(value)


def test_mapping_inputs_and_nested_mapping_are_accepted():
    value = synthetic_protocol()
    value['study'] = UserDict(value['study'])
    assert validate_phase7_protocol(UserDict(value)).as_dict() == value


def test_oversized_threshold_is_reported():
    value = synthetic_protocol()
    value['analysis']['thresholds']['rna_lfc'] = 10 ** 10000
    assert 'invalid_thresholds' in {item.code for item in issues(value)}


@pytest.mark.parametrize('section', ['inputs', 'sample_pairs', 'anchors', 'expected_outputs'])
def test_unsorted_object_lists_are_rejected(section):
    value = synthetic_protocol()
    value[section].reverse()
    assert 'not_canonical_order' in {item.code for item in issues(value)}


def test_unsorted_selected_ids_are_rejected():
    value = synthetic_protocol()
    value['fixture_selection']['sample_pair_ids'].reverse()
    assert 'not_canonical_order' in {item.code for item in issues(value)}


@pytest.mark.parametrize('direction', ['expression_up', 'expression_down', 'motif_enriched', 'motif_depleted'])
def test_directly_reported_tf_directions(direction):
    value = synthetic_protocol()
    tf = copy.deepcopy(value['anchors'][0])
    tf.update(anchor_id='a3', kind='tf', expected_direction=direction)
    value['anchors'].append(tf)
    validate_phase7_protocol(value)
    tf['directly_reported'] = False
    assert 'invalid_anchor' in {item.code for item in issues(value)}


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'version'])
def test_expected_output_contract(change):
    value = synthetic_protocol()
    if change == 'missing':
        value['expected_outputs'].pop()
    elif change == 'duplicate':
        value['expected_outputs'][1]['logical_id'] = value['expected_outputs'][0]['logical_id']
    else:
        value['expected_outputs'][0]['contract_version'] = 'wrong'
    assert issues(value)
