"""Offline validation of a pre-execution Phase 7 case protocol.

The recorded human decisions are checked for completeness, not for truth.
No files, external services, or production analysis modules are accessed.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import re
import unicodedata
from urllib.parse import urlsplit


@dataclass(frozen=True)
class ProtocolIssue:
    code: str
    path: str
    message: str


class Phase7ProtocolValidationError(ValueError):
    def __init__(self, issues):
        self.issues = tuple(sorted(set(issues), key=lambda i: (i.path, i.code, i.message)))
        super().__init__('Invalid Phase 7 protocol')


@dataclass(frozen=True)
class ValidatedPhase7Protocol:
    canonical_json: str
    sha256: str

    def as_dict(self):
        return json.loads(self.canonical_json)

    @property
    def replicate_warnings(self):
        """Return warnings derived from the validated protocol, never caller input."""
        data = self.as_dict()
        if data['schema_version'] != 2:
            return []
        pairs = data['sample_pairs']
        by_id = {p['pair_id']: p['group'] for p in pairs}
        selected = data['fixture_selection']['sample_pair_ids']
        groups = sorted((data['analysis']['primary_contrast']['reference'],
                         data['analysis']['primary_contrast']['test']))
        warnings = []
        for scope in ('case', 'fixture'):
            values = [p['group'] for p in pairs] if scope == 'case' else [by_id[x] for x in selected]
            for group in groups:
                count = values.count(group)
                if count < 3:
                    message = ('1 sample cannot establish within-group variability; '
                               'differential testing may be impossible. At least 3 are recommended.'
                               if count == 1 else
                               '2 samples provide limited information on variability; '
                               'at least 3 are recommended.')
                    warnings.append({'code': 'low_replicate_count', 'scope': scope,
                                     'group': group, 'count': count, 'message': message})
        return warnings


_ID = re.compile(r'^[A-Za-z][A-Za-z0-9_.-]{0,63}$')
_DATA_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$')
_SHA = re.compile(r'^[a-f0-9]{64}$')
_DOI = re.compile(r'^10\.[0-9]{4,9}/[-._;()/:a-z0-9]+$')
_PMID = re.compile(r'^[1-9][0-9]{0,8}$')
_ROLES = ('rna_counts', 'rna_metadata', 'atac_counts', 'atac_metadata', 'reference_annotation')
_ARTIFACTS = ('nearest_peak_candidates_csv', 'nearest_only_edges_csv', 'full_brim_gene_summary_csv',
              'nearest_only_gene_summary_csv', 'peak_mapping_comparison_csv', 'gene_comparison_csv',
              'all_class_crosstab_csv', 'tested_class_crosstab_csv', 'not_tested_involved_crosstab_csv',
              'not_in_rna_results_involved_crosstab_csv', 'class_jaccard_csv', 'comparison_summary_json',
              'fixture_manifest_json', 'anchor_evidence_csv')


def validate_phase7_protocol(protocol: Mapping[str, object]) -> ValidatedPhase7Protocol:
    """Validate and return an immutable canonical JSON/hash, or structured issues."""
    issues = []

    def issue(code, path):
        issues.append(ProtocolIssue(code, path, 'Protocol field does not satisfy the required contract.'))

    def ptr(path, key):
        return path + '/' + str(key).replace('~', '~0').replace('/', '~1')

    def obj(value, keys, path):
        if not isinstance(value, Mapping):
            issue('invalid_root_type' if not path else 'invalid_type', path)
            return {}
        for key in sorted(keys - set(value)):
            issue('missing_key', ptr(path, key))
        for key in sorted(set(value) - keys, key=str):
            issue('forbidden_output_hash' if key == 'sha256' and path.startswith('/expected_outputs/') else 'unknown_key', ptr(path, key))
        return value

    def string(value, path, pattern=None):
        if isinstance(value, str) and (value.startswith('__REQUIRED_') or value.strip().lower() in ('', 'tbd', 'todo', 'placeholder')):
            issue('placeholder_value', path)
            return False
        if not isinstance(value, str):
            issue('invalid_type', path)
            return False
        if pattern is not None and not pattern.fullmatch(value):
            issue('invalid_sha256' if pattern is _SHA else 'invalid_identifier', path)
            return False
        return True

    def label(value, path):
        if not string(value, path):
            return False
        if (len(value) > 128 or value != value.strip() or unicodedata.normalize('NFC', value) != value
                or not value[0].isalnum() or '..' in value
                or any(not (c.isalnum() or c in ' _-.') for c in value)):
            issue('invalid_value', path)
            return False
        return True

    def url(value, path):
        if not string(value, path):
            return
        try:
            parsed = urlsplit(value)
            valid = (parsed.scheme == 'https' and parsed.netloc == parsed.netloc.lower()
                     and parsed.hostname and parsed.hostname.isascii() and parsed.port is None
                     and parsed.username is None and parsed.password is None and not parsed.query
                     and not parsed.fragment and re.fullmatch(r'[a-z0-9.-]+', parsed.hostname)
                     and re.fullmatch(r'/[A-Za-z0-9._~/-]*|', parsed.path)
                     and all(segment not in ('.', '..') for segment in parsed.path.split('/')))
        except ValueError:
            valid = False
        if not valid:
            issue('invalid_https_url', path)

    def array(value, path):
        if not isinstance(value, list):
            issue('invalid_type', path)
            return []
        if not value:
            issue('invalid_value', path)
        return value

    def order(values, path, expected=None):
        if len(values) != len(set(values)):
            issue('duplicate_value', path)
        if values != (list(expected) if expected is not None else sorted(values)):
            issue('not_canonical_order', path)

    def literal(value, expected, path, code='invalid_value'):
        if value not in expected:
            issue(code, path)

    keys = {'schema_version', 'case_id', 'study', 'rights', 'inputs', 'genome',
                          'gene_id_contract', 'coordinate_contract', 'analysis', 'sample_pairs',
                          'fixture_selection', 'anchors', 'expected_outputs'}
    v2 = isinstance(protocol, Mapping) and type(protocol.get('schema_version')) is int and protocol.get('schema_version') == 2
    if v2:
        keys.add('replicate_policy')
    root = obj(protocol, keys, '')
    if type(root.get('schema_version')) is not int or root.get('schema_version') not in (1, 2):
        issue('invalid_value', '/schema_version')
    min_replicates = 3
    if v2:
        if 'replicate_policy' not in root:
            issue('invalid_value', '/schema_version')
        policy = obj(root.get('replicate_policy'), {'allow_low_replicates', 'uncertainty_acknowledged', 'reason'}, '/replicate_policy')
        for key in ('allow_low_replicates', 'uncertainty_acknowledged'):
            if type(policy.get(key)) is not bool:
                issue('invalid_type', '/replicate_policy/' + key)
        literal(policy.get('reason'), ('user_chosen_small_sample',), '/replicate_policy/reason')
        if policy.get('allow_low_replicates') is True and policy.get('uncertainty_acknowledged') is not True:
            issue('uncertainty_not_acknowledged', '/replicate_policy/uncertainty_acknowledged')
        if policy.get('allow_low_replicates') is True and policy.get('uncertainty_acknowledged') is True:
            min_replicates = 1
    string(root.get('case_id'), '/case_id', _ID)
    study = obj(root.get('study'), {'paper_identifiers', 'accession', 'dataset_version', 'source_url'}, '/study')
    papers = obj(study.get('paper_identifiers'), {'doi', 'pmid'}, '/study/paper_identifiers')
    if not papers.get('doi') and not papers.get('pmid'):
        issue('invalid_value', '/study/paper_identifiers')
    for key, pattern in [('doi', _DOI), ('pmid', _PMID)]:
        if papers.get(key) is not None:
            string(papers.get(key), '/study/paper_identifiers/' + key, pattern)
    for key in ('accession', 'dataset_version'):
        string(study.get(key), '/study/' + key, _ID)
    url(study.get('source_url'), '/study/source_url')
    rights = obj(root.get('rights'), {'source_use_status', 'redistribution_status', 'metadata_human_review',
                 'license_human_review', 'user_local_processing_authorization', 'license_label', 'license_url'}, '/rights')
    for key, values in {'source_use_status': ('verified',), 'redistribution_status': ('authorized', 'not_authorized'),
                        'metadata_human_review': ('confirmed',), 'license_human_review': ('confirmed',),
                        'user_local_processing_authorization': ('authorized',)}.items():
        literal(rights.get(key), values, '/rights/' + key, 'rights_unverified')
    label(rights.get('license_label'), '/rights/license_label')
    url(rights.get('license_url'), '/rights/license_url')
    inputs = array(root.get('inputs'), '/inputs')
    roles, input_ids, role_ids, reference_hash = [], [], {}, None
    for n, item in enumerate(inputs):
        p = f'/inputs/{n}'
        item = obj(item, {'logical_id', 'role', 'format', 'sha256'}, p)
        ident, role = item.get('logical_id'), item.get('role')
        if string(ident, p + '/logical_id', _ID):
            input_ids.append(ident)
        if isinstance(role, str):
            roles.append(role)
            role_ids[role] = ident
        literal(role, _ROLES, p + '/role')
        literal(item.get('format'), ('csv', 'tsv'), p + '/format')
        string(item.get('sha256'), p + '/sha256', _SHA)
        if role == 'reference_annotation':
            reference_hash = item.get('sha256')
    order(roles, '/inputs', _ROLES)
    if len(input_ids) != len(set(input_ids)):
        issue('duplicate_value', '/inputs')
    genome = obj(root.get('genome'), {'species', 'build', 'reference_release', 'reference_sha256'}, '/genome')
    for key in ('species', 'build', 'reference_release'):
        label(genome.get(key), '/genome/' + key)
    literal(genome.get('build'), ('hg38', 'mm10'), '/genome/build', 'invalid_reference_contract')
    string(genome.get('reference_sha256'), '/genome/reference_sha256', _SHA)
    if genome.get('reference_sha256') != reference_hash:
        issue('invalid_reference_contract', '/genome/reference_sha256')
    gene = obj(root.get('gene_id_contract'), {'rna_gene_id_type', 'reference_gene_id_type', 'matching_rule', 'transform'}, '/gene_id_contract')
    for key, value in {'rna_gene_id_type': 'gene_id', 'reference_gene_id_type': 'gene_id', 'matching_rule': 'exact', 'transform': 'none'}.items():
        literal(gene.get(key), (value,), '/gene_id_contract/' + key, 'invalid_reference_contract')
    coord = obj(root.get('coordinate_contract'), {'input_coordinate_system', 'analysis_coordinate_system', 'input_chromosome_style',
                'analysis_chromosome_style', 'coordinate_transform', 'chromosome_transform'}, '/coordinate_contract')
    expected_coord = {'zero_based_half_open': 'none', 'one_based_closed': 'one_based_closed_to_zero_based_half_open'}
    input_coord = coord.get('input_coordinate_system')
    if (not isinstance(input_coord, str) or input_coord not in expected_coord
            or coord.get('analysis_coordinate_system') != 'zero_based_half_open'
            or coord.get('coordinate_transform') != expected_coord.get(input_coord)):
        issue('invalid_coordinate_contract', '/coordinate_contract/coordinate_transform')
    styles = ('chr_prefixed', 'unprefixed')
    before, after = coord.get('input_chromosome_style'), coord.get('analysis_chromosome_style')
    expected_chr = 'none' if before == after else ('add_chr_prefix' if before == 'unprefixed' else 'remove_chr_prefix')
    if before not in styles or after not in styles or coord.get('chromosome_transform') != expected_chr:
        issue('invalid_coordinate_contract', '/coordinate_contract/chromosome_transform')
    analysis = obj(root.get('analysis'), {'primary_contrast', 'rna_contrast', 'atac_contrast', 'rna_lfc_inverted',
                   'atac_lfc_inverted', 'transform_log', 'thresholds', 'mapping'}, '/analysis')
    contrasts = {}
    for name in ('primary', 'rna', 'atac'):
        path = '/analysis/' + name + '_contrast'
        contrast = obj(analysis.get(name + '_contrast'), {'reference', 'test'}, path)
        for key in ('reference', 'test'):
            label(contrast.get(key), path + '/' + key)
        if contrast.get('reference') == contrast.get('test'):
            issue('contrast_mismatch', path)
        contrasts[name] = contrast
    if contrasts['primary'] != contrasts['rna'] or contrasts['primary'] != contrasts['atac']:
        issue('contrast_mismatch', '/analysis')
    log = obj(analysis.get('transform_log'), {'rna', 'atac'}, '/analysis/transform_log')
    for name in ('rna', 'atac'):
        flag = analysis.get(name + '_lfc_inverted')
        if type(flag) is not bool:
            issue('invalid_type', '/analysis/' + name + '_lfc_inverted')
        operations = log.get(name)
        path = '/analysis/transform_log/' + name
        if not isinstance(operations, list) or len(operations) != 1 or not isinstance(operations[0], Mapping):
            issue('invalid_transform', path)
            continue
        operation = operations[0]
        if flag is False and operation != {'operation': 'none'}:
            issue('invalid_transform', path)
        elif flag is True:
            contrast = contrasts[name]
            expected = {'operation': 'negate_log2_fold_change', 'reason_code': 'source_contrast_reversed',
                        'source_contrast': {'reference': contrast.get('test'), 'test': contrast.get('reference')},
                        'result_contrast': dict(contrast)}
            if operation != expected:
                issue('invalid_transform', path)
    thresholds = obj(analysis.get('thresholds'), {'rna_padj', 'rna_lfc', 'atac_padj', 'atac_lfc'}, '/analysis/thresholds')
    for key in ('rna_padj', 'rna_lfc', 'atac_padj', 'atac_lfc'):
        value = thresholds.get(key)
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except (OverflowError, TypeError):
            finite = False
        if (not finite or value < 0
                or (key.endswith('padj') and value > 1)):
            issue('invalid_thresholds', '/analysis/thresholds/' + key)
    mapping = obj(analysis.get('mapping'), {'promoter_upstream', 'promoter_downstream', 'nearest_max_distance'}, '/analysis/mapping')
    for key, expected in {'promoter_upstream': 2000, 'promoter_downstream': 500, 'nearest_max_distance': 100000}.items():
        if type(mapping.get(key)) is not int or mapping.get(key) != expected:
            issue('invalid_mapping_contract', '/analysis/mapping/' + key)
    pairs = array(root.get('sample_pairs'), '/sample_pairs')
    pair_ids, rna_ids, atac_ids, pair_groups = [], [], [], {}
    for n, value in enumerate(pairs):
        path = f'/sample_pairs/{n}'
        pair = obj(value, {'pair_id', 'rna_input_id', 'rna_sample_id', 'atac_input_id', 'atac_sample_id', 'group'}, path)
        for key, pattern, collection in [('pair_id', _ID, pair_ids), ('rna_sample_id', _DATA_ID, rna_ids),
                                         ('atac_sample_id', _DATA_ID, atac_ids)]:
            if string(pair.get(key), path + '/' + key, pattern):
                collection.append(pair[key])
        for modality in ('rna', 'atac'):
            key = modality + '_input_id'
            string(pair.get(key), path + '/' + key, _ID)
            if pair.get(key) != role_ids.get(modality + '_counts'):
                issue('invalid_pairing', path + '/' + key)
        group = pair.get('group')
        label(group, path + '/group')
        if group not in (contrasts['primary'].get('reference'), contrasts['primary'].get('test')):
            issue('invalid_pairing', path + '/group')
        if isinstance(pair.get('pair_id'), str):
            pair_groups[pair['pair_id']] = group
    order(pair_ids, '/sample_pairs')
    for ids in (rna_ids, atac_ids):
        if len(ids) != len(set(ids)):
            issue('duplicate_value', '/sample_pairs')
    for group in (contrasts['primary'].get('reference'), contrasts['primary'].get('test')):
        if list(pair_groups.values()).count(group) < min_replicates:
            issue('insufficient_group_replicates', '/sample_pairs')
    selection = obj(root.get('fixture_selection'), {'selection_rule', 'selection_uses_results', 'sample_pair_ids',
                    'rna_gene_ids', 'atac_peak_ids'}, '/fixture_selection')
    if selection.get('selection_rule') != 'explicit_predeclared_ids' or selection.get('selection_uses_results') is not False:
        issue('invalid_selection', '/fixture_selection')
    selections = {}
    for key, pattern in [('sample_pair_ids', _ID), ('rna_gene_ids', _DATA_ID), ('atac_peak_ids', _DATA_ID)]:
        path = '/fixture_selection/' + key
        values = array(selection.get(key), path)
        accepted = [v for v in values if string(v, path, pattern)]
        order(accepted, path)
        selections[key] = accepted
    if any(v not in pair_groups for v in selections['sample_pair_ids']):
        issue('invalid_selection', '/fixture_selection/sample_pair_ids')
    for group in (contrasts['primary'].get('reference'), contrasts['primary'].get('test')):
        if sum(pair_groups.get(v) == group for v in selections['sample_pair_ids']) < min_replicates:
            issue('insufficient_group_replicates', '/fixture_selection/sample_pair_ids')
    anchors = array(root.get('anchors'), '/anchors')
    anchor_ids, kinds = [], []
    for n, value in enumerate(anchors):
        path = f'/anchors/{n}'
        anchor = obj(value, {'anchor_id', 'kind', 'gene_id', 'peak_id', 'expected_direction', 'evidence_location', 'directly_reported'}, path)
        if string(anchor.get('anchor_id'), path + '/anchor_id', _ID):
            anchor_ids.append(anchor['anchor_id'])
        kind = anchor.get('kind')
        if isinstance(kind, str):
            kinds.append(kind)
        directions = {'rna_gene': ('up', 'down'), 'atac_peak_gene': ('opening', 'closing'),
                      'tf': ('expression_up', 'expression_down', 'motif_enriched', 'motif_depleted')}
        if not isinstance(kind, str) or kind not in directions or anchor.get('expected_direction') not in directions.get(kind, ()):
            issue('invalid_anchor', path)
        string(anchor.get('gene_id'), path + '/gene_id', _DATA_ID)
        if anchor.get('gene_id') not in selections['rna_gene_ids']:
            issue('invalid_anchor', path + '/gene_id')
        if kind == 'atac_peak_gene':
            string(anchor.get('peak_id'), path + '/peak_id', _DATA_ID)
            if anchor.get('peak_id') not in selections['atac_peak_ids']:
                issue('invalid_anchor', path + '/peak_id')
        elif anchor.get('peak_id') is not None:
            issue('invalid_anchor', path + '/peak_id')
        if type(anchor.get('directly_reported')) is not bool or (kind == 'tf' and anchor.get('directly_reported') is not True):
            issue('invalid_anchor', path + '/directly_reported')
        evidence = obj(anchor.get('evidence_location'), {'figure_or_table', 'locator'}, path + '/evidence_location')
        for key in ('figure_or_table', 'locator'):
            label(evidence.get(key), path + '/evidence_location/' + key)
    order(anchor_ids, '/anchors')
    if 'rna_gene' not in kinds or 'atac_peak_gene' not in kinds:
        issue('invalid_anchor', '/anchors')
    outputs = array(root.get('expected_outputs'), '/expected_outputs')
    output_kinds, output_ids = [], []
    for n, value in enumerate(outputs):
        path = f'/expected_outputs/{n}'
        output = obj(value, {'logical_id', 'artifact_kind', 'contract_version'}, path)
        if string(output.get('logical_id'), path + '/logical_id', _ID):
            output_ids.append(output['logical_id'])
        kind = output.get('artifact_kind')
        if isinstance(kind, str):
            output_kinds.append(kind)
        version = ('phase7_fixture_manifest_v1' if kind == 'fixture_manifest_json' else
                   'phase7_anchor_evidence_v1' if kind == 'anchor_evidence_csv' else 'phase7_nearest_comparison_v1')
        if kind not in _ARTIFACTS or output.get('contract_version') != version:
            issue('invalid_expected_output', path)
    order(output_kinds, '/expected_outputs', _ARTIFACTS)
    if len(output_ids) != len(set(output_ids)):
        issue('duplicate_value', '/expected_outputs')
    if issues:
        raise Phase7ProtocolValidationError(issues)

    def plain(value):
        if isinstance(value, Mapping):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, list):
            return [plain(item) for item in value]
        return value

    canonical = json.dumps(plain(protocol), sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return ValidatedPhase7Protocol(canonical, hashlib.sha256(canonical.encode('utf-8')).hexdigest())
