import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
from test_phase7_nearest_comparator import inputs

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'run_phase7_nearest_comparison.py'
spec = importlib.util.spec_from_file_location('phase7_cli', SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def make_inputs(tmp_path):
    rna, dar, reference, full, settings = inputs()
    settings['gene_id_type'] = 'gene_id'
    settings.update(schema_version=1, promoter_upstream=2000, promoter_downstream=500,
                    rna_contrast={'reference': 'control', 'test': 'treated'},
                    atac_contrast={'reference': 'control', 'test': 'treated'},
                    rna_lfc_inverted=False, atac_lfc_inverted=False,
                    transform_log={'rna': [{'operation': 'none'}], 'atac': [{'operation': 'none'}]})
    for key in ('mapping_methods', 'mapping_evidence_types'):
        full[key + '_json'] = full[key].map(json.dumps)
        full = full.drop(columns=key)
    paths = {}
    for key, frame in [('rna', rna), ('dar', dar), ('reference', reference), ('full_edges', full)]:
        path = tmp_path / (key + '.csv')
        frame.to_csv(path, index=False)
        paths[key] = path
    paths['settings'] = tmp_path / 'settings.json'
    paths['settings'].write_text(json.dumps(settings), encoding='utf-8')
    return paths


def invoke(paths, output):
    args = [sys.executable, str(SCRIPT)]
    for key in ('rna', 'dar', 'reference', 'full_edges', 'settings'):
        args += ['--' + key.replace('_', '-'), str(paths[key])]
    return subprocess.run(args + ['--output-dir', str(output)], text=True, capture_output=True)


def test_cli_is_reproducible_and_markers_validate(tmp_path):
    paths = make_inputs(tmp_path)
    first, second = tmp_path / 'first', tmp_path / 'second'
    for output in (first, second):
        result = invoke(paths, output)
        assert result.returncode == 0, result.stderr
        assert cli.verify_output(output)
    for name in [*cli.FILES.values(), cli.SUMMARY]:
        assert (first / name).read_bytes() == (second / name).read_bytes()
    summary = json.loads((first / cli.SUMMARY).read_text(encoding='utf-8'))
    assert summary['input_sha256']['rna'] == hashlib.sha256(paths['rna'].read_bytes()).hexdigest()
    assert set(summary['artifact_sha256']) == set(cli.FILES.values())
    assert summary['artifact_hash_scope'] == 'all_generated_files_except_comparison_summary_json'
    assert summary['settings']['rna_contrast'] == {'reference': 'control', 'test': 'treated'}
    assert summary['settings']['atac_lfc_inverted'] is False
    genes = pd.read_csv(first / cli.FILES['gene_comparison'])
    assert {'rna_not_tested', 'not_in_rna_results'} <= set(genes['full_brim_comparison_status'])
    assert 'unmapped_under_nearest_only' in set(genes['nearest_only_comparison_status'])
    assert not pd.read_csv(first / cli.FILES['full_gene_summary']).empty


def test_existing_directory_and_invalid_input_are_never_overwritten(tmp_path):
    paths = make_inputs(tmp_path)
    output = tmp_path / 'exists'; output.mkdir(); (output / 'keep.txt').write_text('keep')
    result = invoke(paths, output)
    assert result.returncode != 0 and (output / 'keep.txt').read_text() == 'keep'
    full = pd.read_csv(paths['full_edges'])
    full.loc[0, 'mapping_methods_json'] = "['promoter']"
    full.to_csv(paths['full_edges'], index=False)
    bad_output = tmp_path / 'invalid'
    assert invoke(paths, bad_output).returncode != 0 and not bad_output.exists()
    settings = json.loads(paths['settings'].read_text()); settings['gene_id_type'] = 'gene_symbol'
    paths['settings'].write_text(json.dumps(settings))
    assert invoke(paths, tmp_path / 'bad_settings').returncode != 0


def test_failed_publish_has_no_valid_complete_marker_and_preserves_conflict(tmp_path, monkeypatch):
    files = cli.build_artifacts(make_inputs(tmp_path))
    output = tmp_path / 'interrupted'
    original = cli.os.link
    def race(source, destination):
        Path(destination).write_bytes(b'external')
        return original(source, destination)
    monkeypatch.setattr(cli.os, 'link', race)
    with pytest.raises(FileExistsError):
        cli.publish(files, output)
    assert (output / cli.INCOMPLETE).exists() and not (output / cli.COMPLETE).exists()
    assert not cli.verify_output(output)
    assert any(p.read_bytes() == b'external' for p in output.iterdir() if p.name != cli.INCOMPLETE)
    with pytest.raises(FileExistsError): cli.publish(files, output)


@pytest.mark.parametrize('change', ['missing', 'same_group', 'mismatch', 'non_boolean', 'empty_log', 'flag_disagrees', 'bad_inversion'])
def test_invalid_direction_declarations_are_rejected(tmp_path, change):
    paths = make_inputs(tmp_path)
    settings = json.loads(paths['settings'].read_text())
    if change == 'missing': del settings['rna_contrast']
    elif change == 'same_group': settings['rna_contrast']['test'] = 'control'
    elif change == 'mismatch': settings['atac_contrast'] = {'reference': 'treated', 'test': 'control'}
    elif change == 'non_boolean': settings['rna_lfc_inverted'] = 'false'
    elif change == 'empty_log': settings['transform_log']['rna'] = []
    elif change == 'flag_disagrees': settings['transform_log']['rna'] = [{'operation': 'negate_log2_fold_change'}]
    elif change == 'bad_inversion':
        settings['rna_lfc_inverted'] = True
        settings['transform_log']['rna'] = [{'operation': 'negate_log2_fold_change', 'reason_code': 'source_contrast_reversed',
                                          'source_contrast': settings['rna_contrast'], 'result_contrast': settings['rna_contrast']}]
    paths['settings'].write_text(json.dumps(settings))
    output = tmp_path / 'invalid_direction'
    assert invoke(paths, output).returncode != 0 and not output.exists()


def test_explicit_inversion_is_recorded_without_changing_values(tmp_path):
    paths = make_inputs(tmp_path)
    settings = json.loads(paths['settings'].read_text())
    settings['rna_lfc_inverted'] = True
    settings['transform_log']['rna'] = [{'operation': 'negate_log2_fold_change', 'reason_code': 'source_contrast_reversed',
        'source_contrast': {'reference': 'treated', 'test': 'control'}, 'result_contrast': settings['rna_contrast']}]
    paths['settings'].write_text(json.dumps(settings))
    output = tmp_path / 'direction'
    result = invoke(paths, output)
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / cli.SUMMARY).read_text(encoding='utf-8'))
    assert summary['settings']['transform_log']['rna'] == settings['transform_log']['rna']
    frame = pd.read_csv(output / cli.FILES['full_gene_summary']).set_index('gene_key')
    assert frame.loc['A', 'rna_log2FoldChange'] == 2.0


@pytest.mark.parametrize('kind', ['missing_file', 'blank_gene', 'duplicate_gene', 'missing_column'])
def test_invalid_input_files_fail_without_creating_output(tmp_path, kind):
    paths = make_inputs(tmp_path)
    if kind == 'missing_file':
        paths['rna'] = tmp_path / 'not-present.csv'
    else:
        rna = pd.read_csv(paths['rna'])
        if kind == 'blank_gene': rna.loc[0, 'gene_key'] = ' '
        elif kind == 'duplicate_gene': rna.loc[1, 'gene_key'] = rna.loc[0, 'gene_key']
        else: rna = rna.drop(columns='gene_key')
        rna.to_csv(paths['rna'], index=False)
    output = tmp_path / 'invalid_input'
    assert invoke(paths, output).returncode != 0
    assert not output.exists()


@pytest.mark.parametrize('kind', ['token', 'summary', 'artifact'])
def test_tampered_markers_or_artifacts_are_rejected(tmp_path, kind):
    paths = make_inputs(tmp_path)
    output = tmp_path / 'output'
    assert invoke(paths, output).returncode == 0
    assert cli.verify_output(output)
    if kind == 'token':
        path = output / cli.COMPLETE
        marker = json.loads(path.read_text(encoding='utf-8'))
        marker['token'] = 'wrong'
        path.write_text(json.dumps(marker), encoding='utf-8')
    elif kind == 'summary':
        with (output / cli.SUMMARY).open('ab') as stream: stream.write(b' ')
    else:
        with (output / cli.FILES['gene_comparison']).open('ab') as stream: stream.write(b'corruption')
    assert not cli.verify_output(output)


@pytest.mark.parametrize('change', ['unknown_top', 'unknown_threshold', 'unknown_contrast', 'unknown_log',
                                    'free_reason', 'unknown_operation', 'path', 'uri', 'dotdot', 'bad_release'])
def test_settings_allowlist_rejects_unknown_fields_and_unsafe_labels(tmp_path, change):
    paths = make_inputs(tmp_path)
    settings = json.loads(paths['settings'].read_text())
    if change == 'unknown_top': settings['hostname'] = 'example'
    elif change == 'unknown_threshold': settings['thresholds']['extra'] = 0
    elif change == 'unknown_contrast': settings['rna_contrast']['path'] = 'example'
    elif change == 'unknown_log': settings['transform_log']['other'] = [{'operation': 'none'}]
    elif change == 'free_reason': settings['transform_log']['rna'][0]['reason'] = 'private text'
    elif change == 'unknown_operation': settings['transform_log']['rna'][0]['operation'] = 'unrecorded'
    elif change == 'path': settings['rna_contrast']['reference'] = 'C:\\private'
    elif change == 'uri': settings['rna_contrast']['reference'] = 'https://example.org'
    elif change == 'dotdot': settings['rna_contrast']['reference'] = '..'
    elif change == 'bad_release': settings['reference_release'] = '/private/file'
    paths['settings'].write_text(json.dumps(settings))
    output = tmp_path / 'rejected'
    assert invoke(paths, output).returncode != 0 and not output.exists()


def test_timepoint_group_labels_are_valid(tmp_path):
    paths = make_inputs(tmp_path)
    settings = json.loads(paths['settings'].read_text())
    settings['rna_contrast'] = settings['atac_contrast'] = {'reference': 'Day 7', 'test': '24h'}
    paths['settings'].write_text(json.dumps(settings))
    result = invoke(paths, tmp_path / 'timepoints')
    assert result.returncode == 0, result.stderr
