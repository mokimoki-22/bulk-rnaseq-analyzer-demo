"""Run a local Phase 7 comparison; never replace an existing output directory."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation.nearest_gene_comparator import compare_nearest  # noqa: E402

INCOMPLETE = '_BRIM_COMPARISON_INCOMPLETE.json'
COMPLETE = '_BRIM_COMPARISON_COMPLETE.json'
FILES = {
    'candidates': 'nearest_peak_candidates.csv', 'nearest_edges': 'nearest_only_edges.csv',
    'peak_mapping': 'peak_mapping_comparison.csv', 'gene_comparison': 'gene_comparison.csv',
    'full_gene_summary': 'full_brim_gene_summary.csv', 'nearest_gene_summary': 'nearest_only_gene_summary.csv',
    'all_crosstab': 'all_class_crosstab.csv', 'tested_crosstab': 'tested_class_crosstab.csv',
    'not_tested_crosstab': 'not_tested_involved_crosstab.csv',
    'missing_rna_crosstab': 'not_in_rna_results_involved_crosstab.csv', 'jaccard': 'class_jaccard.csv',
}
SUMMARY = 'comparison_summary.json'
CROSSTABS = {'all_crosstab', 'tested_crosstab', 'not_tested_crosstab', 'missing_rna_crosstab'}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')


def _frame_bytes(frame: pd.DataFrame, *, index: bool) -> bytes:
    frame = frame.copy()
    for column in frame.columns:
        frame[column] = frame[column].map(lambda value: json.dumps(value, ensure_ascii=False, separators=(',', ':'))
                                          if isinstance(value, (list, tuple, dict)) else value)
    return frame.to_csv(index=index, lineterminator='\n', float_format='%.17g', na_rep='').encode('utf-8')


def _array(value, label):
    try:
        result = json.loads(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f'{label} must be a JSON array of strings') from error
    if not isinstance(result, list) or not all(isinstance(item, str) for item in result):
        raise ValueError(f'{label} must be a JSON array of strings')
    return result


def _contrast(value, label):
    if not isinstance(value, dict) or set(value) != {'reference', 'test'}:
        raise ValueError(f'{label} requires reference and test')
    for key in ('reference', 'test'):
        _safe_label(value[key], f'{label}.{key}')
    if value['reference'] == value['test']:
        raise ValueError(f'{label} reference and test must differ')
    return value


def _safe_label(value, label):
    if (not isinstance(value, str) or not 1 <= len(value) <= 128 or value != value.strip() or
            '..' in value or any(not (ch.isalnum() or ch in ' _-.') for ch in value)):
        raise ValueError(f'{label} must be a safe label (letters, digits, spaces, _, -, .)')
    return value


def _validate_direction(settings):
    contrasts = {name: _contrast(settings.get(name + '_contrast'), name + '_contrast') for name in ('rna', 'atac')}
    if contrasts['rna'] != contrasts['atac']:
        raise ValueError('RNA and ATAC contrast direction must match exactly')
    for name in ('rna', 'atac'):
        inverted = settings.get(name + '_lfc_inverted')
        if type(inverted) is not bool:
            raise ValueError(f'{name}_lfc_inverted must be a JSON boolean')
        log = settings['transform_log'][name]
        if not isinstance(log, list) or len(log) != 1 or not isinstance(log[0], dict):
            raise ValueError(f'transform_log.{name} must contain exactly one typed operation')
        item = log[0]
        if not inverted and item != {'operation': 'none'}:
            raise ValueError(f'{name} inversion flag and transform log disagree')
        if inverted:
            if (set(item) != {'operation', 'reason_code', 'source_contrast', 'result_contrast'} or
                    item['operation'] != 'negate_log2_fold_change' or item['reason_code'] != 'source_contrast_reversed'):
                raise ValueError(f'{name} inversion requires the typed source_contrast_reversed operation')
            before = _contrast(item['source_contrast'], name + ' source_contrast')
            after = _contrast(item['result_contrast'], name + ' result_contrast')
            if after != contrasts[name] or before != {'reference': after['test'], 'test': after['reference']}:
                raise ValueError(f'{name} inversion requires swapped before/after contrasts matching current contrast')


def _read_inputs(paths):
    content = {name: Path(path).read_bytes() for name, path in paths.items()}
    settings = json.loads(content['settings'].decode('utf-8'), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'invalid JSON number {x}')))
    required = {'schema_version', 'gene_id_type', 'genome_build', 'reference_release', 'max_distance',
                'promoter_upstream', 'promoter_downstream', 'thresholds', 'rna_contrast', 'atac_contrast',
                'rna_lfc_inverted', 'atac_lfc_inverted', 'transform_log'}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError('settings must contain exactly the documented keys; unknown or missing keys are not allowed')
    if settings.get('gene_id_type') != 'gene_id':
        raise ValueError('settings must explicitly specify gene_id_type=gene_id')
    if type(settings['schema_version']) is not int or settings['schema_version'] != 1:
        raise ValueError('schema_version must be integer 1')
    _safe_label(settings['genome_build'], 'genome_build')
    _safe_label(settings['reference_release'], 'reference_release')
    if settings['genome_build'] not in ('hg38', 'mm10'):
        raise ValueError('genome_build must be hg38 or mm10')
    for key, expected in [('max_distance', 100000), ('promoter_upstream', 2000), ('promoter_downstream', 500)]:
        if type(settings[key]) is not int or settings[key] != expected:
            raise ValueError(f'{key} must be integer {expected}')
    if (not isinstance(settings['thresholds'], dict) or
            set(settings['thresholds']) != {'rna_padj', 'rna_lfc', 'atac_padj', 'atac_lfc'} or
            any(type(value) not in (int, float) for value in settings['thresholds'].values())):
        raise ValueError('thresholds must contain exactly four numeric RNA/ATAC thresholds')
    if not isinstance(settings['transform_log'], dict) or set(settings['transform_log']) != {'rna', 'atac'}:
        raise ValueError('transform_log requires exactly rna and atac')
    _validate_direction(settings)
    frames = {name: pd.read_csv(io.BytesIO(content[name]), dtype={'peak_id': str, 'gene_id': str, 'gene_key': str, 'edge_id': str})
              for name in ('rna', 'dar', 'reference', 'full_edges')}
    rna, full = frames['rna'], frames['full_edges']
    rna.attrs['gene_id_type'] = 'gene_id'
    for column in ('mapping_methods', 'mapping_evidence_types'):
        source = column + '_json'
        if source not in full or column in full:
            raise ValueError(f'full_edges requires {source} and must not contain {column}')
        full[column] = full[source].map(lambda value: _array(value, source))
        full.drop(columns=source, inplace=True)
    return content, settings, frames


def build_artifacts(paths):
    """Read explicit inputs and return canonical bytes; no output directory is touched."""
    content, settings, frames = _read_inputs(paths)
    result = compare_nearest(frames['rna'], frames['dar'], frames['reference'], frames['full_edges'], settings)
    files = {name: _frame_bytes(result[key], index=key in CROSSTABS) for key, name in FILES.items()}
    hashes = {name: _sha(data) for name, data in files.items()}
    summary = {'schema_version': 1, 'algorithm_version': 'phase7-nearest-1',
               'settings': settings, 'input_sha256': {key: _sha(value) for key, value in content.items()},
               'comparison': result['summary'], 'artifact_sha256': hashes,
               'artifact_hash_scope': 'all_generated_files_except_comparison_summary_json',
               'artifact_names': sorted(hashes)}
    files[SUMMARY] = _json(summary)
    return files


def verify_output(output_dir: Path) -> bool:
    """Require matching sentinel tokens and all recorded hashes before consuming results."""
    try:
        incomplete = json.loads((output_dir / INCOMPLETE).read_bytes())
        complete = json.loads((output_dir / COMPLETE).read_bytes())
        if not incomplete['token'] or incomplete['token'] != complete['token']:
            return False
        summary_bytes = (output_dir / SUMMARY).read_bytes()
        summary = json.loads(summary_bytes)
        hashes = summary['artifact_sha256']
        if (complete['summary_sha256'] != _sha(summary_bytes) or complete['artifact_sha256'] != hashes or
                set(hashes) != set(FILES.values()) or summary['artifact_names'] != sorted(hashes)):
            return False
        return all(_sha((output_dir / name).read_bytes()) == digest for name, digest in hashes.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def publish(files: dict[str, bytes], output_dir: Path) -> None:
    """Reserve exclusively, link complete files without replacement, then create a completion marker.

    On failure after reservation the output remains incomplete for manual investigation;
    existing output is never removed or reused. Staging alone is automatically cleaned.
    """
    output_dir = Path(output_dir)
    parent = output_dir.parent.resolve(strict=True)
    output_dir = parent / output_dir.name
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f'Output already exists; choose a new directory: {output_dir}')
    with tempfile.TemporaryDirectory(prefix='.brim-comparison-', dir=parent) as stage_name:
        stage = Path(stage_name)
        for name, data in files.items():
            (stage / name).write_bytes(data)
            if _sha((stage / name).read_bytes()) != _sha(data):
                raise OSError(f'Staging checksum mismatch: {name}')
        output_dir.mkdir(exist_ok=False)
        token = secrets.token_hex(16)
        with (output_dir / INCOMPLETE).open('xb') as marker:
            marker.write(_json({'token': token}))
        for name in sorted(files):
            os.link(stage / name, output_dir / name)
        summary = json.loads(files[SUMMARY])
        with (output_dir / COMPLETE).open('xb') as marker:
            marker.write(_json({'token': token, 'summary_sha256': _sha(files[SUMMARY]),
                                'artifact_sha256': summary['artifact_sha256']}))
        if not verify_output(output_dir):
            raise OSError('Published output failed validation; do not reuse it; investigate manually')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rna', 'dar', 'reference', 'full-edges', 'settings', 'output-dir'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args(argv)
    paths = {name: getattr(args, name) for name in ('rna', 'dar', 'reference', 'full_edges', 'settings')}
    try:
        files = build_artifacts(paths)
        publish(files, Path(args.output_dir))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Comparison failed: {error}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
