"""Phase 7.1 read-only, in-memory nearest-TSS comparison (schema version 1)."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np
import pandas as pd
import brim_atac as atac
import brim_multiomics as multi

TESTED = ("concordant_activation", "concordant_repression", "discordant_open_down",
          "discordant_closed_up", "atac_only", "rna_only_on_mapped_peak",
          "mixed_accessibility", "not_significant")
NOT_TESTED = ("rna_not_tested", "atac_not_tested", "both_not_tested")
ABSENT = "not_in_rna_results"
UNMAPPED_FULL = "unmapped_under_full_brim"
UNMAPPED_NEAREST = "unmapped_under_nearest_only"
STATES = TESTED + NOT_TESTED + (ABSENT, UNMAPPED_FULL, UNMAPPED_NEAREST)
_ID_ERROR = "P7.1 requires unique canonical gene_id; gene_symbol inputs need an explicitly recorded ID mapping contract"


def _required(frame, columns, label):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} missing required columns: {', '.join(sorted(missing))}")


def _unique_id(frame, column, label):
    _required(frame, [column], label)
    values = frame[column]
    if (values.isna().any() or not values.map(lambda x: isinstance(x, str) and x != '' and x == x.strip()).all()
            or values.duplicated().any()):
        raise ValueError(f"{label}: {_ID_ERROR} ({column})")


def _evidence(value, label):
    if not isinstance(value, (list, tuple)) or not value or len(value) != len(set(value)):
        raise ValueError(f"{label} must be a non-empty list or tuple without duplicates, not a serialized string")
    return set(value)


def _validate(rna, peaks, genes, full, settings):
    if rna.attrs.get('gene_id_type') != 'gene_id':
        raise ValueError(_ID_ERROR)
    _unique_id(rna, 'gene_key', 'RNA')
    _unique_id(peaks, 'peak_id', 'DAR')
    _unique_id(genes, 'gene_id', 'reference')
    _required(rna, ['log2FoldChange', 'padj', 'padj_is_na', 'lfc_is_na'], 'RNA')
    _required(peaks, ['chrom', 'start', 'end', 'log2FoldChange', 'padj', 'padj_is_na', 'lfc_is_na'], 'DAR')
    _required(genes, ['chrom', 'tss', 'strand', 'gene_symbol', 'reference_build', 'reference_release'], 'reference')
    _required(full, atac.EDGE_COLUMNS + ['edge_id', 'mapping_methods', 'mapping_evidence_types'], 'full edges')
    if full['edge_id'].isna().any() or full['edge_id'].astype(str).str.strip().eq('').any() or full['edge_id'].duplicated().any():
        raise ValueError('full edges require unique non-empty edge_id; duplicate IDs are not allowed')
    if full[['peak_id', 'gene_id']].duplicated().any():
        raise ValueError('full edges contain duplicate peak_id/gene_id pairs')
    for key in ('genome_build', 'reference_release', 'max_distance', 'thresholds'):
        if key not in settings:
            raise ValueError(f'settings missing {key}')
    if settings['max_distance'] != 100000:
        raise ValueError('P7.1 requires max_distance=100000')
    if (not genes['reference_build'].eq(settings['genome_build']).all() or
            not genes['reference_release'].eq(settings['reference_release']).all() or
            not full['reference_build'].eq(settings['genome_build']).all() or
            not full['reference_release'].eq(settings['reference_release']).all()):
        raise ValueError('reference build/release mismatch')
    if not set(full['gene_id']).issubset(set(genes['gene_id'])) or not set(full['peak_id']).issubset(set(peaks['peak_id'])):
        raise ValueError('full edge gene_id or peak_id is absent from reference or DAR')
    source = full.merge(peaks[['peak_id', 'chrom', 'start', 'end', 'log2FoldChange', 'padj', 'padj_is_na', 'lfc_is_na']],
                        on='peak_id', how='left', suffixes=('_edge', '_dar'), validate='many_to_one')
    for edge_col, dar_col in (('chrom_edge', 'chrom_dar'), ('start_edge', 'start_dar'), ('end_edge', 'end_dar'),
                              ('atac_log2FoldChange', 'log2FoldChange'), ('atac_padj', 'padj'),
                              ('atac_padj_is_na', 'padj_is_na'), ('atac_lfc_is_na', 'lfc_is_na')):
        if not source[edge_col].eq(source[dar_col]).fillna(False).all():
            raise ValueError(f'full edge disagrees with current DAR: {edge_col} vs {dar_col}')
    ref = full.merge(genes[['gene_id', 'gene_symbol', 'chrom', 'strand']], on='gene_id',
                     how='left', suffixes=('_edge', '_reference'), validate='many_to_one')
    for left, right in (('gene_symbol_edge', 'gene_symbol_reference'), ('chrom_edge', 'chrom_reference'),
                        ('gene_strand', 'strand')):
        if not ref[left].eq(ref[right]).fillna(False).all():
            raise ValueError(f'full edge disagrees with reference: {left} vs {right}')
    allowed = {'promoter': ({'promoter'}, {'promoter_overlap'}),
               'nearest_tss': ({'nearest_tss'}, {'distance_based_candidate'}),
               'multiple': ({'promoter', 'nearest_tss'}, {'promoter_overlap', 'distance_based_candidate'})}
    for row in full.itertuples(index=False):
        expected = allowed.get(row.mapping_method)
        methods = _evidence(row.mapping_methods, 'mapping_methods')
        evidence = _evidence(row.mapping_evidence_types, 'mapping_evidence_types')
        if expected is None or (methods, evidence) != expected:
            raise ValueError('full edge has unsupported or inconsistent mapping method/evidence')
    expected_edges = atac.merge_peak_gene_evidence(
        atac.map_peaks_to_promoters(peaks, genes, 2000, 500),
        atac.map_peaks_to_nearest_tss(peaks, genes, settings['max_distance']))
    def signatures(frame):
        if frame.empty:
            return {}
        return {(row.peak_id, row.gene_id): (frozenset(row.mapping_methods),
                frozenset(row.mapping_evidence_types), int(row.distance_to_tss))
                for row in frame.itertuples(index=False)}
    if signatures(full) != signatures(expected_edges):
        raise ValueError('full edges do not match promoter plus nearest mapping for current DAR/reference/settings')
    multi._validate_thresholds(settings['thresholds'])


def _gene_classes(rna, edges, thresholds):
    if edges.empty:
        return pd.DataFrame(), {}
    joined = multi.integrate_peak_gene_edges(rna, edges, thresholds)
    if joined.empty:
        return pd.DataFrame(), {}
    classified = multi.classify_integration_edges(joined, thresholds)
    summary = multi.summarize_integration_by_gene(classified, thresholds)
    mapped = set(edges['gene_id'])
    summary = summary.loc[summary['gene_key'].isin(mapped)].reset_index(drop=True)
    return summary, dict(summary[['gene_key', 'integration_class']].itertuples(index=False, name=None))


def aggregate_comparison(comparison: pd.DataFrame) -> dict:
    """Aggregate explicit comparison statuses on fixed STATES axes without imputing missing states."""
    columns = ['full_brim_comparison_status', 'nearest_only_comparison_status']
    _required(comparison, columns, 'comparison')
    if not comparison[columns[0]].isin(STATES).all() or not comparison[columns[1]].isin(STATES).all():
        raise ValueError('comparison contains an unknown or missing status')
    all_cross = pd.crosstab(comparison[columns[0]], comparison[columns[1]]).reindex(index=STATES, columns=STATES, fill_value=0)
    not_cross, missing_cross, tested_cross = all_cross.copy(), all_cross.copy(), all_cross.copy()
    for left in STATES:
        for right in STATES:
            if left not in NOT_TESTED and right not in NOT_TESTED:
                not_cross.loc[left, right] = 0
            if ABSENT not in (left, right):
                missing_cross.loc[left, right] = 0
            if not (left in TESTED + (UNMAPPED_FULL,) and right in TESTED + (UNMAPPED_NEAREST,)):
                tested_cross.loc[left, right] = 0
    eligible = comparison[comparison[columns[0]].isin(TESTED + (UNMAPPED_FULL,)) &
                          comparison[columns[1]].isin(TESTED + (UNMAPPED_NEAREST,))]
    scores = []
    for cls in TESTED:
        a, b = eligible[columns[0]].eq(cls), eligible[columns[1]].eq(cls)
        union = int((a | b).sum())
        scores.append({'integration_class': cls, 'full_count': int(a.sum()), 'nearest_count': int(b.sum()),
                       'intersection': int((a & b).sum()), 'union': union,
                       'jaccard': float((a & b).sum() / union) if union else None})
    return {'all_crosstab': all_cross, 'tested_crosstab': tested_cross, 'not_tested_crosstab': not_cross,
            'missing_rna_crosstab': missing_cross, 'jaccard': pd.DataFrame(scores)}


def compare_nearest(rna: pd.DataFrame, peaks: pd.DataFrame, genes: pd.DataFrame,
                    full_edges: pd.DataFrame, settings: Mapping) -> dict:
    """Compare mappings without mutating inputs or performing I/O (schema version 1).

    Inputs: standardized gene_id RNA, standardized DAR, unique-gene TSS reference,
    and merged promoter/nearest full edges. Settings explicitly contain genome_build,
    reference_release, max_distance=100000 and four core integration thresholds.
    Returns candidates, nearest_edges, peak_mapping, gene_comparison, all_crosstab,
    tested_crosstab, not_tested_crosstab, missing_rna_crosstab, jaccard and summary. Candidate rows
    are ordered by peak_id then gene_id; gene rows by gene_id; crosstab axes and
    Jaccard rows use STATES/TESTED order. Input frames and core results are unchanged.
    """
    _validate(rna, peaks, genes, full_edges, settings)
    candidates = atac.map_peaks_to_nearest_tss(peaks, genes, settings['max_distance'])
    candidates = candidates.sort_values(['peak_id', 'gene_id'], kind='stable').reset_index(drop=True)
    counts = candidates.groupby('peak_id')['gene_id'].transform('size')
    candidates['candidate_rank'] = candidates.groupby('peak_id').cumcount() + 1
    candidates['n_nearest_tied_candidates'] = counts
    candidates['selected_for_comparator'] = candidates['candidate_rank'].eq(1)
    candidates['tie_resolved_by'] = np.where(counts.gt(1), 'gene_id_lexical', 'unique_nearest')
    nearest = candidates.loc[candidates['selected_for_comparator']].copy()
    nearest['mapping_method'] = 'phase7_nearest_only'
    nearest['mapping_evidence_type'] = 'validation_comparator'
    nearest['selection_rule'] = 'minimum_distance_then_gene_id'
    nearest['edge_id'] = ['phase7_' + str(i) for i in range(len(nearest))]
    peak_mapping = peaks[['peak_id', 'chrom', 'start', 'end']].sort_values('peak_id', kind='stable').copy()
    peak_mapping['nearest_status'] = np.where(peak_mapping['peak_id'].isin(nearest['peak_id']), 'mapped', 'unmapped_max_distance')
    peak_mapping = peak_mapping.reset_index(drop=True)
    full_genes, near_genes = set(full_edges['gene_id']), set(nearest['gene_id'])
    universe, rna_ids = full_genes | near_genes, set(rna['gene_key'])
    shared = universe & rna_ids
    if not shared:
        raise ValueError(f'No shared RNA/mapped gene IDs: mapped={len(universe)}, RNA={len(rna_ids)}, shared=0')
    full_summary, full_classes = _gene_classes(rna, full_edges, settings['thresholds'])
    near_summary, near_classes = _gene_classes(rna, nearest, settings['thresholds'])
    def status(gene, mapped, classes, absent):
        return absent if gene not in mapped else ABSENT if gene not in rna_ids else classes[gene]
    rows = [{'gene_id': g, 'rna_present': g in rna_ids,
             'full_brim_integration_class': full_classes.get(g),
             'nearest_only_integration_class': near_classes.get(g),
             'full_brim_comparison_status': status(g, full_genes, full_classes, UNMAPPED_FULL),
             'nearest_only_comparison_status': status(g, near_genes, near_classes, UNMAPPED_NEAREST)}
            for g in sorted(universe)]
    comparison = pd.DataFrame(rows)
    aggregates = aggregate_comparison(comparison)
    summary = {'schema_version': 1, 'mapped_full': len(full_genes), 'mapped_nearest': len(near_genes),
               'mapped_union': len(universe), 'rna_genes': len(rna_ids), 'shared': len(shared),
               'missing_rna_full': len(full_genes - rna_ids), 'missing_rna_nearest': len(near_genes - rna_ids),
               'missing_rna_union': len(universe - rna_ids), 'rna_without_mapping': len(rna_ids - universe),
               'shared_rate_rna': len(shared) / len(rna_ids),
               'shared_rate_mapped': len(shared) / len(universe),
               'warnings': ['Low shared gene ID rate; check identifiers and annotations.']
               if len(shared) / len(rna_ids) < .8 or len(shared) / len(universe) < .8 else [],
               'unmapped_peak_ids': sorted(set(peaks['peak_id']) - set(nearest['peak_id'])),
               'tied_peak_count': int((candidates.groupby('peak_id').size() > 1).sum())}
    return {'candidates': candidates, 'nearest_edges': nearest, 'peak_mapping': peak_mapping,
            'full_gene_summary': full_summary, 'nearest_gene_summary': near_summary,
            'gene_comparison': comparison, **aggregates, 'summary': summary}
