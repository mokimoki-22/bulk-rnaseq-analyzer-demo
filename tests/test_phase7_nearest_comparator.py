import pandas as pd
import pytest
import brim_atac as atac
import brim_multiomics as multi
from validation.nearest_gene_comparator import (compare_nearest, aggregate_comparison, ABSENT,
                                                 UNMAPPED_FULL, UNMAPPED_NEAREST, NOT_TESTED, TESTED)


def inputs():
    peaks = pd.DataFrame([
        dict(peak_id='p1', chrom='chr1', start=100, end=110, log2FoldChange=2., padj=.01, padj_is_na=False, lfc_is_na=False),
        dict(peak_id='p2', chrom='chr1', start=500000, end=500010, log2FoldChange=0., padj=1., padj_is_na=True, lfc_is_na=False),
    ])
    genes = pd.DataFrame([
        dict(gene_id='A', gene_symbol='same', chrom='chr1', tss=100, strand='+', reference_build='hg38', reference_release='r1'),
        dict(gene_id='B', gene_symbol='same', chrom='chr1', tss=105, strand='+', reference_build='hg38', reference_release='r1'),
        dict(gene_id='C', gene_symbol='C', chrom='chr1', tss=800, strand='+', reference_build='hg38', reference_release='r1'),
    ])
    raw = pd.DataFrame([dict(gene_id='A', log2FoldChange=2., padj=.01, padj_is_na=False, lfc_is_na=False),
                        dict(gene_id='B', log2FoldChange=0., padj=1., padj_is_na=True, lfc_is_na=False)])
    rna = multi.standardize_rna_results(raw, 'gene_id')
    full = atac.merge_peak_gene_evidence(atac.map_peaks_to_promoters(peaks, genes, 2000, 500),
                                        atac.map_peaks_to_nearest_tss(peaks, genes, 100000))
    settings = dict(genome_build='hg38', reference_release='r1', max_distance=100000,
                    thresholds=dict(rna_padj=.05, rna_lfc=1., atac_padj=.05, atac_lfc=1.))
    return rna, peaks, genes, full, settings


def test_ties_preserve_full_edges_missing_rna_and_are_deterministic():
    rna, peaks, genes, full, settings = inputs()
    before = full.copy(deep=True)
    out = compare_nearest(rna, peaks, genes, full, settings)
    pd.testing.assert_frame_equal(full, before)
    assert out['candidates']['gene_id'].tolist() == ['A', 'B']
    assert out['nearest_edges']['gene_id'].tolist() == ['A']
    assert out['summary']['unmapped_peak_ids'] == ['p2']
    assert out['peak_mapping'].set_index('peak_id').loc['p2', 'nearest_status'] == 'unmapped_max_distance'
    comp = out['gene_comparison'].set_index('gene_id')
    assert comp.loc['B', 'full_brim_comparison_status'] == 'rna_not_tested'
    assert comp.loc['B', 'nearest_only_comparison_status'] == UNMAPPED_NEAREST
    assert comp.loc['C', 'full_brim_comparison_status'] == ABSENT
    assert out['not_tested_crosstab'].loc['rna_not_tested', UNMAPPED_NEAREST] == 1
    assert out['tested_crosstab'].loc['rna_not_tested', UNMAPPED_NEAREST] == 0
    assert comp.loc['B', 'full_brim_integration_class'] == 'rna_not_tested'
    assert pd.isna(comp.loc['B', 'nearest_only_integration_class'])
    assert out['missing_rna_crosstab'].loc[ABSENT, UNMAPPED_NEAREST] == 1
    assert out['summary']['warnings']
    shuffled = compare_nearest(rna.sample(frac=1), peaks.iloc[::-1], genes.iloc[::-1], full.iloc[::-1], settings)
    pd.testing.assert_frame_equal(out['gene_comparison'], shuffled['gene_comparison'])
    pd.testing.assert_frame_equal(out['all_crosstab'], shuffled['all_crosstab'])
    pd.testing.assert_frame_equal(out['jaccard'], shuffled['jaccard'])


def test_rejects_ambiguous_ids_and_invalid_evidence():
    rna, peaks, genes, full, settings = inputs()
    bad = rna.copy(); bad.attrs['gene_id_type'] = 'gene_symbol'
    with pytest.raises(ValueError, match='canonical gene_id'): compare_nearest(bad, peaks, genes, full, settings)
    with pytest.raises(ValueError, match='canonical gene_id'): compare_nearest(rna, peaks, pd.concat([genes, genes.iloc[[0]]]), full, settings)
    bad = full.copy(); bad.at[0, 'mapping_methods'] = "['promoter']"
    with pytest.raises(ValueError, match='list or tuple'): compare_nearest(rna, peaks, genes, bad, settings)
    bad = full.copy(); bad.loc[0, 'mapping_method'] = 'user_provided'
    with pytest.raises(ValueError, match='unsupported'): compare_nearest(rna, peaks, genes, bad, settings)
    with pytest.raises(ValueError, match='duplicate'): compare_nearest(rna, peaks, genes, pd.concat([full, full.iloc[[0]]]), settings)


def test_zero_shared_gene_ids_stops():
    rna, peaks, genes, full, settings = inputs()
    rna = rna.assign(gene_key=['X', 'Y']); rna.attrs['gene_id_type'] = 'gene_id'
    with pytest.raises(ValueError, match='No shared'): compare_nearest(rna, peaks, genes, full, settings)


@pytest.mark.parametrize('change', ['missing_column', 'duplicate_rna', 'blank_rna', 'duplicate_peak', 'missing_reference', 'bad_build', 'bad_multiple', 'duplicate_pair'])
def test_invalid_inputs_are_rejected(change):
    rna, peaks, genes, full, settings = inputs()
    if change == 'missing_column': peaks = peaks.drop(columns='padj')
    elif change == 'duplicate_rna': rna = pd.concat([rna, rna.iloc[[0]]]); rna.attrs['gene_id_type'] = 'gene_id'
    elif change == 'blank_rna': rna.loc[rna.index[0], 'gene_key'] = ''
    elif change == 'duplicate_peak': peaks = pd.concat([peaks, peaks.iloc[[0]]])
    elif change == 'missing_reference': full.loc[0, 'gene_id'] = 'unknown'
    elif change == 'bad_build': full.loc[0, 'reference_build'] = 'mm10'
    elif change == 'bad_multiple': full.at[0, 'mapping_evidence_types'] = ['promoter_overlap']
    elif change == 'duplicate_pair':
        extra = full.iloc[[0]].copy(); extra['edge_id'] = 'different'; full = pd.concat([full, extra])
    with pytest.raises(ValueError): compare_nearest(rna, peaks, genes, full, settings)


def test_atac_and_both_not_tested_are_preserved_and_excluded_from_jaccard():
    rna, peaks, genes, full, settings = inputs()
    peaks.loc[0, 'padj_is_na'] = True
    full['atac_padj_is_na'] = True
    out = compare_nearest(rna, peaks, genes, full, settings)
    comp = out['gene_comparison'].set_index('gene_id')
    assert comp.loc['A', 'full_brim_comparison_status'] == 'atac_not_tested'
    assert comp.loc['A', 'nearest_only_comparison_status'] == 'atac_not_tested'
    assert comp.loc['B', 'full_brim_comparison_status'] == 'both_not_tested'
    assert out['not_tested_crosstab'].loc['both_not_tested', UNMAPPED_NEAREST] == 1
    assert out['jaccard']['union'].sum() == 0


def test_missing_rna_is_not_conflated_with_not_tested():
    rna, peaks, genes, full, settings = inputs()
    rna = rna.loc[rna.gene_key == 'B'].copy(); rna.attrs['gene_id_type'] = 'gene_id'
    out = compare_nearest(rna, peaks, genes, full, settings)
    assert out['all_crosstab'].loc[ABSENT, ABSENT] == 1
    assert out['all_crosstab'].loc[ABSENT, UNMAPPED_NEAREST] == 1
    assert out['missing_rna_crosstab'].to_numpy().sum() == 2
    assert out['not_tested_crosstab'].loc[ABSENT, ABSENT] == 0
    assert out['jaccard']['union'].sum() == 0


@pytest.mark.parametrize('field,value', [('atac_padj', .5), ('atac_log2FoldChange', -2.),
                                         ('atac_padj_is_na', True), ('atac_lfc_is_na', True),
                                         ('start', 101), ('chrom', 'chr2')])
def test_stale_full_edges_cannot_be_compared(field, value):
    rna, peaks, genes, full, settings = inputs()
    full.loc[0, field] = value
    with pytest.raises(ValueError, match='disagrees with current DAR'):
        compare_nearest(rna, peaks, genes, full, settings)


def test_all_inputs_and_settings_are_not_mutated():
    import copy
    rna, peaks, genes, full, settings = inputs()
    originals = [frame.copy(deep=True) for frame in (rna, peaks, genes, full)]
    settings_before = copy.deepcopy(settings)
    compare_nearest(rna, peaks, genes, full, settings)
    for actual, before in zip((rna, peaks, genes, full), originals):
        pd.testing.assert_frame_equal(actual, before)
        assert actual.attrs == before.attrs
    assert settings == settings_before


def test_status_aggregation_contract_includes_even_biologically_unreachable_schema_combinations():
    # Robustness of a status table, not a claim that every pair is reachable by the biological core.
    pairs = [(left, right) for left in NOT_TESTED for right in (*TESTED, UNMAPPED_NEAREST, ABSENT)]
    pairs += [(UNMAPPED_FULL, right) for right in NOT_TESTED]
    table = pd.DataFrame(pairs, columns=['full_brim_comparison_status', 'nearest_only_comparison_status'])
    result = aggregate_comparison(table)
    for left, right in pairs:
        assert result['all_crosstab'].loc[left, right] == 1
        assert result['not_tested_crosstab'].loc[left, right] == 1
        assert result['tested_crosstab'].loc[left, right] == 0
    assert result['jaccard']['union'].sum() == 0


def test_full_mapping_must_be_complete_and_derived_from_current_reference():
    rna, peaks, genes, full, settings = inputs()
    with pytest.raises(ValueError, match='do not match promoter plus nearest'):
        compare_nearest(rna, peaks, genes, full.iloc[1:].copy(), settings)
    bad = full.copy()
    bad.loc[0, 'distance_to_tss'] += 1
    with pytest.raises(ValueError, match='do not match promoter plus nearest'):
        compare_nearest(rna, peaks, genes, bad, settings)


@pytest.mark.parametrize('rna_na, expected_full, expected_nearest', [
    (False, 'concordant_activation', 'atac_not_tested'),
    (True, 'rna_not_tested', 'both_not_tested'),
])
def test_core_reachable_tested_and_not_tested_combinations(rna_na, expected_full, expected_nearest):
    rna, peaks, genes, _, settings = inputs()
    peaks = pd.DataFrame([
        dict(peak_id='p1', chrom='chr1', start=100, end=110, log2FoldChange=2., padj=.01, padj_is_na=False, lfc_is_na=False),
        dict(peak_id='p2', chrom='chr1', start=500, end=510, log2FoldChange=0., padj=1., padj_is_na=True, lfc_is_na=False),
    ])
    genes = genes.iloc[:2].copy(); genes.loc[genes.gene_id == 'B', 'tss'] = 500
    rna.loc[rna.gene_key == 'B', ['log2FoldChange', 'padj', 'padj_is_na']] = [2., .01, rna_na]
    full = atac.merge_peak_gene_evidence(atac.map_peaks_to_promoters(peaks, genes, 2000, 500),
                                        atac.map_peaks_to_nearest_tss(peaks, genes, 100000))
    out = compare_nearest(rna, peaks, genes, full, settings)
    assert out['all_crosstab'].loc[expected_full, expected_nearest] == 1
    assert out['not_tested_crosstab'].loc[expected_full, expected_nearest] == 1
    assert out['tested_crosstab'].loc[expected_full, expected_nearest] == 0
    assert out['jaccard'].set_index('integration_class').loc['concordant_activation', 'full_count'] == 1  # gene A only


def test_core_mixed_accessibility_is_preserved():
    rna, peaks, genes, _, settings = inputs()
    genes = genes.iloc[[0]].copy()
    peaks.loc[1, ['start', 'end', 'log2FoldChange', 'padj', 'padj_is_na']] = [101, 109, -2., .01, False]
    full = atac.merge_peak_gene_evidence(atac.map_peaks_to_promoters(peaks, genes, 2000, 500),
                                        atac.map_peaks_to_nearest_tss(peaks, genes, 100000))
    out = compare_nearest(rna, peaks, genes, full, settings)
    assert out['all_crosstab'].loc['mixed_accessibility', 'mixed_accessibility'] == 1
