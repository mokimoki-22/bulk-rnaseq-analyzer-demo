import io

import numpy as np
import pandas as pd
import pytest

import brim_atac as b


def sample():
    return pd.DataFrame({
        'chrom': ['chr1'] * 4, 'start': [10, 20, 30, 40], 'end': [15, 25, 35, 45],
        'log2FoldChange': [2.0, -2.0, np.nan, 0.0],
        'padj': [0.01, np.nan, 0.5, 1.0], 'pvalue': [0.005, 0.001, 0.4, 1.0],
        'padj_is_na': [False, True, False, False],
        'lfc_is_na': [False, False, True, False],
    })


def validate(frame, coordinate='0-based', padj=0.05):
    return b.validate_dar_table(frame, coordinate, padj, 1.0)


def read(csv, coordinate='0-based', mapping=None, padj=0.05):
    return b.read_dar_table(io.BytesIO(csv.encode()), ',', padj, 1.0, coordinate, mapping)


def test_roundtrip_and_provenance():
    result = validate(sample())
    assert result.valid, result.errors
    first = result.data
    again = read(first.to_csv(index=False))
    for col in ['padj_is_na', 'lfc_is_na', 'padj', 'log2FoldChange', 'accessibility_direction', 'is_significant']:
        pd.testing.assert_series_equal(first[col], again[col], check_names=True)
    assert list(again.accessibility_direction) == ['opening', 'not_tested', 'not_tested', 'not_significant']
    assert again.loc[1, 'pvalue'] == 0.001
    assert again.attrs['transforms'][-1]['details']['padj_na_rows'] == 1
    assert read(first.to_csv(index=False), padj=0.001).loc[0, 'accessibility_direction'] == 'not_significant'


@pytest.mark.parametrize('value', [None, np.nan, 0, 1, '0', '1', '', 'yes'])
def test_bad_flag(value):
    df = sample()
    df['padj_is_na'] = df['padj_is_na'].astype(object)
    df.loc[0, 'padj_is_na'] = value
    assert not validate(df).valid


@pytest.mark.parametrize('column,value', [('padj', 0.5), ('log2FoldChange', 4.0)])
def test_bad_placeholder(column, value):
    df = sample()
    row = 1 if column == 'padj' else 2
    df.loc[row, column] = value
    assert not validate(df).valid


def test_missing_false_and_missing_flag():
    df = sample()
    df.loc[0, 'padj'] = np.nan
    assert not validate(df).valid
    assert not validate(sample().drop(columns='lfc_is_na')).valid
    assert not validate(sample().drop(columns=['padj_is_na', 'lfc_is_na'])).valid


def test_header_and_tokens():
    data = sample().fillna({'padj': 1.0, 'log2FoldChange': 0.0}).to_csv(index=False)
    header, rows = data.split('\n', 1)
    with pytest.raises(b.DARSchemaError):
        read(header + ', PADJ_IS_NA \n' + rows.replace('\n', ',True\n'))
    with pytest.raises(b.DARSchemaError):
        read(data, mapping={'chrom': 'padj_is_na'})
    with pytest.raises(b.DARSchemaError):
        read(data.replace('False', '0'))
    assert len(read(data.replace('True', ' TRUE ').replace('False', ' false '))) == 4


def test_coordinate_and_existing_peak_id():
    data = sample()
    data['peak_id'] = ['a', 'b', 'c', 'd']
    result = validate(data, '1-based')
    assert result.valid
    assert result.data.loc[0, 'start'] == 9
    assert result.data.loc[0, 'peak_id'] == 'a'


def test_both_flags_true_and_original_na():
    frame = sample()
    frame.loc[0, ['padj', 'log2FoldChange']] = np.nan
    frame.loc[0, ['padj_is_na', 'lfc_is_na']] = True
    result = validate(frame)
    assert result.valid, result.errors
    assert result.data.loc[0, 'accessibility_direction'] == 'not_tested'
    assert result.data.loc[0, 'padj'] == 1.0
    assert result.data.loc[0, 'log2FoldChange'] == 0.0
    assert result.data.loc[0, 'padj_is_na'] and result.data.loc[0, 'lfc_is_na']


def test_flagless_external_preserves_existing_transform_contract():
    frame = sample().drop(columns=['padj_is_na', 'lfc_is_na'])
    frame.loc[2, 'log2FoldChange'] = 0.0
    result = validate(frame)
    assert result.valid, result.errors
    assert result.data.loc[1, 'padj_is_na']
    assert result.data.loc[1, 'accessibility_direction'] == 'not_tested'
    assert result.data.attrs['transforms'] == []


def test_duplicate_columns_and_mapping_collision():
    frame = sample()
    duplicate = pd.concat([frame, frame[['padj_is_na']]], axis=1)
    assert not validate(duplicate).valid
    frame['alternate'] = frame['start']
    with pytest.raises(b.DARSchemaError):
        read(frame.to_csv(index=False), mapping={'start': 'alternate'})


def test_generated_peak_id_uses_converted_coordinates():
    result = validate(sample(), '1-based')
    assert result.valid, result.errors
    assert result.data.loc[0, 'peak_id'] == 'chr1:9-15'


HEADER = 'chrom,start,end,log2FoldChange,padj,padj_is_na,lfc_is_na\n'


def test_csv_path_lfc_flag_and_one_based_roundtrip():
    csv = HEADER + 'chr1,11,15,,0.01,False,True\nchr1,21,25,2.0,0.01,False,False\n'
    out = read(csv, coordinate='1-based')
    assert list(out.lfc_is_na) == [True, False]
    assert list(out.start) == [10, 20]
    assert list(out.accessibility_direction) == ['not_tested', 'opening']


@pytest.mark.parametrize('token', ['', 'NA', 'yes', '1'])
def test_csv_path_rejects_non_boolean_flag_tokens(token):
    csv = HEADER + f'chr1,10,15,2.0,0.01,{token},False\n'
    with pytest.raises(b.DARSchemaError, match='true or false'):
        read(csv)


def test_csv_path_rejects_lfc_flag_conflicts():
    with pytest.raises(b.DARSchemaError, match='conflicts'):
        read(HEADER + 'chr1,10,15,2.0,0.01,False,True\n')
    with pytest.raises(b.DARSchemaError, match='not finite'):
        read(HEADER + 'chr1,10,15,inf,0.01,False,False\n')


def test_csv_path_rejects_single_lfc_flag():
    with pytest.raises(b.DARSchemaError, match='required together'):
        read('chrom,start,end,log2FoldChange,padj,lfc_is_na\nchr1,10,15,2.0,0.01,False\n')


def test_reimported_pvalue_with_padj_na_row_is_atac_not_tested_downstream():
    import brim_multiomics as multi
    csv = ('chrom,start,end,log2FoldChange,padj,pvalue,padj_is_na,lfc_is_na\n'
           'chr1,10,20,3.0,1.0,0.0001,True,False\n'
           'chr1,30,40,3.0,0.001,0.0001,False,False\n')
    dar = read(csv)
    assert list(dar.accessibility_direction) == ['not_tested', 'opening']
    thresholds = {'rna_padj': .05, 'rna_lfc': 1., 'atac_padj': .05, 'atac_lfc': 1.}
    rna = multi.standardize_rna_results(
        pd.DataFrame({'log2FoldChange': [2.0, 2.0], 'padj': [.01, .01],
                      'padj_is_na': [False, False], 'lfc_is_na': [False, False]},
                     index=['g1', 'g2']), 'gene_symbol')
    edges = pd.DataFrame({
        'peak_id': dar['peak_id'], 'gene_symbol': ['g1', 'g2'], 'gene_id': ['g1', 'g2'],
        'edge_id': ['e0', 'e1'], 'mapping_method': 'promoter', 'distance_to_tss': 0,
        'atac_log2FoldChange': dar['log2FoldChange'].to_numpy(), 'atac_padj': dar['padj'].to_numpy(),
        'atac_padj_is_na': dar['padj_is_na'].to_numpy(), 'atac_lfc_is_na': dar['lfc_is_na'].to_numpy()})
    out = multi.classify_integration_edges(multi.integrate_peak_gene_edges(rna, edges, thresholds), thresholds)
    assert dict(zip(out.gene_key, out.integration_class)) == {'g1': 'atac_not_tested', 'g2': 'concordant_activation'}


def test_reimported_not_tested_peak_is_excluded_from_motif_sets_and_ora_gene_sets():
    import brim_motif_import as mi
    import brim_multiomics as multi
    import brim_integration_enrichment as ie
    csv = ('chrom,start,end,log2FoldChange,padj,pvalue,peak_id,padj_is_na,lfc_is_na\n'
           'chr1,10,20,3.0,1.0,0.0001,p_na,True,False\n'
           'chr1,30,40,3.0,0.001,0.0001,p_open,False,False\n')
    dar = read(csv)
    sets = mi.build_peak_sets(dar, {'atac_padj': .05, 'atac_lfc': 1.}, 'hg38', 'Human')
    assert list(sets.opening['name']) == ['p_open']
    assert list(sets.background['name']) == ['p_open']
    assert sets.counts['n_not_tested_excluded'] == 1

    thresholds = {'rna_padj': .05, 'rna_lfc': 1., 'atac_padj': .05, 'atac_lfc': 1.}
    rna = multi.standardize_rna_results(
        pd.DataFrame({'log2FoldChange': [2.0, 2.0], 'padj': [.01, .01],
                      'padj_is_na': [False, False], 'lfc_is_na': [False, False]},
                     index=['g1', 'g2']), 'gene_symbol')
    edges = pd.DataFrame({
        'peak_id': dar['peak_id'], 'gene_symbol': ['g1', 'g2'], 'gene_id': ['g1', 'g2'],
        'edge_id': ['e0', 'e1'], 'mapping_method': 'promoter', 'distance_to_tss': 0,
        'atac_log2FoldChange': dar['log2FoldChange'].to_numpy(), 'atac_padj': dar['padj'].to_numpy(),
        'atac_padj_is_na': dar['padj_is_na'].to_numpy(), 'atac_lfc_is_na': dar['lfc_is_na'].to_numpy()})
    classified = multi.classify_integration_edges(multi.integrate_peak_gene_edges(rna, edges, thresholds), thresholds)
    summary = multi.summarize_integration_by_gene(classified, thresholds)
    assert multi.extract_gene_set(summary, 'concordant_activation') == ['g2']
    assert multi.extract_gene_set(summary, 'atac_not_tested') == ['g1']
    assert ie.build_ora_background(summary) == ['g2']


def test_header_only_dar_table_is_rejected():
    with pytest.raises(b.DARSchemaError, match="no peaks"):
        b.read_dar_table(io.BytesIO(b"chrom,start,end,log2FoldChange,padj,pvalue\n"), ",", 0.05, 1.0, "0-based")


@pytest.mark.parametrize("header, message", [
    ("chrom,start,end,c1,c1", "Duplicate sample names"),
    ("chrom,start,end,c1,", "must not be empty"),
    ("chrom,start,end,c1,peak_id", "coordinate column names"),
])
def test_peak_count_matrix_rejects_bad_sample_headers(header, message):
    text = header + "\nchr1,10,20,5,6\nchr1,30,40,7,8\n"
    with pytest.raises(b.PeakCountMatrixError, match=message):
        b.read_peak_count_matrix(io.BytesIO(text.encode()), ",", "columns", "0-based")
