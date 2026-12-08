from pathlib import Path
import io
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
import brim_atac
from rna_support import capture_downloads

_HERE = Path(__file__).resolve().parent
APP_PATH = (_HERE / 'Bulk_RNAseq_Analyzer.py' if (_HERE / 'Bulk_RNAseq_Analyzer.py').exists()
            else _HERE.parent / 'Bulk_RNAseq_Analyzer.py')

def data(nref, ntest):
    rng = np.random.default_rng(7)
    samples = [f's{i}' for i in range(nref + ntest)]
    matrix = pd.DataFrame(rng.negative_binomial(10, .25, size=(100, len(samples))), columns=samples)
    starts = np.arange(100) * 200 + 100
    matrix.insert(0, 'end', starts + 50)
    matrix.insert(0, 'start', starts)
    matrix.insert(0, 'chrom', 'chr1')
    matrix.insert(0, 'peak_id', ['chr1:%d-%d' % (s, s+50) for s in starts])
    meta = pd.DataFrame({'condition': ['control'] * nref + ['treated'] * ntest}, index=samples)
    return matrix, meta


def run(counts, meta, **kw):
    return brim_atac.run_dar(counts, meta, 'control', 'treated', 'deseq2_median_of_ratios', 1, .05, 1., **kw)


def test_old_default_rejects_one_sample_and_opt_in_one_vs_one_stops():
    counts, meta = data(1, 1)
    with pytest.raises(brim_atac.InsufficientSampleError): run(counts, meta)
    with pytest.raises(brim_atac.InsufficientSampleError, match='dispersion'):
        run(counts, meta, allow_single_replicate=True)


def test_one_vs_two_runs_and_carries_warning_and_counts():
    counts, meta = data(1, 2)
    with pytest.raises(brim_atac.InsufficientSampleError): run(counts, meta)
    result = run(counts, meta, allow_single_replicate=True)
    assert result.attrs['samples_by_condition'] == {'treated': 2, 'control': 1}
    assert result.attrs['minimum_group_size'] == 1
    assert result.attrs['sample_size_warning'] is True
    assert 'within-group variability' in result.attrs['warnings'][0]


def test_zero_group_and_invalid_flag_are_rejected():
    counts, meta = data(1, 2)
    with pytest.raises(ValueError, match='boolean'): run(counts, meta, allow_single_replicate=1)
    meta['condition'] = 'control'
    with pytest.raises(brim_atac.InsufficientSampleError): run(counts, meta, allow_single_replicate=True)


def test_atac_ui_low_n_warning_and_export(monkeypatch):
    uploaded = io.BytesIO(b'peak,c1,c2,t1\nchr1:100-200,20,21,22\nchr1:300-400,30,31,32\n')
    uploaded.name = 'counts.csv'
    original = st.file_uploader
    def uploader(label, *args, **kwargs):
        return uploaded if label in ('ATAC input file', 'ATAC入力ファイル') else original(label, *args, **kwargs)
    monkeypatch.setattr(st, 'file_uploader', uploader)
    def fake_dar(counts, metadata, reference, test, normalization, **kwargs):
        assert kwargs['allow_single_replicate'] is True
        result = counts[['peak_id', 'chrom', 'start', 'end']].copy()
        result['log2FoldChange'] = 0.5
        result['padj'] = 0.1
        result['padj_is_na'] = False
        result['lfc_is_na'] = False
        result['is_significant'] = False
        result['accessibility_direction'] = 'none'
        result.attrs['warnings'] = ['n=1: within-group variability cannot be assessed; 3 recommended']
        result.attrs['sample_size_warning'] = True
        result.attrs['samples_by_condition'] = {'Control': 2, 'Treatment': 1}
        result.attrs['normalization'] = normalization
        return result
    monkeypatch.setattr(brim_atac, 'run_dar', fake_dar)
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state['lang_display'] = 'English'
    app.session_state['language_selector'] = 'English'
    app.run(timeout=60)
    app.button(key='atac_load_counts').click().run(timeout=60)
    for _name, _group in (('c1', 'Control'), ('c2', 'Control'), ('t1', 'Treatment')):
        app.text_input(key=f'atac_condition_{_name}').set_value(_group)
    app.run(timeout=60)
    app.selectbox(key='atac_normalization').set_value('deseq2_median_of_ratios').run(timeout=60)
    assert any('fewer than 3' in warning.value for warning in app.warning)
    app.button(key='atac_run_dar').click().run(timeout=60)
    assert not app.exception
    assert app.session_state['atac_results'].attrs['samples_by_condition'] == {'Control': 2, 'Treatment': 1}
    with capture_downloads() as downloads:
        app.run(timeout=60)
    with zipfile.ZipFile(io.BytesIO(downloads['results.zip'])) as archive:
        manifest = json.loads(archive.read('Provenance/manifest.json'))
        sample_table = pd.read_csv(io.BytesIO(archive.read('ATAC/sample_conditions.csv')), index_col=0)
    assert sample_table['condition'].to_dict() == {'c1': 'Control', 'c2': 'Control', 't1': 'Treatment'}
    assert manifest['settings']['atac']['samples_by_condition'] == {'Control': 2, 'Treatment': 1}
    assert manifest['settings']['atac']['sample_size_warnings'] == ['n=1: within-group variability cannot be assessed; 3 recommended']


@pytest.mark.parametrize('nref,ntest,disabled', [(1, 1, True), (1, 2, False), (2, 1, False), (2, 2, False), (3, 3, False)])
def test_rna_screen_warns_and_enables_feasible_contrast(nref, ntest, disabled):
    n = nref + ntest
    names = [f's{i}' for i in range(n)]
    counts = pd.DataFrame(np.random.default_rng(12).negative_binomial(10, .25, size=(100, n)), index=[f'g{i}' for i in range(100)], columns=names)
    meta = pd.DataFrame({'condition': ['control'] * nref + ['treated'] * ntest}, index=names)
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    for k,v in {'counts_df': counts, 'qc_filtered_df': counts.copy(), 'metadata': meta,
                'conditions': ['control', 'treated'], 'upload_mode': 'single',
                'lang_display': 'English', 'language_selector': 'English'}.items(): app.session_state[k] = v
    app.run(timeout=60)
    for sample in names[nref:]:
        app.selectbox(key=f'gs_{sample}').set_value('G2')
    app.run(timeout=60)
    assert not app.exception
    assert app.button(key='deg_analyze_btn').disabled is disabled
    if not disabled and min(nref, ntest) < 3:
        assert any('fewer than 3' in warning.value for warning in app.warning)
    if min(nref, ntest) >= 3:
        assert not any('fewer than 3' in warning.value for warning in app.warning)
    if (nref, ntest) == (1, 2):
        sliders = [s for s in app.slider if s.label == 'Number of CPU cores (Parallel Processing)']
        if sliders:
            sliders[0].set_value(1).run(timeout=60)
        app.button(key='deg_analyze_btn').click().run(timeout=120)
        assert not app.exception
        result = app.session_state['deg_results']
        assert result is not None
        assert result.attrs['samples_by_condition'] == {'G1': 1, 'G2': 2}
        assert 'within-group variability' in result.attrs['warnings'][0]
        with capture_downloads() as downloads:
            app.run(timeout=60)
        with zipfile.ZipFile(io.BytesIO(downloads['results.zip'])) as archive:
            saved = json.loads(archive.read('Provenance/manifest.json'))
        assert saved['settings']['rna']['analysis_samples_by_condition'] == {'G1': 1, 'G2': 2}
        assert saved['settings']['rna']['sample_size_warnings'] == result.attrs['warnings']


def test_unselected_single_sample_group_does_not_block_and_contrast_change_clears_result():
    names = ['a', 'b', 'c', 'd', 'e']
    counts = pd.DataFrame(np.random.default_rng(9).integers(10, 100, size=(50, 5)), index=[f'g{i}' for i in range(50)], columns=names)
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state['counts_df'] = counts
    app.session_state['upload_mode'] = 'single'
    app.session_state['lang_display'] = 'English'
    app.session_state['language_selector'] = 'English'
    app.run(timeout=60)
    next(x for x in app.number_input if x.label == 'Number of groups').set_value(3).run(timeout=60)
    for sample in ('c', 'd'): app.selectbox(key=f'gs_{sample}').set_value('G2')
    app.selectbox(key='gs_e').set_value('G3')
    app.run(timeout=60)
    assert not app.exception
    assert not app.button(key='deg_analyze_btn').disabled
    batch_a = pd.DataFrame({'padj': [.5], 'log2FoldChange': [0.]}, index=['g0'])
    batch_a.attrs.update({'samples_by_condition': {'G1': 2, 'G3': 1}, 'warnings': ['single sample warning']})
    batch_b = pd.DataFrame({'padj': [.6], 'log2FoldChange': [0.]}, index=['g1'])
    batch_b.attrs.update({'samples_by_condition': {'G1': 2, 'G2': 2}, 'warnings': ['two sample warning']})
    app.session_state['batch_deg_results'] = {'G3_vs_G1': batch_a, 'G2_vs_G1': batch_b}
    with capture_downloads() as downloads:
        app.run(timeout=60)
    with zipfile.ZipFile(io.BytesIO(downloads['results.zip'])) as archive:
        saved = json.loads(archive.read('Provenance/manifest.json'))
        details = {entry['contrast']: entry for entry in saved['settings']['rna']['batch_contrasts']}
        assert details['G3_vs_G1']['samples_by_condition'] == {'G1': 2, 'G3': 1}
        assert details['G3_vs_G1']['warnings'] == ['single sample warning']
        assert details['G2_vs_G1']['warnings'] == ['two sample warning']
        assert details['G3_vs_G1']['result_file'] in archive.namelist()
    fake = pd.DataFrame({'padj': [.5], 'log2FoldChange': [0.], 'padj_is_na': [False], 'lfc_is_na': [False]}, index=['g0'])
    app.session_state['deg_results'] = fake
    app.session_state['last_contrast'] = 'G2 vs G1'
    app.session_state['rna_contrast'] = {'reference': 'G1', 'test': 'G2'}
    app.session_state['tf_collectri'] = pd.DataFrame({'old': [1]})
    app.session_state['enr_go'] = pd.DataFrame({'old': [1]})
    app.session_state['gsea_results'] = pd.DataFrame({'old': [1]})
    next(x for x in app.selectbox if x.label == 'Comparison (test) group').set_value('G3').run(timeout=60)
    assert app.session_state['deg_results'] is None
    assert app.session_state['rna_contrast'] is None
    assert app.session_state['tf_collectri'] is None
    assert app.session_state['enr_go'] is None
    assert app.session_state['gsea_results'] is None
    with capture_downloads() as downloads:
        app.run(timeout=60)
    with zipfile.ZipFile(io.BytesIO(downloads['results.zip'])) as archive:
        assert '2.1_TF_CollecTRI.csv' not in archive.namelist()


def test_batch_executes_feasible_contrasts_excludes_one_vs_one_and_exports_warnings():
    names = ['a', 'b', 'c', 'd']
    counts = pd.DataFrame(np.random.default_rng(77).negative_binomial(10, .25, size=(100, 4)), index=[f'g{i}' for i in range(100)], columns=names)
    app = AppTest.from_file(str(APP_PATH), default_timeout=120)
    app.session_state['counts_df'] = counts
    app.session_state['upload_mode'] = 'single'
    app.session_state['lang_display'] = 'English'
    app.session_state['language_selector'] = 'English'
    app.run(timeout=60)
    next(x for x in app.number_input if x.label == 'Number of groups').set_value(3).run(timeout=60)
    app.selectbox(key='gs_b').set_value('G2')
    for sample in ('c', 'd'): app.selectbox(key=f'gs_{sample}').set_value('G3')
    app.run(timeout=60)
    sliders = [s for s in app.slider if s.label == 'Number of CPU cores (Parallel Processing)']
    if sliders: sliders[0].set_value(1).run(timeout=60)
    assert any('1 vs 1 comparisons are excluded' in item.value for item in app.info)
    assert app.button(key='batch_run_btn')
    app.button(key='batch_run_btn').click().run(timeout=120)
    assert not app.exception
    results = app.session_state['batch_deg_results']
    assert set(results) == {'G3_vs_G1', 'G3_vs_G2'}
    assert results['G3_vs_G1'].attrs['samples_by_condition'] == {'G1': 1, 'G3': 2}
    assert results['G3_vs_G2'].attrs['samples_by_condition'] == {'G2': 1, 'G3': 2}
    assert all('within-group variability' in item.attrs['warnings'][0] for item in results.values())
    with capture_downloads() as downloads:
        app.run(timeout=60)
    with zipfile.ZipFile(io.BytesIO(downloads['results.zip'])) as archive:
        manifest = json.loads(archive.read('Provenance/manifest.json'))
        entries = manifest['settings']['rna']['batch_contrasts']
    # A batch-only run has no single contrast, but the thresholds and normalization must still be recorded.
    assert manifest['settings']['rna']['padj_threshold'] == app.session_state['padj_t']
    assert manifest['settings']['rna']['lfc_threshold'] == app.session_state['lfc_t']
    assert manifest['settings']['rna']['deg_normalization']
    assert manifest['inputs']['rna']['count_matrix']['file_name'] == '0.1_Raw_Counts.csv'
    assert {e['contrast'] for e in entries} == set(results)
    assert all('within-group variability' in e['warnings'][0] for e in entries)


def test_rna_engine_failure_clears_previous_downstream_results(monkeypatch):
    import pydeseq2.dds
    names = ['a', 'b', 'c']
    counts = pd.DataFrame(np.random.default_rng(15).integers(10, 100, size=(50, 3)), index=[f'g{i}' for i in range(50)], columns=names)
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state['counts_df'] = counts
    app.session_state['upload_mode'] = 'single'
    app.session_state['lang_display'] = 'English'
    app.session_state['language_selector'] = 'English'
    app.run(timeout=60)
    for sample in ('b', 'c'): app.selectbox(key=f'gs_{sample}').set_value('G2')
    app.run(timeout=60)
    def fail(*args, **kwargs): raise ValueError('synthetic engine failure')
    monkeypatch.setattr(pydeseq2.dds, 'DeseqDataSet', fail)
    app.session_state['deg_results'] = pd.DataFrame({'padj': [.5], 'log2FoldChange': [0.]}, index=['g0'])
    app.session_state['tf_collectri'] = pd.DataFrame({'old': [1]})
    app.session_state['enr_go'] = pd.DataFrame({'old': [1]})
    app.session_state['gsea_results'] = pd.DataFrame({'old': [1]})
    app.button(key='deg_analyze_btn').click().run(timeout=60)
    assert app.session_state['deg_results'] is None
    assert app.session_state['tf_collectri'] is None
    assert app.session_state['enr_go'] is None
    assert app.session_state['gsea_results'] is None
    assert any('synthetic engine failure' in e.value for e in app.error)
