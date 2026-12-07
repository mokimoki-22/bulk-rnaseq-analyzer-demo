import io
import json
from pathlib import Path
import zipfile

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from rna_support import capture_downloads

ROOT = Path(__file__).resolve().parents[1]


def test_dar_na_flags_export_and_failed_revalidation_invalidates_old_data(monkeypatch):
    text = ('chrom,start,end,log2FoldChange,padj,pvalue,padj_is_na,lfc_is_na\n'
            'chr1,10,20,2,0.01,0.005,False,False\n'
            'chr1,30,40,-2,1,0.001,True,False\n')
    uploaded = io.BytesIO(text.encode())
    uploaded.name = 'dar.csv'
    original = st.file_uploader

    def uploader(label, *args, **kwargs):
        return uploaded if label in {'ATAC input file', 'ATAC入力ファイル'} else original(label, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    app = AppTest.from_file(str(ROOT / 'Bulk_RNAseq_Analyzer.py'), default_timeout=60)
    app.session_state['lang_display'] = 'English'
    app.session_state['language_selector'] = 'English'
    app.session_state['atac_input_mode'] = 'dar_table'
    app.run()
    app.text_input(key='atac_dar_reference_condition').set_value('WT').run()
    app.text_input(key='atac_dar_test_condition').set_value('KO').run()
    with capture_downloads() as downloads:
        app.button(key='atac_validate_dar').click().run()
    assert not app.exception
    assert list(app.session_state['atac_results']['accessibility_direction']) == ['opening', 'not_tested']
    with zipfile.ZipFile(io.BytesIO(downloads['results.zip'])) as archive:
        report = json.loads(archive.read('ATAC/atac_validation.json'))
        manifest = json.loads(archive.read('Provenance/manifest.json'))
    assert report['transforms'][-1]['details']['padj_na_rows'] == 1
    assert manifest['settings']['atac']['transform_log'] == report['transforms']

    # An invalid revalidation must discard old ATAC and derived data, even if
    # some previous session result is still present at the point of the click.
    app.text_input(key='atac_dar_test_condition').set_value('').run()
    app.session_state['atac_results'] = pd.DataFrame({'old': [1]})
    app.session_state['atac_input_df'] = pd.DataFrame({'old': [1]})
    app.session_state['integration_edge_results'] = pd.DataFrame({'old': [1]})
    with capture_downloads() as downloads:
        app.button(key='atac_validate_dar').click().run()
    assert not app.exception
    for key in ('atac_results', 'atac_input_df', 'integration_edge_results'):
        assert app.session_state[key] is None
    # With no RNA results and no valid ATAC results the export is not offered.
    assert 'results.zip' not in downloads


def _app(monkeypatch, payload: bytes, controls=True):
    uploaded = io.BytesIO(payload)
    uploaded.name = 'dar.csv'
    original = st.file_uploader

    def uploader(label, *args, **kwargs):
        return uploaded if label in {'ATAC input file', 'ATAC入力ファイル'} else original(label, *args, **kwargs)

    monkeypatch.setattr(st, 'file_uploader', uploader)
    app = AppTest.from_file(str(ROOT / 'Bulk_RNAseq_Analyzer.py'), default_timeout=60)
    app.session_state['lang_display'] = 'English'
    app.session_state['language_selector'] = 'English'
    app.session_state['atac_input_mode'] = 'dar_table'
    app.run()
    if controls:
        app.text_input(key='atac_dar_reference_condition').set_value('WT').run()
        app.text_input(key='atac_dar_test_condition').set_value('KO').run()
    return app


def _validate(app):
    with capture_downloads() as downloads:
        app.button(key='atac_validate_dar').click().run()
    return downloads


def _zip(downloads):
    return zipfile.ZipFile(io.BytesIO(downloads['results.zip']))


FLAGGED = ('chrom,start,end,log2FoldChange,padj,pvalue,padj_is_na,lfc_is_na\n'
           'chr1,10,20,2,0.01,0.005,False,False\n'
           'chr1,30,40,-2,1,0.001,True,False\n')


def test_app_exported_dar_standardized_csv_reimports_identically(monkeypatch):
    first = _validate(_app(monkeypatch, FLAGGED.encode()))
    with _zip(first) as archive:
        exported = archive.read('ATAC/dar_standardized.csv')
    app = _app(monkeypatch, exported)
    second = _validate(app)
    assert not app.exception
    assert list(app.session_state['atac_results']['accessibility_direction']) == ['opening', 'not_tested']
    assert list(app.session_state['atac_results']['padj_is_na']) == [False, True]
    with _zip(second) as archive:
        again = archive.read('ATAC/dar_standardized.csv')
    assert pd.read_csv(io.BytesIO(again)).equals(pd.read_csv(io.BytesIO(exported)))


def test_flagless_input_adds_no_explicit_flag_provenance(monkeypatch):
    text = ('chrom,start,end,log2FoldChange,padj\n'
            'chr1,10,20,2,0.01\nchr1,30,40,-2,\n')
    downloads = _validate(_app(monkeypatch, text.encode()))
    with _zip(downloads) as archive:
        report = json.loads(archive.read('ATAC/atac_validation.json'))
        manifest = json.loads(archive.read('Provenance/manifest.json'))
    assert 'dar_explicit_na_flags' not in json.dumps(report)
    assert 'dar_explicit_na_flags' not in json.dumps(manifest)


def _seed_old_state(app):
    app.session_state['atac_results'] = pd.DataFrame({'old': [1]})
    app.session_state['atac_input_df'] = pd.DataFrame({'old': [1]})
    app.session_state['integration_edge_results'] = pd.DataFrame({'old': [1]})


def test_invalid_flag_values_invalidate_old_data_and_keep_settings(monkeypatch):
    bad = FLAGGED.replace('False,False', '0,0', 1)
    app = _app(monkeypatch, bad.encode())
    _seed_old_state(app)
    downloads = _validate(app)
    assert not app.exception
    assert app.error
    for key in ('atac_results', 'atac_input_df', 'integration_edge_results'):
        assert app.session_state[key] is None
    assert app.text_input(key='atac_dar_reference_condition').value == 'WT'
    assert app.text_input(key='atac_dar_test_condition').value == 'KO'
    assert 'results.zip' not in downloads


def test_unreadable_header_invalidates_old_data(monkeypatch):
    app = _app(monkeypatch, b'', controls=False)
    _seed_old_state(app)
    app.run()
    assert not app.exception
    assert app.error
    for key in ('atac_results', 'atac_input_df', 'integration_edge_results'):
        assert app.session_state[key] is None
