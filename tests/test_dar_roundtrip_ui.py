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
    if 'results.zip' in downloads:
        with zipfile.ZipFile(io.BytesIO(downloads['results.zip'])) as archive:
            assert not any(name.startswith(('ATAC/', 'Integration/', 'Partial_Comparison/'))
                           for name in archive.namelist())
