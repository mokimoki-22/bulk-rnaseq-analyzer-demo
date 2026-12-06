"""Regression for the single-study identifier workflow on supported Streamlit versions."""
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / 'Bulk_RNAseq_Analyzer.py')


def test_single_study_sample_data_renders():
    app = AppTest.from_file(APP, default_timeout=120).run()
    app.button(key='mode_single').click().run()
    assert not app.exception
    sample = next(button for button in app.button if 'Sample Data' in button.label or 'サンプルデータ' in button.label)
    sample.click().run(timeout=120)
    assert not app.exception
    assert app.session_state['counts_df'] is not None


def test_single_study_identifier_input_and_results_render():
    frame = pd.DataFrame(
        np.random.default_rng(42).poisson(80, (120, 6)),
        index=[f'ENSMUSG{i:011d}' for i in range(120)],
        columns=[f's{i}' for i in range(1, 7)],
    )
    upload = io.BytesIO(frame.to_csv(index_label='gene_id').encode())
    upload.name = 'synthetic.csv'
    original_uploader = st.file_uploader

    def uploader(label, *args, **kwargs):
        if label in ('Count Matrix', 'カウントマトリックス'):
            return upload
        return original_uploader(label, *args, **kwargs)

    app = AppTest.from_file(APP, default_timeout=120).run()
    app.button(key='mode_single').click().run()
    assert not app.exception
    app.checkbox(key='p7_id_mode').check().run()
    assert not app.exception
    with patch.object(st, 'file_uploader', side_effect=uploader):
        app.run()
        app.button(key='p7_validate_rna').click().run()
        assert not app.exception
        assert list(app.session_state['counts_df'].index) == list(frame.index)
        for sample in ('s3', 's4', 's5', 's6'):
            app.selectbox(key=f'gs_{sample}').set_value('G2').run()
        analyze = next(button for button in app.button if button.label == 'Analyze')
        with patch('plotly.basedatatypes.BaseFigure.to_image', return_value=b'fake-image'):
            analyze.click().run(timeout=120)
        assert not app.exception
        result = app.session_state['deg_results']
        assert result is not None
        assert set(result.index) == set(frame.index)
