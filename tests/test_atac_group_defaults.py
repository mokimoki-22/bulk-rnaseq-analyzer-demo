import io
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"


def _app(monkeypatch, rna_metadata):
    text = "peak,c1,t1,c2,t2\nchr1:100-200,20,21,22,23\nchr1:300-400,40,41,42,43\n"
    uploaded = io.BytesIO(text.encode())
    uploaded.name = "atac.csv"
    original = st.file_uploader
    monkeypatch.setattr(st, "file_uploader", lambda label, *a, **k: uploaded if label in ("ATAC input file", "ATAC入力ファイル") else original(label, *a, **k))
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.session_state["upload_mode"] = "single"
    if rna_metadata is not None:
        app.session_state["metadata"] = rna_metadata
    app.run()
    app.button(key="atac_load_counts").click().run()
    return app


def test_interleaved_atac_samples_are_prefilled_from_matching_rna_names(monkeypatch):
    meta = pd.DataFrame({"condition": ["ctl", "trt", "ctl", "trt"]}, index=["c1", "t1", "c2", "t2"])
    app = _app(monkeypatch, meta)
    values = {s: app.text_input(key=f"atac_condition_{s}").value for s in ("c1", "t1", "c2", "t2")}
    assert values == {"c1": "ctl", "t1": "trt", "c2": "ctl", "t2": "trt"}


def test_unmatched_atac_samples_have_no_guessed_group(monkeypatch):
    app = _app(monkeypatch, None)
    assert all(app.text_input(key=f"atac_condition_{s}").value == "" for s in ("c1", "t1", "c2", "t2"))
    assert any("condition name" in w.value for w in app.warning)


def test_changed_atac_condition_for_a_matching_rna_sample_is_flagged(monkeypatch):
    meta = pd.DataFrame({"condition": ["ctl", "trt", "ctl", "trt"]}, index=["c1", "t1", "c2", "t2"])
    app = _app(monkeypatch, meta)
    app.text_input(key="atac_condition_c1").set_value("trt").run()
    assert any("differs from the RNA assignment" in w.value and "c1" in w.value for w in app.warning)
