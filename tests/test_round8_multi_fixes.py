"""Multi-study fixes found by the xi hunt."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def _study_file(name, seed):
    rng = np.random.default_rng(seed)
    counts = pd.DataFrame(rng.integers(20, 400, (30, 6)), index=[f"G{i}" for i in range(30)],
                          columns=[f"{name}_c1", f"{name}_c2", f"{name}_c3", f"{name}_d1", f"{name}_d2", f"{name}_d3"])
    handle = io.BytesIO(counts.to_csv().encode())
    handle.name = f"{name}.csv"
    return handle


def _multi_app(monkeypatch):
    files = [_study_file("A", 1)]
    original = st.file_uploader

    def uploader(label, *args, **kwargs):
        if kwargs.get("key") == "multi_files":
            for handle in files:
                handle.seek(0)
            return files
        return original(label, *args, **kwargs)

    monkeypatch.setattr(st, "file_uploader", uploader)
    app = AppTest.from_file(str(ROOT / "Bulk_RNAseq_Analyzer.py"), default_timeout=180)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run(timeout=180)
    app.button(key="mode_multi").click().run(timeout=180)
    return app


def test_renaming_a_group_in_multi_mode_keeps_its_samples(monkeypatch):
    app = _multi_app(monkeypatch)
    for sample in ("A_d1", "A_d2", "A_d3"):
        app.selectbox(key=f"study_gs_0_{sample}").set_value("Disease")
    app.run(timeout=180)
    app.text_input(key="study_gn_0_1").set_value("Disease2").run(timeout=180)
    assigned = {sample: app.selectbox(key=f"study_gs_0_{sample}").value for sample in ("A_c1", "A_d1", "A_d2", "A_d3")}
    assert assigned == {"A_c1": "Control", "A_d1": "Disease2", "A_d2": "Disease2", "A_d3": "Disease2"}


def test_venn_in_multi_mode_without_batch_results_does_not_run_a_cross_study_deg():
    source = (ROOT / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
    assert 'if _upload_mode_venn == "multi" and _batch_res:' not in source
    assert 'if _upload_mode_venn == "multi":' in source


def test_duplicate_gene_rows_in_a_multi_study_upload_are_counted(monkeypatch):
    rng = np.random.default_rng(5)
    counts = pd.DataFrame(rng.integers(20, 400, (10, 6)), index=[f"G{i}" for i in range(10)],
                          columns=["A_c1", "A_c2", "A_c3", "A_d1", "A_d2", "A_d3"])
    counts = pd.concat([counts, counts.iloc[:2]])                       # G0 and G1 appear twice
    handle = io.BytesIO(counts.to_csv().encode())
    handle.name = "A.csv"
    original = st.file_uploader
    monkeypatch.setattr(st, "file_uploader", lambda label, *a, **k: [handle] if k.get("key") == "multi_files" else original(label, *a, **k))
    app = AppTest.from_file(str(ROOT / "Bulk_RNAseq_Analyzer.py"), default_timeout=180)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run(timeout=180)
    app.button(key="mode_multi").click().run(timeout=180)
    for sample in ("A_d1", "A_d2", "A_d3"):
        app.selectbox(key=f"study_gs_0_{sample}").set_value("Disease")
    app.run(timeout=180)
    app.button(key="multi_load_btn").click().run(timeout=180)
    assert app.session_state["sample_duplicate_gene_rows_merged"] == 2


def test_opposite_orientation_contrasts_are_detected():
    source = (ROOT / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
    namespace = {"re": __import__("re")}
    start = source.index("def opposite_orientation_contrasts")
    exec(source[start:source.index("def bh_over_combined")], namespace)
    detect = namespace["opposite_orientation_contrasts"]
    assert detect(["[A] Disease_vs_[A] Control", "[B] Control_vs_[B] Disease"]) == [
        "[A] Disease_vs_[A] Control", "[B] Control_vs_[B] Disease"]
    assert detect(["[A] Disease_vs_[A] Control", "[B] Disease_vs_[B] Control"]) == []
    assert detect(["[A] T1_vs_[A] Control", "[A] T2_vs_[A] Control", "[B] T1_vs_[B] Control"]) == []
