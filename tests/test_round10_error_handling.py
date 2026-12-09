"""Findings of the rho error-handling hunt."""
import json
from pathlib import Path
from unittest.mock import patch

import pydeseq2.dds as dds
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "Bulk_RNAseq_Analyzer.py"


def _sample_app():
    app = AppTest.from_file(str(APP), default_timeout=180)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run(timeout=180)
    app.button(key="mode_single").click().run(timeout=180)
    [b for b in app.button if "Sample Data" in b.label][0].click().run(timeout=180)
    return app


def _subheaders(app):
    return [s.value for s in app.subheader]


def test_a_failed_batch_contrast_is_shown_logged_and_recorded_in_the_manifest():
    original = dds.DeseqDataSet.deseq2

    def failing(self, *args, **kwargs):
        if set(self.obs["condition"].astype(str)) == {"Treatment_A", "Treatment_B"}:
            raise RuntimeError("singular matrix")
        return original(self, *args, **kwargs)

    stored = {}
    original_download = st.download_button

    def capture(label, data, file_name=None, mime=None, **kwargs):
        stored[file_name] = data
        return original_download(label, data, file_name=file_name, mime=mime, **kwargs)

    with patch.object(dds.DeseqDataSet, "deseq2", failing), patch("streamlit.download_button", side_effect=capture):
        app = _sample_app()
        app.button(key="batch_run_btn").click().run(timeout=180)
        assert not app.exception
        failures = app.session_state["batch_deg_failures"]
        assert len(failures) == 1 and "Treatment" in failures[0]["contrast"]
        assert any("failed and is not in the results" in e.value for e in app.error)
        assert any("FAILED" in entry["details"] for entry in app.session_state["analysis_log"])
        assert len(app.session_state["batch_deg_results"]) == 2
        manifest = json.loads(stored["manifest.json"])
        assert manifest["settings"]["rna"]["batch_failed_contrasts"][0]["contrast"] == failures[0]["contrast"]


def test_tpm_without_gene_lengths_does_not_blank_the_export_tab():
    app = _sample_app()
    app.selectbox(key="deg_ref_single").set_value("Control").run(timeout=180)
    app.selectbox(key="deg_test_single").set_value("Treatment_A").run(timeout=180)
    app.button(key="deg_analyze_btn").click().run(timeout=180)
    app.radio(key="norm_method").set_value("TPM").run(timeout=180)
    assert not app.exception
    assert any("Gene length data is required" in e.value for e in app.error)
    assert any("Package Export" in s for s in _subheaders(app)), "later tabs must still render"


def test_deconvolution_with_a_missing_upload_does_not_blank_the_export_tab():
    app = _sample_app()
    app.selectbox(key="deg_ref_single").set_value("Control").run(timeout=180)
    app.selectbox(key="deg_test_single").set_value("Treatment_A").run(timeout=180)
    app.button(key="deg_analyze_btn").click().run(timeout=180)
    app.radio(key="decon_ref_choice").set_value("Upload LM22 or custom CSV").run(timeout=180)
    [b for b in app.button if b.label == "Deconvolve"][0].click().run(timeout=180)
    assert any("Package Export" in s for s in _subheaders(app))


def test_the_app_never_calls_st_stop_inside_a_tab():
    source = APP.read_text(encoding="utf-8")
    assert "st.stop()" not in source, "use `raise TabHalt` so that the tabs after this one still render"


def test_tab_guard_swallows_only_tab_halt():
    import importlib
    app_module = importlib.import_module("Bulk_RNAseq_Analyzer")
    with app_module.tab_guard():
        raise app_module.TabHalt
    with pytest.raises(ValueError):
        with app_module.tab_guard():
            raise ValueError("real errors must still surface")


def test_a_failed_online_lookup_is_not_served_from_the_cache():
    import importlib
    app_module = importlib.import_module("Bulk_RNAseq_Analyzer")
    calls = []

    class Cached:
        def __call__(self, *args, **kwargs):
            calls.append(1)
            return {}, "failed"

        def clear(self):
            calls.append("cleared")

    event = {"requests": [], "lookup_outcome": None}
    app_module.service_lookup(event, Cached(), ["g"], "mouse")
    assert "cleared" in calls


def test_short_error_is_one_bounded_line():
    import importlib
    app_module = importlib.import_module("Bulk_RNAseq_Analyzer")
    text = app_module.short_error(RuntimeError("line1\n  File C:/x/y.py\n" + "z" * 500))
    assert "\n" not in text and len(text) <= 240
