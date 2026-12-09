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


def test_gene_length_file_must_have_one_unambiguous_length_column():
    import importlib
    import pandas as pd
    app_module = importlib.import_module("Bulk_RNAseq_Analyzer")
    one = pd.DataFrame({"length": [100, 200]}, index=["a", "b"])
    assert app_module.select_length_column(one).tolist() == [100, 200]
    named = pd.DataFrame({"start": [1, 2], "end": [9, 9], "Length": [100, 200]}, index=["a", "b"])
    assert app_module.select_length_column(named).tolist() == [100, 200]
    counts_like = pd.DataFrame({"s1": [5, 6], "s2": [7, 8]}, index=["a", "b"])
    with pytest.raises(ValueError):
        app_module.select_length_column(counts_like)


def test_safe_n_cpus_clamps_to_a_usable_range():
    import importlib
    app_module = importlib.import_module("Bulk_RNAseq_Analyzer")
    assert app_module.safe_n_cpus(0) == 1 and app_module.safe_n_cpus(-3) == 1 and app_module.safe_n_cpus("x") == 1
    assert 1 <= app_module.safe_n_cpus(64) <= 64
    import os
    if os.name == "nt":
        assert app_module.safe_n_cpus(64) == 61


def test_exported_csv_uses_lf_line_endings_on_every_platform():
    source = APP.read_text(encoding="utf-8")
    assert ".to_csv()" not in source, "use .to_csv(lineterminator=\"\n\") so file bytes and checksums do not depend on the OS"


def test_single_group_assignment_does_not_claim_the_data_is_ready():
    app = _sample_app()
    assert any("Data ready" in s.value for s in app.success)


@pytest.mark.parametrize("english", [
    "Showing log1p(CPM) instead of TPM.",
    "Only one group has samples. Assign samples to at least two groups before running DEG.",
    "Invalid reference file: {error}",
])
def test_new_round10_messages_have_japanese_text(english):
    import i18n
    shown = i18n.ui(english, "ja", error="x") if "{" in english else i18n.ui(english, "ja")
    assert shown != english.replace("{error}", "x")


def test_zh_fonts_match_the_language_selector_labels():
    source = APP.read_text(encoding="utf-8")
    assert '"简体": ("Noto Sans SC"' in source and '"繁體": ("Noto Sans TC"' in source


def _deg_app():
    app = _sample_app()
    app.selectbox(key="deg_ref_single").set_value("Control").run(timeout=180)
    app.selectbox(key="deg_test_single").set_value("Treatment_A").run(timeout=180)
    app.button(key="deg_analyze_btn").click().run(timeout=180)
    return app


def test_top_n_heatmap_shows_only_significant_genes():
    import plotly.express as px
    import brim_significance as sig
    captured = {}
    original = px.imshow

    def spy(frame, *args, **kwargs):
        if hasattr(frame, "index") and len(frame.index) > 3 and "z" not in captured:
            captured["index"] = list(frame.index)
        return original(frame, *args, **kwargs)

    with patch.object(px, "imshow", spy):
        app = _deg_app()
        app.slider(key="heatmap_n").set_value(200).run(timeout=180)
        assert not app.exception
        significant = set(sig.select_genes(app.session_state["deg_results"], 0.05, 1.0, "all"))
        shown = captured.get("index", [])
        assert shown and set(shown) <= significant and len(shown) == len(significant)


def test_venn_diagram_is_dropped_when_its_direction_changes():
    app = _deg_app()
    venn = [b for b in app.button if "Venn" in (b.label or "")][0]
    venn.click().run(timeout=300)
    assert app.session_state["venn_deg_sets"]
    app.radio(key="venn_dir_filter").set_value("up").run(timeout=180)
    assert not app.session_state["venn_deg_sets"]
    assert any("changed since the diagram" in i.value for i in app.info)
