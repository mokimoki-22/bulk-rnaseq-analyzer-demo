"""Regression tests for the numerical / sequence bugs found in the zeta-eta-theta hunt (2026-12-08)."""
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from rna_support import result_app, small_counts
from test_rna_export import flagged_results

APP = Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"


def test_lfc_threshold_zero_gives_a_zero_lfc_gene_no_direction():
    module = importlib.import_module("Bulk_RNAseq_Analyzer")
    frame = pd.DataFrame({"baseMean": [10.0] * 3, "log2FoldChange": [0.0, 1.5, -1.5],
                          "padj": [0.001] * 3, "padj_is_na": False, "lfc_is_na": False}, index=["zero", "up", "down"])
    for figure in (module.plot_volcano_plotly(frame, 0.05, 0.0, "#f00", "#00f"), module.plot_ma_plotly(frame, 0.05, 0.0)):
        directed = {name for trace in figure.data if trace.name in ("Up", "Down")
                    for name in (trace.hovertext if trace.hovertext is not None else trace.text)}
        assert "zero" not in directed and {"up", "down"} <= directed


def test_untested_gene_is_not_a_measured_zero_in_the_meta_analysis():
    base = flagged_results()

    def study(p, lfc):
        frame = base.copy()
        frame["pvalue"], frame["padj"], frame["log2FoldChange"] = p, p, lfc
        return frame

    a, b, c = study(0.001, 1.5), study(0.002, 1.3), study(0.003, 1.2)
    gene = a.index[0]
    c.loc[gene, ["pvalue"]] = np.nan                      # untested in study C, as run_deg records it
    c.loc[gene, ["padj", "log2FoldChange"]] = [1.0, 0.0]
    c.loc[gene, ["padj_is_na", "lfc_is_na"]] = True
    app = result_app(a)
    app.session_state["batch_deg_results"] = {"sa": a, "sb": b, "sc": c}
    app.session_state["batch_deg_provenance"] = {"sa": "A", "sb": "B", "sc": "C"}
    app.session_state["multi_study_names"] = ["A", "B", "C"]
    app.run()
    app.button(key="meta_plot_btn").click().run()
    assert not app.exception
    matrix = app.session_state["lfc_meta_matrix"]
    assert matrix.loc[gene].isna().sum() >= 1                      # the untested cell is missing, not 0.0
    assert not (matrix.loc[gene].dropna() == 0).any()
    assert not np.isnan(matrix.loc[gene, "meta_padj"])             # two agreeing studies are enough


def test_correlation_panel_uses_the_loaded_gene_lengths_under_tpm():
    counts, _ = small_counts()
    app = result_app(flagged_results())
    app.session_state["norm_method"] = "TPM"
    app.session_state["gene_lengths"] = pd.Series(np.arange(1, 9) * 1000.0, index=counts.index)
    app.run()
    assert not app.exception
    assert not [e.value for e in app.error if "length" in e.value.lower()]
    assert len(app.main.get("download_button")) >= 8            # the page was not cut off by st.stop()


def _app_with_results_in_single_mode():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    app.button[0].click().run()
    [sample_button] = [b for b in app.button if "サンプル" in b.label or "Sample" in b.label]
    sample_button.click().run()
    app.session_state["deg_results"] = flagged_results()
    app.session_state["last_contrast"] = "Treatment_A vs Control"
    app.session_state["rna_contrast"] = {"reference": "Control", "test": "Treatment_A"}
    return app


def test_group_name_error_detour_does_not_leave_results_for_the_old_groups():
    app = _app_with_results_in_single_mode()
    app.text_input(key="gn_1").set_value("Control").run()          # duplicate name -> error, script stops
    app.text_input(key="gn_1").set_value("Q").run()
    assert app.session_state["deg_results"] is None
    assert app.session_state["last_contrast"] == ""


def test_switching_between_single_and_multi_clears_results_of_the_other_mode():
    app = _app_with_results_in_single_mode()
    assert app.session_state["deg_results"] is not None
    app.button(key="mode_multi").click().run()
    assert app.session_state["upload_mode"] == "multi"
    assert app.session_state["deg_results"] is None
