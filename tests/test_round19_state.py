"""Round 19: workflow-state fixes (settings survive an ATAC reset, stale log lines, stale gene lengths)."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_atac_ui import ROOT, _install_atac_uploader, _uploaded  # noqa: E402

DAR = "chrom,start,end,log2FoldChange,padj\nchr1,100,200,1.5,0.01\nchr1,300,400,-1.5,0.02\n"


def _validated_app(monkeypatch):
    _install_atac_uploader(monkeypatch, _uploaded(DAR, "atac_dar.csv"))
    app = AppTest.from_file(str(ROOT / "Bulk_RNAseq_Analyzer.py"), default_timeout=60)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.session_state["atac_input_mode"] = "dar_table"
    app.run()
    app.text_input(key="atac_dar_reference_condition").set_value("Control").run()
    app.text_input(key="atac_dar_test_condition").set_value("Treated").run()
    app.button(key="atac_validate_dar").click().run()
    assert not app.exception
    return app


def test_annotation_settings_survive_an_atac_reset(monkeypatch):
    app = _validated_app(monkeypatch)
    app.radio(key="atac_species").set_value("Mouse").run()
    app.number_input(key="atac_upstream").set_value(5000).run()
    app.number_input(key="atac_maximum_distance").set_value(50000).run()
    assert app.session_state["atac_genome_build"] == "mm10"
    # A threshold change discards the DAR results (and the annotation widgets are no longer drawn).
    app.session_state["atac_results"] = None
    app.run()
    app.run()
    assert not app.exception
    assert app.session_state["atac_species"] == "Mouse"
    assert app.session_state["atac_genome_build"] == "mm10"
    assert app.session_state["atac_upstream"] == 5000
    assert app.session_state["atac_maximum_distance"] == 50000


def test_contrast_reset_drops_log_lines_of_discarded_results():
    from unittest.mock import MagicMock

    source = (ROOT / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
    start = source.index("def reset_contrast_results")
    end = source.index("def reset_threshold_dependent_results")
    state = {"analysis_log": [{"action": "DEG"}, {"action": "KEGG Run"}, {"action": "GO Run"},
                              {"action": "TF Activity"}, {"action": "Deconvolution"}, {"action": "Batch DEG"}]}
    namespace = {"st": MagicMock(session_state=state), "reset_integration_results": lambda: None}
    exec(source[start:end], namespace)
    namespace["reset_contrast_results"]()
    assert [entry["action"] for entry in state["analysis_log"]] == ["DEG", "Batch DEG"]


def test_gene_lengths_are_dropped_when_tpm_is_not_selected():
    app = AppTest.from_file(str(ROOT / "Bulk_RNAseq_Analyzer.py"), default_timeout=60)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run()
    app.button[0].click().run()          # sample data
    assert not app.exception
    import pandas as pd
    app.session_state["gene_lengths"] = pd.Series({"x": 100.0})
    app.run()
    assert app.session_state["gene_lengths"] is None
