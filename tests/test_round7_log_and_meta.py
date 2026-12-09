"""The analysis log must describe what is exported; meta-analysis BH counts only genes that were combined."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from streamlit.testing.v1 import AppTest

from rna_support import capture_downloads

ROOT = Path(__file__).resolve().parents[1]
_SOURCE = (ROOT / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
_NS = {"pd": pd, "np": np, "multipletests": multipletests}
exec(_SOURCE[_SOURCE.index("def bh_over_combined"):_SOURCE.index("def log_analysis_replacing")], _NS)


def test_bh_counts_only_genes_that_were_combined():
    p = pd.Series([1e-6] * 50 + [np.nan] * 50, index=[f"g{i}" for i in range(100)])
    eligible = pd.Series([True] * 50 + [False] * 50, index=p.index)
    padj = _NS["bh_over_combined"](p, eligible)
    assert np.allclose(padj.iloc[:50], 1e-6)                       # not 2e-6: the 50 untestable genes are not tests
    assert padj.iloc[50:].isna().all()


def test_bh_excludes_genes_with_too_few_studies_even_when_they_have_a_p_value():
    p = pd.Series([0.01, 0.02, 0.03, 0.5], index=list("abcd"))
    eligible = pd.Series([True, True, True, False], index=p.index)
    padj = _NS["bh_over_combined"](p, eligible)
    assert np.allclose(padj[["a", "b", "c"]], multipletests([0.01, 0.02, 0.03], method="fdr_bh")[1])
    assert np.isnan(padj["d"])


def _sample_app():
    app = AppTest.from_file(str(ROOT / "Bulk_RNAseq_Analyzer.py"), default_timeout=180)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run(timeout=180)
    app.button(key="mode_single").click().run(timeout=180)
    [sample] = [b for b in app.button if "Sample Data" in b.label]
    sample.click().run(timeout=180)
    return app


def _log(app):
    return [(e["action"], e["details"]) for e in app.session_state["analysis_log"]]


def test_single_deg_run_is_logged_with_thresholds_and_filter_change_keeps_its_entry():
    app = _sample_app()
    app.button(key="deg_analyze_btn").click().run(timeout=180)
    deg = [d for a, d in _log(app) if a == "DEG"]
    assert len(deg) == 1 and "padj threshold" in deg[0] and "log2FC" in deg[0]
    app.checkbox(key="filter_enable").set_value(True).run(timeout=180)
    assert [a for a, _ in _log(app)].count("Low-count filtering applied") == 1
    app.number_input(key="filter_min_count").set_value(30).run(timeout=180)
    entries = [d for a, d in _log(app) if a == "Low-count filtering applied"]
    assert len(entries) == 1 and "Threshold: 30" in entries[0]
