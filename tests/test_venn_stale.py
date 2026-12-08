from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"


def test_changing_thresholds_clears_venn_sets_even_without_a_single_contrast_result():
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state["upload_mode"] = "single"
    app.run()
    app.session_state["venn_deg_sets"] = {"a_vs_b": {"up": {"G1"}, "down": set()}}
    app.session_state["deg_t"] = (1.0, 0.05)
    app.session_state["deg_results"] = None
    app.slider(key="sb_lfc_t").set_value(3.0).run()
    assert app.session_state["venn_deg_sets"] is None
