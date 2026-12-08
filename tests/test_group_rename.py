from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"


def test_renaming_a_group_keeps_its_samples():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    app.button[0].click().run()
    [sample_button] = [b for b in app.button if "サンプル" in b.label or "Sample" in b.label]
    sample_button.click().run()
    app.text_input(key="gn_2").set_value("Treated_B").run()
    conditions = app.session_state["metadata"]["condition"].value_counts().to_dict()
    assert conditions == {"Control": 4, "Treatment_A": 4, "Treated_B": 4}
