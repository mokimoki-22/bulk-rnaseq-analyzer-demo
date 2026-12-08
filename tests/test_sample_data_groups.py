from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"


def test_sample_data_keeps_its_three_groups_and_validation_mentions_merged_duplicates():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.button[0].click().run()
    [button] = [b for b in at.button if "サンプル" in b.label or "Sample" in b.label]
    button.click().run()
    metadata = at.session_state["metadata"]
    assert metadata["condition"].value_counts().to_dict() == {"Control": 4, "Treatment_A": 4, "Treatment_B": 4}
    assert at.session_state["conditions"] == ["Control", "Treatment_A", "Treatment_B"]
    text = " ".join(m.value for m in at.markdown)
    assert "なし" not in text.split("遺伝子名の重複")[1][:20]
