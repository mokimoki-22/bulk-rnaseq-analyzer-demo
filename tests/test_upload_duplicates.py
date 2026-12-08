import io
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"


def test_uploaded_duplicate_gene_rows_are_summed_counted_and_shown(monkeypatch):
    text = "gene,a,b\nDup,1,2\nDup,3,4\nOther,5,6\n"
    uploaded = io.BytesIO(text.encode())
    uploaded.name = "counts.csv"
    original = st.file_uploader

    def uploader(label, *args, **kwargs):
        return uploaded if kwargs.get("type") == ["csv", "tsv", "txt"] and "ength" not in str(label) else original(label, *args, **kwargs)

    monkeypatch.setattr(st, "file_uploader", uploader)
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run()
    app.button[0].click().run()
    [load] = [b for b in app.button if b.label == "Load"]
    load.click().run()
    assert not app.exception
    assert app.session_state["counts_df"].loc["Dup"].tolist() == [4, 6]
    assert app.session_state["sample_duplicate_gene_rows_merged"] == 1
    text_all = " ".join(m.value for m in app.markdown)
    assert "Merged 1 duplicate" in text_all
