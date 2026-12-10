"""Round 22: Salmon/RSEM-style estimated counts and nf-core style annotation columns."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_round15_real_inputs import _load_in_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
NAMESPACE = {"pd": pd, "np": np}
exec(SOURCE[SOURCE.index("def round_estimated_counts"):SOURCE.index("def prepare_gene_lengths")], NAMESPACE)
round_estimated = NAMESPACE["round_estimated_counts"]
prepare = NAMESPACE["prepare_count_matrix"]

SALMON = ("gene_id\tgene_name\tctl1\tctl2\ttrt1\ttrt2\n"
          "ENSG1\tTP53\t10.4\t12.6\t30.0\t28.5\n"
          "ENSG2\tMYC\t100.2\t99.7\t10.1\t12.0\n")


def test_rounding_reports_how_many_values_changed():
    frame = pd.DataFrame({"a": [1.4, 2.0], "b": [3.6, 4.0]}, index=["g1", "g2"])
    rounded, info = round_estimated(frame)
    assert rounded.to_numpy().tolist() == [[1.0, 4.0], [2.0, 4.0]]
    assert info["values_rounded"] == 2 and info["values_total"] == 4 and abs(info["max_change"] - 0.4) < 1e-9
    assert prepare(rounded).dtypes.eq(np.int64).all()


def test_integer_tables_are_not_touched_and_bad_tables_keep_their_own_error():
    ints = pd.DataFrame({"a": [1, 2]}, index=["g1", "g2"])
    assert round_estimated(ints)[1] is None
    negative = pd.DataFrame({"a": [1.5, -2.5]}, index=["g1", "g2"])
    assert round_estimated(negative)[1] is None
    with pytest.raises(ValueError, match="negative"):
        prepare(negative)


def test_decimals_without_the_option_explain_the_fix():
    with pytest.raises(ValueError, match="Round non-integer counts"):
        prepare(pd.DataFrame({"a": [1.5, 2.0]}, index=["g1", "g2"]))


def test_salmon_table_with_gene_name_column_loads_after_ticking_the_option(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    uploaded = io.BytesIO(SALMON.encode())
    uploaded.name = "salmon.merged.gene_counts.tsv"
    original = st.file_uploader
    monkeypatch.setattr(st, "file_uploader", lambda label, *a, **k: uploaded if k.get("type") == ["csv", "tsv", "txt"] and "ength" not in str(label) else original(label, *a, **k))
    app = AppTest.from_file(str(ROOT / "Bulk_RNAseq_Analyzer.py"), default_timeout=120)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run()
    app.button(key="mode_single").click().run()
    app.checkbox(key="round_estimated_counts").check().run()
    [load] = [b for b in app.button if b.label == "Load"]
    load.click().run()
    assert not app.exception
    counts = app.session_state["counts_df"]
    assert list(counts.columns) == ["ctl1", "ctl2", "trt1", "trt2"]
    assert counts.loc["ENSG1"].tolist() == [10, 13, 30, 28]            # 28.5 rounds half to even
    kinds = {note[0] for note in app.session_state["rna_input_notes"]}
    assert {"annotation_columns", "rounded_estimated_counts"} <= kinds
    shown = " ".join(i.value for i in app.info)
    assert "Rounded" in shown


def test_without_the_option_the_decimal_table_is_rejected_with_a_hint(monkeypatch):
    app = _load_in_app(monkeypatch, SALMON, "salmon.tsv")
    assert not app.exception
    assert app.session_state["counts_df"] is None or app.session_state["counts_df"].shape[0] != 2
    assert any("Round non-integer counts" in e.value for e in app.error)


def test_upload_limit_allows_large_peak_count_tables():
    import tomllib

    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["maxUploadSize"] >= 1000
    assert config["browser"]["gatherUsageStats"] is False
