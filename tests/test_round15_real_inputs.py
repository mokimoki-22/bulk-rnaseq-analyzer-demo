"""Count files as aligners and R actually write them (found by a real-world input hunt)."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SOURCE = (Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
_NS = {"pd": pd, "np": np}
exec(_SOURCE[_SOURCE.index("def prepare_count_matrix"):_SOURCE.index("def prepare_gene_lengths")], _NS)
read_count_matrix_file = _NS["read_count_matrix_file"]
read_count_sample_names = _NS["read_count_sample_names"]
prepare_count_matrix = _NS["prepare_count_matrix"]
count_matrix_shape_note = _NS["count_matrix_shape_note"]


def _frame(text, sep=","):
    return read_count_matrix_file(io.BytesIO(text.encode("utf-8")), sep)


def test_htseq_summary_rows_are_not_genes_and_do_not_distort_library_size():
    frame = _frame("gene,s1,s2\nG1,10,20\nG2,5,6\n__no_feature,100,100\n__ambiguous,5,5\n"
                   "__too_low_aQual,1,1\n__not_aligned,1,1\n__alignment_not_unique,1,1\n")
    assert list(frame.index) == ["G1", "G2"]
    kind, names = frame.attrs["input_notes"][0]
    assert kind == "aggregate_rows" and len(names) == 5
    assert prepare_count_matrix(frame).sum().tolist() == [15, 26]


def test_star_reads_per_gene_summary_rows_are_removed():
    frame = _frame("gene\tcounts\nN_unmapped\t100\nN_multimapping\t50\nN_noFeature\t30\nN_ambiguous\t5\nG1\t10\nG2\t20\n", "\t")
    assert list(frame.index) == ["G1", "G2"]


def test_a_real_gene_that_merely_starts_like_a_summary_row_is_kept():
    frame = _frame("gene,s1\nN_unmappedX,3\n__no_feature_like,4\nG1,5\n")
    assert list(frame.index) == ["N_unmappedX", "__no_feature_like", "G1"]
    assert not frame.attrs["input_notes"]


FEATURECOUNTS = ("# Program:featureCounts v2.0.1; Command:\"featureCounts\" -a genes.gtf\n"
                 "Geneid\tChr\tStart\tEnd\tStrand\tLength\tctl1.bam\tctl2.bam\ttrt1.bam\n"
                 "G1\tchr1\t100\t900\t+\t800\t10\t12\t30\n"
                 "G2\tchr2\t5\t55\t-\t50\t7\t8\t1\n")


def test_featurecounts_comment_line_and_annotation_columns_are_handled():
    frame = _frame(FEATURECOUNTS, "\t")
    assert list(frame.columns) == ["ctl1.bam", "ctl2.bam", "trt1.bam"]
    assert prepare_count_matrix(frame).loc["G1"].tolist() == [10, 12, 30]
    assert frame.attrs["input_notes"] == [("annotation_columns", ["Chr", "Start", "End", "Strand", "Length"])]


def test_sample_names_helper_agrees_with_the_loaded_columns():
    names = read_count_sample_names(io.BytesIO(FEATURECOUNTS.encode()), "\t")
    assert names == list(_frame(FEATURECOUNTS, "\t").columns)


def test_a_lone_length_column_is_not_treated_as_a_sample():
    frame = _frame("Geneid,Length,s1,s2\nG1,800,10,20\nG2,50,3,4\n")
    assert list(frame.columns) == ["s1", "s2"]


def test_sample_columns_named_like_annotation_without_the_featurecounts_signature_are_kept():
    frame = _frame("gene,start,end,s1\nG1,1,2,3\n")
    assert list(frame.columns) == ["start", "end", "s1"]


def test_duplicate_sample_names_are_still_rejected_after_the_change():
    with pytest.raises(ValueError, match="Duplicate sample names"):
        _frame("gene,a,a\nG1,1,2\n")


def test_a_transposed_matrix_is_flagged():
    wide = pd.DataFrame(np.ones((3, 40), dtype=int), index=["G1", "G2", "G3"], columns=[f"s{i}" for i in range(40)])
    assert count_matrix_shape_note(wide) == ("transposed", ["3", "40"])
    assert count_matrix_shape_note(wide.T) is None


def _load_in_app(monkeypatch, text, name):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    uploaded = io.BytesIO(text.encode())
    uploaded.name = name
    original = st.file_uploader
    monkeypatch.setattr(st, "file_uploader", lambda label, *a, **k: uploaded if k.get("type") == ["csv", "tsv", "txt"] and "ength" not in str(label) else original(label, *a, **k))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"), default_timeout=120)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run()
    app.button[0].click().run()
    [load] = [b for b in app.button if b.label == "Load"]
    load.click().run()
    return app


def test_the_app_loads_a_featurecounts_table_and_tells_the_user_what_it_ignored(monkeypatch):
    text = FEATURECOUNTS + "__no_feature\t0\t0\t0\t0\t0\t900\t900\t900\n"
    app = _load_in_app(monkeypatch, text, "counts.txt")
    assert not app.exception
    counts = app.session_state["counts_df"]
    assert list(counts.index) == ["G1", "G2"] and list(counts.columns) == ["ctl1.bam", "ctl2.bam", "trt1.bam"]
    shown = " ".join(i.value for i in app.info)
    assert "summary row" in shown and "annotation column" in shown
    [source] = app.session_state["rna_input_files"]
    assert {entry["kind"] for entry in source["input_cleaning"]} == {"aggregate_rows", "annotation_columns"}


def test_the_app_warns_when_the_matrix_looks_transposed(monkeypatch):
    wide = pd.DataFrame(np.arange(1, 31 * 3 + 1).reshape(3, 31), columns=[f"s{i}" for i in range(31)], index=["G1", "G2", "G3"])
    text = wide.to_csv(lineterminator="\n")
    app = _load_in_app(monkeypatch, text, "transposed.csv")
    assert not app.exception
    assert any("transposed" in w.value for w in app.warning)


# ── ATAC: peak identifier spellings and GRanges-style columns ───────────────────────────────────────────────────

@pytest.mark.parametrize("peak_id", ["chr1:100-200", "chr1-100-200", "chr1_100_200", " chr1:100-200 ", "chr1_KI270706v1_random:100-200"])
def test_common_peak_id_spellings_parse_to_the_same_coordinates(peak_id):
    import brim_atac
    parsed = brim_atac.parse_peak_coordinates([peak_id]).iloc[0]
    assert (parsed["start"], parsed["end"]) == (100, 200)
    assert parsed["chrom"] == peak_id.strip().replace("chr1-100-200", "chr1").replace("chr1_100_200", "chr1").split(":")[0]


@pytest.mark.parametrize("bad", ["chr1:abc-200", "chr1:100", "peak_1", "chr1:200-100", "chr1:1,000-2,000"])
def test_malformed_peak_ids_are_still_rejected(bad):
    import brim_atac
    with pytest.raises(brim_atac.CoordinateSystemError):
        brim_atac.parse_peak_coordinates([bad])


def test_columns_mode_accepts_granges_names_and_rejects_annotation_columns():
    import brim_atac
    text = "seqnames,start,end,s1,s2\nchr1,100,200,5,6\n"
    result = brim_atac.read_peak_count_matrix(io.BytesIO(text.encode()), ",", "columns", "0-based")
    assert list(result["peak_id"]) == ["chr1:100-200"] and {"s1", "s2"} <= set(result.columns)
    with pytest.raises(brim_atac.PeakCountMatrixError, match="width"):
        brim_atac.read_peak_count_matrix(io.BytesIO(b"chrom,start,end,width,s1,s2\nchr1,100,200,100,5,6\n"), ",", "columns", "0-based")


@pytest.mark.parametrize("name, text, expected", [
    ("counts.csv", "gene\ts1\ts2\nG1\t1\t2\n", "\t"),        # tab-separated file saved as .csv
    ("counts.txt", "gene,s1,s2\nG1,1,2\n", ","),             # comma-separated file saved as .txt
    ("counts.csv", "gene;s1;s2\nG1;1;2\n", ";"),             # semicolon CSV from a European Excel
    ("counts.csv", "gene,s1,s2\nG1,1,2\n", ","),
    ("counts.tsv", "# Program:featureCounts\nGeneid\tChr\tStart\ns\n", "\t"),
])
def test_separator_follows_the_header_when_the_extension_disagrees(name, text, expected):
    detect = _NS["detect_count_separator"]
    assert detect(io.BytesIO(text.encode()), name) == expected


def test_a_semicolon_file_loads_end_to_end():
    detect = _NS["detect_count_separator"]
    data = io.BytesIO(b"gene;s1;s2\nG1;1;2\nG2;3;4\n")
    assert prepare_count_matrix(read_count_matrix_file(data, detect(data, "counts.csv"))).loc["G2"].tolist() == [3, 4]


def test_excel_trailing_empty_column_and_blank_lines_are_dropped():
    frame = _frame("gene,s1,s2,\nG1,1,2,\nG2,3,4,\n,,,\n,,,\n")
    assert list(frame.columns) == ["s1", "s2"] and list(frame.index) == ["G1", "G2"]
    assert prepare_count_matrix(frame).shape == (2, 2)


def test_a_real_empty_sample_name_is_still_rejected():
    with pytest.raises(ValueError, match="Sample names must not be empty"):
        _frame("gene,s1,,s3\nG1,1,2,3\n")


def test_a_gene_row_with_no_name_but_counts_is_still_rejected():
    with pytest.raises(ValueError, match="Gene names must not be empty"):
        prepare_count_matrix(_frame("gene,s1,s2\n,1,2\nG2,3,4\n"))


def test_r_write_table_header_gets_an_actionable_message():
    with pytest.raises(ValueError, match="empty first header cell"):
        _frame("s1\ts2\nG1\t1\t2\nG2\t3\t4\n", "\t")


def test_custom_peak_ids_survive_chromosome_standardisation():
    import brim_atac
    frame = pd.DataFrame({"peak_id": ["peak_1", "1:30-40"], "chrom": ["1", "1"], "start": [10, 30], "end": [20, 40]})
    result, _ = brim_atac.standardize_chromosomes(frame, "hg38")
    assert result["peak_id"].tolist() == ["peak_1", "chr1:30-40"]
    assert result["original_peak_id"].tolist() == ["peak_1", "1:30-40"]
    assert result["chrom"].tolist() == ["chr1", "chr1"]
