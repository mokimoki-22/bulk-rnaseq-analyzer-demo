"""Input-shape safety for the RNA count matrix reader (found by adversarial input probing)."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SOURCE = (Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
_NS = {"pd": pd, "np": np}
exec(_SOURCE[_SOURCE.index("def prepare_count_matrix"):_SOURCE.index("def prepare_gene_lengths")], _NS)
read_count_matrix_file = _NS["read_count_matrix_file"]
prepare_count_matrix = _NS["prepare_count_matrix"]


def _load(text, sep=","):
    return prepare_count_matrix(read_count_matrix_file(io.BytesIO(text.encode("utf-8")), sep))


def test_valid_matrix_still_loads():
    counts = _load("gene,a,b\ng1,1,2\ng2,3,4\n")
    assert list(counts.columns) == ["a", "b"] and counts.shape == (2, 2)


def test_rows_with_extra_field_do_not_turn_gene_column_into_a_sample():
    # e.g. decimal commas: "1,5" splits into two fields
    with pytest.raises(ValueError, match="more fields than the header"):
        _load("gene,a,b\ng1,1,5,2\ng2,3,4,5\n")


def test_absurdly_large_counts_are_rejected_not_wrapped():
    with pytest.raises(ValueError, match="too large"):
        _load("gene,a,b\ng1,10,20\ng2,1e20,3\n")


def test_surrounding_whitespace_in_gene_and_sample_names_is_stripped():
    counts = _load("gene,a, b\ng1,1,2\n g1,3,4\n")
    assert list(counts.index) == ["g1"] and list(counts.columns) == ["a", "b"]
    assert counts.loc["g1"].tolist() == [4, 6]


def test_samples_equal_after_stripping_are_rejected():
    with pytest.raises(ValueError, match="Duplicate sample names"):
        _load("gene,a, a\ng1,1,2\n")


def test_boolean_cells_are_not_counts():
    with pytest.raises(ValueError, match="Boolean"):
        _load("gene,a,b\ng1,True,2\ng2,False,3\n")


def test_gene_length_reader_accepts_header_or_not_and_rejects_garbage():
    ns = {"pd": pd, "np": np}
    src = _SOURCE
    exec(src[src.index("def prepare_gene_lengths"):src.index("def read_gene_length_frame")], ns)
    exec(src[src.index("def read_csv_text_index"):src.index("def read_count_matrix_file")], ns)
    exec(src[src.index("def read_gene_length_frame"):src.index("def active_counts_df")], ns)
    read = ns["read_gene_length_frame"]
    assert read(io.BytesIO(b"g1,100\ng2,200\n"), ",").iloc[:, 0].tolist() == [100, 200]
    assert read(io.BytesIO(b"gene,len\ng1,100\n"), ",").iloc[:, 0].tolist() == [100]
    with pytest.raises(ValueError):
        read(io.BytesIO(b""), ",")
    with pytest.raises(ValueError):
        read(io.BytesIO("遺伝子,長さ\nあ,1\n".encode("cp932")), ",")
    lengths = ns["prepare_gene_lengths"](pd.Series([100, 200], index=["g1", " g2"]))
    assert list(lengths.index) == ["g1", "g2"]


def test_numeric_looking_gene_ids_are_kept_exactly_as_written():
    # pandas used to turn an all-numeric first column into int64/float64: "0010" -> 10, "1E3" -> 1000.0
    counts = _load("gene,a,b\n0010,10,20\n2,11,21\n1E3,12,22\n1.0,13,23\n")
    assert list(counts.index) == ["0010", "2", "1E3", "1.0"]
    assert all(isinstance(name, str) for name in counts.index)


def test_a_blank_gene_name_is_still_rejected():
    with pytest.raises(ValueError, match="empty"):
        _load("gene,a,b\n,10,20\ng2,11,21\n")


def test_gene_named_like_a_missing_value_is_a_gene():
    counts = _load("gene,a,b\nNA,10,20\nnull,11,21\nnan,12,22\n")
    assert list(counts.index) == ["NA", "null", "nan"]


def test_numeric_gene_ids_survive_a_blank_header_cell():
    # BRIM's own exports (DataFrame.to_csv) have an empty first header cell
    counts = _load(",a,b\n0010,10,20\n2,11,21\n1E3,12,22\n")
    assert list(counts.index) == ["0010", "2", "1E3"]
