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
