"""BRIM's exported ATAC/peak_counts.csv must be readable by BRIM's own peak-count reader."""
import io
from pathlib import Path

import pandas as pd
import pytest

import brim_atac

SAMPLE = Path(__file__).resolve().parents[1] / "sample_data" / "BRIM_ATAC_peak_counts.csv"


def test_exported_peak_counts_load_back_identically():
    original = brim_atac.read_peak_count_matrix(io.StringIO(SAMPLE.read_text(encoding="utf-8")), ",", "index", "0-based")
    exported = original.to_csv(index=False)        # what collect_all_results writes
    reloaded = brim_atac.read_peak_count_matrix(io.StringIO(exported), ",", "columns", "0-based")
    pd.testing.assert_frame_equal(original.reset_index(drop=True), reloaded.reset_index(drop=True))


def test_numeric_column_named_peak_id_is_still_rejected_as_a_sample_name():
    text = "chrom,start,end,peak_id,s1,s2\nchr1,100,200,5,1,2\nchr1,300,400,6,3,4\n"
    with pytest.raises(brim_atac.PeakCountMatrixError):
        brim_atac.read_peak_count_matrix(io.StringIO(text), ",", "columns", "0-based")
