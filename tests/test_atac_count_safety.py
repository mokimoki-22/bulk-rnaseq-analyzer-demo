import io
import gzip
import bz2
import lzma

import pandas as pd
import numpy as np
import pytest

from brim_atac import PeakCountMatrixError, read_peak_count_matrix, run_dar


def read(value):
    return read_peak_count_matrix(io.StringIO(f"chrom,start,end,s1\nchr1,1,2,{value}\n"), ",", "columns", "0-based")


@pytest.mark.parametrize("value,expected", [("9223372036854775807", 2**63-1), ("9007199254740993", 2**53+1), ("1.0", 1), ("1e0", 1), (" +1 ", 1)])
def test_reader_preserves_original_integer_value(value, expected):
    assert read(value).loc[0, "s1"] == expected


@pytest.mark.parametrize("value", ["9223372036854775808", "1e999999999", "-1", "1.2", "NaN", "inf", "", "1" * 300, "1_0", "１２"])
def test_reader_rejects_invalid_or_out_of_range_counts(value):
    with pytest.raises(PeakCountMatrixError):
        read(value)


def test_reader_checks_positive_library_without_overflow():
    result = read_peak_count_matrix(io.StringIO("chrom,start,end,s1\nchr1,1,2,9223372036854775807\nchr1,3,4,1\n"), ",", "columns", "0-based")
    assert list(result.s1) == [2**63-1, 1]


def run(counts, **kwargs):
    metadata = pd.DataFrame({"condition": ["control", "control", "treated", "treated"]}, index=["a", "b", "c", "d"])
    return run_dar(counts, metadata, "control", "treated", "deseq2_median_of_ratios", 1, .05, 1, **kwargs)


def frame(rows):
    return pd.DataFrame(rows, columns=["peak_id", "chrom", "start", "end", "a", "b", "c", "d"])


def test_direct_api_rejects_integer_overflow_before_cast():
    counts = frame([["chr1:1-2", "chr1", 1, 2, str(2**63), 1, 1, 1]])
    with pytest.raises(PeakCountMatrixError, match="int64"):
        run(counts)


def test_direct_api_rejects_unverifiable_large_float():
    counts = frame([["chr1:1-2", "chr1", 1, 2, float(2**53), 1, 1, 1]])
    with pytest.raises(PeakCountMatrixError, match="floating-point"):
        run(counts)


@pytest.mark.parametrize("rows", [
    [["chr1:1-2", "chr1", 1, 2, 2**53, 1, 1, 1]],
    [["chr1:1-2", "chr1", 1, 2, 2**53, 1, 1, 1], ["chr1:3-4", "chr1", 3, 4, 1, 1, 1, 1]],
])
def test_analysis_rejects_unsafe_row_or_library_total(rows):
    with pytest.raises(PeakCountMatrixError, match="safe integer range"):
        run(frame(rows), prefilter_enabled=True, prefilter_total_count=1)


def test_prefilter_sum_does_not_wrap():
    counts = frame([["chr1:1-2", "chr1", 1, 2, 2**63-1, 1, 1, 1]])
    with pytest.raises(PeakCountMatrixError, match="safe integer range"):
        run(counts, prefilter_enabled=True, prefilter_total_count=10)


@pytest.mark.parametrize("dtype,boundary", [(np.float16, 2**11), (np.float32, 2**24), (np.float64, 2**53)])
def test_float_precision_limit_depends_on_dtype(dtype, boundary):
    counts = frame([["chr1:1-2", "chr1", 1, 2, 1, 1, 1, 1]])
    counts["a"] = pd.Series([boundary], dtype=dtype)
    with pytest.raises(PeakCountMatrixError, match="floating-point"):
        run(counts)


def test_column_total_alone_above_safe_limit():
    counts = frame([["chr1:1-2", "chr1", 1, 2, 2**52, 1, 1, 1],
                    ["chr1:3-4", "chr1", 3, 4, 2**52+1, 1, 1, 1]])
    with pytest.raises(PeakCountMatrixError, match="safe integer range"):
        run(counts)


def test_exact_limit_reaches_engine(monkeypatch):
    import pydeseq2.dds
    def engine(*args, **kwargs):
        raise RuntimeError("reached engine")
    monkeypatch.setattr(pydeseq2.dds, "DeseqDataSet", engine)
    counts = frame([["chr1:1-2", "chr1", 1, 2, 2**53-3, 1, 1, 1]])
    with pytest.raises(RuntimeError, match="reached engine"):
        run(counts)


def test_coordinate_inference_remains_unchanged():
    result = read_peak_count_matrix(io.StringIO("chrom,start,end,s1\n01,1,2,1\n"), ",", "columns", "0-based")
    assert result.loc[0, "chrom"] == "1"


def test_input_is_read_once_before_both_parses():
    class ChangingStream(io.StringIO):
        reads = 0
        def read(self, *args):
            self.reads += 1
            if self.reads > 1:
                return "chrom,start,end,s1\nchr2,3,4,7\n"
            return super().read(*args)
    source = ChangingStream("chrom,start,end,s1\nchr1,1,2,3\n")
    result = read_peak_count_matrix(source, ",", "columns", "0-based")
    assert source.reads == 1
    assert (result.loc[0, "peak_id"], result.loc[0, "s1"]) == ("chr1:1-2", 3)


def test_nonseekable_and_path_and_bytes_inputs(tmp_path):
    raw = b"chrom,start,end,s1\nchr1,1,2,3\n"
    class NonSeekable(io.BytesIO):
        def seekable(self):
            return False
    path = tmp_path / "counts.csv"
    path.write_bytes(raw)
    for source in (NonSeekable(raw), raw, path, io.BytesIO(raw)):
        result = read_peak_count_matrix(source, ",", "columns", "0-based")
        assert (result.loc[0, "peak_id"], result.loc[0, "s1"]) == ("chr1:1-2", 3)


@pytest.mark.parametrize("suffix,compress", [(".gz", gzip.compress), (".bz2", bz2.compress), (".xz", lzma.compress)])
def test_compressed_path_keeps_legacy_inference(tmp_path, suffix, compress):
    path = tmp_path / ("counts.csv" + suffix)
    path.write_bytes(compress(b"chrom,start,end,s1\nchr1,1,2,3\n"))
    result = read_peak_count_matrix(path, ",", "columns", "0-based")
    assert result.loc[0, "s1"] == 3
