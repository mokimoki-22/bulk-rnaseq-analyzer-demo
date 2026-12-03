import io
import gzip
import hashlib
import json
import numpy as np
import pandas as pd
import pytest

import brim_atac
from brim_atac import (CoordinateSystemError, parse_peak_coordinates, read_peak_count_matrix,
                       read_dar_table, validate_dar_table, map_peaks_to_nearest_tss, map_peaks_to_promoters)


def test_mixed_coordinate_tokens_are_not_rounded():
    df = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": ["9007199254740993", "1.0"],
                       "end": ["9007199254740995", "4.0"]})
    result = parse_peak_coordinates(df)
    assert result.loc[0, "start"] == 9007199254740993
    assert result.loc[0, "end"] == 9007199254740995


def test_count_reader_preserves_mixed_coordinate_tokens():
    source = io.StringIO("chrom,start,end,s1\nchr1,9007199254740993,9007199254740995,1\nchr1,1.0,4.0,1\n")
    result = read_peak_count_matrix(source, ",", "columns", "0-based")
    assert result.loc[0, "peak_id"] == "chr1:9007199254740993-9007199254740995"


def test_dar_overflow_is_invalid_before_cast():
    df = pd.DataFrame({"chrom": ["chr1"], "start": [1], "end": [str(2**63)],
                       "log2FoldChange": [1.0], "padj": [0.01]})
    assert not validate_dar_table(df, "0-based", 0.05, 1).valid


def test_dar_reader_preserves_mixed_coordinates():
    source = io.StringIO("chrom,start,end,log2FoldChange,padj\nchr1,9007199254740993,9007199254740995,1,0.01\nchr1,1.0,4.0,1,0.01\n")
    result = read_dar_table(source, ",", 0.05, 1, "0-based")
    assert result.loc[0, "start"] == 9007199254740993


@pytest.mark.parametrize("value", [str(2**63), "-1", "1.2", "inf", "NaN", "1_0"])
def test_invalid_coordinates_rejected(value):
    with pytest.raises(CoordinateSystemError):
        parse_peak_coordinates(pd.DataFrame({"chrom": ["chr1"], "start": ["0"], "end": [value]}))


@pytest.mark.parametrize("dtype,boundary", [(np.float16, 2**11), (np.float32, 2**24), (np.float64, 2**53)])
def test_direct_coordinate_float_boundaries(dtype, boundary):
    df = pd.DataFrame({"chrom": ["chr1"], "start": pd.Series([boundary], dtype=dtype), "end": [2**53+10]})
    with pytest.raises(CoordinateSystemError):
        parse_peak_coordinates(df)


def test_one_based_single_base_maps_to_zero_based():
    source = io.StringIO("chrom,start,end,s1\nchr1,1,1,1\n")
    result = read_peak_count_matrix(source, ",", "columns", "1-based")
    assert (result.loc[0, "start"], result.loc[0, "end"]) == (0, 1)


def test_mapping_uses_exact_tss_and_python_arithmetic_at_limit():
    maximum = 2**63-1
    peaks = pd.DataFrame({"peak_id": ["chr1:x"], "chrom": ["chr1"], "start": [maximum-2], "end": [maximum-1]})
    genes = pd.DataFrame({"chrom": ["chr1"], "tss": [str(maximum)], "strand": ["+"], "gene_id": ["g"], "gene_symbol": ["g"]})
    nearest = map_peaks_to_nearest_tss(peaks, genes, 10)
    promoter = map_peaks_to_promoters(peaks, genes, 10, 10)
    assert nearest.loc[0, "distance_to_tss"] == 2
    assert len(promoter) == 1


def test_reference_loader_preserves_mixed_tss_tokens(tmp_path, monkeypatch):
    data = gzip.compress(b"chrom\ttss\tstrand\tgene_id\tgene_symbol\tgene_type\nchr1\t9007199254740993\t+\tg1\tg1\tprotein\nchr1\t1.0\t+\tg2\tg2\tprotein\n")
    (tmp_path / "reference.tsv.gz").write_bytes(data)
    record = {"file": "reference.tsv.gz", "sha256": hashlib.sha256(data).hexdigest(), "build": "mm10", "release": "test"}
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"mm10": record}}), encoding="utf-8")
    monkeypatch.setattr(brim_atac, "REFERENCE_DIR", tmp_path)
    result = brim_atac.load_gene_annotation("mm10")
    assert result.loc[0, "tss"] == 9007199254740993


def test_fractional_promoter_window_is_not_truncated():
    peaks = pd.DataFrame({"peak_id": ["chr1:10-20"], "chrom": ["chr1"], "start": [10], "end": [20]})
    genes = pd.DataFrame({"chrom": ["chr1"], "tss": [21], "strand": ["+"], "gene_id": ["g"], "gene_symbol": ["g"]})
    assert len(map_peaks_to_promoters(peaks, genes, 1.5, 0)) == 1
    assert map_peaks_to_promoters(peaks, genes, 1, 0).empty


def test_promoter_near_zero_accepts_negative_search_boundary():
    peaks = pd.DataFrame({"peak_id": ["chr1:0-1"], "chrom": ["chr1"], "start": [0], "end": [1]})
    genes = pd.DataFrame({"chrom": ["chr1"], "tss": [0], "strand": ["+"], "gene_id": ["g"], "gene_symbol": ["g"]})
    assert len(map_peaks_to_promoters(peaks, genes, 1, 1)) == 1


def test_user_mapping_uses_exact_one_based_coordinates():
    start = 9007199254740993
    peaks = pd.DataFrame({"peak_id": [f"chr1:{start-1}-{start}"], "chrom": ["chr1"], "start": [start-1], "end": [start]})
    source = io.StringIO(f"chrom,start,end,gene\nchr1,{start},{start},g\n")
    result = brim_atac.read_peak_gene_mapping(source, ",", peaks, coordinate_system="1-based")
    assert result.loc[0, "peak_id"] == peaks.loc[0, "peak_id"]


def test_index_coordinate_at_int64_max():
    maximum = 2**63-1
    source = io.StringIO(f"peak,s1\nchr1:{maximum-1}-{maximum},1\n")
    result = read_peak_count_matrix(source, ",", "index", "0-based")
    assert result.loc[0, "end"] == maximum


def test_dar_aliases_and_compressed_path_preserve_large_coordinates(tmp_path):
    data = b"chr,chromstart,chromend,log2fc,fdr\nchr1,9007199254740993,9007199254740995,1,0.01\nchr1,1.0,4.0,1,0.01\n"
    path = tmp_path / "dar.csv.gz"
    path.write_bytes(gzip.compress(data))
    result = read_dar_table(path, ",", 0.05, 1, "0-based")
    assert result.loc[0, "start"] == 9007199254740993


def test_mapping_preserves_inputs_and_nearest_ties():
    peaks = pd.DataFrame({"peak_id": ["chr1:10-11"], "chrom": ["chr1"], "start": [10], "end": [11]})
    genes = pd.DataFrame({"chrom": ["chr1", "chr1"], "tss": [9, 11], "strand": ["+", "-"], "gene_id": ["a", "b"], "gene_symbol": ["a", "b"]})
    old_peaks, old_genes = peaks.copy(deep=True), genes.copy(deep=True)
    result = map_peaks_to_nearest_tss(peaks, genes, 1)
    assert set(result.gene_id) == {"a", "b"}
    pd.testing.assert_frame_equal(peaks, old_peaks)
    pd.testing.assert_frame_equal(genes, old_genes)
