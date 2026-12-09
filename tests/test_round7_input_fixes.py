"""Hostile-input fixes found by the iota hunt: wrong numbers, silent acceptance and unfriendly crashes."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import brim_atac
import brim_motif_import as motif

_SOURCE = (Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
_NS = {"pd": pd, "np": np}
exec(_SOURCE[_SOURCE.index("def prepare_count_matrix"):_SOURCE.index("def prepare_gene_lengths")], _NS)


def _file(text, name="x.csv"):
    handle = io.BytesIO(text.encode("utf-8"))
    handle.name = name
    return handle


def test_near_integer_counts_are_rounded_not_truncated():
    raw = _NS["read_count_matrix_file"](_file("gene,a,b\ng1,2.9999999999,2\ng2,5,6\n"), ",")
    counts = _NS["prepare_count_matrix"](raw)
    assert counts.loc["g1", "a"] == 3


@pytest.mark.parametrize("name", ["NA", "nan", "None", "null"])
def test_sample_names_that_look_like_missing_values_are_kept(name):
    names = _NS["read_count_sample_names"](_file(f"gene,{name},b\ng1,1,2\n"), ",")
    assert names == [name, "b"]


@pytest.mark.parametrize("chrom", ["", "NA"])
def test_missing_chromosome_in_columns_mode_is_rejected(chrom):
    with pytest.raises(brim_atac.ATACError, match="non-empty chrom"):
        brim_atac.read_peak_count_matrix(_file(f"chrom,start,end,a,b\n{chrom},0,100,1,2\nchr1,0,100,3,3\n"),
                                         ",", "columns", "0-based")


def test_peak_count_sample_names_are_stripped_like_rna_names():
    result = brim_atac.read_peak_count_matrix(_file("peak, a ,b\nchr1:0-100,1,2\n"), ",", "index", "0-based")
    assert list(result.columns)[-2:] == ["a", "b"]


def test_boolean_values_are_not_accepted_as_dar_numbers():
    raw = pd.read_csv(io.StringIO("chrom,start,end,log2FoldChange,padj\nchr1,0,100,True,0.01\n"))
    assert not brim_atac.validate_dar_table(raw, "0-based", 0.05, 1.0).valid


def test_cr_only_motif_file_is_read_or_reported_in_a_catchable_way():
    data = b"Motif Name\tConsensus\tP-value\tLog P-value\tq-value (Benjamini)\rGATA1\tNNGATAA\t0.01\t-4\t0.1\r"
    try:
        result = motif.read_motif_results(data, "knownResults.txt", "homer_known")
    except motif.MotifImportError:
        return                                              # a clear, catchable message is acceptable
    assert len(result.rows) == 1


def test_oversized_motif_field_becomes_a_motif_import_error():
    huge = b"a,b\n" + b"x" * 200_000 + b",1\n"
    with pytest.raises(motif.MotifImportError):
        motif.motif_file_columns(huge)


def test_friendly_messages_for_unreadable_uploads():
    ns = {"pd": pd}
    src = _SOURCE[_SOURCE.index("def friendly_file_error"):_SOURCE.index("def read_csv_text_index")]
    ns["ui"] = lambda en, lang, ja=None: en
    exec(src, ns)
    for error in (UnicodeDecodeError("utf-8", b"\x91", 0, 1, "bad"), pd.errors.EmptyDataError("x"), pd.errors.ParserError("y")):
        assert ns["friendly_file_error"](error, "English")
    assert ns["friendly_file_error"](RuntimeError("bug"), "English") is None
