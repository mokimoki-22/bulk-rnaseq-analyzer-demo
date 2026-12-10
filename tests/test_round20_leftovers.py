"""Round 20: leftovers recorded in earlier rounds."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brim_atac  # noqa: E402
import brim_motif_import as mi  # noqa: E402


def test_bed_file_names_distinguish_nearby_thresholds():
    a = mi.bed_file_name("opening", {"atac_padj": 0.123456789, "atac_lfc": 1.0})
    b = mi.bed_file_name("opening", {"atac_padj": 0.12345679, "atac_lfc": 1.0})
    assert a != b
    # Ordinary thresholds keep their familiar short names.
    assert mi.bed_file_name("opening", {"atac_padj": 0.05, "atac_lfc": 1.0}) == "opened_peaks_padj0.05_lfc1.bed"


def test_duplicate_user_mapping_rows_are_one_edge():
    peaks = pd.DataFrame({"peak_id": ["chr1:0-100", "chr1:200-300"], "chrom": ["chr1", "chr1"], "start": [0, 200],
                          "end": [100, 300], "log2FoldChange": [1.5, -1.5], "padj": [0.01, 0.02],
                          "padj_is_na": [False, False], "lfc_is_na": [False, False]})
    text = "peak_id,gene\nchr1:0-100,GENE1\nchr1:0-100,GENE1\nchr1:200-300,GENE2\n"
    edges = brim_atac.read_peak_gene_mapping(io.BytesIO(text.encode()), ",", peaks)
    assert len(edges) == 2
    assert sorted(edges["gene_id"]) == ["GENE1", "GENE2"]
