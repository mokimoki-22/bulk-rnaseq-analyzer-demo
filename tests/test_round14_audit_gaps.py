"""Behaviours a mutation audit found no test for: integration joins/tie-breaks, match-rate warning,
NA-flag handling, exact BED text."""

from __future__ import annotations

import pandas as pd
import pytest

import brim_atac
import brim_multiomics as multi
import brim_significance as sig
from tests.test_multiomics import T, edges, rna


def _summary(r, e):
    integrated = multi.integrate_peak_gene_edges(r, e, T)
    return multi.summarize_integration_by_gene(multi.classify_integration_edges(integrated, T), T).set_index("gene_key")


def test_an_edge_whose_gene_is_absent_from_the_rna_table_is_dropped():
    r = rna([("A", 2, .01, 0, 0)])
    e = edges([("p1", "A", 2, .01, 0, 0), ("p2", "GHOST", 2, .01, 0, 0)])
    joined = multi.integrate_peak_gene_edges(r, e, T)
    assert set(joined["gene_key"]) == {"A"}


def test_rna_symbols_with_surrounding_spaces_still_join_to_edges():
    r = rna([(" A ", 2, .01, 0, 0)])
    e = edges([("p1", "A", 2, .01, 0, 0)])
    assert list(multi.integrate_peak_gene_edges(r, e, T)["gene_key"]) == ["A"]


def test_representative_peak_is_the_smallest_padj_then_the_largest_abs_lfc():
    r = rna([("A", 2, .01, 0, 0), ("B", 2, .01, 0, 0)])
    e = edges([("tie_small", "A", 1.2, .01, 0, 0), ("tie_big", "A", -3.0, .01, 0, 0),
               ("worse_p", "B", 5.0, .04, 0, 0), ("best_p", "B", 1.1, .001, 0, 0)])
    got = _summary(r, e)["representative_peak_id"]
    assert got["A"] == "tie_big", "equal padj: the larger |log2FC| must represent the gene"
    assert got["B"] == "best_p", "a smaller padj beats a larger |log2FC|"


@pytest.mark.parametrize("n_atac, warns", [(10, False), (9, False), (8, False), (7, True), (6, True)])
def test_low_match_rate_warning_appears_below_eighty_percent_only(n_atac, warns):
    genes = [f"G{i}" for i in range(10)]
    meta_rna = {"species": "Human", "genome_build": "not_applicable", "contrast": {"reference": "C", "test": "T"}, "gene_keys": genes}
    # n_atac ATAC genes, 8 of which are shared with RNA when n_atac >= 8; the rate is shared / n_atac and shared / 10.
    shared = genes[:min(n_atac, 8)]
    atac_genes = shared + [f"X{i}" for i in range(n_atac - len(shared))]
    meta_atac = {"species": "human", "genome_build": "hg38", "contrast": {"reference": "C", "test": "T"}, "gene_keys": atac_genes}
    result = multi.check_integration_compatibility(meta_rna, meta_atac)
    assert result.compatible
    assert bool(result.warnings) == (len(shared) / len(atac_genes) < 0.8 or len(shared) / 10 < 0.8)


def test_missing_flags_are_treated_as_tested_not_as_untested():
    frame = pd.DataFrame({"log2FoldChange": [2.0, 2.0, 2.0], "padj": [.01, .01, .01],
                          "padj_is_na": pd.array([pd.NA, True, False], dtype="boolean"),
                          "lfc_is_na": [False, False, False]}, index=["unknown", "flagged", "ok"])
    assert sig.select_genes(frame, .05, 1.0, "up") == ["unknown", "ok"]


def test_bed_export_text_is_exact_and_never_contains_untested_peaks():
    dar = pd.DataFrame({
        "peak_id": ["open", "closed", "na", "lfcna"], "chrom": ["chr1"] * 4,
        "start": [10, 30, 50, 70], "end": [20, 40, 60, 80],
        "log2FoldChange": [2.0, -2.0, 3.0, 3.0], "padj": [0.01, 0.02, 1.0, 0.01],
        "padj_is_na": [False, False, True, False], "lfc_is_na": [False, False, False, True],
    })
    thresholds = {"padj": 0.05, "log2FoldChange": 1.0}
    assert brim_atac.export_peaks_as_bed(dar, "opening", thresholds) == "chr1\t10\t20\topen\n"
    assert brim_atac.export_peaks_as_bed(dar, "closing", thresholds) == "chr1\t30\t40\tclosed\n"
