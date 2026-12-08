"""Regression tests for the vectorised peak-gene merge and per-gene summary.

The expected values were first checked against the previous row-by-row
implementation on randomised 200,000-edge inputs; these hand-built cases pin the
same behaviour so the fast paths cannot drift.
"""
import pandas as pd

import brim_atac
import brim_multiomics as mo

TH = {"rna_padj": 0.05, "rna_lfc": 1.0, "atac_padj": 0.05, "atac_lfc": 1.0}


def _edges(rows):
    return pd.DataFrame(rows, columns=["peak_id", "gene_id", "mapping_method", "mapping_evidence_type"])


def test_merge_keeps_unique_edges_and_collapses_only_duplicates():
    a = _edges([("p1", "g1", "overlap", "a"), ("p1", "g2", "nearest_tss", "b")])
    b = _edges([("p1", "g1", "window", "a"), ("p2", "g1", "window", "c")])
    merged = brim_atac.merge_peak_gene_evidence(a, b)
    assert list(merged["edge_id"]) == ["edge_1", "edge_2", "edge_3"]
    assert list(zip(merged["peak_id"], merged["gene_id"])) == [("p1", "g1"), ("p1", "g2"), ("p2", "g1")]
    assert merged.loc[0, "mapping_method"] == "multiple"
    assert merged.loc[0, "mapping_methods"] == ["overlap", "window"]
    assert merged.loc[0, "mapping_evidence_types"] == ["a"]
    assert merged.loc[1, "mapping_method"] == "nearest_tss"
    assert merged.loc[1, "mapping_methods"] == ["nearest_tss"]


def test_merge_of_nothing_is_empty():
    assert brim_atac.merge_peak_gene_evidence(pd.DataFrame(), None).empty


def _classified(rna_rows, edge_rows):
    rna = pd.DataFrame(rna_rows, columns=["gene_key", "log2FoldChange", "padj", "padj_is_na", "lfc_is_na"])
    rna.attrs["gene_id_type"] = "gene_symbol"
    edges = pd.DataFrame(edge_rows, columns=["edge_id", "peak_id", "gene_id", "atac_log2FoldChange", "atac_padj",
                                             "atac_padj_is_na", "atac_lfc_is_na"])
    edges["gene_symbol"] = edges["gene_id"]
    joined = mo.integrate_peak_gene_edges(rna, edges, TH)
    return mo.classify_integration_edges(joined, TH)


def test_gene_summary_classes_and_representative_peak():
    rna = [("up", 2.0, 0.01, False, False), ("down", -2.0, 0.01, False, False),
           ("flat", 0.1, 0.9, False, False), ("na", 0.0, 1.0, True, True),
           ("lonely_sig", 3.0, 0.001, False, False)]
    edges = [("e1", "pA", "up", 2.0, 0.01, False, False),     # opening on an up gene
             ("e2", "pB", "up", 3.0, 0.001, False, False),    # stronger opening peak
             ("e3", "pC", "down", 2.0, 0.01, False, False),   # opening on a down gene
             ("e4", "pD", "flat", 2.0, 0.01, False, False),   # ATAC only
             ("e5", "pE", "na", 2.0, 0.01, False, False),     # RNA not tested
             ("e6", "pF", "flat", 0.0, 1.0, True, True)]      # untested peak
    summary = mo.summarize_integration_by_gene(_classified(rna, edges), TH).set_index("gene_key")
    assert summary.loc["up", "integration_class"] == "concordant_activation"
    assert summary.loc["up", "representative_peak_id"] == "pB"
    assert summary.loc["up", "n_opening_peaks"] == 2
    assert summary.loc["up", "source_edge_ids"] == ["e1", "e2"]
    assert summary.loc["down", "integration_class"] == "discordant_open_down"
    assert summary.loc["flat", "integration_class"] == "atac_only"
    assert summary.loc["flat", "n_atac_not_tested_peaks"] == 1
    assert summary.loc["na", "integration_class"] == "rna_not_tested"
    assert summary.loc["lonely_sig", "integration_class"] == "rna_only_no_mapped_peak"
    assert summary.loc["lonely_sig", "n_mapped_peaks"] == 0


def test_mixed_accessibility_is_not_resolved_by_vote():
    rna = [("g", 2.0, 0.01, False, False)]
    edges = [("e1", "p1", "g", 2.0, 0.01, False, False), ("e2", "p2", "g", -2.0, 0.01, False, False),
             ("e3", "p3", "g", 2.5, 0.01, False, False)]
    row = mo.summarize_integration_by_gene(_classified(rna, edges), TH).iloc[0]
    assert row["integration_class"] == "mixed_accessibility"
    assert (row["n_opening_peaks"], row["n_closing_peaks"]) == (2, 1)
