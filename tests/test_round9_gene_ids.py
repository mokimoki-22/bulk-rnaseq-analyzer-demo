"""Gene identifiers must be normalised identically on the RNA and ATAC sides (phi hunt), plus tau's ATAC findings."""
import io

import pandas as pd
import pytest

import brim_atac
import brim_multiomics as mo


def test_versioned_ensembl_ids_match_between_rna_and_the_peak_gene_edges():
    rna = pd.DataFrame({"log2FoldChange": [2.0, -2.0], "padj": [0.01, 0.01],
                        "padj_is_na": [False, False], "lfc_is_na": [False, False]},
                       index=["ENSG00000141510.16", "ENSG00000012048.23"])
    standardized = mo.standardize_rna_results(rna, "gene_id")
    edges = pd.DataFrame({"gene_id": ["ENSG00000141510.16", "ENSG00000012048.23"]})
    assert set(mo.edge_gene_keys(edges["gene_id"], "gene_id")) == set(standardized["gene_key"])


def test_version_stripping_only_touches_ensembl_ids_and_keeps_par_y():
    keys = pd.Series(["ENSG00000141510.16", "ENSG00000182378.14_PAR_Y", "AC092069.1", "ENSMUSG00000024401.7", "Tnf"])
    assert mo.strip_ensembl_versions(keys).tolist() == [
        "ENSG00000141510", "ENSG00000182378_PAR_Y", "AC092069.1", "ENSMUSG00000024401", "Tnf"]
    assert mo.edge_gene_keys(pd.Series([" Tnf "]), "gene_symbol").tolist() == ["Tnf"]


def test_user_mapping_gene_names_are_stripped():
    peaks = pd.DataFrame({"peak_id": ["chr1:0-100"], "chrom": ["chr1"], "start": [0], "end": [100]})
    handle = io.BytesIO(b"peak_id,gene\nchr1:0-100, Tnf \n")
    handle.name = "m.csv"
    edges = brim_atac.read_peak_gene_mapping(handle, ",", peaks)
    assert edges["gene_id"].tolist() == ["Tnf"] and edges["gene_symbol"].tolist() == ["Tnf"]


@pytest.mark.parametrize("raw,expected", [("chrx", "chrX"), ("x", "chrX"), ("chry", "chrY"), ("chrm", "chrM"),
                                          ("MT", "chrM"), ("Chr1", "chr1"), ("1", "chr1")])
def test_chromosome_names_are_normalised_regardless_of_case(raw, expected):
    frame = pd.DataFrame({"chrom": [raw], "start": [0], "end": [10]})
    result = brim_atac.standardize_chromosomes(frame, "hg38")
    result = result[0] if isinstance(result, tuple) else result
    assert result["chrom"].iloc[0] == expected


def test_user_mapping_evidence_keeps_the_computed_distance_and_strand():
    base = {"peak_id": "chr1:0-100", "gene_id": "G1", "mapping_evidence_type": "x"}
    user = pd.DataFrame([{**base, "gene_symbol": "G1", "mapping_method": "user_provided",
                          "distance_to_tss": None, "gene_strand": None}])
    computed = pd.DataFrame([{**base, "gene_symbol": "Gm1", "mapping_method": "promoter",
                              "distance_to_tss": 0, "gene_strand": "+"}])
    merged = brim_atac.merge_peak_gene_evidence(user, computed)
    assert len(merged) == 1
    row = merged.iloc[0]
    assert row["distance_to_tss"] == 0 and row["gene_strand"] == "+" and row["gene_symbol"] == "Gm1"
    assert sorted(row["mapping_methods"]) == ["promoter", "user_provided"]
