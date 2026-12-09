"""Validation against simulated ground truth: does BRIM recover a planted signal and control false positives?

These are *validation* tests, not unit tests.  Each simulates data whose true answer is known
(``validation/ground_truth.py``), runs BRIM's real analysis functions, and checks accuracy with BRIM's own
significance rule.  Seeds are fixed, so the numbers are reproducible; thresholds sit well inside the measured
values (see ``docs/validation_report.md``) so a real regression fails but ordinary sampling noise does not.

What this does and does not show: it shows the pipeline recovers planted effects and keeps false positives low
under negative-binomial assumptions.  It does not show accuracy on real data, whose noise is not exactly NB.
"""

from __future__ import annotations

import importlib
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

import brim_atac
import brim_multiomics as mo
from validation.ground_truth import Scenario, evaluate, simulate

app = importlib.import_module("Bulk_RNAseq_Analyzer")
PADJ, LFC = 0.05, 1.0


@lru_cache(maxsize=None)
def _rna(seed, **kwargs):
    data = simulate(Scenario(seed=seed, **dict(kwargs)))
    result = app.run_deg(data.counts, data.metadata, "ref", "test")
    return data, result


def _metrics(seed, lfc_threshold=LFC, **kwargs):
    data, result = _rna(seed, **kwargs)
    return evaluate(result, data.truth, PADJ, lfc_threshold)


# ── RNA: false positives under the null ─────────────────────────────────────────────────────────────────────────

NULL_SEEDS = (0, 1, 2)


def test_rna_null_experiment_calls_almost_nothing():
    """1500 genes x 3 experiments with no true difference: BH keeps the number of false calls near zero."""
    metrics = [_metrics(s, de_fraction=0.0, lfc_threshold=0.0) for s in NULL_SEEDS]
    assert sum(m["n_called"] for m in metrics) <= 3


def test_rna_null_pvalues_are_calibrated():
    metrics = [_metrics(s, de_fraction=0.0) for s in NULL_SEEDS]
    rate = np.mean([m["null_pvalue_below_0.05"] for m in metrics])
    assert 0.03 <= rate <= 0.08, "a calibrated test rejects about 5% of true nulls at p < 0.05"
    assert np.mean([m["pvalue_ks_vs_uniform_null"] for m in metrics]) < 0.06


def test_rna_library_size_differences_do_not_create_false_positives():
    metrics = [_metrics(s, de_fraction=0.0, library_sd=0.8, lfc_threshold=0.0) for s in NULL_SEEDS]
    assert sum(m["n_called"] for m in metrics) <= 3
    assert 0.03 <= np.mean([m["null_pvalue_below_0.05"] for m in metrics]) <= 0.08


# ── RNA: power, effect-size accuracy and direction ──────────────────────────────────────────────────────────────

def test_rna_recovers_planted_two_fold_changes_with_four_replicates():
    for seed in (0, 1):
        m = _metrics(seed)
        assert m["sensitivity"] >= 0.88, m
        assert m["false_discovery_proportion"] <= 0.10, m
        assert m["wrong_direction_calls"] == 0, "a called gene must go in the planted direction"
        assert m["lfc_correlation"] >= 0.95 and abs(m["lfc_bias"]) <= 0.10, m
        assert 0.9 <= m["true_positives"] / max(1, m["n_called"]) <= 1.0


def test_rna_power_grows_with_replicates_and_with_effect_size():
    n3, n4, n6 = (_metrics(0, n_ref=n, n_test=n)["sensitivity"] for n in (3, 4, 6))
    assert n3 < n4 < n6 and n6 >= 0.95
    small = _metrics(0, abs_lfc=1.0, lfc_threshold=0.5)["sensitivity"]
    large = _metrics(0)["sensitivity"]
    assert small < large


def test_rna_swapping_reference_and_test_mirrors_the_result():
    data, forward = _rna(0)
    reverse = app.run_deg(data.counts, data.metadata, "test", "ref")
    a = forward.loc[data.truth.index]
    b = reverse.loc[data.truth.index]
    assert np.allclose(a["log2FoldChange"], -b["log2FoldChange"], atol=1e-9, equal_nan=True)
    called_forward = set(app.select_genes(a, PADJ, LFC, "all"))
    assert called_forward == set(app.select_genes(b, PADJ, LFC, "all"))
    assert set(app.select_genes(a, PADJ, LFC, "up")) == set(app.select_genes(b, PADJ, LFC, "down"))


def test_rna_result_does_not_depend_on_sample_column_order():
    data, forward = _rna(0)
    shuffled_columns = list(data.counts.columns[::-1])
    result = app.run_deg(data.counts[shuffled_columns], data.metadata.loc[shuffled_columns], "ref", "test")
    assert set(app.select_genes(result, PADJ, LFC, "all")) == set(app.select_genes(forward, PADJ, LFC, "all"))


# ── ATAC differential accessibility ─────────────────────────────────────────────────────────────────────────────

def _peaks(data):
    starts = np.arange(len(data.counts)) * 1000
    coordinates = pd.DataFrame({"peak_id": [f"chr1:{s}-{s + 500}" for s in starts], "chrom": "chr1",
                                "start": starts, "end": starts + 500})
    return pd.concat([coordinates, data.counts.reset_index(drop=True)], axis=1)


@lru_cache(maxsize=None)
def _dar(seed, normalization, de_fraction):
    data = simulate(Scenario(seed=seed, n_genes=1200, de_fraction=de_fraction), prefix="p")
    peaks = _peaks(data)
    result = brim_atac.run_dar(peaks, data.metadata, "ref", "test", normalization, 1, PADJ, LFC)
    result = result.set_index("peak_id").loc[peaks["peak_id"].tolist()]
    result.index = data.truth.index                       # run_dar sorts by padj; restore the simulated order
    return data, result


@pytest.mark.parametrize("normalization", ["deseq2_median_of_ratios", "total_reads_in_peaks"])
def test_atac_null_peaks_are_not_called_and_pvalues_are_calibrated(normalization):
    data, result = _dar(0, normalization, 0.0)
    metrics = evaluate(result, data.truth, PADJ, 0.0)
    assert metrics["n_called"] <= 2
    assert 0.03 <= metrics["null_pvalue_below_0.05"] <= 0.09


@pytest.mark.parametrize("normalization", ["deseq2_median_of_ratios", "total_reads_in_peaks"])
def test_atac_recovers_planted_accessibility_changes(normalization):
    data, result = _dar(0, normalization, 0.10)
    metrics = evaluate(result, data.truth, PADJ, LFC)
    assert metrics["sensitivity"] >= 0.85 and metrics["false_discovery_proportion"] <= 0.10, metrics
    assert metrics["wrong_direction_calls"] == 0 and metrics["lfc_correlation"] >= 0.95, metrics
    classes = result["status"] if "status" in result else None
    if classes is not None:
        opening = set(result.index[classes.astype(str).str.contains("open")])
        planted_up = set(data.truth.index[data.truth["true_lfc"] > 0])
        assert opening <= planted_up, "no peak may be called opening unless it was planted opening"


# ── RNA x ATAC integration: planted gene-level designs are recovered ────────────────────────────────────────────

_DESIGN = [("concordant_activation", 70, 2, 2), ("concordant_repression", 70, -2, -2),
           ("discordant_open_down", 40, -2, 2), ("discordant_closed_up", 40, 2, -2),
           ("rna_only", 50, 2, 0), ("atac_only", 50, 0, 2)]


@pytest.fixture(scope="module")
def integration_outcome():
    n = 1200
    rng = np.random.default_rng(7)
    truth = np.array(["null"] * n, dtype=object)
    rna_lfc, atac_lfc = np.zeros(n), np.zeros(n)
    order, position = rng.permutation(n), 0
    for name, count, rna_value, atac_value in _DESIGN:
        chosen = order[position:position + count]
        truth[chosen], rna_lfc[chosen], atac_lfc[chosen] = name, rna_value, atac_value
        position += count
    genes = [f"GENE{i:04d}" for i in range(n)]
    rna_data = simulate(Scenario(n_genes=n, seed=11), prefix="x", true_lfc=rna_lfc)
    atac_data = simulate(Scenario(n_genes=n, seed=12), prefix="y", true_lfc=atac_lfc)
    rna_result = app.run_deg(rna_data.counts.set_axis(genes), rna_data.metadata, "ref", "test")
    peaks = _peaks(atac_data)
    dar = brim_atac.run_dar(peaks, atac_data.metadata, "ref", "test", "deseq2_median_of_ratios", 1, PADJ, LFC)
    dar = dar.set_index("peak_id").loc[peaks["peak_id"]]
    thresholds = {"rna_padj": PADJ, "rna_lfc": LFC, "atac_padj": PADJ, "atac_lfc": LFC}
    edges = pd.DataFrame({
        "peak_id": peaks["peak_id"].to_numpy(), "gene_symbol": genes, "gene_id": genes,
        "edge_id": [f"e{i}" for i in range(n)], "mapping_method": "promoter", "distance_to_tss": 0,
        "atac_log2FoldChange": dar["log2FoldChange"].to_numpy(), "atac_padj": dar["padj"].to_numpy(),
        "atac_padj_is_na": dar["padj_is_na"].to_numpy(), "atac_lfc_is_na": dar["lfc_is_na"].to_numpy(),
    })
    standardized = mo.standardize_rna_results(rna_result, "gene_symbol")
    classified = mo.classify_integration_edges(mo.integrate_peak_gene_edges(standardized, edges, thresholds), thresholds)
    classified = classified.set_index("gene_key")
    classified["truth"] = pd.Series(truth, index=genes)
    return classified


_TWO_MODALITY = ["concordant_activation", "concordant_repression", "discordant_open_down", "discordant_closed_up"]


def test_integration_never_mislabels_one_two_modality_class_as_another(integration_outcome):
    table = integration_outcome
    called = table[table["integration_class"].isin(_TWO_MODALITY)]
    assert (called["integration_class"] == called["truth"]).all(), "a called class must be the planted class"


def test_integration_recovers_each_planted_two_modality_class(integration_outcome):
    table = integration_outcome
    for name in _TWO_MODALITY:
        planted = table[table["truth"] == name]
        recall = (planted["integration_class"] == name).mean()
        assert recall >= 0.80, (name, recall)


def test_integration_calls_no_two_modality_class_for_null_or_single_modality_genes(integration_outcome):
    table = integration_outcome
    others = table[~table["truth"].isin(_TWO_MODALITY)]
    assert not others["integration_class"].isin(_TWO_MODALITY).any()


# ── Over-representation analysis ────────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_pathways(tmp_path_factory):
    rng = np.random.default_rng(3)
    universe = [f"G{i:04d}" for i in range(1000)]
    members = {f"PATHWAY_{i:02d}": list(rng.choice(universe, 20, replace=False)) for i in range(50)}
    path = tmp_path_factory.mktemp("gmt") / "synthetic.gmt"
    path.write_text("".join(f"{name}\tna\t" + "\t".join(genes) + "\n" for name, genes in members.items()), encoding="utf-8")
    return str(path), universe, members


def test_ora_ranks_the_planted_pathway_first(synthetic_pathways):
    import brim_enrichment
    path, universe, members = synthetic_pathways
    rng = np.random.default_rng(4)
    others = [g for g in universe if g not in members["PATHWAY_07"]]
    genes = members["PATHWAY_07"][:15] + list(rng.choice(others, 10, replace=False))
    result = brim_enrichment.run_overrepresentation(genes, path, universe)
    assert result.iloc[0]["Term"] == "PATHWAY_07" and result.iloc[0]["Adjusted P-value"] < 1e-6


def test_ora_does_not_find_pathways_in_random_gene_lists(synthetic_pathways):
    import brim_enrichment
    path, universe, _ = synthetic_pathways
    rng = np.random.default_rng(5)
    significant_lists = 0
    for _ in range(20):
        genes = list(rng.choice(universe, 100, replace=False))
        try:
            result = brim_enrichment.run_overrepresentation(genes, path, universe)
        except ValueError:                                  # no pathway overlaps at all
            continue
        significant_lists += int((result["Adjusted P-value"] < 0.05).any())
    assert significant_lists <= 2, "random gene lists should almost never reach padj < 0.05"
