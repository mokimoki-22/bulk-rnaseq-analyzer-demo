"""The synthetic-truth comparison utility runs without R and is deterministic."""

import numpy as np

from validation import synthetic_deseq2_comparison as sc


def test_simulation_is_deterministic_and_has_known_truth():
    counts_a, truth_a = sc.simulate(200, 3, 3, seed=1)
    counts_b, truth_b = sc.simulate(200, 3, 3, seed=1)
    assert counts_a.equals(counts_b) and truth_a.equals(truth_b)
    assert counts_a.shape == (200, 6) and (counts_a.values >= 0).all()
    assert (truth_a.loc[~truth_a["is_de"], "true_lfc"] == 0).all()
    assert (truth_a.loc[truth_a["is_de"], "true_lfc"].abs() >= 0.8).all()


def test_pydeseq2_summary_is_consistent_without_r():
    counts, truth = sc.simulate(300, 3, 3, seed=2)
    result = sc.run_pydeseq2(counts, 3, 3)
    summary = sc.summarize(truth, result, None)["pydeseq2"]
    assert list(result.index) == list(truth.index)
    assert summary["n_significant"] == summary["true_positives"] + summary["false_positives"]
    assert np.isfinite(summary["lfc_rmse_vs_truth"])
    assert summary["true_positives"] > 0


def test_summary_against_identical_results_shows_full_agreement():
    counts, truth = sc.simulate(300, 3, 3, seed=3)
    result = sc.run_pydeseq2(counts, 3, 3)
    agreement = sc.summarize(truth, result, result.copy())["agreement"]
    assert agreement["significance_call_disagreements"] == 0
    assert agreement["max_abs_lfc_difference"] == 0
