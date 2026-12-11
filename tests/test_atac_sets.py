"""Gene-set-level ATAC shift tests (brim_atac_sets) without Streamlit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

import brim_atac_sets as sets
from brim_atac_sets import AtacSetTestError, remove_intensity_trend, run_atac_gene_set_tests


def _world(n_genes=400, peaks_per_gene=1, noise=0.3, seed=0, tilt=0.0):
    """Synthetic DAR + edges: one or more peaks per gene; optional intensity-dependent tilt."""
    rng = np.random.default_rng(seed)
    genes = [f"G{i:04d}" for i in range(n_genes)]
    rows, edges = [], []
    for gi, gene in enumerate(genes):
        for pi in range(peaks_per_gene):
            peak = f"chr1:{gi * 10_000 + pi * 500}-{gi * 10_000 + pi * 500 + 400}"
            intensity = float(rng.uniform(10, 1000))
            lfc = float(rng.normal(0, noise) + tilt * (np.log10(intensity) - 2))
            rows.append({"peak_id": peak, "log2FoldChange": lfc, "lfc_is_na": False, "baseMean": intensity})
            edges.append({"peak_id": peak, "gene_symbol": gene, "distance_to_tss": int(rng.integers(0, 3000))})
    return pd.DataFrame(rows), pd.DataFrame(edges), genes


def _run(dar, edges, gene_sets, **overrides):
    options = dict(correct_trend=False, n_permutations=2000, seed=7)
    options.update(overrides)
    return run_atac_gene_set_tests(dar, edges, gene_sets, **options)


def test_planted_shift_is_detected_and_a_random_set_is_not():
    dar, edges, genes = _world()
    planted = genes[:15]
    dar.loc[dar.peak_id.isin(edges[edges.gene_symbol.isin(planted)].peak_id), "log2FoldChange"] += 1.0
    result = _run(dar, edges, {"planted": planted, "control": genes[100:115]})
    table = result.table.set_index("set_name")
    assert table.loc["planted", "empirical_p"] < 0.01
    assert table.loc["planted", "padj_sets"] < 0.02
    assert table.loc["planted", "fold_change"] == pytest.approx(2.0, rel=0.25)
    assert table.loc["planted", "shift_vs_random_log2FC"] > 0.7
    assert table.loc["control", "empirical_p"] > 0.05
    assert table.loc["planted", "null_low_log2FC"] < 0 < table.loc["planted", "null_high_log2FC"]


def test_result_is_deterministic_and_independent_of_other_sets():
    dar, edges, genes = _world(seed=3)
    both = _run(dar, edges, {"a": genes[:12], "b": genes[50:62]}).table.set_index("set_name")
    alone = _run(dar, edges, {"b": genes[50:62]}).table.set_index("set_name")
    again = _run(dar, edges, {"a": genes[:12], "b": genes[50:62]}).table.set_index("set_name")
    assert both.loc["b", "empirical_p"] == alone.loc["b", "empirical_p"]
    assert both.loc["b", "null_mean_log2FC"] == alone.loc["b", "null_mean_log2FC"]
    assert both.loc["a", "empirical_p"] == again.loc["a", "empirical_p"]
    other_seed = _run(dar, edges, {"a": genes[:12]}, seed=8).table.set_index("set_name")
    assert other_seed.loc["a", "null_mean_log2FC"] != both.loc["a", "null_mean_log2FC"]


def test_null_is_calibrated_for_random_sets():
    """With no real shift about 5% of random sets should have p < 0.05 (a loose, fixed-seed bound)."""
    dar, edges, genes = _world(seed=11)
    rng = np.random.default_rng(5)
    random_sets = {f"r{i}": list(rng.choice(genes, size=10, replace=False)) for i in range(200)}
    table = _run(dar, edges, random_sets, n_permutations=1000).table
    fraction = float((table.empirical_p < 0.05).mean())
    assert 0.01 <= fraction <= 0.11


def test_rejection_sampler_draws_duplicate_free_uniform_subsets():
    values = np.random.default_rng(0).normal(size=300)
    fast = sets._null_means(values, 12, 20_000, seed=3)            # 12*12 <= 2*300: rejection path
    rng = np.random.default_rng(99)
    exact = np.array([values[rng.choice(300, size=12, replace=False)].mean() for _ in range(20_000)])
    assert fast.mean() == pytest.approx(exact.mean(), abs=0.01)
    assert fast.std() == pytest.approx(exact.std(), rel=0.04)
    # the theoretical sd of a without-replacement sample mean (finite-population correction)
    theory = values.std() / np.sqrt(12) * np.sqrt((300 - 12) / (300 - 1))
    assert fast.std() == pytest.approx(theory, rel=0.04)
    assert not sets._rows_with_repeats(np.array([[1, 2, 3], [4, 5, 6]])).any()
    assert sets._rows_with_repeats(np.array([[1, 2, 1], [4, 5, 6]])).tolist() == [True, False]
    big = sets._null_means(values, 40, 500, seed=3)                # 40*40 > 600: falls back to rng.choice
    assert big.shape == (500,) and big.std() == pytest.approx(values.std() / np.sqrt(40) * np.sqrt(260 / 299), rel=0.15)


def test_untested_peaks_never_enter_the_statistic():
    dar, edges, genes = _world(seed=1)
    target = genes[:10]
    flagged = dar.peak_id.isin(edges[edges.gene_symbol.isin(target)].peak_id)
    dar.loc[flagged, "log2FoldChange"] = 0.0      # the placeholder run_dar leaves for a not-tested peak
    dar.loc[flagged, "lfc_is_na"] = True
    result = _run(dar, edges, {"flagged": genes[:10]})
    row = result.table.iloc[0]
    assert row["status"] == "too_few_genes" and row["n_genes_with_peaks"] == 0
    assert np.isnan(row["empirical_p"]) and np.isnan(row["padj_sets"])
    assert result.summary["counts"]["dar_peaks_not_tested"] == 10
    assert result.summary["counts"]["edges_on_untested_peaks"] == 10
    assert result.summary["background_size"] == 390


def test_one_to_many_edges_are_all_kept_and_traceable():
    dar = pd.DataFrame({
        "peak_id": [f"p{i}" for i in range(60)], "log2FoldChange": np.linspace(-1, 1, 60),
        "lfc_is_na": False, "baseMean": 100.0,
    })
    edges = pd.DataFrame({
        "peak_id": [f"p{i}" for i in range(30)] + ["p0", "p1", "p2"],
        "gene_symbol": [f"G{i}" for i in range(30)] + ["G10", "G10", "G11"],
        "distance_to_tss": 0,
    })
    result = _run(dar, edges, {"s": [f"G{i}" for i in range(10, 16)]}, min_genes=3)
    detail = result.gene_detail.set_index("gene")
    assert detail.loc["G10", "n_peaks"] == 3
    expected = dar.set_index("peak_id").loc[["p10", "p0", "p1"], "log2FoldChange"].mean()
    assert detail.loc["G10", "gene_mean_log2FC"] == pytest.approx(expected)
    assert detail.loc["G10", "peak_ids"] == "p0; p1; p10"
    assert detail.loc["G10", "n_peaks_positive"] + detail.loc["G10", "n_peaks_negative"] == 3
    assert (detail["representative_peak_rule"] == "mean_over_all_tested_peaks_mapped_to_gene").all()
    assert result.table.iloc[0]["n_peaks"] == 6 + 3
    assert result.summary["counts"]["edges_used"] == 33    # nothing was deduplicated


def test_a_repeated_peak_gene_pair_counts_once():
    dar, edges, genes = _world(seed=5)
    repeated = pd.concat([edges, edges.iloc[:30]], ignore_index=True)
    once = _run(dar, edges, {"s": genes[:25]})
    twice = _run(dar, repeated, {"s": genes[:25]})
    assert twice.summary["counts"]["edges_duplicate_pairs_dropped"] == 30
    assert twice.summary["counts"]["edges_used"] == once.summary["counts"]["edges_used"]
    assert twice.table.iloc[0]["mean_log2FC"] == once.table.iloc[0]["mean_log2FC"]
    assert twice.table.iloc[0]["n_peaks"] == once.table.iloc[0]["n_peaks"]


def test_small_empty_and_unknown_genes_are_reported_not_tested():
    dar, edges, genes = _world(seed=2)
    result = _run(dar, edges, {"tiny": genes[:2], "empty": [], "unknown": ["NOPE1", "NOPE2", "NOPE3", genes[0]],
                               "ok": genes[:20]})
    table = result.table.set_index("set_name")
    assert table.loc["tiny", "status"] == "too_few_genes"
    assert table.loc["empty", "status"] == "empty_set"
    assert table.loc["unknown", "status"] == "too_few_genes" and table.loc["unknown", "n_genes_not_in_background"] == 3
    assert table.loc["ok", "status"] == "tested"
    assert table.loc[["tiny", "empty", "unknown"], "padj_sets"].isna().all()
    assert result.summary["counts"]["sets_tested"] == 1


def test_distance_limit_excludes_far_and_unknown_distance_edges():
    dar, edges, genes = _world(seed=4)
    edges["distance_to_tss"] = 1000
    edges.loc[edges.gene_symbol.isin(genes[:5]), "distance_to_tss"] = -80_000
    edges.loc[edges.gene_symbol.isin(genes[5:8]), "distance_to_tss"] = np.nan
    unlimited = _run(dar, edges, {"s": genes[:20]})
    limited = _run(dar, edges, {"s": genes[:20]}, max_abs_distance_to_tss=50_000)
    assert unlimited.summary["background_size"] == 400
    assert limited.summary["background_size"] == 392
    assert limited.summary["counts"]["edges_excluded_by_distance"] == 5
    assert limited.summary["counts"]["edges_without_distance_excluded"] == 3
    assert limited.table.iloc[0]["n_genes_with_peaks"] == 12


def test_benjamini_hochberg_matches_statsmodels():
    rng = np.random.default_rng(9)
    for _ in range(20):
        p = rng.uniform(0, 1, size=int(rng.integers(2, 60)))
        p[rng.integers(0, len(p))] = p.min()          # a tie at the minimum
        np.testing.assert_allclose(sets._benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1])


def test_trend_removal_flattens_intensity_dependence_and_marks_untested_as_nan():
    dar, _, _ = _world(n_genes=3000, seed=6, tilt=0.8, noise=0.2)
    dar.loc[:49, "lfc_is_na"] = True
    dar.loc[50:59, "baseMean"] = np.nan
    corrected = remove_intensity_trend(dar)
    assert corrected.iloc[:60].isna().all()
    usable = dar.iloc[60:]
    raw_slope = np.corrcoef(np.log10(usable.baseMean), usable.log2FoldChange)[0, 1]
    new_slope = np.corrcoef(np.log10(usable.baseMean), corrected.iloc[60:])[0, 1]
    assert raw_slope > 0.7 and abs(new_slope) < 0.1
    assert abs(float(corrected.iloc[60:].median())) < 0.01
    # 2,940 usable peaks: the bin count is capped so every bin keeps at least 100 peaks (2940 // 100 = 29)
    assert corrected.attrs["trend_bins_used"] == 29
    big, _, _ = _world(n_genes=6000, seed=6)
    assert remove_intensity_trend(big).attrs["trend_bins_used"] == 50        # enough peaks: the requested 50


def test_trend_correction_removes_a_false_shift_for_a_high_intensity_set():
    dar, edges, genes = _world(n_genes=3000, seed=8, tilt=0.8, noise=0.2)
    by_gene = edges.merge(dar, on="peak_id").set_index("gene_symbol").baseMean
    strong = list(by_gene.sort_values().index[-25:])
    raw = _run(dar, edges, {"strong": strong}, correct_trend=False).table.iloc[0]
    fixed = _run(dar, edges, {"strong": strong}, correct_trend=True).table.iloc[0]
    assert raw["empirical_p"] < 0.01 and raw["shift_vs_random_log2FC"] > 0.3        # the depth-like artefact
    assert fixed["empirical_p"] > 0.05 and abs(fixed["mean_log2FC"]) < 0.15
    assert bool(fixed["trend_corrected"]) and not bool(raw["trend_corrected"])


def test_trend_correction_keeps_a_real_localized_shift():
    dar, edges, genes = _world(n_genes=3000, seed=10, tilt=0.8, noise=0.2)
    planted = genes[:20]
    dar.loc[dar.peak_id.isin(edges[edges.gene_symbol.isin(planted)].peak_id), "log2FoldChange"] += 1.0
    row = _run(dar, edges, {"planted": planted}, correct_trend=True).table.iloc[0]
    assert row["empirical_p"] < 0.01 and row["mean_log2FC"] > 0.6


def test_trend_correction_errors_are_actionable():
    dar, edges, genes = _world(n_genes=300, seed=12)
    with pytest.raises(AtacSetTestError, match="baseMean"):
        _run(dar.assign(baseMean=np.nan), edges, {"s": genes[:10]}, correct_trend=True)
    with pytest.raises(AtacSetTestError, match="at least"):
        _run(dar.iloc[:150], edges, {"s": genes[:10]}, correct_trend=True)
    with pytest.raises(AtacSetTestError, match="baseMean"):
        _run(dar.drop(columns="baseMean"), edges, {"s": genes[:10]}, correct_trend=True)


def test_summary_records_background_settings_and_counts():
    dar, edges, genes = _world(seed=13)
    result = _run(dar, edges, {"s": genes[:20]}, n_permutations=500, seed=21, max_abs_distance_to_tss=5000)
    summary = result.summary
    assert summary["background_size"] == 400
    assert "at least one tested ATAC peak" in summary["background_definition"] and summary["background_definition_ja"]
    assert summary["settings"]["seed"] == 21 and summary["settings"]["n_permutations"] == 500
    assert summary["settings"]["max_abs_distance_to_tss"] == 5000 and summary["settings"]["correct_trend"] is False
    assert summary["counts"]["edges_in"] == 400 and summary["counts"]["sets_input"] == 1
    assert "never combined" in summary["set_tests_are_new_tests"]
    assert len(summary["caveats"]) == len(summary["caveats_ja"]) >= 3


@pytest.mark.parametrize("bad", [
    {"n_permutations": 10}, {"n_permutations": 5000.0}, {"n_permutations": True}, {"seed": -1}, {"seed": 1.5},
    {"min_genes": 1}, {"max_abs_distance_to_tss": -5},
])
def test_invalid_settings_are_rejected(bad):
    dar, edges, genes = _world(n_genes=100, seed=14)
    with pytest.raises(AtacSetTestError):
        _run(dar, edges, {"s": genes[:10]}, **bad)


def test_invalid_inputs_are_rejected():
    dar, edges, genes = _world(n_genes=100, seed=15)
    with pytest.raises(AtacSetTestError, match="peak_id"):
        _run(pd.concat([dar, dar.iloc[:1]]), edges, {"s": genes[:10]})
    with pytest.raises(AtacSetTestError, match="missing required columns"):
        _run(dar.drop(columns="lfc_is_na"), edges, {"s": genes[:10]})
    with pytest.raises(AtacSetTestError, match="missing required columns"):
        _run(dar, edges.drop(columns="distance_to_tss"), {"s": genes[:10]})
    with pytest.raises(AtacSetTestError, match="at least one gene set"):
        _run(dar, edges, {})
    with pytest.raises(AtacSetTestError, match="not a single string"):
        _run(dar, edges, {"s": "G0001"})
    with pytest.raises(AtacSetTestError, match="Duplicate"):
        _run(dar, edges, {"a": genes[:5], " a ": genes[5:10]})
    with pytest.raises(AtacSetTestError, match="must not contain missing"):
        _run(dar.assign(lfc_is_na=[None] * len(dar)), edges, {"s": genes[:10]})


def test_too_small_background_and_no_usable_edges_are_rejected():
    dar, edges, genes = _world(n_genes=10, seed=16)
    with pytest.raises(AtacSetTestError, match="at least 20"):
        _run(dar, edges, {"s": genes[:5]})
    with pytest.raises(AtacSetTestError, match="nothing to test"):
        _run(dar.assign(lfc_is_na=True), edges, {"s": genes[:5]})


def test_gene_names_are_matched_exactly_after_trimming_only():
    dar, edges, genes = _world(n_genes=100, seed=17)
    edges["gene_symbol"] = edges["gene_symbol"].str.lower()
    result = _run(dar, edges, {"upper": genes[:10], "spaced": [f" {g.lower()} " for g in genes[:10]]})
    table = result.table.set_index("set_name")
    assert table.loc["upper", "status"] == "too_few_genes"                   # no silent case conversion
    assert table.loc["spaced", "status"] == "tested" and table.loc["spaced", "n_genes_with_peaks"] == 10


def test_case_insensitive_matching_is_explicit_and_recorded():
    dar, edges, genes = _world(n_genes=100, seed=18)
    edges["gene_symbol"] = "Gene" + edges["gene_symbol"].str[1:]       # mixed-case symbols such as mouse "Gene0001"
    upper = [("GENE" + gene[1:]) for gene in genes[:12]]
    exact = _run(dar, edges, {"s": upper})
    relaxed = _run(dar, edges, {"s": upper}, match_case=False)
    assert exact.table.iloc[0]["status"] == "too_few_genes"
    assert relaxed.table.iloc[0]["status"] == "tested" and relaxed.table.iloc[0]["n_genes_with_peaks"] == 12
    assert relaxed.summary["settings"]["match_case"] is False and exact.summary["settings"]["match_case"] is True
    assert relaxed.gene_detail["symbol_as_mapped"].str.startswith("Gene").all()      # the mapped symbol is kept
    assert relaxed.summary["counts"]["symbols_merged_by_case_conversion"] == 0


def test_symbols_that_collide_after_upper_casing_are_merged_and_counted():
    dar, edges, genes = _world(n_genes=60, seed=19)
    edges.loc[edges.gene_symbol == "G0001", "gene_symbol"] = "Abcd1"
    edges.loc[edges.gene_symbol == "G0002", "gene_symbol"] = "ABCD1"
    result = _run(dar, edges, {"s": ["abcd1"] + genes[10:20]}, match_case=False)
    assert result.summary["counts"]["symbols_merged_by_case_conversion"] == 1
    row = result.gene_detail.set_index("gene").loc["ABCD1"]
    assert row["n_peaks"] == 2 and row["symbol_as_mapped"] == "ABCD1; Abcd1"


def test_inputs_digest_changes_with_any_used_value_and_is_stored_in_the_summary():
    dar, edges, genes = _world(n_genes=60, seed=20)
    base = sets.inputs_digest(dar, edges)
    assert base == sets.inputs_digest(dar.copy(), edges.copy())
    assert _run(dar, edges, {"s": genes[:20]}).summary["inputs_digest"] == base
    changed = dar.copy()
    changed.loc[3, "log2FoldChange"] += 0.001
    assert sets.inputs_digest(changed, edges) != base
    moved = edges.copy()
    moved.loc[3, "gene_symbol"] = "OTHER"
    assert sets.inputs_digest(dar, moved) != base
    assert sets.inputs_digest(dar.assign(unused=1), edges) == base          # columns the test never reads do not matter


def test_gene_source_is_copied_into_the_summary():
    dar, edges, genes = _world(n_genes=60, seed=21)
    source = {"kind": "custom_list", "name": "mine", "n_genes": 20}
    assert _run(dar, edges, {"s": genes[:20]}, gene_set_source=source).summary["gene_set_source"] == source
    assert _run(dar, edges, {"s": genes[:20]}).summary["gene_set_source"] is None


def test_gmt_reader_handles_kegg_and_enrichr_styles_and_rejects_bad_files():
    text = ("# comment\nABC transporters\t\tABCG8\tABCC4\tABCG8\n\nSet B\tdesc\tGENE1,1.0\tGENE2,1.0\t\n")
    parsed = sets.read_gmt_gene_sets(text)
    assert parsed == {"ABC transporters": ["ABCG8", "ABCC4"], "Set B": ["GENE1", "GENE2"]}
    assert sets.read_gmt_gene_sets(("﻿" + text).encode("utf-8")) == parsed          # BOM from Excel/Notepad
    with pytest.raises(AtacSetTestError, match="twice"):
        sets.read_gmt_gene_sets("A\t\tG1\nA\t\tG2\n")
    with pytest.raises(AtacSetTestError, match="no gene sets"):
        sets.read_gmt_gene_sets("# only a comment\n\n")
    with pytest.raises(AtacSetTestError, match="tab-separated"):
        sets.read_gmt_gene_sets("name only\n")
    with pytest.raises(AtacSetTestError, match="UTF-8"):
        sets.read_gmt_gene_sets("A\t\tGé\n".encode("latin-1"))


def test_bundled_kegg_library_is_readable_and_upper_case():
    from pathlib import Path
    kegg = sets.read_gmt_gene_sets(Path(sets.__file__).parent.joinpath(
        "references", "gene_sets", "KEGG_2019_Mouse.gmt").read_bytes())
    assert len(kegg) > 250 and "ABC transporters" in kegg and kegg["ABC transporters"][0] == "ABCG8"


def test_pasted_gene_lists_split_on_any_separator():
    assert sets.parse_gene_list("Il1b, Cxcl1;Mmp9\nTrem2\t Cd9  Il1b") == ["Il1b", "Cxcl1", "Mmp9", "Trem2", "Cd9"]
    assert sets.parse_gene_list("") == [] and sets.parse_gene_list(None) == []


def test_module_is_streamlit_free():
    import inspect
    source = inspect.getsource(sets)
    assert "streamlit" not in source and "session_state" not in source


# --- audit follow-ups: what the p-value floor means for padj, and the wording of the limits --------------------------------

def test_the_p_value_floor_and_the_sets_needed_at_it():
    assert sets.p_value_floor(999) == pytest.approx(0.001)
    # 303 sets: 7 at the floor are needed with 1,000 permutations, 2 with 5,000, 1 with 10,000
    assert [sets.sets_needed_at_floor(303, n) for n in (999, 4_999, 9_999)] == [7, 2, 1]
    assert sets.sets_needed_at_floor(20, 99) == 5                          # 0.01 * 20 / 0.05 = 4, so more than 4 sets
    assert sets.sets_needed_at_floor(3, 99) == 1
    with pytest.raises(AtacSetTestError):
        sets.sets_needed_at_floor(0, 999)
    with pytest.raises(AtacSetTestError):
        sets.sets_needed_at_floor(5, 999, alpha=1.0)


def test_the_floor_claim_is_what_benjamini_hochberg_really_gives():
    m, n = 303, 999
    needed = sets.sets_needed_at_floor(m, n)
    floor = sets.p_value_floor(n)
    for k, expect_below in ((needed - 1, False), (needed, True)):
        p = np.array([floor] * k + [1.0] * (m - k))
        assert bool(sets._benjamini_hochberg(p).min() < 0.05) is expect_below


def test_the_summary_records_the_multiple_testing_scope_and_the_floor():
    dar, edges, genes = _world(n_genes=120)
    summary = _run(dar, edges, {"a": genes[:10], "b": genes[10:20]}, n_permutations=199).summary
    testing = summary["multiple_testing"]
    assert testing["scope"] == "sets tested in this run" and testing["n_sets_tested"] == 2
    assert testing["p_value_floor"] == pytest.approx(1 / 200) and testing["sets_needed_at_floor_for_padj_below_reference"] == 1
    assert "different gene-set list" in testing["note"] and "多重性" in testing["note_ja"]
    none_tested = _run(dar, edges, {"tiny": genes[:1]}, n_permutations=199).summary["multiple_testing"]
    assert none_tested["n_sets_tested"] == 0 and none_tested["sets_needed_at_floor_for_padj_below_reference"] is None


def test_the_caveats_name_peak_composition_and_that_the_units_are_genes():
    joined = " ".join(sets.CAVEATS)
    assert "mean of its peaks" in joined and "not samples" in joined and "not independent evidence" in joined
    assert "やや楽観的" not in " ".join(sets.CAVEATS_JA) and len(sets.CAVEATS) == len(sets.CAVEATS_JA)


# --- second audit round: exact floor arithmetic, p-value formula, ties, trend median, implausible fold changes -------------

def test_the_floor_count_is_exact_at_decimal_boundaries():
    assert sets.sets_needed_at_floor(15, 99) == 4                 # 0.01 * 15 / 0.05 is exactly 3: more than 3 sets are needed
    assert sets.sets_needed_at_floor(20, 99) == 5 and sets.sets_needed_at_floor(19, 99) == 4
    assert sets.sets_needed_at_floor(303, 999) == 7 and sets.sets_needed_at_floor(1, 99) == 1
    # against exact rational arithmetic over a grid (a float evaluation gets some of these wrong)
    from fractions import Fraction
    for n in (99, 199, 999, 1_999, 4_999, 9_999):
        for m in range(1, 400, 7):
            exact = int(Fraction(m, n + 1) / Fraction(1, 20)) + 1
            assert sets.sets_needed_at_floor(m, n) == exact


def test_empirical_p_values_are_exactly_extreme_plus_one_over_runs_plus_one():
    dar, edges, genes = _world(n_genes=300, noise=0.3, seed=4)
    planted = genes[:20]
    dar.loc[dar.peak_id.isin(edges[edges.gene_symbol.isin(planted)].peak_id), "log2FoldChange"] += 0.12
    named = {f"set{i}": genes[i * 20:(i + 1) * 20] for i in range(10)}
    named["planted"] = planted
    table = _run(dar, edges, named, n_permutations=1999).table
    scaled = table["empirical_p"] * 2000
    assert np.allclose(scaled, scaled.round(), atol=1e-9)                       # (extreme + 1) / 2000, an integer over 2000
    assert ((scaled > 1.5) & (scaled < 1999.5)).sum() >= 5                      # and several sets sit strictly between the ends


def test_values_equal_to_the_null_count_as_extreme_ties_give_p_of_one():
    dar, edges, genes = _world(n_genes=60, noise=0.0)
    dar["log2FoldChange"] = 0.3                                                 # every gene has the same value: nothing can be extreme
    row = _run(dar, edges, {"flat": genes[:10]}, n_permutations=199).table.iloc[0]
    assert row["empirical_p"] == 1.0 and row["shift_vs_random_log2FC"] == pytest.approx(0.0, abs=1e-12)


def test_the_trend_is_the_bin_median_not_the_bin_mean():
    peaks = 200
    dar = pd.DataFrame({"peak_id": [f"p{i}" for i in range(peaks)], "log2FoldChange": 0.0, "lfc_is_na": False,
                        "baseMean": np.arange(1, peaks + 1, dtype=float)})
    dar.loc[4, "log2FoldChange"] = 50.0                                         # one outlier among the 100 weakest peaks
    corrected = remove_intensity_trend(dar, n_bins=2)
    assert corrected.attrs["trend_bins_used"] == 2
    assert corrected.drop(index=4).iloc[:99].eq(0.0).all() and corrected[4] == 50.0     # the median is 0; the mean would be 0.5


def test_a_fold_change_column_that_holds_raw_ratios_is_refused_not_overflowed():
    dar, edges, genes = _world(n_genes=60)
    dar["log2FoldChange"] = 5_000.0
    with pytest.raises(AtacSetTestError, match="not log2 fold changes"):
        _run(dar, edges, {"s": genes[:10]}, n_permutations=199)
    dar["log2FoldChange"] = 999.0                                               # large but still representable: runs, finite fold change
    row = _run(dar, edges, {"s": genes[:10]}, n_permutations=199).table.iloc[0]
    assert np.isfinite(row["fold_change"])


def test_the_trend_caveat_is_shown_and_the_simulation_claim_is_not_a_number():
    joined = " ".join(sets.CAVEATS)
    assert "cannot be told apart" in joined and "several times" in joined and "3 to 6" not in joined
    assert "区別できない" in " ".join(sets.CAVEATS_JA) and "3〜6" not in " ".join(sets.CAVEATS_JA)


def test_the_calibration_limits_in_the_design_note_are_reproduced_by_a_small_simulation():
    """Synthetic true null: random sets are calibrated, sets of one-peak genes and clusters sharing a peak are not."""
    rng = np.random.default_rng(11)
    n_genes = 3000
    peaks_per_gene = 1 + rng.poisson(1.8, n_genes)
    rows = [(f"p{i}", f"G{g}") for i, (g, k) in enumerate((g, k) for g in range(n_genes) for k in range(peaks_per_gene[g]))]
    edges = pd.DataFrame(rows, columns=["peak_id", "gene_symbol"])
    edges["distance_to_tss"] = 0
    dar = pd.DataFrame({"peak_id": edges["peak_id"], "log2FoldChange": rng.normal(0, 0.4, len(edges)), "lfc_is_na": False})

    def share_below_005(pool, n_sets=300):
        chosen = {f"s{i}": [f"G{g}" for g in rng.choice(pool, 30, replace=False)] for i in range(n_sets)}
        return float((_run(dar, edges, chosen, n_permutations=499, seed=1).table["empirical_p"] < 0.05).mean())

    random_sets = share_below_005(np.arange(n_genes))
    one_peak = share_below_005(np.where(peaks_per_gene == 1)[0])
    assert random_sets < 0.12                                                   # about the nominal 5%
    assert one_peak > 2 * max(random_sets, 0.05)                                # clearly more than nominal


# --- third audit round: pin behaviours that were only implied --------------------------------------------------------------

def test_trend_corrected_values_that_cannot_be_log2_fold_changes_are_refused_not_overflowed():
    dar, edges, genes = _world(n_genes=400, noise=0.0)
    dar["log2FoldChange"] = -400.0                                         # a strong bulk shift: the bin median removes it
    planted = genes[:20]
    dar.loc[dar.peak_id.isin(edges[edges.gene_symbol.isin(planted)].peak_id), "log2FoldChange"] = 700.0
    dar["baseMean"] = np.arange(1, len(dar) + 1, dtype=float)               # planted peaks are all in the weak bins
    with pytest.raises(AtacSetTestError, match="intensity-trend removal"):
        _run(dar, edges, {"s": planted}, correct_trend=True, n_permutations=199)


def test_a_symbol_written_in_two_cases_for_one_peak_is_counted_as_a_case_merge_and_both_spellings_are_kept():
    dar, edges, genes = _world(n_genes=60)
    extra = edges.iloc[[0]].copy()
    extra["gene_symbol"] = genes[0].lower()                                  # the same peak, the same gene, another spelling
    edges = pd.concat([edges, extra], ignore_index=True)
    result = _run(dar, edges, {"s": genes[:10]}, n_permutations=199, match_case=False)
    assert result.summary["counts"]["symbols_merged_by_case_conversion"] == 1
    assert result.summary["counts"]["edges_duplicate_pairs_dropped"] == 1
    spellings = result.gene_detail.set_index("gene").loc[genes[0].upper(), "symbol_as_mapped"]
    assert genes[0] in spellings and genes[0].lower() in spellings
    assert result.gene_detail["n_peaks"].eq(1).all()                         # one peak, not two


def test_the_run_settings_are_columns_of_the_set_table_and_the_column_meanings_are_in_the_summary():
    dar, edges, genes = _world(n_genes=60)
    result = _run(dar, edges, {"s": genes[:10], "t": genes[:2]}, n_permutations=199, seed=13)
    assert result.table["n_permutations"].eq(199).all() and result.table["seed"].eq(13).all()
    notes = " ".join(result.summary["column_notes"].values())
    assert "signs of all tested peaks" in notes and "after the trend removal" in notes


def test_the_caveats_name_the_signed_mean_the_competitive_null_and_what_counts_as_a_tested_peak():
    english, japanese = " ".join(sets.CAVEATS), " ".join(sets.CAVEATS_JA)
    for phrase in ("signed mean", "cancel", "shared by every gene", "finite number", "low-count peaks are noisier"):
        assert phrase in english, phrase
    for phrase in ("符号つきの平均", "打ち消し合う", "共通のシフト", "有限の数", "弱いpeak"):
        assert phrase in japanese, phrase


def test_a_distance_exactly_at_the_limit_is_kept_and_one_base_further_is_dropped():
    dar, edges, genes = _world(n_genes=60)
    edges["distance_to_tss"] = 5_000
    edges.loc[:4, "distance_to_tss"] = 5_001
    edges.loc[5:9, "distance_to_tss"] = -5_000                               # the sign does not matter
    result = _run(dar, edges, {"s": genes[10:30]}, n_permutations=199, max_abs_distance_to_tss=5_000)
    assert result.summary["counts"]["edges_excluded_by_distance"] == 5
    assert result.summary["background_size"] == 55


def test_a_set_with_exactly_min_genes_is_tested_and_one_gene_less_is_not():
    dar, edges, genes = _world(n_genes=100)
    result = _run(dar, edges, {"at": genes[:3], "below": genes[10:12]}, n_permutations=199, min_genes=3).table.set_index("set_name")
    assert result.loc["at", "status"] == "tested" and result.loc["below", "status"] == "too_few_genes"
    assert np.isnan(result.loc["below", "empirical_p"])


def test_the_digest_follows_the_intensity_and_the_distance_that_the_test_reads():
    dar, edges, genes = _world(n_genes=60)
    base = sets.inputs_digest(dar, edges)
    changed_intensity = dar.copy()
    changed_intensity.loc[3, "baseMean"] += 1.0
    changed_distance = edges.copy()
    changed_distance.loc[3, "distance_to_tss"] += 1
    changed_lfc = dar.copy()
    changed_lfc.loc[3, "log2FoldChange"] += 0.001
    assert len({base, sets.inputs_digest(changed_intensity, edges), sets.inputs_digest(dar, changed_distance),
                sets.inputs_digest(dar, edges), sets.inputs_digest(changed_lfc, edges)}) == 4
    assert sets.inputs_digest(dar, edges) == base


def test_sets_of_different_sizes_do_not_share_a_stream_but_equal_sizes_do():
    dar, edges, genes = _world(n_genes=200, seed=2)
    first = _run(dar, edges, {"a": genes[:10], "b": genes[20:30], "c": genes[40:55]}, n_permutations=499).table.set_index("set_name")
    assert first.loc["a", "null_mean_log2FC"] == first.loc["b", "null_mean_log2FC"]       # equal size: one shared null
    assert first.loc["a", "null_low_log2FC"] == first.loc["b", "null_low_log2FC"]
    assert first.loc["a", "null_mean_log2FC"] != first.loc["c", "null_mean_log2FC"]
    a_ten = sets._null_means(np.arange(200, dtype=float), 10, 50, seed=1)
    assert not np.array_equal(a_ten, sets._null_means(np.arange(200, dtype=float), 10, 50, seed=2))
    assert not np.array_equal(a_ten, sets._null_means(np.arange(200, dtype=float), 11, 50, seed=1))
