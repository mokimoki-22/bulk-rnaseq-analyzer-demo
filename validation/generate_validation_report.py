"""Generate ``docs/validation_report.md``: accuracy of BRIM's analyses on simulated data with known truth.

    python validation/generate_validation_report.py [--seeds 5] [--out docs/validation_report.md]

Every scenario is repeated over several seeds and reported as mean (min-max).  Only synthetic data are used and
nothing is downloaded.  The tests in ``tests/test_validation_synthetic.py`` enforce thresholds that sit inside
these measured values.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")

from validation.ground_truth import Scenario, evaluate, simulate  # noqa: E402

PADJ, LFC = 0.05, 1.0


def _fmt(values, digits=3):
    values = [v for v in values if v == v]
    if not values:
        return "n/a"
    return f"{np.mean(values):.{digits}f} ({min(values):.{digits}f}-{max(values):.{digits}f})"


_NULL_NA = {"sensitivity", "false_discovery_proportion", "lfc_correlation", "lfc_bias", "direction_accuracy"}


def _row(label, metrics, keys):
    """One table row; in a null experiment nothing can be discovered, so those columns are not applicable."""
    is_null = all(m["n_planted"] == 0 for m in metrics)
    cells = []
    for key in keys:
        if key == "n_called":
            cells.append(_fmt([m[key] for m in metrics], 1))
        else:
            cells.append("n/a" if is_null and key in _NULL_NA else _fmt([m[key] for m in metrics]))
    return "| " + label + " | " + " | ".join(cells) + " |"


def rna_scenarios(app, seeds):
    scenarios = [
        ("No true difference (null), 4 vs 4", dict(de_fraction=0.0), 0.0),
        ("Null, strong library-size differences (sd 0.8)", dict(de_fraction=0.0, library_sd=0.8), 0.0),
        ("10% planted, |log2FC| 2, 3 vs 3", dict(n_ref=3, n_test=3), LFC),
        ("10% planted, |log2FC| 2, 4 vs 4", dict(), LFC),
        ("10% planted, |log2FC| 2, 6 vs 6", dict(n_ref=6, n_test=6), LFC),
        ("10% planted, |log2FC| 1, 4 vs 4 (LFC threshold 0.5)", dict(abs_lfc=1.0), 0.5),
        ("10% planted, |log2FC| 1, 12 vs 12 (LFC threshold 0.5)", dict(n_ref=12, n_test=12, abs_lfc=1.0), 0.5),
        ("10% planted, |log2FC| 0.5, 4 vs 4 (LFC threshold 0)", dict(abs_lfc=0.5), 0.0),
    ]
    out = []
    for label, kwargs, lfc_threshold in scenarios:
        metrics = []
        for seed in seeds:
            data = simulate(Scenario(seed=seed, **kwargs))
            result = app.run_deg(data.counts, data.metadata, "ref", "test")
            metrics.append(evaluate(result, data.truth, PADJ, lfc_threshold))
        out.append((label, lfc_threshold, metrics))
    return out


def atac_scenarios(brim_atac, seeds):
    out = []
    for normalization in ("deseq2_median_of_ratios", "total_reads_in_peaks"):
        for label, fraction in (("null", 0.0), ("10% planted, |log2FC| 2", 0.10)):
            metrics = []
            for seed in seeds:
                data = simulate(Scenario(seed=seed, n_genes=1200, de_fraction=fraction), prefix="p")
                starts = np.arange(len(data.counts)) * 1000
                peaks = pd.concat([pd.DataFrame({"peak_id": [f"chr1:{s}-{s + 500}" for s in starts], "chrom": "chr1",
                                                 "start": starts, "end": starts + 500}),
                                   data.counts.reset_index(drop=True)], axis=1)
                result = brim_atac.run_dar(peaks, data.metadata, "ref", "test", normalization, 1, PADJ, LFC)
                result = result.set_index("peak_id").loc[peaks["peak_id"].tolist()]
                result.index = data.truth.index
                metrics.append(evaluate(result, data.truth, PADJ, 0.0 if fraction == 0 else LFC))
            out.append((f"{normalization}, {label}", metrics))
    return out


def integration_design(app, brim_atac, mo, seeds):
    design = [("concordant_activation", 70, 2, 2), ("concordant_repression", 70, -2, -2),
              ("discordant_open_down", 40, -2, 2), ("discordant_closed_up", 40, 2, -2),
              ("rna_only", 50, 2, 0), ("atac_only", 50, 0, 2)]
    tables = []
    for seed in seeds:
        n = 1200
        rng = np.random.default_rng(100 + seed)
        truth = np.array(["null"] * n, dtype=object)
        rna_lfc, atac_lfc = np.zeros(n), np.zeros(n)
        order, position = rng.permutation(n), 0
        for name, count, rna_value, atac_value in design:
            chosen = order[position:position + count]
            truth[chosen], rna_lfc[chosen], atac_lfc[chosen] = name, rna_value, atac_value
            position += count
        genes = [f"GENE{i:04d}" for i in range(n)]
        rna_data = simulate(Scenario(n_genes=n, seed=2 * seed + 11), prefix="x", true_lfc=rna_lfc)
        atac_data = simulate(Scenario(n_genes=n, seed=2 * seed + 12), prefix="y", true_lfc=atac_lfc)
        rna_result = app.run_deg(rna_data.counts.set_axis(genes), rna_data.metadata, "ref", "test")
        starts = np.arange(n) * 1000
        peaks = pd.concat([pd.DataFrame({"peak_id": [f"chr1:{s}-{s + 500}" for s in starts], "chrom": "chr1",
                                         "start": starts, "end": starts + 500}),
                           atac_data.counts.reset_index(drop=True)], axis=1)
        dar = brim_atac.run_dar(peaks, atac_data.metadata, "ref", "test", "deseq2_median_of_ratios", 1, PADJ, LFC)
        dar = dar.set_index("peak_id").loc[peaks["peak_id"]]
        thresholds = {"rna_padj": PADJ, "rna_lfc": LFC, "atac_padj": PADJ, "atac_lfc": LFC}
        edges = pd.DataFrame({
            "peak_id": peaks["peak_id"].to_numpy(), "gene_symbol": genes, "gene_id": genes,
            "edge_id": [f"e{i}" for i in range(n)], "mapping_method": "promoter", "distance_to_tss": 0,
            "atac_log2FoldChange": dar["log2FoldChange"].to_numpy(), "atac_padj": dar["padj"].to_numpy(),
            "atac_padj_is_na": dar["padj_is_na"].to_numpy(), "atac_lfc_is_na": dar["lfc_is_na"].to_numpy()})
        classified = mo.classify_integration_edges(
            mo.integrate_peak_gene_edges(mo.standardize_rna_results(rna_result, "gene_symbol"), edges, thresholds), thresholds)
        classified = classified.set_index("gene_key")
        classified["truth"] = pd.Series(truth, index=genes)
        tables.append(pd.crosstab(classified["truth"], classified["integration_class"]))
    return tables


def build_report(seeds):
    app = importlib.import_module("Bulk_RNAseq_Analyzer")
    brim_atac = importlib.import_module("brim_atac")
    mo = importlib.import_module("brim_multiomics")
    started = time.time()
    lines = [
        "# BRIM validation on simulated ground truth", "",
        f"Generated {date.today().isoformat()} by `validation/generate_validation_report.py` "
        f"(seeds: {len(seeds)}; Python {platform.python_version()}; PyDESeq2 "
        f"{importlib.import_module('pydeseq2').__version__}).", "",
        "All data are simulated, so the true answer is known. Counts are negative-binomial with a DESeq2-style "
        "dispersion trend (`0.10 + 1.0/mean`, log-normal scatter 0.30), log-normal base means (median about 150), "
        "and per-sample library-size variation (log sd 0.30), unless stated. Calls use BRIM's rule: padj < 0.05 and "
        "|log2FC| >= the stated LFC threshold; NaN means not tested. Cells show mean (min-max) across seeds.", "",
        "**What this shows:** BRIM recovers planted effects, controls false positives and keeps directions right "
        "under negative-binomial assumptions. **What it does not show:** accuracy on real data, whose noise is not "
        "exactly negative-binomial, or agreement with other software (see `validation/synthetic_deseq2_comparison.py` "
        "for an optional comparison with R DESeq2 when R is installed).", "",
        "## 1. RNA differential expression (`run_deg`, 1500 genes)", "",
        "| Scenario | Genes called | Sensitivity | False discovery proportion | False positive rate | "
        "Wrong-direction calls | LFC correlation | LFC bias | Null p<0.05 rate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    keys = ["n_called", "sensitivity", "false_discovery_proportion", "false_positive_rate", "wrong_direction_calls",
            "lfc_correlation", "lfc_bias", "null_pvalue_below_0.05"]
    for label, lfc_threshold, metrics in rna_scenarios(app, seeds):
        lines.append(_row(label, metrics, keys))
    lines += ["", "In null experiments nothing can be discovered, so the discovery columns are n/a: read *Genes called* "
              "(false calls, expected near 0 out of 1500) and the p-value column (should be near 0.05). The 0.5-fold "
              "row shows the power limit: at 4 vs 4 BRIM calls almost nothing, so the few calls it makes carry a "
              "noisy false-discovery proportion.", "",
              "## 2. ATAC differential accessibility (`run_dar`, 1200 peaks)", "",
              "| Normalization, scenario | Peaks called | Sensitivity | False discovery proportion | False positive rate | "
              "Wrong-direction calls | LFC correlation | Null p<0.05 rate |", "|---|---|---|---|---|---|---|---|"]
    keys_atac = ["n_called", "sensitivity", "false_discovery_proportion", "false_positive_rate", "wrong_direction_calls",
                 "lfc_correlation", "null_pvalue_below_0.05"]
    for label, metrics in atac_scenarios(brim_atac, seeds):
        lines.append(_row(label, metrics, keys_atac))
    tables = integration_design(app, brim_atac, mo, seeds)
    total = sum(tables).fillna(0).astype(int)
    lines += ["", "## 3. RNA x ATAC integration (end to end, one peak per gene, 1200 genes)", "",
              "Gene-level designs were planted independently in RNA and ATAC (70 concordant activation, 70 concordant "
              "repression, 40 discordant open/down, 40 discordant closed/up, 50 RNA only, 50 ATAC only, rest null). "
              "Rows are the planted truth; columns are BRIM's class. Counts are summed over seeds.", "",
              "| planted \\ called | " + " | ".join(total.columns) + " |", "|---|" + "---|" * len(total.columns)]
    for truth_name, row in total.iterrows():
        lines.append(f"| {truth_name} | " + " | ".join(str(int(v)) for v in row) + " |")
    lines += ["", "Read the table for two things: the diagonal (recovery) and cells where a planted two-modality class "
              "is called as a *different* two-modality class (should be 0). Misses appear as a single-modality call "
              "(`atac_only` / `rna_only_on_mapped_peak`) because one of the two modalities fell below the power limit.", ""]
    lines += [f"_Report generated in {time.time() - started:.0f} s._", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", default=str(ROOT / "docs" / "validation_report.md"))
    args = parser.parse_args(argv)
    report = build_report(list(range(args.seeds)))
    Path(args.out).write_text(report, encoding="utf-8", newline="\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
