"""Synthetic-truth comparison of PyDESeq2 and (optionally) R DESeq2.

Generates negative-binomial counts with a known set of differentially expressed
genes, runs PyDESeq2 with BRIM's default settings, optionally runs R DESeq2
with the same settings, and reports agreement with the truth and between the
two implementations.  Only synthetic data are used; nothing is downloaded.

This is a consistency check for one simulated setting.  It is not a proof of
statistical equivalence or of accuracy on real data.

Example (Python only)::

    python validation/synthetic_deseq2_comparison.py --out out_dir

Example (with R; DESeq2 must be installed in the given library)::

    python validation/synthetic_deseq2_comparison.py --out out_dir \
        --rscript C:/R/bin/Rscript.exe --r-lib path/to/R/library
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

R_SCRIPT = """\
args <- commandArgs(trailingOnly = TRUE)
out <- args[[1]]; lib <- args[[2]]; n_a <- as.integer(args[[3]]); n_b <- as.integer(args[[4]])
if (nzchar(lib)) .libPaths(c(lib, .Library))
suppressPackageStartupMessages(library(DESeq2))
x <- read.csv(file.path(out, "counts.csv"), row.names = 1, check.names = FALSE)
m <- as.matrix(x); storage.mode(m) <- "integer"
meta <- data.frame(condition = factor(rep(c("A", "B"), c(n_a, n_b)), levels = c("A", "B")), row.names = colnames(m))
d <- DESeqDataSetFromMatrix(m, meta, ~condition)
d <- DESeq(d, test = "Wald", sfType = "ratio", fitType = "parametric",
           minReplicatesForReplace = 7, minmu = 0.5, quiet = TRUE)
r <- results(d, contrast = c("condition", "B", "A"), alpha = 0.05, independentFiltering = TRUE,
             cooksCutoff = TRUE, pAdjustMethod = "BH")
write.csv(as.data.frame(r), file.path(out, "r_results.csv"), quote = TRUE, na = "NA")
writeLines(c(R.version.string, paste0("DESeq2=", as.character(packageVersion("DESeq2")))),
           file.path(out, "r_versions.txt"))
"""


def simulate(n_genes: int, n_a: int, n_b: int, seed: int, log_mean: float = 3.0,
             log_sd: float = 2.0, de_fraction: float = 0.10):
    """Return (counts, truth) for a two-group negative-binomial experiment."""
    rng = np.random.default_rng(seed)
    mu0 = np.exp(rng.normal(log_mean, log_sd, n_genes)).clip(0.5, 20000)
    dispersion = 0.05 + 1.5 / mu0 ** 0.6
    lfc = np.zeros(n_genes)
    is_de = rng.random(n_genes) < de_fraction
    lfc[is_de] = rng.choice([-1, 1], is_de.sum()) * rng.uniform(0.8, 3.0, is_de.sum())
    n = n_a + n_b
    size = np.exp(rng.normal(0.0, 0.5, n))
    groups = ["A"] * n_a + ["B"] * n_b
    counts = np.zeros((n_genes, n), dtype=int)
    for j in range(n):
        mu = mu0 * size[j] * (2.0 ** lfc if groups[j] == "B" else 1.0)
        r = 1.0 / dispersion
        counts[:, j] = rng.negative_binomial(r, r / (r + mu))
    ids = [f"g{i:05d}" for i in range(n_genes)]
    columns = [f"A{i}" for i in range(1, n_a + 1)] + [f"B{i}" for i in range(1, n_b + 1)]
    return (pd.DataFrame(counts, index=ids, columns=columns),
            pd.DataFrame({"true_lfc": lfc, "is_de": is_de}, index=ids))


def run_pydeseq2(counts: pd.DataFrame, n_a: int, n_b: int) -> pd.DataFrame:
    """Run PyDESeq2 with the settings used by BRIM's RNA analysis."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    meta = pd.DataFrame({"condition": ["A"] * n_a + ["B"] * n_b}, index=counts.columns)
    dds = DeseqDataSet(counts=counts.T, metadata=meta, design="~condition", fit_type="parametric",
                       size_factors_fit_type="ratio", min_mu=0.5, refit_cooks=True,
                       min_replicates=7, n_cpus=1, quiet=True)
    dds.deseq2()
    stats = DeseqStats(dds, contrast=["condition", "B", "A"], alpha=0.05, cooks_filter=True,
                       independent_filter=True, n_cpus=1, quiet=True)
    stats.summary()
    return stats.results_df


def run_r(out: Path, rscript: str, r_lib: str, n_a: int, n_b: int) -> pd.DataFrame:
    script = out / "run_deseq2.R"
    script.write_text(R_SCRIPT, encoding="utf-8")
    subprocess.run([rscript, str(script), str(out), r_lib, str(n_a), str(n_b)], check=True)
    return pd.read_csv(out / "r_results.csv", index_col=0)


def summarize(truth: pd.DataFrame, py: pd.DataFrame, r: pd.DataFrame | None, alpha: float = 0.05) -> dict:
    """Summarize agreement with the truth and, if R results are given, between implementations."""
    def versus_truth(result: pd.DataFrame) -> dict:
        result = result.loc[truth.index]
        has_lfc = result["log2FoldChange"].notna()
        error = (result["log2FoldChange"] - truth["true_lfc"])[has_lfc]
        significant = result["padj"].le(alpha) & result["log2FoldChange"].notna()
        tp = int((significant & truth["is_de"]).sum())
        fp = int((significant & ~truth["is_de"]).sum())
        return {"lfc_rmse_vs_truth": float(np.sqrt((error ** 2).mean())),
                "n_significant": int(significant.sum()), "true_positives": tp, "false_positives": fp,
                "padj_na": int(result["padj"].isna().sum()), "pvalue_na": int(result["pvalue"].isna().sum())}

    summary = {"pydeseq2": versus_truth(py)}
    if r is not None:
        summary["r_deseq2"] = versus_truth(r)
        both = py["log2FoldChange"].notna() & r.loc[py.index, "log2FoldChange"].notna()
        r = r.loc[py.index]
        summary["agreement"] = {
            "lfc_correlation": float(np.corrcoef(py.loc[both, "log2FoldChange"], r.loc[both, "log2FoldChange"])[0, 1]),
            "max_abs_lfc_difference": float((py["log2FoldChange"] - r["log2FoldChange"])[both].abs().max()),
            "significance_call_disagreements": int((py["padj"].le(alpha) != r["padj"].le(alpha)).sum()),
        }
    return summary


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="output directory (created if missing)")
    parser.add_argument("--genes", type=int, default=5000)
    parser.add_argument("--n-a", type=int, default=3)
    parser.add_argument("--n-b", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--rscript", default="", help="path to Rscript; omit to skip the R comparison")
    parser.add_argument("--r-lib", default="", help="R library directory containing DESeq2")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    counts, truth = simulate(args.genes, args.n_a, args.n_b, args.seed)
    counts.to_csv(args.out / "counts.csv")
    truth.to_csv(args.out / "truth.csv")
    py = run_pydeseq2(counts, args.n_a, args.n_b)
    py.to_csv(args.out / "py_results.csv")
    r = run_r(args.out, args.rscript, args.r_lib, args.n_a, args.n_b) if args.rscript else None
    summary = summarize(truth, py, r)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
