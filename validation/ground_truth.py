"""Synthetic ground-truth data and accuracy metrics for validating BRIM's analysis paths.

Everything here is simulated, so the true answer is known.  The generator draws negative-binomial counts whose
dispersion follows a DESeq2-style trend (``asymptote + extra / mean``) with gene-to-gene scatter, varies the library
size per sample, and plants differentially expressed (or accessible) features with a chosen log2 fold change.

The metrics are computed with BRIM's own significance rule (``brim_significance``), so they measure what a BRIM user
would see: padj < threshold AND |log2FC| >= threshold, with NaN meaning "not tested".

This is validation against *simulated* truth.  It shows that the pipeline recovers a planted signal and controls false
positives under the stated assumptions.  It does not prove accuracy on real data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import brim_significance as significance


@dataclass(frozen=True)
class Scenario:
    """One simulated experiment.  ``de_fraction = 0`` is the null experiment (no true differences)."""

    n_genes: int = 1500
    n_ref: int = 4
    n_test: int = 4
    de_fraction: float = 0.10
    abs_lfc: float = 2.0
    up_fraction: float = 0.5               # share of planted genes that go up in the test group
    log_mean_center: float = 5.0           # log of the typical base mean (about 150 counts)
    log_mean_sd: float = 1.5
    dispersion_asymptote: float = 0.10
    dispersion_extra: float = 1.0
    dispersion_scatter: float = 0.30       # sd of the log-normal scatter around the trend
    library_sd: float = 0.30               # sd of log library size across samples
    seed: int = 0


@dataclass
class SimulatedData:
    counts: pd.DataFrame
    metadata: pd.DataFrame
    truth: pd.DataFrame                    # index = feature, columns true_lfc, is_de, base_mean
    scenario: Scenario = field(default_factory=Scenario)


def simulate(scenario: Scenario, prefix: str = "g", true_lfc: np.ndarray | None = None) -> SimulatedData:
    """Draw counts.  ``true_lfc`` (one value per feature) replaces the random planting, for designed truths."""
    rng = np.random.default_rng(scenario.seed)
    n = scenario.n_genes
    base_mean = np.exp(rng.normal(scenario.log_mean_center, scenario.log_mean_sd, n)).clip(1.0, 5e4)
    n_de = int(round(n * scenario.de_fraction))
    is_de = np.zeros(n, dtype=bool)
    is_de[rng.choice(n, n_de, replace=False)] = True
    signs = np.where(rng.random(n) < scenario.up_fraction, 1.0, -1.0)
    if true_lfc is None:
        true_lfc = np.where(is_de, signs * scenario.abs_lfc, 0.0)
    else:
        true_lfc = np.asarray(true_lfc, dtype=float)
        if len(true_lfc) != n:
            raise ValueError("true_lfc must have one value per feature.")
        is_de = true_lfc != 0.0
    trend = scenario.dispersion_asymptote + scenario.dispersion_extra / base_mean
    dispersion = trend * np.exp(rng.normal(0.0, scenario.dispersion_scatter, n))
    groups = ["ref"] * scenario.n_ref + ["test"] * scenario.n_test
    size = np.exp(rng.normal(0.0, scenario.library_sd, len(groups)))
    counts = np.zeros((n, len(groups)), dtype=np.int64)
    for j, group in enumerate(groups):
        mu = base_mean * size[j] * (2.0 ** true_lfc if group == "test" else 1.0)
        r = 1.0 / dispersion
        counts[:, j] = rng.negative_binomial(r, r / (r + mu))
    features = [f"{prefix}{i:05d}" for i in range(n)]
    samples = [f"ref{i + 1}" for i in range(scenario.n_ref)] + [f"test{i + 1}" for i in range(scenario.n_test)]
    return SimulatedData(
        counts=pd.DataFrame(counts, index=features, columns=samples),
        metadata=pd.DataFrame({"condition": groups}, index=samples),
        truth=pd.DataFrame({"true_lfc": true_lfc, "is_de": is_de, "base_mean": base_mean}, index=features),
        scenario=scenario,
    )


def evaluate(result: pd.DataFrame, truth: pd.DataFrame, padj_threshold: float = 0.05,
             lfc_threshold: float = 1.0) -> dict:
    """Accuracy of one analysis against the planted truth, using BRIM's significance rule.

    A planted feature counts as detectable only for the *rule used*: with ``lfc_threshold`` above the planted
    |log2FC| nothing could be called, so sensitivity is reported against every planted feature and callers choose
    thresholds below the effect they plant.
    """
    result = result.loc[truth.index]
    called = pd.Series(False, index=truth.index)
    called.loc[significance.select_genes(result, padj_threshold, lfc_threshold, "all")] = True
    up = pd.Series(False, index=truth.index)
    up.loc[significance.select_genes(result, padj_threshold, lfc_threshold, "up")] = True
    down = pd.Series(False, index=truth.index)
    down.loc[significance.select_genes(result, padj_threshold, lfc_threshold, "down")] = True
    is_de = truth["is_de"].astype(bool)
    tp = int((called & is_de).sum())
    fp = int((called & ~is_de).sum())
    fn = int((~called & is_de).sum())
    tn = int((~called & ~is_de).sum())
    correct_direction = int(((up & (truth["true_lfc"] > 0)) | (down & (truth["true_lfc"] < 0))).sum())
    wrong_direction = int(((up & (truth["true_lfc"] < 0)) | (down & (truth["true_lfc"] > 0))).sum())
    lfc = result["log2FoldChange"]
    both = is_de & lfc.notna()
    error = (lfc - truth["true_lfc"])[both]
    pvalue = result["pvalue"].dropna()
    return {
        "n_features": int(len(truth)), "n_planted": int(is_de.sum()), "n_called": int(called.sum()),
        "true_positives": tp, "false_positives": fp, "false_negatives": fn, "true_negatives": tn,
        "sensitivity": tp / (tp + fn) if (tp + fn) else float("nan"),
        "false_discovery_proportion": fp / (tp + fp) if (tp + fp) else 0.0,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else float("nan"),
        "direction_accuracy": correct_direction / (correct_direction + wrong_direction)
        if (correct_direction + wrong_direction) else float("nan"),
        "wrong_direction_calls": wrong_direction,
        "lfc_bias": float(error.mean()) if len(error) else float("nan"),
        "lfc_rmse": float(np.sqrt((error ** 2).mean())) if len(error) else float("nan"),
        "lfc_correlation": float(np.corrcoef(lfc[both], truth["true_lfc"][both])[0, 1]) if both.sum() > 2 else float("nan"),
        "null_pvalue_below_0.05": float((result["pvalue"][~is_de].dropna() < 0.05).mean()) if (~is_de).any() else float("nan"),
        "pvalue_ks_vs_uniform_null": _ks_uniform(result["pvalue"][~is_de].dropna()),
        "n_pvalue_na": int(len(result) - len(pvalue)),
    }


def _ks_uniform(values: pd.Series) -> float:
    """Kolmogorov-Smirnov statistic of p-values against Uniform(0, 1); large means miscalibrated."""
    from scipy import stats
    if len(values) < 10:
        return float("nan")
    return float(stats.kstest(values.to_numpy(), "uniform").statistic)
