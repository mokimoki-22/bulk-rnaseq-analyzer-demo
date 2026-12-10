"""Diagnostics that say how far a peak-level ATAC test can be trusted.

With two samples per group the per-peak test often cannot call anything.  A table with "0 differential
peaks" then says little about the biology.  This module checks one thing a reader can verify without the
counts: whether the table's p-values are skewed toward 1.

Why that is informative: for a correctly calibrated test the p-values of peaks without a real change are
uniform on (0, 1), and real changes only push p-values toward 0.  So at least half of all p-values should
lie below 0.5.  A clearly smaller share means the test treats the replicate noise as larger than it is
(it is too strict), and "nothing is significant" must not be read as "nothing changed".

This module is Streamlit-free (AGENTS.md I-3.1).  Thresholds are arguments (I-3.2).  It never changes a
p-value and never combines p-values (I-1.2).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from brim_atac import ATACError

DEFAULT_BINS = 20
MIN_PEAKS_FOR_CHECK = 1000
SKEW_SHARE_BELOW_HALF = 0.45
SKEW_BINOMIAL_P = 1e-6

SKEWED_MESSAGE = (
    "The p-values are skewed toward 1: only {share:.0%} are below 0.5, and at least 50% are expected from a correctly "
    "calibrated test (real changes only push p-values toward 0). The test probably treats the replicate noise as larger "
    "than it is, which is common with very few samples per group. Do not read 'no significant peak' as 'no change'. "
    "The gene-set test below asks whether accessibility near a whole gene set moves together."
)
SKEWED_MESSAGE_JA = (
    "p値が1の側に偏っています。0.5未満は{share:.0%}しかありません。正しく較正された検定なら、少なくとも50%は0.5未満のはずです"
    "（本当の変化はp値を0に近づけるだけです）。この検定は、繰り返し間のばらつきを実際より大きく見積もっている可能性が高く、"
    "群あたりのサンプルが非常に少ないとよく起こります。「有意なpeakが無い」を「変化が無い」と読まないでください。"
    "下の遺伝子セット検定では、遺伝子セット全体のaccessibilityがそろって動いているかを調べられます。"
)
OK_MESSAGE = (
    "The p-values do not show the skew toward 1 that marks an overly strict test ({share:.0%} are below 0.5). "
    "This is a check of one failure mode, not proof that the test is well calibrated."
)
OK_MESSAGE_JA = (
    "p値には、検定が厳しすぎるときに出る1の側への偏りは見られません（0.5未満は{share:.0%}）。"
    "これは1つの失敗の形を確かめるものであり、検定が正しく較正されている証明ではありません。"
)
TOO_FEW_MESSAGE = "Too few peaks with a p-value (fewer than {minimum}) to check the distribution."
TOO_FEW_MESSAGE_JA = "p値のあるpeakが少なすぎて（{minimum}個未満）、分布を点検できません。"
NO_P_MESSAGE = "This table has no p-values, so the distribution cannot be checked."
NO_P_MESSAGE_JA = "この表にはp値が無いため、分布を点検できません。"


class ATACDiagnosticError(ATACError):
    """Raised when a diagnostic cannot run with the supplied table."""

    code = "ATAC_DIAGNOSTIC_INVALID"


def pvalue_distribution(
    dar: pd.DataFrame,
    *,
    n_bins: int = DEFAULT_BINS,
    min_peaks: int = MIN_PEAKS_FOR_CHECK,
) -> dict[str, Any]:
    """Summarize the p-value distribution of a DAR table and flag a skew toward 1.

    Peaks without a p-value, or with ``lfc_is_na`` set, were not tested and are left out (a missing p-value
    is not "not significant", I-1.1); their number is reported.  The result is JSON-compatible.
    """
    if "pvalue" not in dar.columns:
        raise ATACDiagnosticError("The DAR table needs a pvalue column.")
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 2:
        raise ATACDiagnosticError("n_bins must be an integer of at least 2.")
    if not isinstance(min_peaks, int) or isinstance(min_peaks, bool) or min_peaks < 1:
        raise ATACDiagnosticError("min_peaks must be a positive integer.")
    values = pd.to_numeric(dar["pvalue"], errors="coerce")
    excluded = values.isna() | ~np.isfinite(values)
    if "lfc_is_na" in dar.columns:
        excluded = excluded | dar["lfc_is_na"].astype(bool)
    p = values[~excluded].to_numpy(dtype=float)
    if len(p) and (p.min() < 0 or p.max() > 1):
        raise ATACDiagnosticError("p-values must lie between 0 and 1.")
    counts, edges = np.histogram(p, bins=n_bins, range=(0.0, 1.0))
    result: dict[str, Any] = {
        "n_peaks": int(len(dar)), "n_with_pvalue": int(len(p)), "n_without_pvalue": int(excluded.sum()),
        "bin_edges": [float(edge) for edge in edges], "bin_counts": [int(count) for count in counts],
        "expected_per_bin_if_uniform": float(len(p) / n_bins),
        "median_p": None, "share_below_0_5": None, "share_below_0_05": None, "share_above_0_95": None,
        "binomial_p_below_half": None, "skewed_toward_one": False, "status": "ok",
        "settings": {"n_bins": n_bins, "min_peaks": min_peaks, "skew_share_below_half": SKEW_SHARE_BELOW_HALF,
                     "skew_binomial_p": SKEW_BINOMIAL_P},
    }
    if len(p) == 0:
        result["status"] = "no_pvalues"
        return result
    result.update({
        "median_p": float(np.median(p)), "share_below_0_5": float((p < 0.5).mean()),
        "share_below_0_05": float((p < 0.05).mean()), "share_above_0_95": float((p > 0.95).mean()),
    })
    if len(p) < min_peaks:
        result["status"] = "too_few_peaks"
        return result
    below_half = int((p < 0.5).sum())
    result["binomial_p_below_half"] = float(binomtest(below_half, len(p), 0.5, alternative="less").pvalue)
    result["skewed_toward_one"] = bool(
        result["share_below_0_5"] < SKEW_SHARE_BELOW_HALF and result["binomial_p_below_half"] < SKEW_BINOMIAL_P)
    result["status"] = "skewed_toward_one" if result["skewed_toward_one"] else "no_skew_detected"
    return result


def describe_pvalue_check(check: dict[str, Any]) -> tuple[str, str, str]:
    """(severity, English text, Japanese text) for a :func:`pvalue_distribution` result.

    ``severity`` is ``warning`` for a skew and ``info`` otherwise.
    """
    status = check["status"]
    share = check["share_below_0_5"] or 0.0
    if status == "skewed_toward_one":
        return "warning", SKEWED_MESSAGE.format(share=share), SKEWED_MESSAGE_JA.format(share=share)
    if status == "no_skew_detected":
        return "info", OK_MESSAGE.format(share=share), OK_MESSAGE_JA.format(share=share)
    if status == "too_few_peaks":
        minimum = check["settings"]["min_peaks"]
        return "info", TOO_FEW_MESSAGE.format(minimum=minimum), TOO_FEW_MESSAGE_JA.format(minimum=minimum)
    return "info", NO_P_MESSAGE, NO_P_MESSAGE_JA


def histogram_frame(check: dict[str, Any]) -> pd.DataFrame:
    """The histogram as a frame (``bin_start``, ``bin_end``, ``count``, ``expected_if_uniform``) for plotting."""
    edges: Sequence[float] = check["bin_edges"]
    return pd.DataFrame({
        "bin_start": edges[:-1], "bin_end": edges[1:], "count": check["bin_counts"],
        "expected_if_uniform": check["expected_per_bin_if_uniform"],
    })
