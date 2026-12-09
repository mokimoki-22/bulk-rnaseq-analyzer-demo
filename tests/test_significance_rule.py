"""One significance rule everywhere: padj < t and |log2FC| >= t, LFC == 0 has no direction, NA is not tested."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import brim_atac
import brim_multiomics
import brim_significance as sig

ROOT = Path(__file__).resolve().parents[1]


def _frame(lfc, padj, **flags):
    frame = pd.DataFrame({"log2FoldChange": lfc, "padj": padj})
    for name, values in flags.items():
        frame[name] = values
    return frame


def test_boundaries_are_inclusive_for_lfc_and_exclusive_for_padj():
    frame = _frame([1.0, -1.0, 0.99, 1.0], [0.04, 0.04, 0.001, 0.05])
    assert sig.up_mask(frame, 0.05, 1.0).tolist() == [True, False, False, False]
    assert sig.down_mask(frame, 0.05, 1.0).tolist() == [False, True, False, False]
    assert sig.significant_mask(frame, 0.05, 1.0).tolist() == [True, True, False, False]


def test_zero_lfc_has_no_direction_even_with_a_zero_threshold():
    frame = _frame([0.0, 0.5, -0.5], [0.001, 0.001, 0.001])
    assert sig.significant_mask(frame, 0.05, 0.0).tolist() == [False, True, True]
    assert not (sig.up_mask(frame, 0.05, 0.0) & sig.down_mask(frame, 0.05, 0.0)).any()


def test_nan_and_na_flagged_rows_are_never_significant():
    frame = _frame([2.0, np.nan, 2.0, 2.0], [0.001, 0.001, np.nan, 0.001],
                   padj_is_na=[False, False, True, False], lfc_is_na=[False, True, False, True])
    assert sig.significant_mask(frame, 0.05, 1.0).tolist() == [True, False, False, False]   # only the clean row


def test_select_genes_follows_the_masks():
    frame = _frame([2.0, -2.0, 0.0], [0.001] * 3).set_axis(["u", "d", "z"])
    assert sig.select_genes(frame, 0.05, 1.0, "up") == ["u"]
    assert sig.select_genes(frame, 0.05, 1.0, "down") == ["d"]
    assert sig.select_genes(frame, 0.05, 0.0, "all") == ["u", "d"]
    with pytest.raises(ValueError):
        sig.select_genes(frame, 0.05, 1.0, "sideways")


@pytest.mark.parametrize("padj_t,lfc_t", [(0.05, 1.0), (0.05, 0.0), (0.1, 0.5), (0.001, 2.0)])
def test_rna_helper_agrees_with_the_integration_and_atac_rules(padj_t, lfc_t):
    rng = np.random.default_rng(3)
    n = 4000
    lfc = np.round(rng.normal(0, 1.5, n), 1)                    # many exact ties with the thresholds, incl. 0.0
    padj = rng.choice([0.0005, 0.001, 0.04, 0.05, 0.1, 0.3, 1.0], n)
    padj_na, lfc_na = rng.random(n) < 0.1, rng.random(n) < 0.05
    frame = _frame(lfc, padj, padj_is_na=padj_na, lfc_is_na=lfc_na)
    expected = sig.significant_mask(frame, padj_t, lfc_t)

    atac = brim_atac._classify_dar(frame.copy(), padj_t, lfc_t)
    assert atac["is_significant"].tolist() == expected.tolist()

    edges = pd.DataFrame({
        "rna_log2FoldChange": lfc, "rna_padj": padj, "rna_padj_is_na": padj_na, "rna_lfc_is_na": lfc_na,
        "atac_log2FoldChange": lfc, "atac_padj": padj, "atac_padj_is_na": padj_na, "atac_lfc_is_na": lfc_na})
    classified = brim_multiomics.classify_integration_edges(
        edges, {"rna_padj": padj_t, "rna_lfc": lfc_t, "atac_padj": padj_t, "atac_lfc": lfc_t})
    assert classified["rna_significant"].tolist() == expected.tolist()
    assert classified["atac_significant"].tolist() == expected.tolist()


def test_the_app_does_not_rewrite_the_rule_inline():
    """New copies of the comparison would drift; the app must call brim_significance instead."""
    source = (ROOT / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
    forbidden = [r"log2FoldChange['\"]\]\s*(>=|<=)\s*-?(lfc_t|lfc_th)\b",
                 r"padj\s*<\s*\{padj_t\}", r"\.abs\(\)\s*>=\s*(lfc_t|lfc_th|_ia_lfc)\b",
                 r"\b_lf(\.abs\(\))?\s*(>=|<=)\s*-?lfc_t"]
    hits = [(pattern, match.group(0)) for pattern in forbidden for match in re.finditer(pattern, source)]
    assert not hits, f"inline significance comparisons found: {hits}"
