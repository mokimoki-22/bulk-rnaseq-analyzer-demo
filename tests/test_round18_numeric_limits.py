"""Round 18: count matrices whose values or column totals exceed exact float64 range are rejected."""
import numpy as np
import pandas as pd
import pytest

from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
START = SOURCE.index("def prepare_count_matrix")
END = SOURCE.index("def prepare_gene_lengths")
NAMESPACE = {"pd": pd, "np": np}
exec(SOURCE[START:END], NAMESPACE)
prep = NAMESPACE["prepare_count_matrix"]


def frame(a, n=10):
    return pd.DataFrame({"a": [a] * n, "b": [3] * n, "c": [4] * n, "d": [5] * n}, index=[f"g{i}" for i in range(n)])


def test_column_total_wrapping_int64_is_rejected_not_miscounted():
    # Ten genes of 2e18: the true total is 2e19; before the fix it wrapped and the matrix was accepted.
    with pytest.raises(ValueError, match="too large"):
        prep(frame(2 * 10**18, 10))


def test_negative_wrapping_total_gives_size_message_not_zero_library():
    with pytest.raises(ValueError, match="too large"):
        prep(frame(2 * 10**18, 5))


def test_values_above_two_pow_53_rejected():
    with pytest.raises(ValueError, match="too large"):
        prep(frame(2**53 + 2, 1))


def test_realistic_large_counts_still_accepted():
    result = prep(frame(10**9, 10))
    assert int(result["a"].sum()) == 10**10
    assert result.dtypes.eq(np.int64).all()


# ---- Round 18: degenerate results flowing into plots / enrichment ----
import sys
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
_UPSET_SRC = SOURCE[SOURCE.index("def draw_upset_figure"):SOURCE.index("def normalize_counts(")]
_upset_ns = {}
exec(_UPSET_SRC, _upset_ns)
draw_upset_figure = _upset_ns["draw_upset_figure"]


def test_upset_handles_genes_sharing_one_membership():
    # Before: ValueError "subset_size='auto' cannot be used for a Series with non-unique groups".
    fig = draw_upset_figure([["g1", "g2"]] * 20 + [["g1"]] * 3)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_upset_with_one_group_returns_none_instead_of_crashing():
    assert draw_upset_figure([["g1"], ["g1"], ["g1"]]) is None


def test_ora_without_overlap_raises_the_documented_value_error():
    from brim_enrichment import run_overrepresentation

    import gseapy

    fake = SimpleNamespace(results=[])  # what gseapy returns when no gene overlaps any set
    with patch.object(gseapy, "enrichr", return_value=fake), patch("brim_enrichment.resolve_gene_set", return_value="x"):
        with pytest.raises(ValueError, match="No pathway overlaps"):
            run_overrepresentation(["A", "B"], "KEGG", ["A", "B", "C"])


def _all_untested_result():
    from tests.rna_support import small_counts

    counts, _ = small_counts()
    frame = pd.DataFrame({
        "baseMean": counts.mean(axis=1), "log2FoldChange": 0.0, "lfcSE": np.nan, "stat": np.nan,
        "pvalue": np.nan, "padj": 1.0,
    }, index=counts.index)
    frame["padj_is_na"] = True
    frame["lfc_is_na"] = True
    return frame


def test_volcano_with_no_testable_genes_shows_a_message_not_a_blank_plot():
    from tests.rna_support import result_app

    app = result_app(_all_untested_result(), "English")
    app.run()
    assert not app.exception
    assert any("nothing to plot" in info.value for info in app.info)


def test_heatmap_title_counts_genes_actually_drawn():
    assert 'title=f"Top {len(top_genes)} genes by padj' in SOURCE
    assert 'title=f"Top {top_n_h} genes' not in SOURCE


def test_gsea_rejects_constant_ranking_before_calling_gseapy():
    start = SOURCE.index("if rank['score'].nunique() < 2:")
    assert SOURCE.index("gp.prerank(", start) > start


def test_gene_ids_differing_only_in_unicode_normalisation_are_merged():
    composed, decomposed = "café", "café"
    df = pd.DataFrame({"a": [1, 2, 5], "b": [3, 4, 5]}, index=[composed, decomposed, "g"])
    result = prep(df)
    assert list(result.index) == [composed, "g"]
    assert result.loc[composed].tolist() == [3, 7]


def test_gene_plot_facet_label_keeps_equals_sign_in_gene_name():
    assert "a.text.split('=', 1)[-1]" in SOURCE


def test_correlation_filename_is_sanitised_and_constant_gene_shows_na():
    assert 'correlation_{_gene_a}_{_gene_b}.{img_format}"' not in SOURCE
    assert "_corr_file_stem" in SOURCE and '"n/a"' in SOURCE
