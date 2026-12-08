import importlib

import pandas as pd


def _frame():
    return pd.DataFrame({
        "baseMean": [10.0, 20.0, 30.0], "log2FoldChange": [2.0, 0.0, 0.0],
        "padj": [0.001, 1.0, 1.0], "padj_is_na": [False, True, False], "lfc_is_na": [False, False, True],
    }, index=["tested", "padj_na", "lfc_na"])


def test_volcano_and_ma_exclude_untested_placeholder_rows():
    module = importlib.import_module("Bulk_RNAseq_Analyzer")
    volcano = module.plot_volcano_plotly(_frame(), 0.05, 1.0, "#f00", "#00f")
    assert sum(len(trace.x) for trace in volcano.data) == 1
    ma = module.plot_ma_plotly(_frame(), 0.05, 1.0)
    assert sum(len(trace.x) for trace in ma.data) == 2  # padj-NA gene has a real LFC and is kept
