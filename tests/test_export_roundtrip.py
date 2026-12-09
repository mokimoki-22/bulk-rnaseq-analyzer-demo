"""What BRIM writes must be readable by BRIM and mean the same thing (names, numbers, results)."""
import importlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rna_support import small_counts

_SOURCE = (Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
_NS = {"pd": pd, "np": np}
exec(_SOURCE[_SOURCE.index("def prepare_count_matrix"):_SOURCE.index("def prepare_gene_lengths")], _NS)


def _load(text):
    return _NS["prepare_count_matrix"](_NS["read_count_matrix_file"](io.BytesIO(text.encode("utf-8")), ","))


AWKWARD_GENES = ["007", "1E3", "2023-01-05", "Mar-1", "a,b", 'say "hi"', "遺伝子", "=cmd", "x" * 300, "plain"]
AWKWARD_SAMPLES = ["ctrl 1", "ctrl_2", "試料3", "1E3", "007"]


@pytest.mark.parametrize("genes", [AWKWARD_GENES, ["0010", "2", "1E3", "1.0", "300", "4", "5", "6", "7", "8"]])
def test_exported_counts_load_back_to_the_same_matrix(genes):
    rng = np.random.default_rng(0)
    counts = pd.DataFrame(rng.integers(0, 5000, (len(genes), len(AWKWARD_SAMPLES))), index=genes,
                          columns=AWKWARD_SAMPLES)
    exported = counts.to_csv()                                  # what 0.1_Raw_Counts.csv contains
    reloaded = _load(exported)
    pd.testing.assert_frame_equal(reloaded, counts, check_dtype=False, check_names=False)
    assert list(reloaded.index) == genes and all(isinstance(name, str) for name in reloaded.index)


def test_exported_deg_results_keep_full_precision_and_flags():
    module = importlib.import_module("Bulk_RNAseq_Analyzer")
    counts, metadata = small_counts()
    result = module.run_deg(counts, metadata, "control", "treated")
    reloaded = pd.read_csv(io.StringIO(result.to_csv()), index_col=0)
    numeric = ["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"]
    pd.testing.assert_frame_equal(reloaded[numeric], result[numeric], rtol=1e-12, atol=0, check_dtype=False)
    for flag in ("padj_is_na", "lfc_is_na"):
        assert reloaded[flag].astype(bool).tolist() == result[flag].astype(bool).tolist()
