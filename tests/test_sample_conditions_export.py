import io
import zipfile
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from rna_support import capture_downloads, result_app, small_counts

ROOT = Path(__file__).resolve().parents[1]


def test_zip_contains_rna_sample_condition_table():
    counts, metadata = small_counts()
    result = pd.DataFrame({"baseMean": 1.0, "log2FoldChange": 0.0, "lfcSE": 1.0, "stat": 0.0, "pvalue": 1.0, "padj": 1.0,
                           "padj_is_na": False, "lfc_is_na": False}, index=counts.index)
    app = result_app(result)
    with capture_downloads() as downloads:
        app.run()
    with zipfile.ZipFile(io.BytesIO(downloads["results.zip"])) as archive:
        table = pd.read_csv(io.BytesIO(archive.read("0.3_RNA_Sample_Conditions.csv")), index_col=0)
    assert table["condition"].to_dict() == metadata["condition"].to_dict()
