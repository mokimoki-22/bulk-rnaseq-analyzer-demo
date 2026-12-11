"""Round 21: spreadsheet-formula neutralisation and UTF-8 BOM in every CSV export."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brim_safe_text import csv_file_bytes, csv_safe, with_csv_bom  # noqa: E402
from rna_support import capture_downloads, result_app, small_counts  # noqa: E402


def test_formula_like_cells_get_an_apostrophe_and_normal_values_are_untouched():
    frame = pd.DataFrame({"gene": ["=HYPERLINK(1)", "-", "-1.5", "-abc", "ok", "@x"], "v": [1, 2, 3, 4, 5, 6]},
                         index=["+cmd", "g2", "g3", "g4", "\tx", "g6"])
    frame.columns = ["gene", "=v"]
    safe = csv_safe(frame)
    assert list(safe.index) == ["'+cmd", "g2", "g3", "g4", "'\tx", "g6"]
    assert list(safe.columns) == ["gene", "'=v"]
    assert safe["gene"].tolist() == ["'=HYPERLINK(1)", "-", "-1.5", "'-abc", "ok", "'@x"]
    assert frame.index[0] == "+cmd"                      # the caller's frame is not modified


def test_csv_safe_leaves_numeric_frames_and_series_alone():
    counts = pd.DataFrame({"a": [1, 2], "b": [3, 4]}, index=["g1", "g2"])
    assert csv_safe(counts).equals(counts)
    series = pd.Series(["=x", "y"], index=["a", "b"], name="s")
    assert csv_safe(series).tolist() == ["'=x", "y"]


def test_bom_is_added_once_to_text_and_bytes():
    assert with_csv_bom("a,b\n").startswith("﻿") and with_csv_bom(with_csv_bom("a")) == "﻿a"
    assert with_csv_bom(b"a").startswith(b"\xef\xbb\xbf") and with_csv_bom(with_csv_bom(b"a")).count(b"\xef\xbb\xbf") == 1
    assert csv_file_bytes("a") == b"\xef\xbb\xbfa"


def _zip(result):
    app = result_app(result)
    with capture_downloads() as downloads:
        app.run()
    assert not app.exception
    return zipfile.ZipFile(io.BytesIO(downloads["results.zip"]))


def _result():
    counts, _ = small_counts()
    return pd.DataFrame({"baseMean": 10.0, "log2FoldChange": 1.0, "lfcSE": 0.1, "stat": 2.0, "pvalue": 0.01,
                         "padj": 0.02, "padj_is_na": False, "lfc_is_na": False}, index=counts.index)


def test_every_csv_in_the_results_zip_has_a_bom_and_the_recorded_checksum_matches():
    archive = _zip(_result())
    csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    assert csv_names
    for name in csv_names:
        assert archive.read(name).startswith(b"\xef\xbb\xbf"), name
    manifest = json.loads(archive.read("Provenance/manifest.json"))
    recorded = manifest["inputs"]["rna"]["count_matrix"]["sha256"]
    assert recorded == hashlib.sha256(archive.read("0.1_Raw_Counts.csv")).hexdigest()
    # The BOM does not get in the way of reading the file back.
    frame = pd.read_csv(io.BytesIO(archive.read("1.1_DEG_Results.csv")), index_col=0, encoding="utf-8-sig")
    assert list(frame.index)[0].startswith("Gene_")


def test_hostile_gene_names_are_neutralised_in_the_deg_csv():
    result = _result()
    result.index = ["=cmd|' /C calc'!A0"] + list(result.index[1:])
    archive = _zip(result)
    text = archive.read("1.1_DEG_Results.csv").decode("utf-8-sig")
    assert "\n'=cmd" in text or text.splitlines()[1].startswith("\"'=cmd") or "'=cmd" in text.splitlines()[1]
    assert not any(line.startswith("=") for line in text.splitlines())


def test_string_typed_columns_index_and_series_are_neutralised_like_object_columns():
    """Gene-set test tables hold gene symbols as pandas string columns; a formula-looking symbol must not stay one."""
    dtypes = ["string"]
    try:
        import pyarrow  # noqa: F401
        dtypes.append(pd.StringDtype("pyarrow"))
    except ImportError:
        pass
    for dtype in dtypes:
        frame = pd.DataFrame({"gene": pd.array(["=HYPERLINK(1)", "@SUM(1+1)", "+cmd", "-2+3", "ok", None], dtype=dtype),
                              "n": range(6)})
        frame.index = pd.Index(["=a", "b", "c", "d", "e", "f"], dtype=dtype)
        safe = csv_safe(frame)
        assert safe["gene"].tolist()[:5] == ["'=HYPERLINK(1)", "'@SUM(1+1)", "'+cmd", "'-2+3", "ok"]
        assert pd.isna(safe["gene"].iloc[5]) and safe.index[0] == "'=a"
        assert csv_safe(frame["gene"]).tolist()[0] == "'=HYPERLINK(1)"
        assert frame["gene"].iloc[0] == "=HYPERLINK(1)"                           # the caller's frame is not modified
        assert csv_safe(pd.DataFrame({"n": [1, 2]})).equals(pd.DataFrame({"n": [1, 2]}))
        assert "'=HYPERLINK(1)" in safe.to_csv(index=False)
    assert "'=HYPERLINK(1)" not in frame.to_csv(index=False)                    # without csv_safe the formula goes out as it is


def test_the_gene_set_gene_table_is_neutralised_end_to_end():
    import numpy as np

    import brim_atac_sets as sets

    genes = [f"G{i}" for i in range(30)]
    genes[0], genes[1], genes[2] = "=HYPERLINK(1)", "@SUM(1+1)", "+cmd"
    peak_ids = [f"p{i}" for i in range(30)]
    dar = pd.DataFrame({"peak_id": peak_ids, "log2FoldChange": np.linspace(-1, 1, 30), "lfc_is_na": False})
    edges = pd.DataFrame({"peak_id": peak_ids, "gene_symbol": genes, "distance_to_tss": 0})
    result = sets.run_atac_gene_set_tests(dar, edges, {"=evil_set": genes[:10]}, correct_trend=False, n_permutations=100, seed=1,
                                          match_case=True)
    csv_text = result.gene_detail.pipe(csv_safe).to_csv(index=False)
    lines = csv_text.splitlines()
    assert any(line.startswith("'=evil_set,'=HYPERLINK(1),") for line in lines)
    assert not any(line.split(",")[1].startswith(("=", "@", "+")) for line in lines[1:])


def test_index_names_series_names_multiindex_labels_and_category_cells_are_neutralised_too():
    named = pd.DataFrame({"n": [1, 2]}, index=pd.Index(["a", "b"], name="=HYPERLINK(1)"))
    safe = csv_safe(named)
    assert safe.index.name == "'=HYPERLINK(1)" and named.index.name == "=HYPERLINK(1)"
    assert safe.to_csv().splitlines()[0] == "'=HYPERLINK(1),n"
    counts = pd.DataFrame({"s1": [1, 2]}, index=pd.Index(["g1", "g2"], name="@SUM(A1)"))
    assert csv_safe(counts).to_csv().splitlines()[0].startswith("'@SUM(A1),")

    series = pd.Series([1, 2], index=["a", "b"], name="+cmd")
    assert csv_safe(series).name == "'+cmd" and series.name == "+cmd"

    categorical = pd.DataFrame({"gene": pd.Categorical(["=x", "ok", "@y"]), "n": [1, 2, 3]})
    assert csv_safe(categorical)["gene"].tolist() == ["'=x", "ok", "'@y"]
    assert csv_safe(pd.Series(pd.Categorical(["=x", "ok"]), name="c")).tolist() == ["'=x", "ok"]

    multi = pd.DataFrame({"n": [1, 2]}, index=pd.MultiIndex.from_tuples([("=a", "x"), ("b", "-3+4")], names=["+k", "level2"]))
    safe_multi = csv_safe(multi)
    assert safe_multi.index.names == ["'+k", "level2"]
    assert safe_multi.index.tolist() == [("'=a", "x"), ("b", "'-3+4")]
    assert multi.index.tolist()[0] == ("=a", "x")                                  # the caller's frame is not modified


def test_ordinary_headers_and_names_are_left_exactly_as_they_were():
    frame = pd.DataFrame({"n": [1, 2]}, index=pd.Index(["a", "b"], name="gene"))
    safe = csv_safe(frame)
    assert safe.equals(frame) and safe.index.name == "gene" and safe.to_csv() == frame.to_csv()
    assert csv_safe(pd.Series([1.5], name="-")).name == "-" and csv_safe(pd.Series([1.5], name="-2.5")).name == "-2.5"
    assert csv_safe(pd.DataFrame({"n": [1]})).index.name is None
