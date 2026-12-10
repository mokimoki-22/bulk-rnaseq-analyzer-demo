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
