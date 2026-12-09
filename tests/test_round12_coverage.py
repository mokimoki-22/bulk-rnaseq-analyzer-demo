"""Coverage gaps found by mutation testing (theta hunt): each test fails if the guarded behaviour is mutated."""
import hashlib
import importlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import brim_provenance

ROOT = Path(__file__).resolve().parents[1]
app = importlib.import_module("Bulk_RNAseq_Analyzer")


def _counts(values, columns=("s1", "s2")):
    return pd.DataFrame(values, index=[f"g{i}" for i in range(len(values))], columns=list(columns))


def test_prepare_count_matrix_rejects_negative_fractional_and_empty_library_input():
    with pytest.raises(ValueError):
        app.prepare_count_matrix(_counts([[1, -1], [2, 3]]))
    with pytest.raises(ValueError):
        app.prepare_count_matrix(_counts([[1.5, 2], [2, 3]]))
    assert app.prepare_count_matrix(_counts([[1.0, 2], [2.0000000001, 3]])).to_numpy().dtype.kind == "i"


def test_normalize_counts_values_are_numerically_correct():
    counts = pd.DataFrame({"a": [10, 30, 60], "b": [1, 1, 2]}, index=["x", "y", "z"], dtype=float)
    cpm = app.normalize_counts(counts, "CPM")
    assert cpm["a"].tolist() == pytest.approx([1e5, 3e5, 6e5]) and cpm["b"].tolist() == pytest.approx([2.5e5, 2.5e5, 5e5])
    assert app.normalize_counts(counts, "log1p").to_numpy() == pytest.approx(np.log1p(cpm.to_numpy()))
    lengths = pd.Series([1000.0, 2000.0, 1000.0], index=["x", "y", "z"])
    tpm = app.normalize_counts(counts, "TPM", lengths)
    assert tpm.sum(axis=0).tolist() == pytest.approx([1e6, 1e6])
    assert tpm["a"].tolist() == pytest.approx([10 / (10 + 15 + 60) * 1e6, 15 / 85 * 1e6, 60 / 85 * 1e6])


def test_file_checksum_covers_every_byte_of_a_large_input():
    data = bytes(range(256)) * 20000                   # about 5 MB, several read blocks
    expected = hashlib.sha256(data).hexdigest()
    assert brim_provenance.file_checksum(data) == expected
    stream = io.BytesIO(data)
    assert brim_provenance.file_checksum(stream) == expected
    assert stream.tell() == 0
    assert brim_provenance.file_checksum(data[:-1] + b"\x00") != expected


def test_every_csv_export_forces_lf_line_endings():
    for name in ("Bulk_RNAseq_Analyzer.py", "brim_motif_import.py", "brim_provenance.py", "brim_atac.py", "brim_multiomics.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for match in re.finditer(r"\.to_csv\(([^)]*)\)", text):
            arguments = match.group(1)
            if arguments.strip().startswith(("path", "\"", "'", "buffer")) or "Path" in arguments:
                continue
            assert "lineterminator" in arguments, f"{name}: to_csv({arguments}) must pass lineterminator"


def test_markdown_escape_neutralises_each_active_character():
    import brim_safe_text
    for character in "[]<>!`$":
        escaped = brim_safe_text.md_text(f"a{character}b")
        assert escaped == "a" + chr(92) + character + "b", character
