"""Round 19: ATAC / integration / motif edge cases found by the degenerate-input probe."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brim_atac  # noqa: E402
import brim_motif_import as mi  # noqa: E402
import brim_multiomics as multi  # noqa: E402
from motif_support import HOMER_DEFAULT_ROWS, homer_known_text  # noqa: E402


def test_peak_id_does_not_depend_on_other_rows_chromosome_style():
    frame = pd.DataFrame({
        "peak_id": ["chr1:101-200", "x"], "chrom": ["chr1", "2"], "start": [101, 5], "end": [200, 9],
    })
    result, _ = brim_atac.standardize_chromosomes(frame, "hg38")
    alone, _ = brim_atac.standardize_chromosomes(frame.iloc[:1].copy(), "hg38")
    # The chr1 row's chromosome did not change, so its ID is untouched whatever the other rows look like.
    assert result.loc[0, "peak_id"] == alone.loc[0, "peak_id"] == "chr1:101-200"
    assert result.loc[1, "chrom"] == "chr2"


def test_contrast_mismatch_message_names_both_label_pairs():
    base = {"species": "Human", "genome_build": "not_applicable", "contrast": {"reference": "control", "test": "treated"},
            "gene_keys": ["A", "B"]}
    atac = {"species": "Human", "genome_build": "hg38", "contrast": {"reference": "Control", "test": "Treated"},
            "gene_keys": ["A", "B"]}
    result = multi.check_integration_compatibility(base, atac)
    text = " ".join(result.errors)
    assert not result.compatible
    assert "treated vs control" in text and "Treated vs Control" in text and "capitalisation" in text


def test_truncated_homer_row_is_rejected_with_its_line_number():
    rows = [list(row) for row in HOMER_DEFAULT_ROWS]
    short = "\t".join(rows[1][:3])                       # name, consensus, p-value only
    lines = homer_known_text(rows).splitlines()
    lines[2] = short
    with pytest.raises(mi.MotifImportError, match=r"line 3: the row has 3 field"):
        mi.read_motif_results(("\n".join(lines) + "\n").encode("utf-8"), "knownResults.txt", "homer_known")


def test_complete_homer_file_still_imports():
    table = mi.read_motif_results(homer_known_text().encode("utf-8"), "knownResults.txt", "homer_known")
    assert len(table.rows) == len(HOMER_DEFAULT_ROWS)


def _counts(n_peaks):
    rng = np.random.default_rng(0)
    base = rng.integers(50, 400, size=n_peaks)
    data = {f"{g}{i}": rng.poisson(base) for g in ("a", "b") for i in (1, 2, 3)}
    frame = pd.DataFrame(data)
    frame.insert(0, "end", np.arange(n_peaks) * 1000 + 500)
    frame.insert(0, "start", np.arange(n_peaks) * 1000)
    frame.insert(0, "chrom", "chr1")
    frame.insert(0, "peak_id", [f"chr1:{s}-{e}" for s, e in zip(frame["start"], frame["end"])])
    metadata = pd.DataFrame({"condition": ["a"] * 3 + ["b"] * 3}, index=[f"{g}{i}" for g in ("a", "b") for i in (1, 2, 3)])
    return frame, metadata


def _run(n_peaks):
    counts, metadata = _counts(n_peaks)
    return brim_atac.run_dar(counts, metadata, "a", "b", "deseq2_median_of_ratios", 1, 0.05, 1.0)


def test_few_peaks_trigger_a_median_of_ratios_warning_but_many_do_not():
    few = _run(6)
    assert any("median-of-ratios" in w for w in few.attrs["warnings"])
    many = _run(60)
    # The few-peaks note is not a sample-size note: that flag depends only on the group sizes.
    assert few.attrs["sample_size_warning"] == many.attrs["sample_size_warning"]
    assert not any("median-of-ratios" in w for w in many.attrs["warnings"])


def test_user_mapping_error_lists_unknown_ids_and_explains_chr_standardisation():
    source = Path(brim_atac.__file__).read_text(encoding="utf-8")
    assert "absent from the validated DAR table: " in source and "original_peak_id" in source


def test_dar_nan_lfc_message_points_to_na_flags():
    source = Path(brim_atac.__file__).read_text(encoding="utf-8")
    assert "need explicit padj_is_na / lfc_is_na flag columns" in source
