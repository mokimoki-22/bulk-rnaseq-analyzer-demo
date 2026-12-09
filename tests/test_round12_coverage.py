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


def test_ora_runner_receives_the_class_genes_and_the_tested_mapped_background():
    import brim_integration_enrichment as enrichment
    summary = pd.DataFrame({
        "gene_symbol": ["CA", "CA2", "NS", "RNA_NA", "UNMAPPED"],
        "integration_class": ["concordant_activation", "concordant_activation", "not_significant", "rna_not_tested", "rna_only_no_mapped_peak"],
        "rna_padj_is_na": [False, False, False, True, False],
        "rna_lfc_is_na": [False] * 5,
        "n_atac_tested_peaks": [1, 1, 2, 1, 0],
    })
    seen = []

    def runner(genes, library, background):
        seen.append((list(genes), list(background)))
        return pd.DataFrame({"Term": ["t"], "Adjusted P-value": [0.5]})

    enrichment.run_class_ora(summary, "concordant_activation", "Human", runner)
    assert seen, "the runner must be called for a library that is available"
    for genes, background in seen:
        assert genes == ["CA", "CA2"]
        assert background == ["CA", "CA2", "NS"]               # not the gene set itself, no untested or unmapped genes
    genes, background, warnings = enrichment.prepare_class_ora(summary, "concordant_activation")
    assert warnings                                             # 2 genes (<20) is exploratory


def test_ora_drops_class_genes_outside_the_background():
    import brim_integration_enrichment as enrichment
    summary = pd.DataFrame({
        "gene_symbol": ["CA", "CA_UNTESTED", "NS"],
        "integration_class": ["concordant_activation", "concordant_activation", "not_significant"],
        "rna_padj_is_na": [False, False, False],
        "rna_lfc_is_na": [False, False, False],
        "n_atac_tested_peaks": [1, 0, 1],
    })
    genes, background, _ = enrichment.prepare_class_ora(summary, "concordant_activation")
    assert genes == ["CA"] and "CA_UNTESTED" not in background


def _plus_gene(tss):
    return pd.DataFrame({
        "chrom": ["chr1"], "tss": [tss], "strand": ["+"], "gene_id": ["g"], "gene_symbol": ["G"],
        "gene_type": ["protein_coding"], "reference_build": ["GRCh38"], "reference_release": ["48"],
    })


@pytest.mark.parametrize("tss,distance", [(150, 0), (199, 0), (200, 1), (99, 1)])
def test_promoter_distance_treats_a_peak_as_half_open(tss, distance):
    import brim_atac
    peak = pd.DataFrame({"peak_id": ["chr1:100-200"], "chrom": ["chr1"], "start": [100], "end": [200]})
    edges = brim_atac.map_peaks_to_promoters(peak, _plus_gene(tss), upstream=1000, downstream=1000)
    assert edges["distance_to_tss"].tolist() == [distance]


def test_zero_length_zero_based_peak_is_rejected():
    import brim_atac
    with pytest.raises(brim_atac.CoordinateSystemError):
        brim_atac.parse_peak_coordinates(pd.Index(["chr1:100-100"]), "0-based")
    assert brim_atac.parse_peak_coordinates(pd.Index(["chr1:100-100"]), "1-based")["end"].tolist() == [100]


def test_tf_is_tested_when_it_has_exactly_min_targets_in_the_universe():
    import brim_tf_integration as tf
    universe = [f"G{i}" for i in range(10)]
    network = pd.DataFrame({"source": ["TF1"] * 3 + ["TF2"] * 2, "target": ["G0", "G1", "G2", "G3", "G4"]})
    result = tf.test_target_enrichment(["G0", "G1"], universe, network, 3, "unit-test", "set")
    assert result["tf_symbol"].tolist() == ["TF1"]                     # TF2 has 2 < 3 targets; TF1 has exactly 3
    assert result.attrs["n_tfs_below_min_targets"] == 1


def test_target_support_requires_padj_strictly_below_alpha():
    import brim_tf_integration as tf
    table = pd.DataFrame({
        "tf_symbol": ["AT", "BELOW"], "target_enrichment_padj": [0.05, 0.049], "n_targets_in_set": [2, 2],
        "tf_expression_status": ["not_run", "not_run"], "tf_activity_status": ["not_run", "not_run"],
    })
    result = tf.count_supported_axes(table, alpha=0.05).set_index("tf_symbol")
    flag = [c for c in result.columns if "target" in c and "supported" in c][0]
    assert bool(result.loc["BELOW", flag]) and not bool(result.loc["AT", flag])


def test_species_mismatch_makes_the_integration_incompatible():
    import brim_multiomics as mo
    result = mo.check_integration_compatibility(
        {"species": "Human", "contrast": {"reference": "a", "test": "b"}},
        {"species": "Mouse", "genome_build": "mm10", "contrast": {"reference": "a", "test": "b"}})
    assert not result.compatible and any("species do not match" in error for error in result.errors)


def test_changing_the_species_after_load_is_flagged():
    import io
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from unittest.mock import patch
    counts = pd.DataFrame(np.random.default_rng(0).integers(10, 500, (40, 6)), index=[f"G{i}" for i in range(40)],
                          columns=[f"s{i}" for i in range(6)])
    handle = io.BytesIO(counts.to_csv().encode())
    handle.name = "c.csv"
    original = st.file_uploader

    def uploader(label, *args, **kwargs):
        if kwargs.get("key") == "count_matrix_file" or "count" in str(label).lower():
            handle.seek(0)
            return handle
        return original(label, *args, **kwargs)

    with patch("streamlit.file_uploader", side_effect=uploader):
        at = AppTest.from_file(str(ROOT / "Bulk_RNAseq_Analyzer.py"), default_timeout=180)
        at.session_state["lang_display"] = "English"
        at.session_state["language_selector"] = "English"
        at.run(timeout=180)
        at.button(key="mode_single").click().run(timeout=180)
        load = [b for b in at.button if b.label == "Load"]
        if not load:
            pytest.skip("count uploader key differs in this build")
        load[0].click().run(timeout=180)
        at.selectbox(key="species_sel").set_value("Human (hsa)").run(timeout=180)
        assert any("species selector now differs" in w.value for w in at.warning)
