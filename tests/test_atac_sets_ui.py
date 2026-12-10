"""UI coverage for the gene-set accessibility test in the ATAC tab."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import brim_atac
import brim_atac_sets
from rna_support import capture_downloads

ROOT = Path(__file__).resolve().parents[1]
N_PEAKS = 400
PLANTED = [f"GENE{i:03d}" for i in range(12)]


def _counts_text(n_peaks: int = N_PEAKS) -> str:
    rows = ["peak,control_0,control_1,control_2,treated_0,treated_1,treated_2"]
    for index in range(n_peaks):
        start = index * 1000
        rows.append(f"chr1:{start}-{start + 400},20,21,22,30,31,32")
    return "\n".join(rows) + "\n"


def _uploaded(text: str, name: str) -> io.BytesIO:
    file_obj = io.BytesIO(text.encode("utf-8"))
    file_obj.name = name
    return file_obj


def _fake_dar(counts, metadata, ref_condition, test_condition, normalization, **kwargs):
    rng = np.random.default_rng(0)
    lfc = rng.normal(0, 0.3, len(counts))
    lfc[:len(PLANTED)] += 1.2                                    # the planted genes' peaks open
    result = pd.DataFrame({
        "peak_id": counts["peak_id"], "chrom": counts["chrom"], "start": counts["start"], "end": counts["end"],
        "log2FoldChange": lfc, "padj": 0.9, "pvalue": np.sqrt(rng.uniform(size=len(counts))),   # skewed toward 1
        "padj_is_na": False, "lfc_is_na": False,
        "is_significant": False, "accessibility_direction": "not_significant",
        "baseMean": rng.uniform(10, 1000, len(counts)),
    })
    result.attrs["warnings"] = []
    result.attrs["normalization"] = normalization
    result.attrs["transforms"] = list(counts.attrs.get("transforms", []))
    result.attrs["samples_by_condition"] = {"Control": 3, "Treatment": 3}
    return result


def _edges(peak_ids, symbols=None) -> pd.DataFrame:
    symbols = symbols or [f"GENE{i:03d}" for i in range(len(peak_ids))]
    return pd.DataFrame({
        "peak_id": list(peak_ids), "chrom": "chr1", "start": 0, "end": 1, "gene_id": symbols, "gene_symbol": symbols,
        "mapping_method": "promoter", "mapping_evidence_type": "promoter_overlap", "distance_to_tss": 0,
    })


def _build_app(monkeypatch, n_peaks):
    uploaded = _uploaded(_counts_text(n_peaks), "atac_counts.csv")
    original_uploader = st.file_uploader

    def upload(label, *args, **kwargs):
        if label in {"ATAC input file", "ATAC入力ファイル"}:
            return uploaded
        return original_uploader(label, *args, **kwargs)

    monkeypatch.setattr(st, "file_uploader", upload)
    monkeypatch.setattr(brim_atac, "run_dar", _fake_dar)
    app = AppTest.from_file(str(ROOT / "Bulk_RNAseq_Analyzer.py"), default_timeout=90)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run()
    app.button(key="atac_load_counts").click().run()
    for name in ("control_0", "control_1", "control_2"):
        app.text_input(key=f"atac_condition_{name}").set_value("Control")
    for name in ("treated_0", "treated_1", "treated_2"):
        app.text_input(key=f"atac_condition_{name}").set_value("Treatment")
    app.run()
    app.selectbox(key="atac_normalization").set_value("deseq2_median_of_ratios").run()
    app.button(key="atac_run_dar").click().run()
    assert not app.exception
    peak_ids = app.session_state["atac_results"]["peak_id"].tolist()
    app.session_state["atac_peak_gene_edges"] = _edges(peak_ids)
    app.run()
    assert not app.exception
    return app


@pytest.fixture
def app(monkeypatch):
    return _build_app(monkeypatch, N_PEAKS)


@pytest.fixture
def big_app(monkeypatch):
    return _build_app(monkeypatch, 1_200)


def _run_custom_list(app, genes, name="Planted", permutations=1000):
    app.radio(key="atac_set_source").set_value("custom_list").run()
    app.text_input(key="atac_set_name").set_value(name)
    app.text_area(key="atac_set_genes").set_value(" ".join(genes))
    app.selectbox(key="atac_set_permutations").set_value(permutations)
    app.run()
    app.button(key="atac_set_run").click().run()
    assert not app.exception


def test_set_test_runs_from_a_pasted_list_and_shows_the_result(app):
    _run_custom_list(app, PLANTED)
    result = app.session_state["atac_set_test"]["result"]
    row = result.table.iloc[0]
    assert row["set_name"] == "Planted" and row["status"] == "tested" and row["n_genes_with_peaks"] == 12
    assert row["empirical_p"] < 0.01 and row["fold_change"] > 1.8
    assert result.summary["settings"]["correct_trend"] is True        # baseMean is present, so the default is on
    assert result.summary["gene_set_source"]["kind"] == "pasted_list"
    assert any("Gene-set accessibility test" in subheader.value for subheader in app.subheader)
    assert not any("Fewer than three" in warning.value for warning in app.warning)          # 3 per group here
    assert any("Sets tested" in metric.label for metric in app.metric)
    assert any("Planted" in str(frame.value.to_dict()) for frame in app.dataframe)


def test_fewer_than_three_samples_per_group_shows_the_exploratory_warning(app):
    app.session_state["atac_results"].attrs["samples_by_condition"] = {"Control": 2, "Treatment": 2}
    _run_custom_list(app, PLANTED)
    assert any("Fewer than three" in warning.value for warning in app.warning)


def test_changing_the_peak_mapping_after_a_run_discards_the_result_and_the_export(app):
    _run_custom_list(app, PLANTED)
    assert app.session_state["atac_set_test"] is not None
    edges = app.session_state["atac_peak_gene_edges"].copy()
    edges.loc[0, "gene_symbol"] = "SOMETHING_ELSE"
    app.session_state["atac_peak_gene_edges"] = edges
    with capture_downloads() as downloads:
        app.run()
    assert not app.exception
    assert app.session_state["atac_set_test"] is None
    assert any("changed after this test ran" in warning.value for warning in app.warning)
    with zipfile.ZipFile(io.BytesIO(downloads["results.zip"])) as archive:
        assert not any("gene_set_test" in name for name in archive.namelist())


def test_export_contains_the_set_test_files_and_manifest_block_while_current(app):
    _run_custom_list(app, PLANTED)
    with capture_downloads() as downloads:
        app.run()
    with zipfile.ZipFile(io.BytesIO(downloads["results.zip"])) as archive:
        names = set(archive.namelist())
        table = pd.read_csv(io.BytesIO(archive.read("ATAC/gene_set_tests.csv")))
        summary = json.loads(archive.read("ATAC/gene_set_test_summary.json"))
        manifest = json.loads(archive.read("Provenance/manifest.json"))
    assert {"ATAC/gene_set_tests.csv", "ATAC/gene_set_test_genes.csv", "ATAC/gene_set_test_summary.json"} <= names
    assert table.loc[0, "set_name"] == "Planted"
    assert summary["background_size"] == N_PEAKS and "never combined" in summary["set_tests_are_new_tests"]
    block = manifest["settings"]["atac"]["gene_set_test"]
    assert block["settings"]["seed"] == 1 and block["settings"]["n_permutations"] == 1000
    assert block["inputs_digest"] == summary["inputs_digest"] and block["gene_set_source"]["kind"] == "pasted_list"


def test_resetting_the_atac_results_clears_the_set_test(app):
    _run_custom_list(app, PLANTED)
    assert app.session_state["atac_set_test"] is not None
    app.radio(key="atac_input_mode").set_value("dar_table").run()         # a mode change resets every ATAC result
    assert app.session_state["atac_set_test"] is None


def test_an_error_is_shown_not_raised_when_the_background_is_too_small(app):
    app.session_state["atac_peak_gene_edges"] = _edges(app.session_state["atac_results"]["peak_id"].tolist()[:10])
    app.run()
    _run_custom_list(app, PLANTED[:5])
    assert not app.exception
    assert any("at least" in error.value for error in app.error)
    assert app.session_state["atac_set_test"] is None


def test_bundled_kegg_library_runs_locally(app):
    library = brim_atac_sets.read_gmt_gene_sets(
        (ROOT / "references" / "gene_sets" / "KEGG_2021_Human.gmt").read_bytes())
    genes = sorted({gene for name in list(library)[:6] for gene in library[name]})
    peaks = app.session_state["atac_results"]["peak_id"].tolist()[:len(genes)]
    app.session_state["atac_peak_gene_edges"] = _edges(peaks, genes[:len(peaks)])
    app.session_state["atac_species"] = "Human"
    app.run()
    app.radio(key="atac_set_source").set_value("kegg").run()
    app.selectbox(key="atac_set_permutations").set_value(1000)
    app.run()
    app.button(key="atac_set_run").click().run()
    assert not app.exception
    result = app.session_state["atac_set_test"]["result"]
    assert result.summary["gene_set_source"]["library"] == "KEGG_2021_Human"
    assert result.summary["settings"]["match_case"] is False
    assert result.summary["counts"]["sets_tested"] >= 1


def test_a_skewed_p_value_distribution_is_flagged_in_the_check(big_app):
    assert any("skewed toward 1" in warning.value for warning in big_app.warning)
    assert any("p-value distribution" in expander.label for expander in big_app.expander)
    assert any("Median p-value" in metric.label for metric in big_app.metric)


def test_a_small_table_gets_an_info_not_a_warning(app):
    assert not any("skewed toward 1" in warning.value for warning in app.warning)
    assert any("Too few peaks" in info.value for info in app.info)


def test_the_p_value_check_is_exported_with_the_atac_results(big_app):
    with capture_downloads() as downloads:
        big_app.run()
    with zipfile.ZipFile(io.BytesIO(downloads["results.zip"])) as archive:
        check = json.loads(archive.read("ATAC/pvalue_check.json"))
    assert check["status"] == "skewed_toward_one" and check["n_with_pvalue"] == 1_200
    assert sum(check["bin_counts"]) == 1_200
