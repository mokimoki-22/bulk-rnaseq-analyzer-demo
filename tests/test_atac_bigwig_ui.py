"""UI coverage for the bigWig signal tracks in the ATAC tab (synthetic bigWig files written by the tests)."""

from __future__ import annotations

import io
import json
import zipfile

import pytest
import streamlit as st

from bigwig_support import write_bigwig
from rna_support import capture_downloads
from test_atac_sets_ui import _build_app, _edges

SIZES = {"chr1": 1_000_000}


def _write_pair(tmp_path, control_peak=4.0, treated_peak=8.0):
    paths = []
    for name, peak in (("control_0", control_peak), ("treated_0", treated_peak)):
        paths.append(write_bigwig(tmp_path / f"{name}.bw", SIZES, {"chr1": [(0, 2_900, 1.0), (2_900, 3_500, peak), (3_500, 20_000, 1.0)]}))
    return paths


@pytest.fixture
def app(monkeypatch):
    app = _build_app(monkeypatch, 400)
    results = app.session_state["atac_results"].copy()
    results.loc[0, ["log2FoldChange", "is_significant"]] = [2.0, True]
    results.loc[1, ["log2FoldChange", "is_significant"]] = [-2.0, True]
    results.loc[3, ["log2FoldChange", "is_significant"]] = [1.5, True]            # chr1:3000-3400, the peak of GENE003
    app.session_state["atac_results"] = results
    edges = _edges(results["peak_id"].tolist())
    edges["chrom"], edges["start"], edges["end"] = results["chrom"].to_numpy(), results["start"].to_numpy(), results["end"].to_numpy()
    app.session_state["atac_peak_gene_edges"] = edges
    app.run()
    assert not app.exception
    return app


def _paths_text(paths):
    return "\n".join(f'"{path}"' for path in paths)                          # "Copy as path" in Windows adds the quotes


def test_a_gene_is_drawn_from_files_named_by_path_with_groups_prefilled_from_the_sample_names(app, tmp_path):
    app.text_area(key="atac_bw_paths").set_value(_paths_text(_write_pair(tmp_path))).run()
    assert not app.exception
    assert [box.value for box in app.selectbox if box.key and box.key.startswith("atac_bw_group_")] == ["Control", "Treatment"]
    app.text_input(key="atac_bw_gene").set_value("gene003").run()                 # case does not matter
    assert not app.exception and not app.error
    state = app.session_state["atac_locus_tracks"]
    tracks, locus = state["tracks"], state["locus"]
    assert (locus["chrom"], locus["start"], locus["end"]) == ("chr1", 0, 8_400)    # peak chr1:3000-3400, 5 kb either side, never below 0
    assert tracks.samples["sample"].tolist() == ["control_0", "treated_0"] and tracks.samples["group"].tolist() == ["Control", "Treatment"]
    assert tracks.settings == {"bin_size": 100, "normalization": "total_signal", "n_bins": 84,
                               "scale_reference": "mean genome-wide signal sum of the plotted samples"}
    assert tracks.samples["sha256"].str.len().eq(64).all()
    assert state["peaks"]["peak_id"].tolist()[:2] == app.session_state["atac_results"]["peak_id"].tolist()[:2]
    assert state["peaks"]["status"].tolist()[:2] == ["opening", "closing"] and len(state["peaks"]) == 9
    assert state["peaks"].loc[state["peaks"]["peak_id"] == "chr1:3000-3400", "status"].tolist() == ["opening"]
    assert any(chart for chart in app.get("plotly_chart"))
    by_sample = tracks.table.pivot(index="bin_start", columns="sample", values="signal_raw")
    assert by_sample.loc[3_000, "treated_0"] == pytest.approx(2 * by_sample.loc[3_000, "control_0"])


def test_a_typed_region_uses_genome_browser_coordinates(app, tmp_path):
    app.text_area(key="atac_bw_paths").set_value(_paths_text(_write_pair(tmp_path))).run()
    app.radio(key="atac_bw_mode").set_value("region").run()
    app.text_input(key="atac_bw_region").set_value("chr1:2,901-3,500").run()
    assert not app.exception and not app.error
    locus = app.session_state["atac_locus_tracks"]["locus"]
    assert (locus["start"], locus["end"]) == (2_900, 3_500)
    table = app.session_state["atac_locus_tracks"]["tracks"].table
    assert table.loc[table["sample"] == "control_0", "signal_raw"].eq(4.0).all()     # exactly the raised stretch, no neighbours


def test_problems_are_explained_and_nothing_stale_is_kept(app, tmp_path):
    app.text_area(key="atac_bw_paths").set_value(_paths_text(_write_pair(tmp_path)) + "\nC:/nowhere/missing.bw").run()
    assert any("Not an existing file" in warning.value for warning in app.warning)
    app.radio(key="atac_bw_mode").set_value("region").run()
    app.text_input(key="atac_bw_region").set_value("chr1:2,901-3,500").run()
    assert app.session_state["atac_locus_tracks"] is not None
    app.text_input(key="atac_bw_region").set_value("chrZ:1-100").run()
    assert not app.exception and any("same genome build" in error.value for error in app.error)
    assert app.session_state["atac_locus_tracks"] is None
    app.text_input(key="atac_bw_region").set_value("not a region").run()
    assert any("chromosome:start-end" in error.value for error in app.error) and app.session_state["atac_locus_tracks"] is None


def test_unassigned_files_are_left_out_and_no_file_means_a_hint(app, tmp_path):
    app.run()
    assert any("Add bigWig files" in info.value for info in app.info) and app.session_state["atac_locus_tracks"] is None
    app.text_area(key="atac_bw_paths").set_value(_paths_text(_write_pair(tmp_path))).run()
    app.selectbox(key="atac_bw_group_1_treated_0").set_value("-").run()
    app.radio(key="atac_bw_mode").set_value("region").run()
    app.text_input(key="atac_bw_region").set_value("chr1:2,901-3,500").run()
    assert app.session_state["atac_locus_tracks"]["tracks"].samples["sample"].tolist() == ["control_0"]
    app.selectbox(key="atac_bw_group_0_control_0").set_value("-").run()
    assert any("Choose a group" in info.value for info in app.info) and app.session_state["atac_locus_tracks"] is None


def test_uploaded_bigwig_files_work_like_paths(monkeypatch, tmp_path):
    original_uploader = st.file_uploader
    uploads = []
    for path in _write_pair(tmp_path):
        data = io.BytesIO(path.read_bytes())
        data.name = path.name
        uploads.append(data)

    def upload(label, *args, **kwargs):
        if label in {"...or upload bigWig files", "…またはbigWigファイルをアップロード"}:
            return uploads
        return original_uploader(label, *args, **kwargs)

    monkeypatch.setattr(st, "file_uploader", upload)
    app = _build_app(monkeypatch, 400)
    app.radio(key="atac_bw_mode").set_value("region").run()
    app.text_input(key="atac_bw_region").set_value("chr1:2,901-3,500").run()
    assert not app.exception and not app.error
    tracks = app.session_state["atac_locus_tracks"]["tracks"]
    assert tracks.samples["file_name"].tolist() == ["control_0.bw", "treated_0.bw"]


def _draw_region(app, tmp_path):
    app.text_area(key="atac_bw_paths").set_value(_paths_text(_write_pair(tmp_path))).run()
    app.radio(key="atac_bw_mode").set_value("region").run()
    app.text_input(key="atac_bw_region").set_value("chr1:2,901-3,500").run()
    assert not app.exception and not app.error


def test_the_drawn_tracks_are_exported_with_their_peaks_and_settings(app, tmp_path):
    _draw_region(app, tmp_path)
    with capture_downloads() as downloads:
        app.run()
    with zipfile.ZipFile(io.BytesIO(downloads["results.zip"])) as archive:
        names = set(archive.namelist())
        summary = json.loads(archive.read("ATAC/locus_tracks_summary.json"))
        manifest = json.loads(archive.read("Provenance/manifest.json"))
        table = archive.read("ATAC/locus_tracks.csv").decode("utf-8-sig")
        peaks = archive.read("ATAC/locus_track_peaks.csv").decode("utf-8-sig")
    assert {"ATAC/locus_tracks.csv", "ATAC/locus_track_peaks.csv", "ATAC/locus_tracks_summary.json"}.issubset(names)
    assert summary["statistics_run"] is False and summary["region"]["start"] == 2_900 and len(summary["samples"]) == 2
    assert all(len(sample["sha256"]) == 64 for sample in summary["samples"])
    exported = manifest["settings"]["atac"]["locus_tracks"]
    assert exported["region"]["chrom"] == "chr1" and exported["settings"]["bin_size"] == 100 and exported["locus_chosen_by"] == "region"
    assert table.splitlines()[0].startswith("sample,group,chrom,bin_start,bin_end,signal_raw,signal") and "control_0" in table
    assert peaks.splitlines()[1].endswith(",opening") and len(peaks.splitlines()) == 2        # only the peak inside the window


def test_changed_dar_results_redraw_the_peaks_and_the_export_follows_what_is_shown(app, tmp_path):
    _draw_region(app, tmp_path)
    results = app.session_state["atac_results"].copy()
    results.loc[3, "log2FoldChange"] = -2.0                       # the drawn peak now closes
    app.session_state["atac_results"] = results
    with capture_downloads() as downloads:
        app.run()
    assert app.session_state["atac_locus_tracks"]["peaks"]["status"].tolist() == ["closing"]
    with zipfile.ZipFile(io.BytesIO(downloads["results.zip"])) as archive:
        assert archive.read("ATAC/locus_track_peaks.csv").decode("utf-8-sig").splitlines()[1].endswith(",closing")


def test_removing_the_files_removes_the_picture_and_its_export(app, tmp_path):
    _draw_region(app, tmp_path)
    app.text_area(key="atac_bw_paths").set_value("").run()
    assert app.session_state["atac_locus_tracks"] is None
    with capture_downloads() as downloads:
        app.run()
    with zipfile.ZipFile(io.BytesIO(downloads["results.zip"])) as archive:
        assert not any(name.startswith("ATAC/locus_track") for name in archive.namelist())
        assert "locus_tracks" not in json.loads(archive.read("Provenance/manifest.json"))["settings"]["atac"]
