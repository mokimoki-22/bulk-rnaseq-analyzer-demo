"""RNA--ATAC quadrant assignment and figure, and the standalone HTML figure export."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

import brim_figure_export
import brim_quadrant
from rna_support import capture_downloads
from test_integration_ui import ROOT, _app

LABELS = {
    "x_title": "RNA", "y_title": "ATAC", "rna_up_atac_up": "RNA up, ATAC up", "rna_up_atac_down": "RNA up, ATAC down",
    "rna_down_atac_up": "RNA down, ATAC up", "rna_down_atac_down": "RNA down, ATAC down", "on_axis": "On an axis",
    "rna": "RNA", "atac": "ATAC", "rna_padj": "RNA padj", "tested_peaks": "Tested peaks", "peak": "Peak",
    "class": "Class", "beyond": "past thresholds",
}


def _frame(rna, atac, genes=None):
    genes = genes or [f"G{i}" for i in range(len(rna))]
    return pd.DataFrame({
        "gene_symbol": genes, "rna_log2FoldChange": rna, "atac_log2FoldChange": atac, "rna_padj": [0.01] * len(rna),
        "n_atac_tested_peaks": [1] * len(rna), "representative_peak_id": [f"p{i}" for i in range(len(rna))],
        "integration_class": ["not_significant"] * len(rna),
    })


def test_each_sign_combination_gets_its_own_quadrant():
    frame = _frame([2.0, 2.0, -2.0, -2.0, 0.0, 1.0], [2.0, -2.0, 2.0, -2.0, 1.0, 0.0])
    assigned = brim_quadrant.assign_quadrants(frame, 1.0, 1.0)
    assert list(assigned["quadrant"]) == [
        "rna_up_atac_up", "rna_up_atac_down", "rna_down_atac_up", "rna_down_atac_down", "on_axis", "on_axis"]


def test_beyond_threshold_needs_both_modalities_and_uses_the_arguments():
    frame = _frame([1.0, 1.0, 0.9, 3.0], [1.0, 0.5, 1.0, -1.0])
    assigned = brim_quadrant.assign_quadrants(frame, 1.0, 1.0)
    assert list(assigned["beyond_threshold"]) == [True, False, False, True]          # "at or past" (>=), as in the integration
    relaxed = brim_quadrant.assign_quadrants(frame, 0.5, 0.5)
    assert list(relaxed["beyond_threshold"]) == [True, True, True, True]


def test_missing_fold_change_is_not_placed_and_not_filled():
    frame = _frame([2.0, np.nan, 2.0, np.inf], [2.0, 2.0, np.nan, 2.0])
    assigned = brim_quadrant.assign_quadrants(frame, 1.0, 1.0)
    assert assigned["quadrant"].tolist()[0] == "rna_up_atac_up"
    assert assigned["quadrant"].iloc[1:].isna().all()
    assert not assigned["beyond_threshold"].iloc[1:].any()
    assert frame["rna_log2FoldChange"].isna().sum() == 1                                # the input is not modified
    figure = brim_quadrant.build_quadrant_figure(assigned, 1.0, 1.0, LABELS)
    assert sum(len(trace.x) for trace in figure.data) == 1


def test_counts_add_up_to_the_placed_genes():
    frame = _frame([2.0, 3.0, -2.0, 0.0], [2.0, -1.0, -2.0, 0.0])
    counts = brim_quadrant.quadrant_counts(brim_quadrant.assign_quadrants(frame, 1.0, 1.0))
    assert counts["rna_up_atac_up"] == {"n": 1, "beyond": 1}
    assert counts["rna_up_atac_down"] == {"n": 1, "beyond": 1}
    assert counts["on_axis"] == {"n": 1, "beyond": 0}
    assert sum(entry["n"] for entry in counts.values()) == 4


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_bad_thresholds_are_refused(bad):
    with pytest.raises(brim_quadrant.QuadrantError):
        brim_quadrant.assign_quadrants(_frame([1.0], [1.0]), bad, 1.0)


def test_missing_columns_are_reported():
    with pytest.raises(brim_quadrant.QuadrantError, match="atac_log2FoldChange"):
        brim_quadrant.assign_quadrants(pd.DataFrame({"rna_log2FoldChange": [1.0]}), 1.0, 1.0)


def test_fold_ticks_label_whole_log2_steps_as_folds():
    values, text = brim_quadrant.fold_ticks(2.2)
    assert values == [-3, -2, -1, 0, 1, 2, 3]
    assert text == ["×1/8", "×1/4", "×1/2", "×1", "×2", "×4", "×8"]


def test_figure_shows_fold_hover_and_escapes_user_text():
    frame = _frame([2.0, -1.0], [1.0, -1.0], genes=["Thbs1", "<b>X</b>&"])
    assigned = brim_quadrant.assign_quadrants(frame, 1.0, 1.0)
    figure = brim_quadrant.build_quadrant_figure(assigned, 1.0, 1.0, LABELS, title="t")
    first = figure.data[0]
    assert first.text == ("Thbs1",) and abs(first.customdata[0][0] - 4.0) < 1e-9 and abs(first.customdata[0][1] - 2.0) < 1e-9
    second = figure.data[1]
    assert second.text == ("&lt;b&gt;X&lt;/b&gt;&amp;",)
    assert "%{text}" in first.hovertemplate and "×%{customdata[0]:.2f}" in first.hovertemplate
    names = [trace.name for trace in figure.data]
    assert names == ["RNA up, ATAC up (1)", "RNA down, ATAC down (1)"]
    assert list(figure.layout.xaxis.ticktext)[figure.layout.xaxis.tickvals.index(0)] == "×1"
    texts = " ".join(annotation.text for annotation in figure.layout.annotations)
    assert "n = 1" in texts and "RNA up, ATAC down" in texts                          # every corner is labelled, even when empty


def test_figure_dims_points_inside_the_thresholds():
    frame = _frame([2.0, 0.2], [2.0, 0.2])
    assigned = brim_quadrant.assign_quadrants(frame, 1.0, 1.0)
    figure = brim_quadrant.build_quadrant_figure(assigned, 1.0, 1.0, LABELS)
    assert list(figure.data[0].marker.opacity) == [0.95, 0.18]


def test_html_export_is_one_self_contained_file_without_network_references():
    figure = go.Figure(go.Scatter(x=[1, 2], y=[3, 4], text=["Thbs1", "Il1b"]))
    document = brim_figure_export.figure_html_bytes(figure).decode("utf-8")
    assert document.lstrip().startswith("<html") and "Thbs1" in document and "Plotly.newPlot" in document
    # No network call when opened (I-4.1): no external script or stylesheet tag.  (plotly.js itself holds a default
    # map-data URL as a string; it is used only by map traces, which BRIM does not draw.)
    assert not re.search(r"<script[^>]*\ssrc=", document) and not re.search(r"<link[^>]*href=", document)
    assert "displaylogo" in document


def test_html_export_cannot_be_broken_out_of_by_a_gene_name():
    figure = go.Figure(go.Scatter(x=[1], y=[1], text=["</script><script>alert(1)</script>"]))
    document = brim_figure_export.figure_html_bytes(figure).decode("utf-8")
    assert "</script><script>alert(1)" not in document


def test_html_export_rejects_a_non_figure_and_leaves_the_figure_unchanged():
    with pytest.raises(TypeError):
        brim_figure_export.figure_html_bytes({"data": []})
    figure = go.Figure(go.Scatter(x=[1], y=[1]))
    before = figure.to_json()
    brim_figure_export.figure_html_bytes(figure, {"toImageButtonOptions": {"format": "png"}})
    assert figure.to_json() == before


def test_integration_screen_draws_the_quadrant_and_offers_the_html_file():
    app = _app()
    app.run()
    app.button(key="integration_run").click().run()
    assert not app.exception
    with capture_downloads() as downloads:
        app.run()
    assert "BRIM_RNA_ATAC_quadrant.html" in downloads
    data = downloads["BRIM_RNA_ATAC_quadrant.html"]
    document = (data() if callable(data) else data).decode("utf-8")
    assert "G1" in document and "Plotly.newPlot" in document
    figures = [chart for chart in app.get("plotly_chart")]
    assert figures


def test_only_beyond_draws_just_the_points_past_both_thresholds_but_counts_all():
    frame = _frame([2.0, 0.2, -2.0], [2.0, 0.2, -2.0])
    assigned = brim_quadrant.assign_quadrants(frame, 1.0, 1.0)
    figure = brim_quadrant.build_quadrant_figure(assigned, 1.0, 1.0, LABELS, only_beyond=True)
    assert sum(len(trace.x) for trace in figure.data) == 2
    assert all(list(trace.marker.opacity) == [0.95] * len(trace.x) for trace in figure.data)
    assert any("n = 2" in annotation.text for annotation in figure.layout.annotations)   # the corner still counts all placed genes


def test_integration_screen_checkbox_limits_the_drawn_genes():
    app = _app()
    app.run()
    app.button(key="integration_run").click().run()
    app.checkbox(key="integration_quadrant_only_beyond").check().run()
    assert not app.exception
    with capture_downloads() as downloads:
        app.run()
    data = downloads["BRIM_RNA_ATAC_quadrant.html"]
    assert "G1" in (data() if callable(data) else data).decode("utf-8")
