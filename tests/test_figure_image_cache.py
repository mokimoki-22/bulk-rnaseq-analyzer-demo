"""Rendering figure PNGs through kaleido is slow; unchanged figures must not be re-rendered on a rerun."""
from unittest.mock import patch

import pandas as pd

from rna_support import FIXTURES, result_app


def _results():
    result = pd.read_csv(FIXTURES / "deg_results.csv", index_col=0)
    result["padj_is_na"] = False
    result["lfc_is_na"] = False
    return result


def test_unchanged_figures_are_rendered_once_across_reruns():
    calls = []

    def fake_to_image(self, *args, **kwargs):
        calls.append(1)
        return b"test-image"

    app = result_app(_results())
    with patch("plotly.basedatatypes.BaseFigure.to_image", fake_to_image):
        app.run()
        first = len(calls)
        app.run()
        second = len(calls)
    assert not app.exception
    assert first > 0, "the visualization tab is expected to prepare at least one image download"
    assert second == first, "an unchanged rerun must reuse the cached image bytes"


def test_changed_figure_is_rendered_again():
    calls = []

    def fake_to_image(self, *args, **kwargs):
        calls.append(1)
        return b"test-image"

    app = result_app(_results())
    with patch("plotly.basedatatypes.BaseFigure.to_image", fake_to_image):
        app.run()
        before = len(calls)
        app.session_state["deg_t"] = (2.0, 0.01)      # changes the volcano/heatmap content
        app.session_state["lfc_t"] = 2.0
        app.session_state["padj_t"] = 0.01
        app.run()
    assert len(calls) > before
