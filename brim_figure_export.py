"""Standalone interactive HTML export of a Plotly figure.

This module is Streamlit-free (AGENTS.md I-3.1).  The HTML file carries its own copy of plotly.js and the figure
data, so it opens in any browser without BRIM, Python or an internet connection (I-4.1: no network call is made
when it is created or opened).  Hovering, zooming and legend toggles work in the file.

Because the file contains the plotted values, sharing it shares those values.
"""

from __future__ import annotations

from typing import Any, Mapping

import plotly.graph_objects as go

DEFAULT_CONFIG: dict[str, Any] = {"displaylogo": False, "responsive": True}


def figure_html_bytes(figure: go.Figure, config: Mapping[str, Any] | None = None) -> bytes:
    """Return the figure as one self-contained UTF-8 HTML document.

    ``config`` is merged over the defaults; it is the Plotly ``config`` dictionary (for example the image
    export options).  The figure is not modified.
    """
    if not isinstance(figure, go.Figure):
        raise TypeError("figure_html_bytes needs a plotly.graph_objects.Figure.")
    merged = {**DEFAULT_CONFIG, **dict(config or {})}
    document = figure.to_html(full_html=True, include_plotlyjs=True, include_mathjax=False, config=merged)
    return document.encode("utf-8")
