"""RNA--ATAC quadrant: which of the four sign combinations each gene falls in, and the interactive figure.

This module is Streamlit-free (AGENTS.md I-3.1) and every threshold is an argument (I-3.2).

The quadrant is only the signs of the two log2 fold changes.  It does not use any p-value, so no p-values from
different modalities are combined (I-1.2), and it never adds or votes across peaks (I-1.4): the caller passes one
ATAC value per gene (the representative peak recorded by Level 1).  A gene without a fold change in either
modality is not placed (I-1.1).  The wording is descriptive ("RNA up, ATAC up"); it makes no causal claim (I-5.4).
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from brim_safe_text import html_text

QUADRANTS: tuple[str, ...] = ("rna_up_atac_up", "rna_up_atac_down", "rna_down_atac_up", "rna_down_atac_down")
ON_AXIS = "on_axis"
# Okabe-Ito colours: distinguishable with the common kinds of colour-blindness.
QUADRANT_COLORS: dict[str, str] = {
    "rna_up_atac_up": "#D55E00", "rna_up_atac_down": "#E69F00",
    "rna_down_atac_up": "#56B4E9", "rna_down_atac_down": "#0072B2", ON_AXIS: "#9AA0A6",
}
_REQUIRED = ("rna_log2FoldChange", "atac_log2FoldChange")


class QuadrantError(ValueError):
    """Raised for input that cannot be placed in a quadrant."""


def _threshold(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise QuadrantError(f"{name} must be a finite number that is 0 or larger.")
    return number


def assign_quadrants(frame: pd.DataFrame, rna_lfc_threshold: float, atac_lfc_threshold: float) -> pd.DataFrame:
    """Return a copy with ``quadrant`` and ``beyond_threshold`` columns.

    ``quadrant`` is one of :data:`QUADRANTS`, ``"on_axis"`` (a fold change of exactly 0), or missing when a fold
    change is missing (not tested; never filled).  ``beyond_threshold`` is True when both |log2 fold change|
    values reach their thresholds (a threshold of 1 means two-fold).
    """
    missing = [column for column in _REQUIRED if column not in frame.columns]
    if missing:
        raise QuadrantError("Missing column(s): " + ", ".join(missing))
    rna_threshold = _threshold(rna_lfc_threshold, "RNA log2FC threshold")
    atac_threshold = _threshold(atac_lfc_threshold, "ATAC log2FC threshold")
    result = frame.copy()
    rna = pd.to_numeric(result["rna_log2FoldChange"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    atac = pd.to_numeric(result["atac_log2FoldChange"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    placed = rna.notna() & atac.notna()
    quadrant = pd.Series(pd.NA, index=result.index, dtype="object")
    quadrant[placed & (rna > 0) & (atac > 0)] = "rna_up_atac_up"
    quadrant[placed & (rna > 0) & (atac < 0)] = "rna_up_atac_down"
    quadrant[placed & (rna < 0) & (atac > 0)] = "rna_down_atac_up"
    quadrant[placed & (rna < 0) & (atac < 0)] = "rna_down_atac_down"
    quadrant[placed & ((rna == 0) | (atac == 0))] = ON_AXIS
    result["quadrant"] = quadrant
    result["beyond_threshold"] = (placed & (rna.abs() >= rna_threshold) & (atac.abs() >= atac_threshold)).to_numpy()
    return result


def quadrant_counts(assigned: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Genes per quadrant: ``{"n": all placed, "beyond": those at or past both thresholds}``."""
    counts: dict[str, dict[str, int]] = {}
    for name in (*QUADRANTS, ON_AXIS):
        in_quadrant = assigned["quadrant"] == name
        counts[name] = {"n": int(in_quadrant.sum()), "beyond": int((in_quadrant & assigned["beyond_threshold"]).sum())}
    return counts


def fold_ticks(limit: float) -> tuple[list[int], list[str]]:
    """Axis ticks at whole log2 values, labelled as fold changes (log2 0 -> x1, 1 -> x2, -1 -> x1/2)."""
    top = int(min(10, max(1, math.ceil(limit))))
    values = list(range(-top, top + 1))
    labels = ["×1" if v == 0 else f"×{2 ** v}" if v > 0 else f"×1/{2 ** -v}" for v in values]
    return values, labels


def build_quadrant_figure(
    assigned: pd.DataFrame, rna_lfc_threshold: float, atac_lfc_threshold: float, labels: Mapping[str, str],
    *, title: str = "", font_family: str | None = None, only_beyond: bool = False,
) -> go.Figure:
    """Scatter of RNA (x) against ATAC (y) fold change, coloured by quadrant, with hover text per gene.

    ``assigned`` comes from :func:`assign_quadrants`.  Points that reach both thresholds are drawn solid, the
    others faded.  ``labels`` supplies the display text: ``x_title``, ``y_title``, the four quadrant names,
    ``on_axis``, and the hover captions ``rna``, ``atac``, ``rna_padj``, ``tested_peaks``, ``peak``, ``class``,
    ``beyond``.  With ``only_beyond`` just the points past both thresholds are drawn; the counts in the
    corners still cover every placed gene.  Gene, peak and class text is HTML-escaped because Plotly renders hover text as HTML.
    """
    rna_threshold = _threshold(rna_lfc_threshold, "RNA log2FC threshold")
    atac_threshold = _threshold(atac_lfc_threshold, "ATAC log2FC threshold")
    placed = assigned[assigned["quadrant"].notna()]
    counts = quadrant_counts(assigned)
    figure = go.Figure()
    for name in (*QUADRANTS, ON_AXIS):
        subset = placed[placed["quadrant"] == name]
        if only_beyond:
            subset = subset[subset["beyond_threshold"]]
        if subset.empty:
            continue
        rna_fold = 2.0 ** subset["rna_log2FoldChange"].astype(float)
        atac_fold = 2.0 ** subset["atac_log2FoldChange"].astype(float)
        padj = subset["rna_padj"].astype(float) if "rna_padj" in subset else pd.Series(np.nan, index=subset.index)
        tested = subset["n_atac_tested_peaks"] if "n_atac_tested_peaks" in subset else pd.Series(np.nan, index=subset.index)
        peak = subset["representative_peak_id"] if "representative_peak_id" in subset else pd.Series("", index=subset.index)
        klass = subset["integration_class"] if "integration_class" in subset else pd.Series("", index=subset.index)
        custom = [[float(a), float(b), float(c), "" if pd.isna(d) else int(d), html_text(e), html_text(f)]
                  for a, b, c, d, e, f in zip(rna_fold, atac_fold, padj, tested, peak, klass)]
        figure.add_trace(go.Scatter(
            x=subset["rna_log2FoldChange"].astype(float), y=subset["atac_log2FoldChange"].astype(float), mode="markers",
            name=f"{labels[name]} ({counts[name]['n']})", text=[html_text(g) for g in subset["gene_symbol"]],
            customdata=custom,
            marker={"color": QUADRANT_COLORS[name], "size": 6,
                    "opacity": np.where(subset["beyond_threshold"].to_numpy(), 0.95, 0.18).tolist(),
                    "line": {"width": 0}},
            hovertemplate=(
                "<b>%{text}</b><br>" + html_text(labels["rna"]) + ": ×%{customdata[0]:.2f} (log2 %{x:+.2f})<br>"
                + html_text(labels["atac"]) + ": ×%{customdata[1]:.2f} (log2 %{y:+.2f})<br>"
                + html_text(labels["rna_padj"]) + ": %{customdata[2]:.3g}<br>"
                + html_text(labels["tested_peaks"]) + ": %{customdata[3]}<br>"
                + html_text(labels["peak"]) + ": %{customdata[4]}<br>"
                + html_text(labels["class"]) + ": %{customdata[5]}<extra></extra>"),
        ))
    # Each axis gets its own range: the two modalities do not share a scale, so a square plot would waste space.
    x_limit = max(1.0, rna_threshold, float(placed["rna_log2FoldChange"].astype(float).abs().max()) if len(placed) else 0.0)
    y_limit = max(1.0, atac_threshold, float(placed["atac_log2FoldChange"].astype(float).abs().max()) if len(placed) else 0.0)
    x_ticks, x_text = fold_ticks(x_limit)
    y_ticks, y_text = fold_ticks(y_limit)
    x_span, y_span = x_limit * 1.08, y_limit * 1.08
    figure.update_xaxes(title=labels["x_title"], tickvals=x_ticks, ticktext=x_text, range=[-x_span, x_span],
                        zeroline=True, zerolinecolor="#333", zerolinewidth=1, showgrid=True, gridcolor="#e5e7eb")
    figure.update_yaxes(title=labels["y_title"], tickvals=y_ticks, ticktext=y_text, range=[-y_span, y_span],
                        zeroline=True, zerolinecolor="#333", zerolinewidth=1, showgrid=True, gridcolor="#e5e7eb")
    for sign in (-1, 1):
        if rna_threshold > 0:
            figure.add_vline(x=sign * rna_threshold, line_dash="dash", line_color="#888", line_width=1)
        if atac_threshold > 0:
            figure.add_hline(y=sign * atac_threshold, line_dash="dash", line_color="#888", line_width=1)
    corners = {"rna_up_atac_up": (0.99, 0.99, "right", "top"), "rna_up_atac_down": (0.99, 0.01, "right", "bottom"),
               "rna_down_atac_up": (0.01, 0.99, "left", "top"), "rna_down_atac_down": (0.01, 0.01, "left", "bottom")}
    for name, (x, y, xanchor, yanchor) in corners.items():
        figure.add_annotation(
            xref="paper", yref="paper", x=x, y=y, xanchor=xanchor, yanchor=yanchor, showarrow=False, align=xanchor,
            text=f"<b>{html_text(labels[name])}</b><br>n = {counts[name]['n']} ({html_text(labels['beyond'])} {counts[name]['beyond']})",
            font={"size": 12, "color": QUADRANT_COLORS[name]}, bgcolor="rgba(255,255,255,0.8)")
    layout = {"title": title, "template": "plotly_white", "legend": {"title": ""}, "hovermode": "closest"}
    if font_family:
        layout["font"] = {"family": font_family}
    figure.update_layout(**layout)
    return figure
