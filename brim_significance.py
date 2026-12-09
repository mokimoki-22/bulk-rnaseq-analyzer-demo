"""Single definition of the RNA-side significance rule.

A gene is significant when ``padj < padj_threshold`` AND ``|log2FC| >= lfc_threshold``.  A log2FC of exactly 0
has no direction, so it is never Up, Down or significant, even when the threshold is 0.  Missing values
(NaN) and rows flagged ``padj_is_na`` / ``lfc_is_na`` are *not tested* and are never significant.

Every place that counts, colours, exports or selects genes by significance must call these functions rather than
re-writing the comparison, so the rule can only drift in one place (see README, "有意性の判定規則").
"""
from __future__ import annotations

import pandas as pd


def direction_masks(log2fc: pd.Series, padj: pd.Series, padj_threshold: float,
                    lfc_threshold: float) -> tuple[pd.Series, pd.Series]:
    """Return boolean ``(up, down)`` masks aligned to the inputs."""
    tested_padj = padj < padj_threshold                       # NaN compares False
    up = tested_padj & (log2fc >= lfc_threshold) & (log2fc > 0)
    down = tested_padj & (log2fc <= -lfc_threshold) & (log2fc < 0)
    return up, down


def _masks(frame: pd.DataFrame, padj_threshold: float, lfc_threshold: float) -> tuple[pd.Series, pd.Series]:
    up, down = direction_masks(frame["log2FoldChange"], frame["padj"], padj_threshold, lfc_threshold)
    for flag in ("padj_is_na", "lfc_is_na"):
        if flag in frame:
            untested = frame[flag].fillna(False).astype(bool)
            up, down = up & ~untested, down & ~untested
    return up, down


def up_mask(frame: pd.DataFrame, padj_threshold: float, lfc_threshold: float) -> pd.Series:
    return _masks(frame, padj_threshold, lfc_threshold)[0]


def down_mask(frame: pd.DataFrame, padj_threshold: float, lfc_threshold: float) -> pd.Series:
    return _masks(frame, padj_threshold, lfc_threshold)[1]


def significant_mask(frame: pd.DataFrame, padj_threshold: float, lfc_threshold: float) -> pd.Series:
    up, down = _masks(frame, padj_threshold, lfc_threshold)
    return up | down


def select_genes(frame: pd.DataFrame, padj_threshold: float, lfc_threshold: float, direction: str = "all") -> list:
    """Gene names (index labels) that are Up, Down or significant in either direction."""
    if direction == "up":
        mask = up_mask(frame, padj_threshold, lfc_threshold)
    elif direction == "down":
        mask = down_mask(frame, padj_threshold, lfc_threshold)
    elif direction == "all":
        mask = significant_mask(frame, padj_threshold, lfc_threshold)
    else:
        raise ValueError("direction must be 'up', 'down' or 'all'.")
    return frame.index[mask].tolist()
