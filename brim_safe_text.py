"""Escaping for user-controlled strings (gene, sample and group names, file names) shown in the UI or written to notebooks."""
from __future__ import annotations

import html
import re
from urllib.parse import quote

# Characters that start a link, image, autolink or raw HTML in Markdown.  Emphasis characters (* _) cannot inject
# anything and are left alone so that ordinary names such as Treatment_A stay readable in the exported log.
_MARKDOWN_ACTIVE = "\\`[]<>!$"
# A line starting like this turns the whole line into a heading, list, quote, table or rule.
_BLOCK_START = re.compile(r"^\s*(?:[#>|+=~-]|\*\s|\d+[.)]\s)")


def html_text(value: object) -> str:
    """Text safe to place between or inside HTML tags and attribute values."""
    return html.escape(str(value), quote=True)


def md_text(value: object) -> str:
    """Text safe to place in Markdown: no links, images, raw HTML or line breaks produced by user strings."""
    text = str(value).replace("\r", " ").replace("\n", " ")
    text = "".join("\\" + char if char in _MARKDOWN_ACTIVE else char for char in text)
    # A bare URL becomes a live link in GitHub-flavoured Markdown; "://" is what makes it one.
    text = text.replace("://", "\\://")
    if _BLOCK_START.match(text):
        text = "\\" + text
    return text


def ncbi_gene_url(gene: object, species_label: object) -> str:
    """NCBI Gene search URL with the user's gene text percent-encoded, so it cannot add attributes or other links."""
    return "https://www.ncbi.nlm.nih.gov/gene/?term=" + quote(f"{gene} [{species_label}]", safe="")


# --- CSV export safety ---------------------------------------------------------------------------------------
# A spreadsheet treats a cell that starts with = + - @ (or a tab / carriage return) as a formula.  Names that come
# from the user's files (genes, samples, groups, peaks) are written to many CSVs, so such a cell gets a leading
# apostrophe, which spreadsheets show as plain text.  The apostrophe is part of the stored text: a gene literally
# named "=X" is read back as "'=X".  A bare "-" (a common placeholder) and plain negative numbers are left alone.
_CSV_FORMULA_START = re.compile(r"^(?:[=+@\t\r]|-(?!$)(?!\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$))")
CSV_BOM = chr(0xFEFF)  # U+FEFF, the UTF-8 byte order mark


def _neutralise_labels(values):
    import pandas as pd

    series = pd.Series(list(values), dtype=object)
    is_text = series.map(lambda item: isinstance(item, str))
    if not is_text.any():
        return values
    hit = is_text & series.where(is_text, "").astype(str).str.match(_CSV_FORMULA_START)
    if not hit.any():
        return values
    series[hit] = "'" + series[hit].astype(str)
    return series.tolist()


def _is_text_dtype(dtype) -> bool:
    """Object columns and pandas string columns (``string[python]``, ``string[pyarrow]``) hold text cells."""
    import pandas as pd

    return dtype == object or pd.api.types.is_string_dtype(dtype)


def _safe_name(name):
    """A header label (the index name, a Series name) with a formula start neutralised."""
    if isinstance(name, str):
        safe = _neutralise_labels([name])
        return safe[0] if safe is not None else name
    return name


def csv_safe(frame):
    """Copy of a DataFrame/Series whose text cells, index and column names cannot be read as spreadsheet formulas."""
    import pandas as pd

    result = frame.copy(deep=False)
    index = result.index
    if _is_text_dtype(index.dtype) and index.nlevels == 1:
        safe_index = _neutralise_labels(index)
        if safe_index is not index:
            result.index = pd.Index(safe_index, name=index.name)
    if isinstance(result.index, pd.MultiIndex):
        levels = [pd.Index(_neutralise_labels(level)) if _is_text_dtype(level.dtype) else level for level in result.index.levels]
        result.index = result.index.set_levels(levels)
    if any(isinstance(name, str) for name in result.index.names):
        result.index = result.index.set_names([_safe_name(name) for name in result.index.names])
    if isinstance(result, pd.DataFrame):
        columns = result.columns
        if _is_text_dtype(columns.dtype) and columns.nlevels == 1:
            safe_columns = _neutralise_labels(columns)
            if safe_columns is not columns:
                result.columns = pd.Index(safe_columns, name=columns.name)
        for position in range(result.shape[1]):
            data = result.iloc[:, position]
            if isinstance(data.dtype, pd.CategoricalDtype):
                data = data.astype(object)                           # the labels of a category column are text cells
            if _is_text_dtype(data.dtype):
                safe_values = _neutralise_labels(data)
                if safe_values is not data:
                    result.isetitem(position, pd.Series(safe_values, index=result.index, dtype=object))
    else:
        if isinstance(result.dtype, pd.CategoricalDtype):
            result = result.astype(object)
        if _is_text_dtype(result.dtype):
            safe_values = _neutralise_labels(result)
            if safe_values is not result:
                result = pd.Series(safe_values, index=result.index, name=result.name, dtype=object)
        if isinstance(result.name, str):
            result = result.rename(_safe_name(result.name))
    return result


def with_csv_bom(data):
    """UTF-8 BOM so spreadsheet programs on Japanese Windows read the CSV as UTF-8 rather than Shift-JIS."""
    if isinstance(data, str):
        return data if data.startswith(CSV_BOM) else CSV_BOM + data
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        bom = CSV_BOM.encode("utf-8")
        return raw if raw.startswith(bom) else bom + raw
    return data


def csv_file_bytes(text: str) -> bytes:
    """The bytes a CSV entry has on disk (BOM + UTF-8): what a recorded checksum must be computed over."""
    return with_csv_bom(text).encode("utf-8")
