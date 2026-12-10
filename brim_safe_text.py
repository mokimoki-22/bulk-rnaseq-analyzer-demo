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
