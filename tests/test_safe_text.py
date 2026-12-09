"""User strings must not become links, images, HTML or extra lines in the UI and exported notebooks."""
from pathlib import Path

import pytest

from brim_safe_text import html_text, md_text, ncbi_gene_url

ROOT = Path(__file__).resolve().parents[1]


def test_gene_names_cannot_break_out_of_the_html_link():
    name = '"><img src=x onerror=alert(1)>'
    url = ncbi_gene_url(name, "mouse")
    assert url.startswith("https://www.ncbi.nlm.nih.gov/gene/?term=")
    assert not any(char in url for char in '"<> ')
    assert "<" not in html_text(name) and '"' not in html_text(name)
    assert html_text("A&B") == "A&amp;B"


@pytest.mark.parametrize("name", ["![b](https://evil.example/x.png)", "[click](https://evil.example)", "<a href=x>y</a>"])
def test_markdown_active_syntax_is_neutralised(name):
    text = md_text(name)
    for pair in ("![", "](", "<a", "<img"):
        assert pair not in text.replace("\\" + pair[0], "").replace(pair[0] + "\\", "") or "\\" in text


def test_markdown_escape_keeps_ordinary_names_and_single_lines():
    assert md_text("Treatment_A vs Control_1") == "Treatment_A vs Control_1"
    assert "\n" not in md_text("a\nb\r\nc")


def test_app_routes_gene_names_through_the_escaping_helpers():
    source = (ROOT / "Bulk_RNAseq_Analyzer.py").read_text(encoding="utf-8")
    assert "term={g}" not in source
    assert "html_text(g)" in source
    assert "md_text(entry['details'])" in source or 'md_text(entry["details"])' in source


def test_bed_export_rejects_whitespace_in_names():
    import pandas as pd
    import brim_atac
    frame = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [50], "peak_id": ["a\tb"],
                          "padj": [0.01], "log2FoldChange": [2.0], "padj_is_na": [False], "lfc_is_na": [False]})
    with pytest.raises(ValueError, match="whitespace"):
        brim_atac.export_peaks_as_bed(frame, "all", {"padj": 0.05, "log2FoldChange": 1.0})


def test_markdown_escape_covers_dollar_and_backslash():
    bs = chr(92)
    assert md_text("Ctrl $5 vs Drug $10") == f"Ctrl {bs}$5 vs Drug {bs}$10"      # would otherwise render as math
    assert md_text(f"a{bs}b") == f"a{bs}{bs}b"
    assert md_text("`code`") == f"{bs}`code{bs}`"


def test_the_helper_module_imports_without_warnings():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-W", "error", "-c", "import brim_safe_text"], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
