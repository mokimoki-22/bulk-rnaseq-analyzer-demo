"""The Japanese fallback table must stay consistent with the English source strings."""
import ast
import string
from pathlib import Path

import i18n
from i18n_ja import JA_UI_FALLBACK

APP = Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"


def _fields(text):
    return sorted(name for _, name, _, _ in string.Formatter().parse(text) if name)


def test_placeholders_match_and_ui_returns_japanese_only_for_ja():
    for en, ja in JA_UI_FALLBACK.items():
        assert _fields(en) == _fields(ja), en
        assert i18n.ui(en, "ja", **dict.fromkeys(_fields(en), 1)) != en or ja == en
        assert i18n.ui(en, "en", **dict.fromkeys(_fields(en), 1)) == en.format(**dict.fromkeys(_fields(en), 1))


def test_an_inline_japanese_argument_wins_over_the_fallback():
    en = next(iter(JA_UI_FALLBACK))
    assert i18n.ui(en, "ja", "inline wins") == "inline wins"


def test_every_fallback_key_is_still_a_source_string_in_the_app():
    constants = {node.value for node in ast.walk(ast.parse(APP.read_text(encoding="utf-8")))
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    stale = [en for en in JA_UI_FALLBACK if en not in constants]
    assert not stale, f"fallback keys that no longer exist in the app: {stale}"
