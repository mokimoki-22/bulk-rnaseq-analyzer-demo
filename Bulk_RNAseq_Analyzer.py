import os
import glob
import datetime
import io
import re
import sys
import multiprocessing
import time
import platform
import zipfile
import json
import zlib
import hashlib
from contextlib import contextmanager
from dataclasses import asdict
import brim_atac
import brim_atac_diagnostics
import brim_bigwig
import brim_atac_sets
import brim_integration_enrichment
import brim_motif_import
import brim_multiomics
import brim_provenance
from brim_safe_text import csv_file_bytes, csv_safe, html_text, md_text, ncbi_gene_url, with_csv_bom
from brim_significance import direction_masks, down_mask, select_genes, significant_mask, up_mask
import brim_tf_integration
from scipy import stats
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

APP_VERSION = "1.1.0"
APP_NAME = "BRIM"
APP_SUBTITLE = "Bulk RNA-seq Insight in Minutes"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import brim_quadrant
from brim_enrichment import resolve_gene_set, run_overrepresentation
from brim_figure_export import figure_html_bytes
from brim_tf_networks import compare_tf_activity, infer_tf_activity, load_collectri_network, load_dorothea_network
import seaborn as sns
# i18n
from i18n import LANGUAGE_OPTIONS, t, ui

import streamlit as st
try:
    from streamlit_plotly_events import plotly_events as _plotly_events
    _HAS_PLOTLY_EVENTS = True
except ImportError:
    _HAS_PLOTLY_EVENTS = False
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from matplotlib.gridspec import GridSpec
# Prefer a CJK-capable font so Japanese group/contrast names are not drawn as empty boxes.
plt.rcParams["font.sans-serif"] = ["Yu Gothic", "Meiryo", "MS Gothic", "Hiragino Sans", "Noto Sans CJK JP",
                                    "IPAexGothic", "DejaVu Sans"]

# Platform check
is_mac = platform.system() == "Darwin"

# ═══════════════════════════════════════════
# 0. PAGE CONFIG & THEME
# ═══════════════════════════════════════════
st.set_page_config(
    page_title="BRIM",
    page_icon="🎩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a "Premium" Mac-like feel
mac_css = """
<style>
    /* Global font: San Francisco / Apple style */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif, "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol" !important;
    }
    
    /* Font sizes */
    html, body, .stApp {
        font-size: 20px !important;
    }
    .stMarkdown p, .stMarkdown li, .stText p {
        font-size: 20px !important;
    }
    
    /* Sidebar text */
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {
        font-size: 17px !important;
    }
    
    /* Tabs labels */
    button[data-baseweb="tab"] p, [data-testid="stTab"] {
        font-size: 18px !important;
        font-weight: 600 !important;
    }
    
    /* Button text */
    .stButton > button, .stDownloadButton > button {
        font-size: 17px !important;
        border-radius: 8px !important;
        transition: all 0.2s ease-in-out;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1) !important;
    }

    /* Target mode selection buttons specifically */
    [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {
        font-size: 18px !important;
        padding-top: 16px !important;
        padding-bottom: 16px !important;
        border-radius: 12px !important;
    }
    
    /* st.metric labels and values */
    [data-testid="stMetricValue"] div {
        font-size: 1.6rem !important;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 1.0rem !important;
    }
    
    /* selectbox / radio / slider labels */
    .stSelectbox label, .stRadio label, .stSlider label, [data-testid="stWidgetLabel"] p {
        font-size: 17px !important;
    }
    
    /* Card-like containers for metrics */
    [data-testid="stMetric"] {
        background-color: rgba(151, 166, 195, 0.08);
        padding: 15px;
        border-radius: 12px;
        border: 1px solid rgba(0,0,0,0.05);
    }
</style>
"""
st.markdown(mac_css, unsafe_allow_html=True)

# — Hero Header
_, h_center, _ = st.columns([1, 2, 1])
with h_center:
    try:
        st.image("brim_logo.png", width=160)
    except Exception:
        st.markdown("<div style='font-size:4rem; text-align:center;'>🎩</div>",
                    unsafe_allow_html=True)
    st.markdown(f"""
<div style='text-align:center; padding:16px 0 32px 0;'>
  <div style='font-size:3rem; font-weight:800; line-height:1.2;'>{APP_NAME}</div>
  <div style='font-size:1.1rem; color:gray; margin-top:8px;'>{APP_SUBTITLE}</div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════
# 1. CONSTANTS & MAPPINGS
# ═══════════════════════════════════════════
SPECIES_MAP = {
    "Mouse (mmu)": {
        "org": "mmu", "string_id": 10090, 
        "gene_sets_kegg": "KEGG_2019_Mouse",
        "gene_sets_go": "GO_Biological_Process_2021"
    },
    "Human (hsa)": {
        "org": "hsa", "string_id": 9606, 
        "gene_sets_kegg": "KEGG_2021_Human",
        "gene_sets_go": "GO_Biological_Process_2021"
    },
}
FONTS = ["Arial", "Helvetica", "Times New Roman", "DejaVu Sans", "Roboto", "Courier New", "Verdana", "Georgia", "Segoe UI", "sans-serif"]


MMCP_COUNTER_MARKERS = {
    "T_cells":               ["Cd3d", "Cd3e", "Cd3g", "Cd247", "Trac"],
    "CD8_T_cells":           ["Cd8a", "Cd8b1", "Gzmk", "Trgc2", "Eomes"],
    "Cytotoxic_lymphocytes": ["Prf1", "Gzma", "Gzmb", "Nkg7", "Klrk1"],
    "B_lineage":             ["Cd19", "Ms4a1", "Cd79a", "Cd79b", "Pax5"],
    "NK_cells":              ["Ncam1", "Klrb1c", "Klrd1", "Xcl1", "Gzmb"],
    "Monocytes":             ["Cd14", "Csf1r", "Fcgr3", "S100a8", "S100a9"],
    "Macrophages":           ["Adgre1", "Mrc1", "Cd68", "Itgam", "C1qa"],
    "Neutrophils":           ["Csf3r", "S100a8", "Ly6g", "Cxcr2", "Mpo"],
    "Mast_cells":            ["Kit", "Ms4a2", "Cpa3", "Tpsb2", "Hpgds"],
    "Dendritic_cells":       ["Itgax", "H2-Eb1", "Clec9a", "Siglech", "Ccr7"],
    "Fibroblasts":           ["Col1a1", "Col3a1", "Acta2", "Pdgfra", "Thy1"],
    "Endothelial_cells":     ["Pecam1", "Cdh5", "Kdr", "Tek", "Esam"],
}

# ── 外部リファレンスCSVの自動スキャン ──────────────────────────
_REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "references")
_EXTERNAL_REFS = {}
_FAILED_REFS = []
if os.path.isdir(_REF_DIR):
    for _ref_path in sorted(glob.glob(os.path.join(_REF_DIR, "*.csv"))):
        _ref_name = os.path.splitext(os.path.basename(_ref_path))[0]
        try:
            _EXTERNAL_REFS[_ref_name] = pd.read_csv(_ref_path, index_col=0)
        except Exception as _ref_err:
            _FAILED_REFS.append((_ref_name, str(_ref_err)))
# Source: Petitprez et al., Genome Medicine 12, 86 (2020)
# DOI: 10.1186/s13073-020-00783-w
# License: GPL-3



# Results storage
if "enr_kegg"     not in st.session_state: st.session_state["enr_kegg"]     = None
if "enr_go"       not in st.session_state: st.session_state["enr_go"]       = None
if "gsea_results" not in st.session_state: st.session_state["gsea_results"] = None
if "tf_results"   not in st.session_state: st.session_state["tf_results"]   = None
if "tf_collectri" not in st.session_state: st.session_state["tf_collectri"] = None
if "tf_collectri_meta" not in st.session_state: st.session_state["tf_collectri_meta"] = None
if "tf_dorothea"  not in st.session_state: st.session_state["tf_dorothea"]  = None
if "ciber_results" not in st.session_state: st.session_state["ciber_results"] = None
if "fig_font_sz"  not in st.session_state: st.session_state["fig_font_sz"]  = 12
if "rna_input_files" not in st.session_state: st.session_state["rna_input_files"] = []
if "rna_id_mapping" not in st.session_state: st.session_state["rna_id_mapping"] = []
if "external_service_events" not in st.session_state: st.session_state["external_service_events"] = []
if "external_service_history" not in st.session_state: st.session_state["external_service_history"] = []

# ═══════════════════════════════════════════
# 2. SESSION STATE
# ═══════════════════════════════════════════
if "analysis_log" not in st.session_state: st.session_state["analysis_log"] = []
if "counts_df" not in st.session_state: st.session_state["counts_df"] = None
if "qc_filtered_df" not in st.session_state: st.session_state["qc_filtered_df"] = None
if "deg_results" not in st.session_state: st.session_state["deg_results"] = None
if "metadata" not in st.session_state: st.session_state["metadata"] = None
if "conditions" not in st.session_state: st.session_state["conditions"] = [] # BUG FIX: バグ④
if "last_contrast" not in st.session_state: st.session_state["last_contrast"] = ""
if "rna_contrast" not in st.session_state: st.session_state["rna_contrast"] = None
if "venn_deg_sets"  not in st.session_state: st.session_state["venn_deg_sets"]  = None
if "venn_v_sel"     not in st.session_state: st.session_state["venn_v_sel"]     = None
if "venn_enr_kegg"  not in st.session_state: st.session_state["venn_enr_kegg"]  = None
if "venn_enr_go"    not in st.session_state: st.session_state["venn_enr_go"]    = None
if "up_color"      not in st.session_state: st.session_state["up_color"]      = "#E64B35"
if "down_color"    not in st.session_state: st.session_state["down_color"]    = "#4DBBD5"
if "fig_width"     not in st.session_state: st.session_state["fig_width"]     = 800
if "fig_height"    not in st.session_state: st.session_state["fig_height"]    = 500
if "img_format"    not in st.session_state: st.session_state["img_format"]    = "png"
if "img_dpi"       not in st.session_state: st.session_state["img_dpi"]       = 300
if "enr_cmap"      not in st.session_state: st.session_state["enr_cmap"]      = "Viridis_r"
if "hm_cmap"       not in st.session_state: st.session_state["hm_cmap"]       = "RdBu_r"
if "selected_font" not in st.session_state: st.session_state["selected_font"] = "sans-serif"
if "lfc_t"          not in st.session_state: st.session_state["lfc_t"]          = 1.0
if "padj_t"         not in st.session_state: st.session_state["padj_t"]         = 0.05
if "deg_t"          not in st.session_state: st.session_state["deg_t"]          = (1.0, 0.05)


_ATAC_STATE_DEFAULTS = {
    "atac_input_mode": "count_matrix",
    "atac_counts_df": None,
    "atac_metadata": None,
    "atac_normalization": None,
    "atac_input_df": None,
    "atac_validated_df": None,
    "atac_validation_report": None,
    "atac_genome_build": "hg38",
    "atac_species": "Human",
    "atac_contrast": None,
    "atac_set_test": None,
    "atac_locus_tracks": None,
    "atac_mapping_settings": {"upstream": 2000, "downstream": 500, "max_distance": 100_000},
    "atac_peak_gene_edges": None,
    "atac_unmapped_peaks": None,
    "atac_results": None,
    "atac_qc_summary": None,
    "atac_uploaded_file_signature": None,
    "atac_input_provenance": None,
    "atac_user_mapping_signature": None,
    "atac_user_mapping_provenance": None,
    "atac_applied_user_mapping": None,
    "atac_reference_metadata": None,
    "integration_edge_results": None,
    "integration_gene_results": None,
    "integration_settings": None,
    "integration_summary": None,
    "integration_enrichment": None,
    "integration_tf_results": None,
    "integration_motif_results": None,
    "integration_motif_source": None,
    "integration_provenance": None,
}

for _atac_key, _atac_default in _ATAC_STATE_DEFAULTS.items():
    if _atac_key not in st.session_state:
        st.session_state[_atac_key] = (
            _atac_default.copy() if isinstance(_atac_default, (dict, list)) else _atac_default
        )


_DATA_RESULT_DEFAULTS = {
    "deg_results": None,
    "last_contrast": "",
    "rna_contrast": None,
    "batch_deg_results": {},
    "batch_deg_provenance": {},
    "batch_deg_failures": [],
    "enr_kegg": None,
    "enr_go": None,
    "gsea_results": None,
    "gsea_object": None,
    "tf_results": None,
    "tf_collectri": None,
    "tf_collectri_meta": None,
    "tf_dorothea": None,
    "ciber_results": None,
    "venn_deg_sets": None,
    "venn_v_sel": None,
    "venn_enr_kegg": None,
    "venn_enr_go": None,
    "ia_results": None,
    "ia_all_term_results": {},
    "ia_coef_names": [],
    "ia_lasso_genes": [],
    "custom_gene_list": [],
    "lfc_meta_matrix": None,
}


class TabHalt(BaseException):
    """Stops the rest of ONE tab's code (like st.stop) without blanking the tabs that follow it."""


import contextlib


@contextlib.contextmanager
def tab_guard():
    try:
        yield
    except TabHalt:
        pass


def short_error(error, limit=240):
    """One line of an exception for the user: no traceback, no multi-line library dump."""
    text = " ".join(str(error).split()) or type(error).__name__
    return text if len(text) <= limit else text[:limit - 1] + "…"


def reset_data_results():
    """Clear every result derived from a count matrix before replacing it."""
    for key, default in _DATA_RESULT_DEFAULTS.items():
        st.session_state[key] = default.copy() if isinstance(default, (dict, list)) else default
    st.session_state["analysis_log"] = []
    reset_integration_results()


def p7_reset_rna_input():
    """Candidate-only: do not reuse RNA input across identifier modes."""
    previous_log = list(st.session_state.get("analysis_log") or [])
    st.session_state["p7_previous_analysis_log"] = (
        list(st.session_state.get("p7_previous_analysis_log") or []) + previous_log
    )
    reset_data_results()
    for key in ("counts_df", "qc_filtered_df", "metadata", "last_validation_df", "rna_contrast", "gene_lengths"):
        st.session_state[key] = None
    st.session_state["sp"] = {}
    for key in ("conditions", "rna_input_files", "rna_id_mapping", "external_service_events", "multi_study_names", "rna_input_notes"):
        st.session_state[key] = []
    st.session_state["is_sample_data"] = False
    st.session_state["sample_duplicate_gene_rows_merged"] = 0
    st.session_state["p7_candidate_counts_df"] = None
    st.session_state["p7_candidate_upload_hash"] = None
    for key in list(st.session_state):
        if key == "n_extra_vars" or key.startswith(("gs_", "gn_", "extra_var_")):
            del st.session_state[key]


def reset_rna_input_for_mode_switch():
    """Single <-> Multi: the loaded RNA input belongs to the old mode, so drop all of it (results, matrix, groups)."""
    reset_data_results()
    for key in ("counts_df", "qc_filtered_df", "metadata", "last_validation_df", "rna_contrast", "gene_lengths"):
        st.session_state[key] = None
    st.session_state["sp"] = {}
    for key in ("conditions", "rna_input_files", "rna_id_mapping", "external_service_events", "multi_study_names", "rna_input_notes"):
        st.session_state[key] = []
    st.session_state["is_sample_data"] = False
    st.session_state["sample_duplicate_gene_rows_merged"] = 0
    for key in list(st.session_state):
        if key == "n_extra_vars" or key.startswith(("gs_", "gn_", "extra_var_")):
            del st.session_state[key]


def invalidate_tf_level2_results():
    """Clear the Level 2 TF results, and with them the Level 3 motif state (it needs Level 2), leaving Level 1 ORA alone.

    The Level 3 keys and the ``tf_level2`` / ``tf_level3`` provenance copies are cleared inline (no helper call) so that
    the function stays self-contained.
    """
    st.session_state["integration_tf_results"] = None
    st.session_state["integration_motif_source"] = None
    st.session_state["integration_motif_results"] = None
    provenance = st.session_state.get("integration_provenance")
    if isinstance(provenance, dict):
        st.session_state["integration_provenance"] = {
            key: value for key, value in provenance.items() if key not in ("tf_level2", "tf_level3")
        }


def reset_tf_integration_results():
    """Clear level-2/3 outputs (and the ORA results) after an upstream ATAC/RNA change."""
    invalidate_tf_level2_results()
    for key in ("integration_enrichment", "integration_tf_results", "integration_motif_results",
                "integration_motif_source"):
        st.session_state[key] = None


def reset_motif_results():
    """Clear only the Level 3 motif state (used by the render-time stale check; nothing else calls it)."""
    st.session_state["integration_motif_source"] = None
    st.session_state["integration_motif_results"] = None
    provenance = st.session_state.get("integration_provenance")
    if isinstance(provenance, dict):
        st.session_state["integration_provenance"] = {
            key: value for key, value in provenance.items() if key != "tf_level3"
        }


def reset_integration_results():
    """Clear every future level-1 integration output without deleting ATAC input."""
    if st.session_state.get("p7_partial_result") is not None:
        st.session_state["p7_partial_invalidated"] = True
    for key in ("integration_edge_results", "integration_gene_results", "integration_settings",
                "integration_summary", "integration_provenance", "p7_partial_result"):
        st.session_state[key] = None
    reset_tf_integration_results()


def reset_selected_rna_contrast():
    """Clear results tied to a previous RNA contrast without clearing input data."""
    st.session_state["deg_results"] = None
    st.session_state["last_contrast"] = ""
    reset_contrast_results()


def reset_peak_mapping_results():
    """Clear mapping outputs and all downstream integration outputs."""
    for key in ("atac_peak_gene_edges", "atac_unmapped_peaks", "atac_qc_summary", "atac_set_test", "atac_locus_tracks",
                "atac_applied_user_mapping", "atac_reference_metadata", "p7_reference_bytes", "p7_reference_hash",
                "p7_reference_id_map"):
        st.session_state[key] = None
    _report = st.session_state.get("atac_validation_report")
    if isinstance(_report, dict) and "user_mapping" in _report:
        st.session_state["atac_validation_report"] = {k: v for k, v in _report.items() if k != "user_mapping"}
    reset_integration_results()


def p7_reset_reference():
    reset_peak_mapping_results()
    st.session_state["p7_reference_bytes"] = None
    st.session_state["p7_reference_hash"] = None
    report = st.session_state.get("atac_validation_report")
    if isinstance(report, dict):
        report = dict(report)
        report.pop("user_mapping", None)
        st.session_state["atac_validation_report"] = report


def p7_switch_id_mode():
    """Keep DAR but invalidate mapping when changing identifier mode."""
    p7_reset_rna_input()
    p7_reset_reference()


def p7_reference_current():
    """Invalidate experimental mapping if its saved reference bytes diverge."""
    if not st.session_state.get("p7_id_mode", False) or st.session_state.get("atac_peak_gene_edges") is None:
        return True
    import hashlib
    reference = st.session_state.get("p7_reference_bytes")
    mapping = st.session_state.get("p7_reference_id_map")
    meta = st.session_state.get("atac_reference_metadata") or {}
    valid = (isinstance(meta, dict) and type(reference) is bytes and type(mapping) is bytes
             and hashlib.sha256(reference).hexdigest() == st.session_state.get("p7_reference_hash")
             and st.session_state.get("p7_reference_hash") == meta.get("derived_sha256")
             and hashlib.sha256(mapping).hexdigest() == meta.get("id_map_sha256"))
    if not valid:
        p7_reset_reference()
    return valid


def reset_atac_results():
    """Clear all results derived from ATAC input while preserving uploaded input state."""
    st.session_state["atac_validated_df"] = None
    st.session_state["atac_validation_report"] = None
    st.session_state["atac_results"] = None
    st.session_state["atac_contrast"] = None
    reset_peak_mapping_results()


def reset_atac_input():
    """Clear ATAC input and every result that depends on it."""
    for key in ("atac_counts_df", "atac_metadata", "atac_input_df", "atac_contrast",
                "atac_uploaded_file_signature", "atac_input_provenance",
                "atac_user_mapping_signature", "atac_user_mapping_provenance"):
        st.session_state[key] = None
    reset_atac_results()


def reset_atac_species_mapping():
    """Select the supported build for the explicitly selected species and clear mappings."""
    st.session_state["atac_genome_build"] = "hg38" if st.session_state["atac_species"] == "Human" else "mm10"
    reset_peak_mapping_results()


def has_data_results():
    """Return whether any analysis output is currently stored."""
    for key in _DATA_RESULT_DEFAULTS:
        value = st.session_state.get(key)
        if value is None:
            continue
        if isinstance(value, (dict, list, str)) and len(value) == 0:
            continue
        return True
    return False


def reset_contrast_results(clear_rna_contrast=True):
    """Clear outputs that depend on the currently selected DEG contrast."""
    for key in (
        "enr_kegg", "enr_go", "gsea_results", "gsea_object",
        "tf_results", "tf_collectri", "tf_collectri_meta", "tf_dorothea", "ciber_results",
        "custom_gene_list",
    ):
        st.session_state[key] = [] if key == "custom_gene_list" else None
    # Log lines of the results discarded above would otherwise describe tables that are no longer exported.
    discarded_actions = ("KEGG Run", "GO Run", "TF Activity", "Deconvolution")
    st.session_state["analysis_log"] = [
        entry for entry in st.session_state.get("analysis_log") or []
        if entry.get("action") not in discarded_actions
    ]
    if clear_rna_contrast:
        st.session_state["rna_contrast"] = None
    reset_integration_results()


def reset_threshold_dependent_results():
    """Clear cached selections/results whose gene membership uses DEG thresholds."""
    reset_contrast_results(clear_rna_contrast=False)
    for key in ("venn_deg_sets", "venn_v_sel", "venn_enr_kegg", "venn_enr_go"):
        st.session_state[key] = None


def opposite_orientation_contrasts(contrast_names):
    """Contrast keys '<test>_vs_<reference>' in which the same two group names (study prefix removed) appear in
    both orders; their log2FC have opposite meaning and must not be combined without flipping one."""
    pairs = {}
    for name in contrast_names:
        test, separator, reference = str(name).partition("_vs_")
        if not separator:
            continue
        strip = lambda text: re.sub(r"^\[[^\]]*\]\s*", "", text).strip()
        pairs.setdefault((strip(test), strip(reference)), []).append(name)
    return sorted(name for (test, reference), names in pairs.items() if (reference, test) in pairs
                  for name in names)


def bh_over_combined(p_values, eligible):
    """Benjamini-Hochberg over only the genes that were actually combined (a p-value and enough studies).

    Genes without a combined p-value must not count towards the number of tests; they would inflate every padj.
    """
    padj = pd.Series(np.nan, index=p_values.index, dtype=float)
    use = eligible.reindex(p_values.index).fillna(False).astype(bool) & p_values.notna()
    if use.any():
        padj[use] = multipletests(p_values[use], method="fdr_bh")[1]
    return padj


def download_button(label, data, file_name=None, mime=None, **kwargs):
    """st.download_button; CSV files get a UTF-8 BOM so Excel on Japanese Windows does not read them as Shift-JIS."""
    if str(file_name or "").lower().endswith(".csv") or mime == "text/csv":
        data = with_csv_bom(data)
    return st.download_button(label, data, file_name=file_name, mime=mime, **kwargs)


def download_figure_html(figure, file_stem, key, config=None):
    """Offer the figure as one self-contained HTML file whose hover, zoom and legend toggles work in any browser.

    The bytes are built only when the button is clicked (Streamlit accepts a callable), so a rerun does not pay for
    the roughly 5 MB plotly.js copy inside the file.  The file contains the plotted values.
    """
    return st.download_button(
        ui("📥 Download interactive figure (HTML)", lang, "📥 動く図をダウンロード（HTML）"),
        lambda: figure_html_bytes(figure, config), file_name=f"{file_stem}.html", mime="text/html", key=key,
        help=ui("A single file that opens in a browser. Hover and zoom work. It contains the plotted values.", lang,
                "ブラウザで開ける1つのファイルです。ホバーや拡大が使えます。図の数値が含まれます。"),
    )


def zip_entry_data(name, data):
    """ZIP entry content: text CSV entries carry the same BOM as the single-file downloads.

    Entries that are already bytes (the pinned reference ID map) are exact artifacts whose hash is recorded
    elsewhere, so they are written unchanged."""
    return with_csv_bom(data) if isinstance(data, str) and str(name).lower().endswith(".csv") else data


def log_analysis_replacing(action, details=""):
    """Log an action whose earlier entries no longer describe what is exported (only the latest run is)."""
    st.session_state["analysis_log"] = [entry for entry in st.session_state["analysis_log"] if entry["action"] != action]
    log_analysis(action, details)


def log_analysis(action, details=""):
    st.session_state["analysis_log"].append({"time": datetime.datetime.now().strftime("%H:%M:%S"), "action": action, "details": details})


def external_service_record(service, data_type, source=None):
    """Journal a lookup before execution; never discard it on input failure."""
    history = st.session_state["external_service_history"]
    event = {"event_id": len(history) + 1, "service": service, "data_type": data_type,
             "timestamp": datetime.datetime.now().astimezone().isoformat(),
             "source": dict(source) if source is not None else None,
             "input_outcome": "pending" if source is not None else "not_applicable",
             "lookup_outcome": "pending", "access": "pending", "requests": []}
    history.append(event)
    return event


@contextmanager
def service_input_attempt():
    """Reject uncommitted lookup associations even on st.stop or exceptions."""
    events = []
    try:
        yield events
    finally:
        for event in events:
            if event["input_outcome"] == "pending":
                event["input_outcome"] = "rejected"


def service_post(event, url, data):
    """Record every real HTTP attempt before sending, including failed chunks."""
    request = {"timestamp": datetime.datetime.now().astimezone().isoformat(),
               "outcome": "pending", "http_status": None}
    event["requests"].append(request)
    try:
        response = requests.post(url, data=data, timeout=30)
    except Exception as error:
        request.update(outcome="failed", error_type=type(error).__name__)
        raise
    request.update(http_status=response.status_code,
                   outcome="success" if response.status_code == 200 else "failed")
    return response, request


def service_lookup(event, cached_lookup, *args, **kwargs):
    """Keep cached results separate from actual requests in this session."""
    try:
        value, outcome = cached_lookup(*args, _event=event, **kwargs)
        event["lookup_outcome"] = outcome
        if outcome == "failed":
            cached_lookup.clear()          # a failed lookup must not be served from the cache when the user retries
        return value
    except Exception as error:
        event.update(lookup_outcome="failed", error_type=type(error).__name__)
        raise
    finally:
        event["access"] = "network" if event["requests"] else "cache"


def show_id_mapping_notice():
    """Persistent warning (it survives st.rerun) when online ID mapping left IDs unmapped."""
    for entry in st.session_state.get("rna_id_mapping") or []:
        if entry.get("method") != "mygene.info":
            continue
        total, matched = entry.get("unique_ids"), entry.get("matched_ids")
        if total and matched is not None and matched < total:
            st.warning(ui("Gene ID mapping matched {mapped} of {total} unique IDs in {name}; unmapped IDs were kept as they are, "
                          "so symbol-based steps (KEGG/GO, TF activity, integration) may find few genes. Check your connection and Load again.",
                          lang, mapped=matched, total=total, name=md_text(entry.get("file_name", ""))))


def get_string_network_img(gene_list, species_id, limit=30, flavor="confidence", *, event=None):
    """Fetch the existing STRING image while retaining the lookup's outcome."""
    if event is None:
        event = external_service_record("string-db.org", "gene list")
    return service_lookup(event, _cached_string_network_img, gene_list, species_id, limit, flavor)


def _is_valid_string_network_image(content):
    """Return whether a STRING response contains a structurally valid PNG.

    The STRING image endpoint is expected to return PNG data.  Checking the
    PNG chunk structure keeps a successful HTTP request distinct from a usable
    network image without adding an image-processing dependency.
    """
    if not isinstance(content, (bytes, bytearray)):
        return False
    data = bytes(content)
    signature = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(signature):
        return False

    offset = len(signature)
    saw_ihdr = False
    saw_idat = False
    while offset < len(data):
        if len(data) - offset < 12:
            return False
        chunk_length = int.from_bytes(data[offset:offset + 4], "big")
        chunk_type = data[offset + 4:offset + 8]
        chunk_end = offset + 12 + chunk_length
        if chunk_end > len(data):
            return False
        chunk_data = data[offset + 8:offset + 8 + chunk_length]
        expected_crc = int.from_bytes(data[offset + 8 + chunk_length:chunk_end], "big")
        if zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF != expected_crc:
            return False
        if not saw_ihdr:
            if chunk_type != b"IHDR" or chunk_length != 13:
                return False
            width = int.from_bytes(chunk_data[:4], "big")
            height = int.from_bytes(chunk_data[4:8], "big")
            if width == 0 or height == 0:
                return False
            saw_ihdr = True
        if chunk_type == b"IDAT":
            saw_idat = True
        if chunk_type == b"IEND":
            return saw_ihdr and saw_idat and chunk_length == 0 and chunk_end == len(data)
        offset = chunk_end
    return False


@st.cache_data(show_spinner=False, ttl=300)
def _cached_string_network_img(gene_list, species_id, limit, flavor, _event):
    url = "https://string-db.org/api/image/network"
    params = {
        "identifiers": "\r".join(gene_list[:limit]),
        "species": species_id,
        "add_white_nodes": 1,
        "network_flavor": flavor
    }
    try:
        res, _ = service_post(_event, url, params)
        if res.status_code != 200 or not _is_valid_string_network_image(res.content):
            return None, "failed"
        return res.content, "success"
    except requests.RequestException:
        return None, "failed"

# ═══════════════════════════════════════════
# 3. ANALYSIS HELPERS
# ═══════════════════════════════════════════
def run_online_mapping(id_list, species_id, *, event=None):
    """Map IDs with the existing cache, preserving request and lookup outcomes."""
    if event is None:
        event = external_service_record("mygene.info", "gene IDs")
    return service_lookup(event, _cached_online_mapping, id_list, species_id)


@st.cache_data(show_spinner=False, ttl=300)
def _cached_online_mapping(id_list, species_id, _event):
    mapped_dict = {}
    failed = False
    for i in range(0, len(id_list), 1000):
        chunk = id_list[i:i+1000]
        request = None
        try:
            res, request = service_post(_event, "https://mygene.info/v3/query", {'q':",".join(chunk),'scopes':'ensembl.gene,entrezgene,refseq,uniprot','species':species_id,'fields':'symbol'})
            if res.status_code == 200:
                payload = res.json()
                if not isinstance(payload, list):
                    raise ValueError("Mapping response must be a list.")
                for item in payload:
                    if (not isinstance(item, dict) or not isinstance(item.get("query"), str)
                            or item["query"] not in chunk
                            or ("symbol" in item and (not isinstance(item["symbol"], str) or not item["symbol"]))):
                        raise ValueError("Invalid mapping response entry.")
                    if 'symbol' in item and item['query'] not in mapped_dict:      # hits come best-first; keep the best
                        mapped_dict[item['query']] = item['symbol']
            else:
                failed = True
        except (requests.RequestException, ValueError, TypeError) as error:
            failed = True
            if request is not None:
                request.update(outcome="failed", error_type=type(error).__name__)
        if i + 1000 < len(id_list):
            time.sleep(0.3)
    if not failed and len(mapped_dict) == len(set(id_list)):
        outcome = "success"
    elif mapped_dict:
        outcome = "partial"
    else:
        outcome = "failed" if failed else "unmapped"
    return mapped_dict, outcome



def draw_upset_figure(memberships, figsize=(12, 6)):
    """UpSet figure for a list of per-gene group memberships, or None when fewer than two groups have members.

    ``subset_size="count"`` is required: genes sharing a membership (the normal case) otherwise raise
    "subset_size='auto' cannot be used for a Series with non-unique groups".  A single group has no
    intersections to draw and makes upsetplot fail inside ``from_memberships``.  ImportError propagates.
    """
    from upsetplot import from_memberships, UpSet
    import matplotlib.pyplot as plt

    if len({name for membership in memberships for name in membership}) < 2:
        return None
    fig = plt.figure(figsize=figsize)
    UpSet(from_memberships(memberships), subset_size="count", show_counts=True).plot(fig=fig)
    return fig


def normalize_counts(counts_df, method="log1p", gene_lengths=None):
    """Apply selected normalization to count matrix."""
    if counts_df is None or counts_df.empty:
        raise ValueError("No genes remain for normalization.")
    zero_library_samples = counts_df.columns[counts_df.sum(axis=0) <= 0].tolist()
    if zero_library_samples:
        raise ValueError(
            "Samples with zero total counts cannot be normalized: "
            + ", ".join(map(str, zero_library_samples))
        )
    if method == "log1p":
        # log1p(CPM): 可視化・探索的解析向けの簡便法。DEG解析には raw counts を用い、相関解析やPCAではデータによってVSTがより適切な場合があります。
        lib_size = counts_df.sum(axis=0)
        cpm = counts_df.div(lib_size, axis=1) * 1e6
        return np.log1p(cpm)
    elif method == "CPM":
        lib_size = counts_df.sum(axis=0)
        return (counts_df.div(lib_size, axis=1) * 1e6)
    elif method == "TPM":
        import streamlit as st

        def _tpm_unavailable():
            st.session_state["_tpm_fallback"] = True          # figures must say log1p(CPM), not TPM
            _lib = counts_df.sum(axis=0)
            return np.log1p(counts_df.div(_lib, axis=1) * 1e6)

        st.session_state["_tpm_fallback"] = False
        if gene_lengths is not None:
            try:
                gene_lengths = prepare_gene_lengths(gene_lengths)
            except ValueError as _length_error:
                st.error(ui("Invalid gene length data: {error}", lang, error=_length_error) + " "
                         + ui("Showing log1p(CPM) instead of TPM.", lang))
                return _tpm_unavailable()
            common_genes = counts_df.index.intersection(gene_lengths.index)

            if len(common_genes) == 0:
                st.error(ui("⛔ Gene IDs in counts data and gene length data do not match. TPM calculation was stopped.", lang))
                return _tpm_unavailable()

            # 遺伝子の欠落を検出して警告
            _n_total_genes = len(counts_df.index)
            _n_common = len(common_genes)
            _n_dropped = _n_total_genes - _n_common
            _drop_rate = _n_dropped / _n_total_genes if _n_total_genes > 0 else 0
            if _drop_rate >= 0.5:
                st.warning(ui("⚠️ TPM: Only {matched:,} / {total:,} genes matched gene-length data; {dropped:,} ({rate:.0%}) were excluded. Check that gene ID formats match.", lang,
                              matched=_n_common, total=_n_total_genes, dropped=_n_dropped, rate=_drop_rate))
            elif _n_dropped > 0:
                st.info(ui("ℹ️ TPM: Using {matched:,} / {total:,} genes ({dropped:,} excluded because length data were unavailable).", lang,
                           matched=_n_common, total=_n_total_genes, dropped=_n_dropped))

            c_df = counts_df.loc[common_genes]
            lengths_kb = gene_lengths.loc[common_genes] / 1000.0
            rpk = c_df.div(lengths_kb, axis=0)

            scaling_factor = rpk.sum(axis=0) / 1e6
            return rpk.div(scaling_factor, axis=1)

        else:
            st.error(ui("⛔ Gene length data is required for TPM calculation. Please provide gene length data in the Upload tab.", lang) + " "
                     + ui("Showing log1p(CPM) instead of TPM.", lang))
            return _tpm_unavailable()
    elif method == "VST":
        import streamlit as st
        # VST takes 20-30 s at 60,000 genes and every tab body runs on every rerun, so keep the last result for the
        # same matrix (content hash) instead of recomputing it for each widget click.
        _vst_key = (counts_df.shape, tuple(map(str, counts_df.columns)),
                    int(pd.util.hash_pandas_object(counts_df, index=True).sum()))
        _cached = st.session_state.get("_vst_cache")
        if _cached and _cached["key"] == _vst_key:
            st.session_state["_vst_fallback"] = _cached["fallback"]
            if _cached["fallback"]:
                st.warning(ui("⚠️ VST failed ({error}). Falling back to log1p(CPM). Check that PyDESeq2 is installed correctly.", lang,
                              error=_cached["error"]))
            return _cached["result"].copy()
        try:
            try:
                from pydeseq2.preprocessing import vst_fit_transform      # PyDESeq2 0.4.x
                _vst = pd.DataFrame(vst_fit_transform(counts_df.T.values), index=counts_df.columns,
                                    columns=counts_df.index).T
            except ImportError:                                           # PyDESeq2 0.5+: VST is a DeseqDataSet method
                from pydeseq2.dds import DeseqDataSet
                _vst_dds = DeseqDataSet(counts=counts_df.T,
                                        metadata=pd.DataFrame({"condition": ["all"] * counts_df.shape[1]}, index=counts_df.columns),
                                        design="~1", quiet=True)
                _vst_dds.vst(use_design=False)
                _vst = pd.DataFrame(_vst_dds.layers["vst_counts"], index=counts_df.columns, columns=counts_df.index).T
            st.session_state["_vst_fallback"] = False
            st.session_state["_vst_cache"] = {"key": _vst_key, "result": _vst, "fallback": False, "error": ""}
            return _vst
        except Exception as _vst_err:
            st.session_state["_vst_fallback"] = True          # the figures must not be labelled "VST" any more
            st.warning(ui("⚠️ VST failed ({error}). Falling back to log1p(CPM). Check that PyDESeq2 is installed correctly.", lang,
                          error=_vst_err))
            lib_size = counts_df.sum(axis=0)
            cpm = counts_df.div(lib_size, axis=1) * 1e6
            _fallback = np.log1p(cpm)
            st.session_state["_vst_cache"] = {"key": _vst_key, "result": _fallback, "fallback": True, "error": str(_vst_err)}
            return _fallback
    lib_size = counts_df.sum(axis=0)
    cpm = counts_df.div(lib_size, axis=1) * 1e6
    return np.log1p(cpm)


def round_estimated_counts(raw_df):
    """Round non-integer (estimated) counts, e.g. Salmon / RSEM / tximport output, to the nearest integer.

    Returns (frame, info).  ``info`` is None when nothing needed rounding, or when the table has missing,
    non-numeric, infinite or negative values (those keep failing in ``prepare_count_matrix`` with their own message).
    """
    numeric = raw_df.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or (values < 0).any():
        return raw_df, None
    distance = np.abs(values - np.rint(values))
    changed = distance > 1e-9
    if not changed.any():
        return raw_df, None
    rounded = pd.DataFrame(np.rint(values), index=raw_df.index, columns=raw_df.columns)
    return rounded, {"values_rounded": int(changed.sum()), "values_total": int(values.size),
                     "max_change": float(distance.max())}


def prepare_count_matrix(raw_df):
    """Validate raw count input without silently changing invalid values."""
    if raw_df is None or raw_df.empty or raw_df.shape[1] == 0:
        raise ValueError("The count matrix must contain at least one gene and one sample.")
    if raw_df.columns.duplicated().any():
        duplicates = raw_df.columns[raw_df.columns.duplicated()].astype(str).tolist()
        raise ValueError("Duplicate sample names: " + ", ".join(duplicates))
    if raw_df.index.isna().any() or (raw_df.index.astype(str).str.strip() == "").any():
        raise ValueError("Gene names must not be empty.")

    if any(dtype == bool for dtype in raw_df.dtypes):
        raise ValueError("Boolean (True/False) values are not valid counts.")
    raw_df = raw_df.copy()
    # Surrounding whitespace would make "g1" and " g1" different genes/samples.
    if raw_df.index.dtype == object:
        raw_df.index = [x.strip() if isinstance(x, str) else x for x in raw_df.index]
        # "é" typed as one code point vs "e" + combining accent look identical but would stay two genes.
        _is_text = pd.Series([isinstance(x, str) for x in raw_df.index], dtype=bool)
        if _is_text.any():
            _labels = pd.Series(list(raw_df.index), dtype=object)
            _labels[_is_text] = _labels[_is_text].str.normalize("NFC")
            raw_df.index = list(_labels)
    if raw_df.columns.dtype == object:
        raw_df.columns = [x.strip() if isinstance(x, str) else x for x in raw_df.columns]
    if raw_df.columns.duplicated().any():
        duplicates = raw_df.columns[raw_df.columns.duplicated()].astype(str).tolist()
        raise ValueError("Duplicate sample names: " + ", ".join(duplicates))
    numeric = raw_df.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        invalid_count = int(numeric.isna().sum().sum())
        raise ValueError(f"{invalid_count} missing or non-numeric count value(s) detected.")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Infinite count values are not allowed.")
    if (values < 0).any():
        raise ValueError(f"{int((values < 0).sum())} negative count value(s) detected.")
    if not np.allclose(values, np.rint(values), rtol=0, atol=1e-9):
        raise ValueError("Decimal values were detected. Raw integer counts are required. If these are estimated counts "
                         "(Salmon, RSEM, tximport), tick \"Round non-integer counts\" before loading a Single Study file, "
                         "or round them yourself and note how.")

    # 2**53 is the largest integer a float64 (what DESeq2 works in) holds exactly; real read counts are many orders
    # of magnitude below it.  Checking the column totals too stops int64 sums from wrapping around silently.
    if (values > 2.0 ** 53).any() or (values.sum(axis=0) > 2.0 ** 53).any():
        raise ValueError("Count values are too large to be raw read counts.")
    # Round before casting: a value such as 2.9999999999 passes the near-integer check and must become 3, not 2.
    counts_df = numeric.apply(lambda column: np.rint(column) if column.dtype.kind == "f" else column).astype(np.int64)
    if counts_df.index.duplicated().any():
        counts_df = counts_df.groupby(level=0, sort=False).sum()
    if counts_df.empty:
        raise ValueError("The count matrix contains no valid genes.")
    zero_library_samples = counts_df.columns[counts_df.sum(axis=0) <= 0].astype(str).tolist()
    if zero_library_samples:
        raise ValueError("Samples with zero total counts: " + ", ".join(zero_library_samples))
    return counts_df


# Rows an aligner/counter appends to a count table that are bookkeeping, not genes.  Keeping them would make
# them dominate every library size (CPM/TPM/PCA) and appear as "genes" in results.
_AGGREGATE_ROW_PATTERN = r"^(?:__(?:no_feature|ambiguous|too_low_aQual|not_aligned|alignment_not_unique)|N_(?:unmapped|multimapping|noFeature|ambiguous))$"
# featureCounts writes these annotation columns before the samples; "Length" is also common on its own.
_FEATURECOUNTS_ANNOTATION = ("chr", "start", "end", "strand")
_ANNOTATION_COLUMN_NAMES = ("length", "gene_length", "entrez", "entrezid", "ncbi_gene_id",
                            "gene_name", "gene_symbol", "symbol", "gene_biotype", "biotype", "gene_type", "description")


def annotation_columns_in(names):
    """Names of non-sample annotation columns (featureCounts Chr/Start/End/Strand/Length, a lone Length/Entrez)."""
    lowered = {str(name).strip().lower() for name in names}
    wanted = set(_ANNOTATION_COLUMN_NAMES)
    if all(key in lowered for key in _FEATURECOUNTS_ANNOTATION[:3]):
        wanted |= set(_FEATURECOUNTS_ANNOTATION)
    return [name for name in names if str(name).strip().lower() in wanted]


def leading_comment_lines(file_obj):
    """Number of leading '#' lines (featureCounts writes '# Program:featureCounts ...' before the header)."""
    file_obj.seek(0)
    count = 0
    while True:
        line = file_obj.readline()
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        if not line or not line.lstrip("\ufeff").startswith("#"):
            break
        count += 1
    file_obj.seek(0)
    return count


def clean_count_frame(frame):
    """Drop bookkeeping rows and annotation columns; return (frame, notes) with notes as (kind, [names])."""
    notes = []
    index_text = pd.Series([str(x).strip() for x in frame.index], index=frame.index)
    blank_rows = ((index_text == "") & frame.isna().all(axis=1)).to_numpy()      # ",,," lines an Excel export appends
    if blank_rows.any():
        frame, index_text = frame.loc[~blank_rows], index_text.loc[~blank_rows]
    bookkeeping = index_text.str.match(_AGGREGATE_ROW_PATTERN).to_numpy()
    if bookkeeping.any():
        notes.append(("aggregate_rows", index_text[bookkeeping].tolist()))
        frame = frame.loc[~bookkeeping]
    annotation = annotation_columns_in(frame.columns)
    if annotation:
        notes.append(("annotation_columns", [str(c) for c in annotation]))
        frame = frame.drop(columns=annotation)
    return frame, notes


def detect_count_separator(file_obj, file_name):
    """Separator of a count file: the one its extension implies, unless the header clearly uses another."""
    default = "\t" if str(file_name).lower().endswith((".tsv", ".txt")) else ","
    skip = leading_comment_lines(file_obj)
    file_obj.seek(0)
    header = ""
    for _ in range(skip + 1):
        line = file_obj.readline()
        header = line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line
    file_obj.seek(0)
    counts = {sep: header.count(sep) for sep in ("\t", ",", ";")}
    if counts[default] > 0:
        return default
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else default


def count_matrix_shape_note(counts_df):
    """A warning note when the matrix looks transposed (more samples than genes)."""
    genes, samples = counts_df.shape
    if samples > genes and samples > 20:
        return ("transposed", [str(genes), str(samples)])
    return None


def format_count_input_notes(notes, lang):
    """Readable lines for the notes produced while reading a count file."""
    lines = []
    for kind, items in notes:
        shown = ", ".join(items[:6]) + (" ..." if len(items) > 6 else "")
        if kind == "aggregate_rows":
            lines.append(ui("Removed {n} counter summary row(s) that are not genes ({names}); they would distort library sizes.", lang,
                            "遺伝子ではないカウンターの集計行を{n}行除外しました（{names}）。ライブラリサイズを歪めるためです。",
                            n=len(items), names=shown))
        elif kind == "annotation_columns":
            lines.append(ui("Ignored {n} annotation column(s) that are not samples ({names}).", lang,
                            "サンプルではない注釈列を{n}列無視しました（{names}）。",
                            n=len(items), names=shown))
        elif kind == "rounded_estimated_counts":
            lines.append(ui("Rounded {n} non-integer (estimated) count value(s) to the nearest integer (largest change {change}).", lang,
                            "小数の（推定）カウント値{n}個を最も近い整数に丸めました（最大の変化 {change}）。",
                            n=items[0], change=items[1]))
        elif kind == "transposed":
            lines.append(ui("The matrix has {genes} genes but {samples} samples. Samples should be columns and genes rows; the file may be transposed.", lang,
                            "遺伝子{genes}個に対してサンプルが{samples}個です。列がサンプル、行が遺伝子である必要があります。転置されている可能性があります。",
                            genes=items[0], samples=items[1]))
    return lines


def read_count_sample_names(file_obj, sep):
    """Read and validate only the header row of a count matrix."""
    skip = leading_comment_lines(file_obj)
    file_obj.seek(0)
    header = pd.read_csv(file_obj, sep=sep, header=None, nrows=1, dtype=str, keep_default_na=False, skiprows=skip)
    file_obj.seek(0)
    if header.shape[1] < 2:
        raise ValueError("The count matrix must contain a gene column and at least one sample column.")
    sample_names = header.iloc[0, 1:].fillna("").astype(str).str.strip()
    # Excel leaves empty trailing columns ("gene,s1,s2,"); they carry no data and are dropped when the rows are read.
    while len(sample_names) and sample_names.iloc[-1] == "":
        sample_names = sample_names.iloc[:-1]
    if (sample_names == "").any() or not len(sample_names):
        raise ValueError("Sample names must not be empty.")
    if sample_names.duplicated().any():
        duplicates = sample_names[sample_names.duplicated()].tolist()
        raise ValueError("Duplicate sample names: " + ", ".join(duplicates))
    names = sample_names.tolist()
    drop = set(map(str, annotation_columns_in(names)))
    return [name for name in names if name not in drop]


def friendly_file_error(error, lang):
    """A readable message for the errors pandas raises on unreadable uploads, or None for any other exception."""
    if isinstance(error, UnicodeDecodeError):
        return ui("The file is not UTF-8 text. Re-save it as a UTF-8 CSV/TSV file and upload it again.", lang,
                  "ファイルがUTF-8のテキストではありません。UTF-8のCSV/TSVで保存し直してアップロードしてください。")
    if isinstance(error, pd.errors.EmptyDataError):
        return ui("The file is empty.", lang, "ファイルが空です。")
    if isinstance(error, pd.errors.ParserError):
        return ui(f"The file could not be parsed (check the separator, quoting and that every row has the same number of fields): {error}", lang,
                  f"ファイルを解析できません（区切り文字・引用符・各行の列数を確認してください）: {error}")
    return None


def read_csv_text_index(file_obj, sep, header="infer", skiprows=0):
    """pd.read_csv with the first column kept as text and used as the index.

    ``index_col=0`` silently turns an all-numeric first column into numbers when its header cell is blank (which is
    what BRIM's own exports contain), so the column is read as text first and promoted afterwards.
    """
    frame = pd.read_csv(file_obj, sep=sep, header=header, converters={0: str}, skiprows=skiprows)
    if not isinstance(frame.index, pd.RangeIndex):
        # Data rows with more fields than the header: pandas promotes the surplus leading field(s) to an implicit
        # index and shifts every column, so the gene column would silently turn into a "sample".
        raise ValueError("Data rows have more fields than the header (check the separator, "
                         "decimal commas and quoting; a header without a gene-ID cell, as R write.table writes it, "
                         "needs an empty first header cell); the column layout does not match the header.")
    frame = frame.set_index(frame.columns[0])
    if isinstance(frame.index.name, str) and frame.index.name.startswith("Unnamed:"):
        frame.index.name = None
    return frame


def read_count_matrix_file(file_obj, sep):
    """Read a count file while preserving detection of duplicate sample headers."""
    names = read_count_sample_names(file_obj, sep)
    # Gene identifiers are read as text exactly as written: '0010', '1E3' or '1.0' must not become numbers.
    frame = read_csv_text_index(file_obj, sep, skiprows=leading_comment_lines(file_obj))
    file_obj.seek(0)
    # A data row with more fields than the header makes pandas shift the columns
    # (the gene column would silently become a "sample").  Reject that shape.
    empty_trailing = [c for c in frame.columns if str(c).startswith("Unnamed:") and frame[c].isna().all()]
    frame = frame.drop(columns=empty_trailing)
    frame_names = [str(c).strip() for c in frame.columns]
    annotation = set(map(str, annotation_columns_in(frame_names)))
    if [name for name in frame_names if name not in annotation] != names:
        raise ValueError("Data rows have more fields than the header (check the separator, "
                         "decimal commas and quoting); the column layout does not match the header.")
    frame, notes = clean_count_frame(frame)
    frame.attrs["input_notes"] = notes
    return frame


def prepare_gene_lengths(raw_lengths):
    """Validate gene lengths used for TPM; every value must be positive and finite."""
    if raw_lengths is None or len(raw_lengths) == 0:
        raise ValueError("Gene length data is empty.")
    raw_lengths = raw_lengths.copy()
    if raw_lengths.index.dtype == object:
        raw_lengths.index = [x.strip() if isinstance(x, str) else x for x in raw_lengths.index]
    if raw_lengths.index.duplicated().any():
        duplicates = raw_lengths.index[raw_lengths.index.duplicated()].astype(str).tolist()
        raise ValueError("Duplicate gene IDs: " + ", ".join(duplicates[:10]))
    if raw_lengths.index.isna().any() or (raw_lengths.index.astype(str).str.strip() == "").any():
        raise ValueError("Gene IDs must not be empty.")
    numeric = pd.to_numeric(raw_lengths, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError(f"{int(np.isnan(values).sum())} missing or non-numeric length value(s) detected.")
    if not np.isfinite(values).all():
        raise ValueError("Infinite gene lengths are not allowed.")
    if (values <= 0).any():
        raise ValueError(f"{int((values <= 0).sum())} zero or negative gene length value(s) detected.")
    return numeric.astype(float)


def select_length_column(frame):
    """The length column of a gene-length table: the only data column, or the one named like 'length'.

    Taking the first column blindly accepted a count matrix (or gene,start,end,length) as gene lengths.
    """
    if frame.shape[1] == 1:
        return frame.iloc[:, 0]
    named = [c for c in frame.columns if "length" in str(c).lower() or str(c).strip().lower() in ("len", "gene_len", "bp")]
    if len(named) == 1:
        return frame[named[0]]
    raise ValueError("the file has several data columns; keep one column named 'length' (gene ID in the first column) "
                     "- this looks like a different kind of file")


def read_gene_length_frame(file_obj, sep):
    """Read a gene-length file with or without a header; raise ValueError on unreadable input."""
    file_obj.seek(0)
    first = pd.read_csv(file_obj, sep=sep, nrows=1, header=None)
    file_obj.seek(0)
    first_val = first.iloc[0, 1] if first.shape[1] >= 2 else None
    try:
        float(first_val)
        has_header = False
    except (ValueError, TypeError):
        has_header = True
    frame = read_csv_text_index(file_obj, sep, header=0 if has_header else None)
    file_obj.seek(0)
    return frame


def active_counts_df():
    """Return filtered counts when present, without truth-testing a DataFrame."""
    filtered = st.session_state.get("qc_filtered_df")
    return filtered if filtered is not None else st.session_state.get("counts_df")

# ── 共通遺伝子リスト（Single / Multi Study 両方で使用） ──────────────
_IMMUNE_GENES = [
    "Tnf","Il6","Il1b","Il10","Il4","Il13","Ifng","Tgfb1","Ccl2","Ccl5",
    "Cxcl1","Cxcl10","Stat1","Stat3","Stat6","Nfkb1","Irf3","Irf7","Tlr4","Myd88",
    "Cd4","Cd8a","Foxp3","Gata3","Tbx21","Rorc","Il17a","Il22","Il33","Il25",
    "Tslp","Il31","Il5","Csf2","Vegfa","Mmp9","Mmp2","Timp1","Col1a1","Col3a1",
    "Fn1","Vim","Cdh1","Ocln","Cldn1","Krt1","Krt10","Flg","Lor","Ivl"
]
_BARRIER_GENES = [
    "Flg","Lce1a","Lce1b","Lce2a","Krt2","Krt5","Krt14","Krt16",
    "Dsg1","Dsg3","Dsp","Pkp1","Gja1","Aqp3","Smpd1","Cers3","Elovl4","Fa2h",
    "Abca12","Cldn4","Cldn7","Cldn11","Tjp1","Ocln","Cdh2","Itgb4","Itga6",
    "Lamb3","Lamc2","Lama3"
]
_SIGNAL_GENES = [
    "Egfr","Erbb2","Fgfr1","Pdgfra","Igf1r","Insr","Met",
    "Akt1","Akt2","Pten","Mtor","Mapk1","Mapk3","Mapk8","Mapk14","Mapk9",
    "Pik3ca","Pik3r1","Kras","Hras","Nras","Braf","Raf1","Map2k1",
    "Jak1","Jak2","Tyk2","Socs1","Socs3","Ptpn11","Grb2","Sos1","Shc1",
    "Plcg1","Prkca","Prkcb","Prkcd","Calm1","Camk2a","Creb1","Jun","Fos",
    "Myc","Tp53","Rb1","Cdkn1a","Cdkn2a","Bcl2","Bax"
]
_EXTRA_GENES = [f"Gene{str(i).zfill(3)}" for i in range(1, 371)]
_ALL_GENES = _IMMUNE_GENES + _BARRIER_GENES + _SIGNAL_GENES + _EXTRA_GENES  # 計500遺伝子

@st.cache_data(show_spinner=False)
def generate_sample_data():
    try:
        counts_df = pd.read_csv(
            os.path.join(os.path.dirname(__file__), "sample_data/single_study_counts.csv"),
            index_col=0
        )
        metadata = pd.read_csv(
            os.path.join(os.path.dirname(__file__), "sample_data/single_study_metadata.csv"),
            index_col=0
        )
        return counts_df, metadata
    except FileNotFoundError:
        np.random.seed(42)
        genes = _ALL_GENES  # 500遺伝子・Gene Symbol直接使用
        n_genes = len(genes)
        samples = [f"Ctrl_{i}" for i in range(1,5)] + \
                  [f"TrtA_{i}" for i in range(1,5)] + \
                  [f"TrtB_{i}" for i in range(1,5)]  # 12サンプル・3群各4
        
        base_expr = np.random.negative_binomial(n=20, p=0.05, size=(n_genes, 12)).astype(float)
        
        # TrtA: 免疫系遺伝子25〜49をup（index 25-49）
        base_expr[25:50, 4:8] = base_expr[25:50, 4:8] * np.random.uniform(3.0, 8.0, size=(25, 4))
        # TrtA: 免疫系遺伝子0〜24をdown
        base_expr[0:25, 4:8]  = base_expr[0:25, 4:8]  * np.random.uniform(0.1, 0.4, size=(25, 4))
        # TrtB: 免疫系遺伝子0〜49をup
        base_expr[0:50, 8:12] = base_expr[0:50, 8:12] * np.random.uniform(2.0, 5.0, size=(50, 4))
        # TrtB: バリア遺伝子50〜79をdown
        base_expr[50:80, 8:12] = base_expr[50:80, 8:12] * np.random.uniform(0.1, 0.4, size=(30, 4))
        # TrtA: シグナル遺伝子80〜129をup
        base_expr[80:130, 4:8] = base_expr[80:130, 4:8] * np.random.uniform(4.0, 10.0, size=(50, 4))
        
        base_expr = np.clip(base_expr, 0, None).astype(int)
        counts_df = pd.DataFrame(base_expr, index=genes, columns=samples)
        meta_dict = {s: ("Control" if "Ctrl" in s else ("Treatment_A" if "TrtA" in s else "Treatment_B")) for s in samples}
        metadata = pd.DataFrame.from_dict(meta_dict, orient="index", columns=["condition"])
        return counts_df, metadata


@st.cache_data(show_spinner=False)
def generate_multi_study_sample_data():
    try:
        base_path = os.path.dirname(__file__)
        pdf_a = pd.read_csv(os.path.join(base_path, "sample_data/multi_study_atopic_counts.csv"), index_col=0)
        meta_a = pd.read_csv(os.path.join(base_path, "sample_data/multi_study_atopic_metadata.csv"), index_col=0)
        pdf_p = pd.read_csv(os.path.join(base_path, "sample_data/multi_study_psoriasis_counts.csv"), index_col=0)
        meta_p = pd.read_csv(os.path.join(base_path, "sample_data/multi_study_psoriasis_metadata.csv"), index_col=0)
        pdf_e = pd.read_csv(os.path.join(base_path, "sample_data/multi_study_aew_counts.csv"), index_col=0)
        meta_e = pd.read_csv(os.path.join(base_path, "sample_data/multi_study_aew_metadata.csv"), index_col=0)
        
        return {
            "Atopic": {"counts": pdf_a, "metadata": meta_a},
            "Psoriasis": {"counts": pdf_p, "metadata": meta_p},
            "AEW": {"counts": pdf_e, "metadata": meta_e}
        }
    except FileNotFoundError:
        np.random.seed(123)
        genes = _ALL_GENES  # 500遺伝子・全Study共通
        n_genes = len(genes)

        def _idx(name):
            try: return genes.index(name)
            except ValueError: return None

        result = {}

        # ── Study 1: Atopic ──────────────────────────────────────────
        sA = [f"Atopic_Ctrl_{i}" for i in range(1,4)] + [f"Atopic_Disease_{i}" for i in range(1,4)]
        exA = np.random.negative_binomial(n=20, p=0.05, size=(n_genes, 6)).astype(float)
        for g in ["Il4","Il13","Il5","Il33","Tslp","Il31"]:
            idx = _idx(g)
            if idx is not None: exA[idx, 3:6] *= np.random.uniform(5.0, 10.0, size=3)
        for g in ["Flg","Lor","Ivl","Krt1","Krt10","Cldn1","Ocln"]:
            idx = _idx(g)
            if idx is not None: exA[idx, 3:6] *= np.random.uniform(0.1, 0.3, size=3)
        for g in ["Tnf","Il6","Stat3","Nfkb1"]:
            idx = _idx(g)
            if idx is not None: exA[idx, 3:6] *= np.random.uniform(2.0, 4.0, size=3)
        exA = np.clip(exA, 0, None).astype(int)
        cdfA = pd.DataFrame(exA, index=genes, columns=sA)
        metaA = pd.DataFrame(
            {"condition": ["Control"]*3 + ["Atopic_Disease"]*3, "batch": "Atopic"},
            index=sA
        )
        result["Atopic"] = {"counts": cdfA, "metadata": metaA}

        # ── Study 2: Psoriasis ───────────────────────────────────────
        sP = [f"Psori_Ctrl_{i}" for i in range(1,4)] + [f"Psori_Disease_{i}" for i in range(1,4)]
        exP = np.random.negative_binomial(n=20, p=0.05, size=(n_genes, 6)).astype(float)
        for g in ["Il17a","Il22","Tnf","Il6","Cxcl1","Cxcl10"]:
            idx = _idx(g)
            if idx is not None: exP[idx, 3:6] *= np.random.uniform(5.0, 10.0, size=3)
        for g in ["Flg","Lor","Krt1"]:
            idx = _idx(g)
            if idx is not None: exP[idx, 3:6] *= np.random.uniform(0.2, 0.4, size=3)
        for g in ["Stat1","Stat3","Nfkb1","Irf3"]:
            idx = _idx(g)
            if idx is not None: exP[idx, 3:6] *= np.random.uniform(3.0, 6.0, size=3)
        exP = np.clip(exP, 0, None).astype(int)
        cdfP = pd.DataFrame(exP, index=genes, columns=sP)
        metaP = pd.DataFrame(
            {"condition": ["Control"]*3 + ["Psoriasis_Disease"]*3, "batch": "Psoriasis"},
            index=sP
        )
        result["Psoriasis"] = {"counts": cdfP, "metadata": metaP}

        # ── Study 3: AEW ─────────────────────────────────────────────
        sE = [f"AEW_Ctrl_{i}" for i in range(1,4)] + [f"AEW_Treated_{i}" for i in range(1,4)]
        exE = np.random.negative_binomial(n=20, p=0.05, size=(n_genes, 6)).astype(float)
        for g in ["Flg","Lor","Ivl","Cldn1","Ocln","Krt1","Krt10","Dsg1"]:
            idx = _idx(g)
            if idx is not None: exE[idx, 3:6] *= np.random.uniform(0.1, 0.3, size=3)
        for g in ["Il4","Il33","Tslp","Tnf","Il6"]:
            idx = _idx(g)
            if idx is not None: exE[idx, 3:6] *= np.random.uniform(2.0, 5.0, size=3)
        for g in ["Cers3","Elovl4","Abca12","Aqp3"]:
            idx = _idx(g)
            if idx is not None: exE[idx, 3:6] *= np.random.uniform(0.2, 0.5, size=3)
        exE = np.clip(exE, 0, None).astype(int)
        cdfE = pd.DataFrame(exE, index=genes, columns=sE)
        metaE = pd.DataFrame(
            {"condition": ["Control"]*3 + ["AEW_Treated"]*3, "batch": "AEW"},
            index=sE
        )
        result["AEW"] = {"counts": cdfE, "metadata": metaE}

        return result

def safe_n_cpus(n_cpus):
    """Clamp the worker count: joblib/loky hangs on Windows above 61 workers, and 0 is not a valid count."""
    limit = 61 if os.name == "nt" else 1024
    try:
        value = int(n_cpus)
    except (TypeError, ValueError):
        value = 1
    return max(1, min(value, limit))


def run_deg(counts_df, metadata, ref_condition, test_condition, n_cpus=1):
    n_cpus = safe_n_cpus(n_cpus)
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    # A contrast must be fitted only from its two selected groups.  This is
    # especially important in multi-study mode, where unrelated studies must
    # not enter a within-study dispersion model without a batch term.
    contrast_metadata = metadata.loc[
        metadata["condition"].isin([ref_condition, test_condition])
    ].copy()
    if contrast_metadata["condition"].nunique() != 2:
        raise ValueError("Both contrast groups must be present in metadata.")
    if len(contrast_metadata) <= 2:
        raise ValueError("Both groups have only one sample; dispersion cannot be estimated. Add biological replicates.")
    group_counts = contrast_metadata["condition"].value_counts()
    missing_samples = contrast_metadata.index.difference(counts_df.columns)
    if len(missing_samples):
        raise ValueError("Metadata samples missing from count matrix: " + ", ".join(map(str, missing_samples)))
    count_matrix = counts_df.loc[:, contrast_metadata.index].T

    dds = DeseqDataSet(
        counts=count_matrix,
        metadata=contrast_metadata,
        design="~condition",
        refit_cooks=True,
        n_cpus=n_cpus
    )
    dds.deseq2()

    stat_res = DeseqStats(
        dds,
        contrast=["condition", test_condition, ref_condition],
        n_cpus=n_cpus
    )
    stat_res.summary()
    res = stat_res.results_df.copy()
    res["padj_is_na"] = res["padj"].isna()
    res["lfc_is_na"] = res["log2FoldChange"].isna()
    res["padj"] = res["padj"].fillna(1.0)
    res["log2FoldChange"] = res["log2FoldChange"].fillna(0.0)
    res["stat"] = res["stat"].fillna(0.0)
    result = res.sort_values("padj")
    result.attrs["samples_by_condition"] = {str(group): int(group_counts[group]) for group in (ref_condition, test_condition)}
    minimum_n = min(group_counts[ref_condition], group_counts[test_condition])
    if minimum_n == 1:
        result.attrs["warnings"] = ["At least one group has n=1; its within-group variability cannot be assessed. At least 3 independent biological samples per group are recommended. Sample counts reflect assigned columns, not proven independence. / 1検体の群では群内のばらつきを評価できません。各群3検体以上を推奨します。列数は生物学的独立性を保証しません。"]
    elif minimum_n == 2:
        result.attrs["warnings"] = ["At least one group has n=2; estimates are uncertain. At least 3 independent biological samples per group are recommended. Sample counts reflect assigned columns, not proven independence. / 2検体の群では推定が不安定になり得ます。各群3検体以上を推奨します。列数は生物学的独立性を保証しません。"]
    else:
        result.attrs["warnings"] = []
    return result

# ═══════════════════════════════════════════
# 4. PLOTTING & EXPORT HELPERS
# ═══════════════════════════════════════════
def _drop_untested_rows(df, columns):
    """Drop rows whose NA flags mark placeholder values (padj=1, LFC=0) rather than tested results."""
    mask = pd.Series(False, index=df.index)
    for column in columns:
        if column in df.columns:
            mask |= df[column].fillna(False).astype(bool)
    return df.loc[~mask]


def plot_volcano_plotly(df, padj_th, lfc_th, up_c, down_c, template='plotly_white', font="sans-serif", highlight_gene=None, font_size=12):
    df_plot = _drop_untested_rows(df, ("padj_is_na", "lfc_is_na")).copy()
    df_plot['-log10(padj)'] = -np.log10(df_plot['padj'].replace(0, 1e-300))
    df_plot['Status'] = 'NS'
    df_plot.loc[up_mask(df_plot, padj_th, lfc_th), 'Status'] = 'Up'
    df_plot.loc[down_mask(df_plot, padj_th, lfc_th), 'Status'] = 'Down'
    df_plot = df_plot.reset_index()
    gene_col = df_plot.columns[0]
    fig = px.scatter(df_plot, x='log2FoldChange', y='-log10(padj)', color='Status', 
                     hover_name=gene_col, color_discrete_map={'Up': up_c, 'Down': down_c, 'NS': '#7f8c8d'}, 
                     template=template, title="Volcano Plot")
    fig.add_hline(y=-np.log10(padj_th), line_dash="dash", line_color="gray")
    fig.add_vline(x=lfc_th, line_dash="dash", line_color="gray")
    fig.add_vline(x=-lfc_th, line_dash="dash", line_color="gray")

    if highlight_gene and highlight_gene in df_plot[gene_col].values:
        h_df = df_plot[df_plot[gene_col] == highlight_gene]
        fig.add_trace(go.Scatter(
            x=h_df['log2FoldChange'], y=h_df['-log10(padj)'],
            mode='markers+text',
            marker=dict(color='yellow', size=15, symbol='star', line=dict(width=2, color='black')),
            text=[highlight_gene], textposition="top center",
            name="Highlighted"
        ))

    fig.update_layout(font=dict(family=font, size=font_size))
    return fig

def plot_ma_plotly(df, padj_th, lfc_th=1.0, up_c="#E64B35", down_c="#4DBBD5", template='plotly_white', font="sans-serif", highlight_gene=None, font_size=12):
    df_plot = _drop_untested_rows(df, ("lfc_is_na",)).copy().reset_index()
    gene_col = df_plot.columns[0]
    df_plot['Status'] = 'NS'
    df_plot.loc[up_mask(df_plot, padj_th, lfc_th), 'Status'] = 'Up'
    df_plot.loc[down_mask(df_plot, padj_th, lfc_th), 'Status'] = 'Down'
    fig = px.scatter(df_plot, x='baseMean', y='log2FoldChange', color='Status', 
                     hover_name=gene_col, log_x=True,
                     color_discrete_map={'Up': up_c, 'Down': down_c, 'NS': '#7f8c8d'}, 
                     template=template, title="MA Plot")
    fig.add_hline(y=0, line_dash="dash", line_color="gray")

    if highlight_gene and highlight_gene in df_plot[gene_col].values:
        h_df = df_plot[df_plot[gene_col] == highlight_gene]
        fig.add_trace(go.Scatter(
            x=h_df['baseMean'], y=h_df['log2FoldChange'],
            mode='markers+text',
            marker=dict(color='yellow', size=15, symbol='star', line=dict(width=2, color='black')),
            text=[highlight_gene], textposition="top center",
            name="Highlighted"
        ))

    fig.update_layout(font=dict(family=font, size=font_size))
    return fig

def plot_pca_plotly(pca_df, explained_var, cond_colors, template='plotly_white', font="sans-serif", font_size=12):
    df_plot = pca_df.reset_index()
    sample_col = df_plot.columns[0]
    fig = px.scatter(df_plot, x='PC1', y='PC2', color='condition', 
                     hover_name=sample_col, text=sample_col, 
                     color_discrete_map=cond_colors, 
                     labels={'PC1': f'PC1 ({explained_var[0]:.1%})', 'PC2': f'PC2 ({explained_var[1]:.1%})'}, 
                     template=template, title="PCA Plot")
    fig.update_traces(marker=dict(size=12, line=dict(width=1, color='DarkSlateGrey')), textposition='top center')
    fig.update_layout(font=dict(family=font, size=font_size))
    return fig


def fit_qc_pca(log_cpm_by_gene: pd.DataFrame) -> tuple[PCA, np.ndarray]:
    """Fit the two-component QC PCA without treating gene labels as feature names.

    Count matrices may legitimately contain repeated gene symbols.  Those rows
    remain separate PCA features; converting to a NumPy array only prevents
    scikit-learn from rejecting duplicate DataFrame column labels after the
    sample-by-gene transpose.
    """
    pca = PCA(n_components=2)
    return pca, pca.fit_transform(log_cpm_by_gene.T.to_numpy())

def plot_corr_heatmap_plotly(df, template='plotly_white', font="sans-serif", font_size=12):
    corr = df.corr()
    fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r', 
                    template=template, title="Sample Correlation Heatmap")
    fig.update_layout(font=dict(family=font, size=font_size))
    return fig

def plot_enrich_dot_plotly(df, title, template='plotly_white', font="sans-serif", font_size=12):
    """Plotly Dot Plot for Enrichr (KEGG/GO) results."""
    df_plot = df.copy()
    try:
        df_plot['Count'] = df_plot['Overlap'].apply(lambda x: int(x.split('/')[0]) if isinstance(x, str) else 0)
    except (AttributeError, TypeError, ValueError):
        df_plot['Count'] = 10
    
    fig = px.scatter(df_plot, x='Combined Score', y='Term', size='Count', color='Adjusted P-value',
                     hover_data=['Adjusted P-value', 'Overlap'],
                     title=title, template=template, color_continuous_scale=st.session_state.get("enr_cmap", "Viridis_r"))
    fig.update_layout(yaxis={'categoryorder':'total ascending', 'title': ''}, font=dict(family=font, size=font_size))
    return fig

def plot_gsea_bar_plotly(df, title, template='plotly_white', font="sans-serif", font_size=12):
    """Plotly Bar Plot for GSEA results (NES)."""
    fig = px.bar(df, x='NES', y='Term', orientation='h', title=title,
                 color='FDR q-val', color_continuous_scale=st.session_state.get("enr_cmap", "Viridis_r"), template=template)
    fig.update_layout(yaxis={'categoryorder':'total ascending', 'title': ''}, font=dict(family=font, size=font_size))
    return fig

def plot_gsea_dot_plotly(df, title, template='plotly_white', font="sans-serif", font_size=12):
    """Plotly Dot Plot for GSEA results (NES)."""
    df_plot = df.copy()
    try:
        if 'Tag %' in df_plot.columns:
            def _tag_percent(x):
                if isinstance(x, str):
                    if "/" in x:
                        hits, total = x.split("/", 1)
                        return 100.0 * float(hits) / float(total)
                    return float(x.replace('%', ''))
                return x
            df_plot['Size'] = df_plot['Tag %'].apply(_tag_percent)
        else:
            df_plot['Size'] = 10
    except (AttributeError, TypeError, ValueError):
        df_plot['Size'] = 10
        
    fig = px.scatter(df_plot, x='NES', y='Term', size='Size', color='FDR q-val',
                     hover_data=['FDR q-val', 'NOM p-val'],
                     title=title, template=template, color_continuous_scale=st.session_state.get("enr_cmap", "Viridis_r"))
    fig.update_layout(yaxis={'categoryorder':'total ascending', 'title': ''}, font=dict(family=font, size=font_size))
    return fig

def build_analysis_notebook():
    """Markdown notebook of the analysis log, or None when nothing was logged."""
    if not st.session_state["analysis_log"]:
        return None
    nb_md = "# Analysis Notebook\n\n"
    for entry in st.session_state["analysis_log"]:
        nb_md += f"### [{entry['time']}] {md_text(entry['action'])}\n{md_text(entry['details'])}\n\n"
    return nb_md


def collect_all_results():
    """Collect existing result files plus one shared provenance document."""
    files = {}
    if p7_reference_current() and st.session_state.get("p7_id_mode", False) and st.session_state.get("atac_peak_gene_edges") is not None:
        files["ATAC/reference_id_map.csv"] = st.session_state["p7_reference_id_map"]
    partial = p7_current_partial()
    if partial is not None:
        files["Partial_Comparison/gene_comparison.csv"] = partial["csv"]
        files["Partial_Comparison/provenance.json"] = partial["provenance_json"]
    inputs = {"rna": None, "atac": None}
    settings = {
        "app_version": APP_VERSION,
        "species": st.session_state.get("sp", {}).get("org", "unknown"),
        "genome_build": None,
        "rna": None,
        "atac": None,
    }
    counts = {"rna": None, "atac": None}
    if st.session_state["counts_df"] is not None:
        files["0.1_Raw_Counts.csv"] = st.session_state["counts_df"].pipe(csv_safe).to_csv(lineterminator="\n")
    _rna_sample_meta = st.session_state.get("metadata")
    if st.session_state["counts_df"] is not None and _rna_sample_meta is not None and len(_rna_sample_meta):
        _listed = _rna_sample_meta.loc[_rna_sample_meta.index.isin(st.session_state["counts_df"].columns)]
        files["0.3_RNA_Sample_Conditions.csv"] = _listed.rename_axis("sample").pipe(csv_safe).to_csv(lineterminator="\n")
    if st.session_state.get("qc_filtered_df") is not None:
        files["0.2_QC_Filtered_Counts.csv"] = st.session_state["qc_filtered_df"].pipe(csv_safe).to_csv(lineterminator="\n")
    if st.session_state["deg_results"] is not None:
        files["1.1_DEG_Results.csv"] = st.session_state["deg_results"].pipe(csv_safe).to_csv(lineterminator="\n")
    batch_details = []
    for index, (contrast, result) in enumerate(sorted(st.session_state.get("batch_deg_results", {}).items()), 1):
        file_name = f"Batch_DEG/contrast_{index:03}.csv"
        files[file_name] = result.pipe(csv_safe).to_csv(lineterminator="\n")
        batch_details.append({"contrast": str(contrast), "result_file": file_name,
                              "samples_by_condition": result.attrs.get("samples_by_condition"),
                              "warnings": result.attrs.get("warnings", [])})
    if st.session_state.get("tf_collectri") is not None:
        files["2.1_TF_CollecTRI.csv"] = st.session_state["tf_collectri"].pipe(csv_safe).to_csv(lineterminator="\n")
    if st.session_state.get("tf_dorothea") is not None:
        files["2.2_TF_DoRothEA.csv"] = st.session_state["tf_dorothea"].pipe(csv_safe).to_csv(lineterminator="\n")
    if st.session_state.get("ciber_results") is not None:
        files["3.1_Immune_Deconvolution.csv"] = st.session_state["ciber_results"].pipe(csv_safe).to_csv(lineterminator="\n")
        
    _notebook = build_analysis_notebook()
    if _notebook is not None:
        files["Analysis_Notebook.md"] = _notebook
    if st.session_state["deg_results"] is not None:
        matrix, rna_counts = brim_provenance.describe_rna_data(
            files["0.1_Raw_Counts.csv"], st.session_state["deg_results"],
            st.session_state.get("metadata"),
        )
        rna_counts["qc_genes"] = (
            len(st.session_state["qc_filtered_df"])
            if st.session_state.get("qc_filtered_df") is not None else None
        )
        inputs["rna"] = {"source_mode": "count_matrix", "count_matrix": matrix,
                         "source_files": st.session_state["rna_input_files"],
                         "is_sample_data": st.session_state.get("is_sample_data", False)}
        if st.session_state.get("is_sample_data") and st.session_state.get("upload_mode") == "single":
            inputs["rna"]["sample_data_preprocessing"] = {
                "duplicate_gene_rows_merged": st.session_state.get("sample_duplicate_gene_rows_merged", 0),
                "duplicate_gene_aggregation": "sum by gene symbol",
            }
        if (not st.session_state.get("is_sample_data") and st.session_state.get("upload_mode") in ("single", "multi")
                and st.session_state.get("sample_duplicate_gene_rows_merged", 0)):
            inputs["rna"]["duplicate_gene_rows_merged"] = st.session_state["sample_duplicate_gene_rows_merged"]
            inputs["rna"]["duplicate_gene_aggregation"] = "sum by gene identifier"
        _filter_applied = bool(st.session_state.get("filter_enable", False)) and st.session_state.get("upload_mode") != "multi"
        settings["rna"] = {
            "lfc_threshold": st.session_state.get("lfc_t", 1.0),
            "padj_threshold": st.session_state.get("padj_t", 0.05),
            "normalization": st.session_state.get("norm_method", "log1p"),  # display/QC setting only
            "deg_normalization": "DESeq2 median-of-ratios size factors on raw counts (independent of the display setting)",
            "low_count_filtering": {
                # The low-count filter is applied only in single-study mode; unused widget values are not reported.
                "enabled": _filter_applied,
                "min_count": st.session_state.get("filter_min_count", 10) if _filter_applied else None,
                "min_samples": st.session_state.get("filter_min_samples", 2) if _filter_applied else None,
            },
            "contrast": st.session_state.get("last_contrast", ""),
            "structured_contrast": st.session_state.get("rna_contrast"),
            "analysis_log": st.session_state.get("analysis_log", []),
            "gene_id_mapping": st.session_state["rna_id_mapping"],
            "log2fc_inverted": False,
        }
        counts["rna"] = rna_counts
        settings["rna"]["analysis_samples_by_condition"] = st.session_state["deg_results"].attrs.get("samples_by_condition")
        settings["rna"]["sample_size_warnings"] = st.session_state["deg_results"].attrs.get("warnings", [])
    if batch_details:
        if settings["rna"] is None:
            # Batch-only run (no single contrast): still record the thresholds and normalization used.
            settings["rna"] = {
                "lfc_threshold": st.session_state.get("lfc_t", 1.0),
                "padj_threshold": st.session_state.get("padj_t", 0.05),
                "normalization": st.session_state.get("norm_method", "log1p"),
                "deg_normalization": "DESeq2 median-of-ratios size factors on raw counts (independent of the display setting)",
                "analysis_log": st.session_state.get("analysis_log", []),
                "log2fc_inverted": False,
            }
        settings["rna"]["batch_contrasts"] = batch_details
    if st.session_state.get("batch_deg_failures") and settings["rna"] is not None:
        settings["rna"]["batch_failed_contrasts"] = list(st.session_state["batch_deg_failures"])
    if inputs["rna"] is None and "0.1_Raw_Counts.csv" in files:
        inputs["rna"] = {
            "source_mode": "count_matrix",
            "count_matrix": {"file_name": "0.1_Raw_Counts.csv",
                             "sha256": brim_provenance.file_checksum(csv_file_bytes(files["0.1_Raw_Counts.csv"])),
                             "representation": "BRIM exported count matrix (UTF-8 CSV), after input preparation"},
            "source_files": st.session_state["rna_input_files"],
            "is_sample_data": st.session_state.get("is_sample_data", False),
        }
    atac_results = st.session_state.get("atac_results")
    if atac_results is not None:
        _atac_sample_meta = st.session_state.get("atac_metadata")
        if _atac_sample_meta is not None and len(_atac_sample_meta):
            files["ATAC/sample_conditions.csv"] = _atac_sample_meta.rename_axis("sample").pipe(csv_safe).to_csv(lineterminator="\n")
        report = st.session_state.get("atac_validation_report") or {}
        source, atac_counts = brim_provenance.describe_atac_data(
            st.session_state.get("atac_input_provenance") or {
                "file_name": None, "byte_size": None, "sha256": None,
                "source_mode": report.get("source_mode"),
            },
            atac_results, st.session_state.get("atac_counts_df"),
            st.session_state.get("atac_peak_gene_edges"), st.session_state.get("atac_unmapped_peaks"),
        )
        inputs["atac"] = {"source_mode": report.get("source_mode"), "source_file": source}
        annotation_reference = st.session_state.get("atac_reference_metadata")
        if settings["rna"] is None and annotation_reference is not None:
            settings["species"] = st.session_state.get("atac_species")
            settings["genome_build"] = st.session_state.get("atac_genome_build")
        settings["atac"] = {
            "coordinate_system": report.get("coordinate_system"),
            "column_mapping": report.get("column_map"),
            # Upload-time transforms plus those applied when peaks were annotated (e.g. chromosome renaming).
            "transform_log": list(report.get("transforms", [])) + [
                record for record in atac_results.attrs.get("transforms", [])
                if record not in report.get("transforms", [])],
            "thresholds": report.get("thresholds"),
            "normalization": atac_results.attrs.get("normalization"),
            "prefilter": atac_results.attrs.get("prefilter"),
            "size_factors": atac_results.attrs.get("size_factors"),
            "samples_by_condition": atac_results.attrs.get("samples_by_condition"),
            "sample_size_warnings": atac_results.attrs.get("warnings", []),
            "contrast": st.session_state.get("atac_contrast"),
            "species": st.session_state.get("atac_species") if annotation_reference is not None else None,
            "genome_build": st.session_state.get("atac_genome_build") if annotation_reference is not None else None,
            "mapping_settings": st.session_state.get("atac_mapping_settings") if annotation_reference is not None else None,
            "reference": annotation_reference,
            "user_provided_mapping": st.session_state.get("atac_applied_user_mapping"),
        }
        counts["atac"] = atac_counts
        files["ATAC/dar_standardized.csv"] = atac_results.pipe(csv_safe).to_csv(index=False, lineterminator="\n")
        if "is_significant" in atac_results:
            files["ATAC/dar_significant.csv"] = atac_results.loc[
                atac_results["is_significant"].astype(bool)
            ].pipe(csv_safe).to_csv(index=False, lineterminator="\n")
        if report.get("source_mode") == "count_matrix" and st.session_state.get("atac_counts_df") is not None:
            files["ATAC/peak_counts.csv"] = st.session_state["atac_counts_df"].pipe(csv_safe).to_csv(index=False, lineterminator="\n")
        if st.session_state.get("atac_peak_gene_edges") is not None:
            files["ATAC/peak_gene_edges.csv"] = st.session_state["atac_peak_gene_edges"].pipe(csv_safe).to_csv(index=False, lineterminator="\n")
        if st.session_state.get("atac_unmapped_peaks") is not None:
            files["ATAC/unmapped_peaks.csv"] = st.session_state["atac_unmapped_peaks"].pipe(csv_safe).to_csv(index=False, lineterminator="\n")
        if "pvalue" in atac_results and atac_results["pvalue"].notna().any():
            files["ATAC/pvalue_check.json"] = json.dumps(
                brim_atac_diagnostics.pvalue_distribution(atac_results), indent=2, ensure_ascii=False, allow_nan=False)
        _set_results, _set_edges = _atac_set_test_inputs()
        set_test = _atac_set_test_current(_set_results, _set_edges) if _set_results is not None else None
        if set_test is not None:
            # Only a result whose DAR table and peak-gene edges are still the live ones is exported (I-6.2).
            files["ATAC/gene_set_tests.csv"] = set_test.table.pipe(csv_safe).to_csv(index=False, lineterminator="\n")
            files["ATAC/gene_set_test_genes.csv"] = set_test.gene_detail.pipe(csv_safe).to_csv(index=False, lineterminator="\n")
            files["ATAC/gene_set_test_summary.json"] = json.dumps(set_test.summary, indent=2, ensure_ascii=False, allow_nan=False)
            settings["atac"]["gene_set_test"] = {
                key: set_test.summary[key] for key in ("settings", "gene_set_source", "background_size", "background_definition",
                                                       "multiple_testing", "counts", "inputs_digest")}
        locus_state = st.session_state.get("atac_locus_tracks")
        if isinstance(locus_state, dict) and locus_state.get("tracks") is not None:
            # Only a picture whose drawn peaks still match the live DAR table is exported (I-6.2).
            _locus = locus_state["locus"]
            _live_peaks = brim_bigwig.peaks_in_region(atac_results, _locus["chrom"], _locus["start"], _locus["end"])
            if brim_bigwig.peaks_digest(_live_peaks) == locus_state["peaks_digest"]:
                _tracks = locus_state["tracks"]
                files["ATAC/locus_tracks.csv"] = _tracks.table.pipe(csv_safe).to_csv(index=False, lineterminator="\n")
                files["ATAC/locus_track_peaks.csv"] = _live_peaks.pipe(csv_safe).to_csv(index=False, lineterminator="\n")
                _track_summary = dict(_tracks.summary, locus=_locus, locus_chosen_by=locus_state["source_mode"])
                files["ATAC/locus_tracks_summary.json"] = json.dumps(_track_summary, indent=2, ensure_ascii=False, allow_nan=False)
                settings["atac"]["locus_tracks"] = {
                    "region": _tracks.region, "settings": _tracks.settings, "locus_chosen_by": locus_state["source_mode"],
                    "samples": _track_summary["samples"], "statistics_run": False}
        files["ATAC/atac_validation.json"] = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if st.session_state.get("atac_reference_metadata") is not None:
            files["Provenance/reference_manifest.json"] = json.dumps(
                st.session_state["atac_reference_metadata"], indent=2, ensure_ascii=False, allow_nan=False
            )
    integration_edges = st.session_state.get("integration_edge_results")
    integration_genes = st.session_state.get("integration_gene_results")
    integration_summary = st.session_state.get("integration_summary")
    integration_provenance = st.session_state.get("integration_provenance")
    if integration_edges is not None and integration_genes is not None:
        # Level 2 is exported only from results whose inputs are still current (I-6.2), and its provenance block
        # is built from those results alone, never from a stale copy kept beside the Level 1 provenance.
        exported_provenance = {key: value for key, value in (integration_provenance or {}).items()
                               if key != "tf_level2"}
        exported_provenance.pop("tf_level3", None)          # rebuilt below from the current state only
        tf_runs, _tf_stale = _current_tf_level2_runs(integration_genes)
        if tf_runs:
            tf_block = brim_tf_integration.build_tf_summary(tf_runs, next(iter(tf_runs.values()))["network_info"])
            files["Integration/tf_candidates.csv"] = brim_tf_integration.combine_tf_tables(tf_runs).pipe(csv_safe).to_csv(index=False, lineterminator="\n")
            files["Integration/tf_summary.json"] = json.dumps(tf_block, indent=2, ensure_ascii=False, allow_nan=False)
            exported_provenance["tf_level2"] = tf_block
            # Level 3 needs a current Level 2 result and peak sets that still match (I-6.2); like Level 2 it is rebuilt
            # from the current state only, never from the stored provenance copy.
            motif_source, motif_state, _motif_reason = _current_motif_state(integration_genes)
            if motif_source is not None:
                integration_settings = st.session_state["integration_settings"]
                motif_peak_sets = brim_motif_import.build_peak_sets(
                    st.session_state["atac_results"], integration_settings["thresholds"],
                    integration_settings["genome_build"], integration_settings["species"])
                motif_bundle = brim_motif_import.build_motif_bundle(
                    motif_peak_sets, motif_source["app_version"], motif_source["generated_at"])
                files.update(brim_motif_import.build_motif_export_files(
                    motif_bundle, motif_source, motif_state, tf_runs, float(st.session_state.get("tf_level3_alpha", 0.05))))
                exported_provenance["tf_level3"] = brim_motif_import.build_motif_summary(
                    motif_source, motif_state, float(st.session_state.get("tf_level3_alpha", 0.05)))
        files["Integration/integration_edges.csv"] = integration_edges.pipe(csv_safe).to_csv(index=False, lineterminator="\n")
        files["Integration/gene_summary.csv"] = integration_genes.pipe(csv_safe).to_csv(index=False, lineterminator="\n")
        files["Integration/summary.json"] = json.dumps(
            integration_summary or {}, indent=2, ensure_ascii=False, allow_nan=False
        )
        files["Integration/analysis_notebook.md"] = (
            "# Level 1 Integration Notebook\n\n```json\n"
            + json.dumps(exported_provenance, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n```\n"
        )
        enrichment = st.session_state.get("integration_enrichment") or {}
        ora_history = list((integration_provenance or {}).get("ora_history", []))
        if not ora_history:
            # Compatibility for an in-memory session created before the history contract.
            ora_history = [
                {"integration_class": integration_class, **record}
                for integration_class, ora_result in enrichment.items()
                for record in ora_result.get("history", [])
            ]
        for integration_class, ora_result in enrichment.items():
            for library_type, library_result in ora_result.get("libraries", {}).items():
                result_frame = library_result.get("results")
                if isinstance(result_frame, pd.DataFrame):
                    files[f"Integration/ORA/{integration_class}_{library_type}.csv"] = result_frame.pipe(csv_safe).to_csv(index=False, lineterminator="\n")
        files["Integration/ORA/history.json"] = json.dumps(ora_history, indent=2, ensure_ascii=False, allow_nan=False)
        settings["integration"] = exported_provenance if integration_provenance is not None or tf_runs else None
        counts["integration"] = {
            "edge_count": int(len(integration_edges)), "gene_count": int(len(integration_genes)),
            "gene_classes": (integration_summary or {}).get("gene_classes", {}), "ora_history": ora_history,
        }
    if inputs["rna"] is not None or inputs["atac"] is not None:
        events = st.session_state["external_service_events"]
        manifest = brim_provenance.build_manifest(
            inputs=inputs, settings=settings, counts=counts,
            services={"external_services_used": sorted({event["service"] for event in events
                                                        if event.get("lookup_outcome") in ("success", "partial")}),
                      "events": events,
                      "external_service_events": st.session_state["external_service_history"]},
        )
        files["Provenance/manifest.json"] = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
        files["Provenance/manifest.md"] = brim_provenance.render_manifest_markdown(manifest)
    return files

# — Variable Initialization (Global UI/Plot variables)
_language_display_options = list(LANGUAGE_OPTIONS.keys())
if st.session_state.get("lang_display") not in _language_display_options:
    st.session_state["lang_display"] = "日本語"
if st.session_state.get("language_selector") not in _language_display_options:
    st.session_state["language_selector"] = st.session_state["lang_display"]


def _sync_language_selection():
    selected = st.session_state.get("language_selector")
    if selected in LANGUAGE_OPTIONS:
        st.session_state["lang_display"] = selected


_is_jp      = st.session_state.get("lang_display", "日本語") == "日本語"
lang        = LANGUAGE_OPTIONS[st.session_state.get("lang_display", "日本語")]
lfc_t       = st.session_state.get("lfc_t", 1.0)
padj_t      = st.session_state.get("padj_t", 0.05)
up_color    = st.session_state.get("up_color", "#E64B35")
down_color  = st.session_state.get("down_color", "#4DBBD5")
fig_width   = st.session_state.get("fig_width", 800)
fig_height  = st.session_state.get("fig_height", 500)
fig_font_sz = st.session_state.get("fig_font_sz", 12)
img_format  = st.session_state.get("img_format", "png")
img_dpi     = st.session_state.get("img_dpi", 300)
sel_font    = st.session_state.get("selected_font", "sans-serif")

# — Sidebar: Analysis Status (Quick Navigation) ───
with st.sidebar:
    st.markdown(f"### {ui('📊 Analysis Status', lang, '📊 解析ステータス')}")

    # ── 各ステップの完了判定 ──────────────────────────────
    _upload_mode_sb = st.session_state.get("upload_mode")
    if _upload_mode_sb is None: _upload_mode_sb = "single" # Default to single for status display logic
    s1 = "✅" if st.session_state.get("counts_df") is not None else "⏳"
    s2 = "✅" if st.session_state.get("metadata") is not None else "⏳"
    s3 = "✅" if st.session_state.get("deg_results") is not None else "⏳"
    s4 = "✅" if st.session_state.get("tf_collectri") is not None else "⏳"

    # Multi Study専用ステータス
    _n_batch_sb   = len(st.session_state.get("batch_deg_results", {}))
    _n_studies_sb = len(st.session_state.get("multi_study_names", []))
    s_batch = "✅" if _n_batch_sb >= 2 else ("⏳" if _n_batch_sb == 1 else "⏳")
    s_meta  = "✅" if st.session_state.get("lfc_meta_matrix") is not None else "⏳"

    # ── モード別表示 ─────────────────────────────────────
    if _upload_mode_sb == "single":
        _status_items = [
            (s1, ui('Upload Data', lang, 'データアップロード')),
            (s2, ui('Group Assignment', lang, '群の設定')),
            (s3, ui('DEG Analysis', lang, 'DEG解析')),
            (s4, ui('TF / Network', lang, 'TF / Network解析')),
        ]
        # 次のアクション案内
        if st.session_state.get("counts_df") is None:
            _next = "⬆️ " + (ui('Upload your data in the Upload tab', lang, 'アップロードタブでデータをアップロード'))
        elif st.session_state.get("metadata") is None:
            _next = "⬆️ " + (ui('Assign groups in the Upload tab', lang, 'アップロードタブで群を設定してください'))
        elif st.session_state.get("deg_results") is None:
            _next = "➡️ " + (ui('Run Analyze in the DEG tab', lang, 'DEGタブでAnalyzeを実行'))
        else:
            _next = "➡️ " + (ui('Go to Visualization or Network tab', lang, '可視化またはネットワークタブへ'))
    else:
        _status_items = [
            (s1, ui('Upload ({value_0} Studies)', lang, 'データアップロード（{value_0} Study）', value_0=_n_studies_sb)),
            (s2, ui('Group / Study Assignment', lang, '群・Study設定')),
            (s_batch, ui('Batch DEG ({value_0} contrasts)', lang, '一括DEG解析（{value_0}コントラスト）', value_0=_n_batch_sb)),
            (s_meta, ui('Meta LFC Integration', lang, 'Meta LFC統合')),
            (s4, ui('TF / Network', lang, 'TF / Network解析')),
        ]
        if st.session_state.get("counts_df") is None:
            _next = "⬆️ " + (ui('Upload files in the Upload tab', lang, 'アップロードタブでファイルをアップロード'))
        elif _n_batch_sb < 2:
            _next = "➡️ " + (ui('Run Batch DEG (2+ contrasts) in DEG tab', lang, 'DEGタブで一括実行（2コントラスト以上）'))
        elif st.session_state.get("lfc_meta_matrix") is None:
            _next = "➡️ " + (ui('Run LFC integration in Meta tab', lang, 'メタ解析タブでLFC統合を実行'))
        else:
            _next = "✅ " + (ui('All steps complete', lang, '全ステップ完了'))

    # ── ステータスカード描画 ─────────────────────────────
    _items_html = "".join([
        f"<div style='font-size:16px; margin-bottom:5px;'>{_s} <b>{_label}</b></div>"
        for _s, _label in _status_items
    ])
    st.markdown(f"""
    <div style='background:rgba(79,110,247,0.05); padding:10px; border-radius:8px; border:1px solid rgba(79,110,247,0.1); margin-bottom:10px;'>
        {_items_html}
    </div>
    <div style='background:rgba(79,110,247,0.08); padding:8px 10px; border-radius:6px; border-left:3px solid #4F6EF7; font-size:16px; color:#4F6EF7; margin-bottom:15px;'>
        {_next}
    </div>
    """, unsafe_allow_html=True)
    st.divider()

# — Sidebar: Language & Theme
with st.sidebar.expander(ui("Language & Theme", lang), expanded=True):
    _lang_opts = list(LANGUAGE_OPTIONS.keys())
    sel_lang_display = st.selectbox(
        ui("Language", lang), _lang_opts, label_visibility="collapsed",
        key="language_selector",
        on_change=_sync_language_selection,
    )
    st.session_state["lang_display"] = sel_lang_display
    lang = LANGUAGE_OPTIONS[sel_lang_display]

    _theme_ids = ["light", "dark", "ocean"]
    _theme_labels = [t("theme_light", lang), t("theme_dark", lang), "Ocean"]
    _saved_id = st.session_state.get("theme_id")
    if _saved_id not in _theme_ids:
        _legacy_theme = st.session_state.get("theme_choice", "")
        _saved_id = "ocean" if "Ocean" in _legacy_theme else (
            "dark" if ("Dark" in _legacy_theme or "ダーク" in _legacy_theme) else "light"
        )
    sel_theme = st.selectbox(
        ui("Theme", lang), _theme_labels, index=_theme_ids.index(_saved_id), key="theme_selector"
    )
    st.session_state["theme_id"] = _theme_ids[_theme_labels.index(sel_theme)]
    st.session_state["theme_choice"] = sel_theme

lang = LANGUAGE_OPTIONS[st.session_state.get("lang_display", "日本語")]
sel_theme = st.session_state.get("theme_choice", "Light") # BUG FIX: バグ⑤
theme_id = st.session_state.get("theme_id", "light")
is_dark  = theme_id == "dark"
is_ocean = theme_id == "ocean"
plotly_template = "plotly_dark" if (is_dark or is_ocean) else "plotly_white"

# ─── Dynamic Font Setup ───
_lang_str = st.session_state.get("lang_display", "日本語")
font_map = {
    "日本語": ("Noto Sans JP", "https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700&display=swap"),
    "简体": ("Noto Sans SC", "https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;500;700&display=swap"),
    "繁體": ("Noto Sans TC", "https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700&display=swap"),
}
# デフォルト（英語・スペイン語等）は Inter を適用
app_font_name = "Inter"
font_url = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700&display=swap"

for k, (f_name, f_url) in font_map.items():
    if k in _lang_str:
        app_font_name = f_name
        font_url = f_url
        break

st.markdown(f"""
    <style>
    @import url('{font_url}');
    
    /* 基本テキストへの適用 */
    .stApp, p, h1, h2, h3, h4, h5, h6, label, li, [data-baseweb="select"], .stMarkdown {{
        font-family: '{app_font_name}', sans-serif !important;
    }}
    
    /* アイコンフォントの保護（文字化け対策） */
    [data-testid*="Icon"], .material-icons, .material-symbols-rounded {{
        font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    }}
    </style>
""", unsafe_allow_html=True)

# Thresholds are still in sidebar as they trigger re-analysis
if st.session_state.get("upload_mode") is not None:
    with st.sidebar.expander(ui("Thresholds", lang), expanded=True):
        if "lfc_t"  not in st.session_state: st.session_state["lfc_t"]  = 1.0
        if "padj_t" not in st.session_state: st.session_state["padj_t"] = 0.05
        lfc_t  = st.slider(t("logfc_threshold", lang), 0.0, 5.0,   st.session_state["lfc_t"],  0.25, key="sb_lfc_t")
        st.caption("LFC threshold: " + (ui('Absolute log2FoldChange threshold. 1.0 = 2-fold, 2.0 = 4-fold change. Start with 1.0 if unsure.', lang, 'log2FoldChange の絶対値の閾値です。1.0 = 2倍変動、2.0 = 4倍変動に相当します。迷ったら 1.0 から始めてください。')))
        padj_t = st.slider(t("pval_threshold",  lang), 0.001, 0.1, st.session_state["padj_t"], 0.001, key="sb_padj_t", format="%.3f")
        st.caption("padj threshold: " + (ui('Adjusted p-value threshold. 0.05 (5%) is standard. Try 0.1 if too few DEGs are found.', lang, '多重検定補正済みp値の閾値です。0.05（5%）が一般的です。DEGが少なすぎる場合は 0.1 に緩めてみてください。')))
        st.session_state["lfc_t"]  = lfc_t
        st.session_state["padj_t"] = padj_t
        _new_deg_thresholds = (lfc_t, padj_t)
        if (
            st.session_state.get("deg_t") != _new_deg_thresholds
            and st.session_state.get("deg_results") is not None
        ):
            reset_threshold_dependent_results()
        elif st.session_state.get("deg_t") != _new_deg_thresholds:
            # Venn/UpSet gene sets (batch or multi-study workflows) also depend on the thresholds.
            for _key in ("venn_deg_sets", "venn_v_sel", "venn_enr_kegg", "venn_enr_go"):
                st.session_state[_key] = None
        st.session_state["deg_t"] = _new_deg_thresholds

# — Sidebar: Low-count Filtering
if st.session_state.get("upload_mode") is not None:
    with st.sidebar.expander(ui("Low-count Filtering", lang), expanded=False):
        do_filter = st.checkbox(ui("Enable filtering", lang), value=False, key="filter_enable")
        min_count = st.number_input(ui("Minimum count threshold", lang), 0, 1000, 10, key="filter_min_count")
        min_samples = st.number_input(ui("Minimum samples expressing gene", lang), 1, 100, 2, key="filter_min_samples")

# ─── Dynamic Theme Injection ───
if is_dark:
    st.markdown("""
        <style>
        /* === DARK THEME (VS Code / Catppuccin Style) === */
        .stApp, [data-testid="stAppViewContainer"] { background-color: #1E1E2E !important; color: #CDD6F4 !important; }
        section[data-testid="stSidebar"] { background-color: #252537 !important; border-right: 1px solid #3E3E5E !important; }
        section[data-testid="stSidebar"] * { color: #CDD6F4 !important; }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] { background-color: #252537 !important; border-bottom: 1px solid #3E3E5E !important; }
        .stTabs [data-baseweb="tab"] { color: #8A95A5 !important; background: transparent !important; }
        .stTabs [aria-selected="true"] { color: #89B4FA !important; border-bottom: 2px solid #89B4FA !important; }
        .stTabs [data-baseweb="tab-panel"] { background-color: #1E1E2E !important; }

        /* Text */
        p, h1, h2, h3, h4, h5, h6, label, .stMarkdown, .stText { color: #CDD6F4 !important; }
        .stCaption { color: #8A95A5 !important; }

        /* Inputs */
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stNumberInput > div > div > input,
        div[data-baseweb="select"] { background-color: #1E1E2E !important; color: #CDD6F4 !important; border-color: #3E3E5E !important; }

        /* Info / Warning / Success / Error */
        div[data-testid="stInfo"]    { background-color: #2A2F45 !important; border-left: 4px solid #89B4FA !important; }
        div[data-testid="stInfo"]    * { color: #CDD6F4 !important; }
        div[data-testid="stSuccess"] { background-color: #2A3A35 !important; border-left: 4px solid #A6E3A1 !important; }
        div[data-testid="stSuccess"] * { color: #A6E3A1 !important; }
        div[data-testid="stWarning"] { background-color: #3B332A !important; border-left: 4px solid #F9E2AF !important; }
        div[data-testid="stWarning"] * { color: #F9E2AF !important; }
        div[data-testid="stError"]   { background-color: #3D2930 !important; border-left: 4px solid #F38BA8 !important; }
        div[data-testid="stError"]   * { color: #F38BA8 !important; }

        /* Plotly chart */
        [data-testid="stPlotlyChart"] > div,
        .js-plotly-plot, .plotly, .plot-container { background-color: transparent !important; }
        canvas { background-color: transparent !important; }
        iframe { background: transparent !important; }

        /* Buttons */
        .stButton > button { background-color: #252537 !important; color: #CDD6F4 !important; border: 1px solid #3E3E5E !important; }
        .stButton > button[kind="primary"] { background-color: #89B4FA !important; color: #1E1E2E !important; border: none !important; }
        .stDownloadButton > button { background-color: #252537 !important; color: #CDD6F4 !important; border: 1px solid #3E3E5E !important; }

        /* Metrics, expanders (with shadows) */
        .stMetric { background-color: #252537 !important; border-radius: 8px; padding: 8px; border: 1px solid #3E3E5E !important; box-shadow: 0 2px 8px rgba(0,0,0,0.3), 0 1px 2px rgba(0,0,0,0.2) !important; }
        .stMetric label, .stMetric [data-testid="stMetricValue"] { color: #CDD6F4 !important; }
        .stExpander, div[data-testid="stExpander"] { background-color: #252537 !important; border: 1px solid #3E3E5E !important; border-radius: 8px !important; box-shadow: 0 2px 8px rgba(0,0,0,0.3), 0 1px 2px rgba(0,0,0,0.2) !important; }
        div[data-testid="stExpander"] summary { color: #CDD6F4 !important; }
        hr { border-color: #3E3E5E !important; }
        .stSlider > label { color: #CDD6F4 !important; }
        </style>
    """, unsafe_allow_html=True)

elif is_ocean:
    st.markdown("""
        <style>
        /* === OCEAN THEME (Deep Sea Refined) === */
        .stApp, [data-testid="stAppViewContainer"] { background-color: #060F20 !important; color: #B8E4F0 !important; }
        section[data-testid="stSidebar"] { background-color: #0A1628 !important; border-right: 1px solid #0E4272 !important; }
        section[data-testid="stSidebar"] * { color: #B8E4F0 !important; }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] { background-color: #0A1628 !important; border-bottom: 1px solid #0E4272 !important; }
        .stTabs [data-baseweb="tab"] { color: #5B849C !important; background: transparent !important; }
        .stTabs [aria-selected="true"] { color: #00B8D9 !important; border-bottom: 2px solid #00B8D9 !important; }
        .stTabs [data-baseweb="tab-panel"] { background-color: #060F20 !important; }

        /* Text */
        p, h1, h2, h3, h4, h5, h6, label, .stMarkdown { color: #B8E4F0 !important; }
        .stCaption { color: #5B849C !important; }

        /* Inputs */
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stNumberInput > div > div > input,
        div[data-baseweb="select"] { background-color: #060F20 !important; color: #B8E4F0 !important; border-color: #0E4272 !important; }

        /* Info / boxes */
        div[data-testid="stInfo"]    { background-color: #0A1D38 !important; border-left: 4px solid #00B8D9 !important; }
        div[data-testid="stInfo"]    * { color: #B8E4F0 !important; }
        div[data-testid="stSuccess"] { background-color: #0A2822 !important; border-left: 4px solid #06D6A0 !important; }
        div[data-testid="stSuccess"] * { color: #06D6A0 !important; }
        div[data-testid="stWarning"] { background-color: #211A0A !important; border-left: 4px solid #FFB703 !important; }
        div[data-testid="stWarning"] * { color: #FFD166 !important; }
        div[data-testid="stError"]   { background-color: #210A0A !important; border-left: 4px solid #EF233C !important; }
        div[data-testid="stError"]   * { color: #FF8FA3 !important; }

        /* Plotly chart */
        [data-testid="stPlotlyChart"] > div,
        .js-plotly-plot, .plotly, .plot-container { background-color: transparent !important; }
        canvas { background-color: transparent !important; }

        /* Buttons */
        .stButton > button { background-color: #0A1628 !important; color: #B8E4F0 !important; border: 1px solid #0E4272 !important; }
        .stButton > button[kind="primary"] { background-color: #00B8D9 !important; color: #060F20 !important; border: none !important; }
        .stDownloadButton > button { background-color: #0A1628 !important; color: #B8E4F0 !important; border: 1px solid #0E4272 !important; }

        /* Metrics, expanders (with shadows) */
        .stMetric { background-color: #0A1628 !important; border-radius: 8px; padding: 8px; border: 1px solid #0E4272 !important; box-shadow: 0 2px 8px rgba(0,180,220,0.08), 0 1px 2px rgba(0,0,0,0.2) !important; }
        .stMetric label, .stMetric [data-testid="stMetricValue"] { color: #B8E4F0 !important; }
        .stExpander, div[data-testid="stExpander"] { background-color: #0A1628 !important; border: 1px solid #0E4272 !important; border-radius: 8px !important; box-shadow: 0 2px 8px rgba(0,180,220,0.08), 0 1px 2px rgba(0,0,0,0.2) !important; }
        div[data-testid="stExpander"] summary { color: #B8E4F0 !important; }
        hr { border-color: #0E4272 !important; }
        .stSlider > label { color: #B8E4F0 !important; }
        </style>
    """, unsafe_allow_html=True)

else:
    st.markdown("""
        <style>
        /* === LIGHT THEME === */
        .stApp, [data-testid="stAppViewContainer"] { background-color: #F5F7FA !important; color: #24292F; }
        section[data-testid="stSidebar"] { background-color: #EDF0F5 !important; border-right: 1px solid #D1D9E6 !important; }
        .stTabs [data-baseweb="tab-list"] { border-bottom: 1px solid #D1D9E6 !important; }
        .stExpander, div[data-testid="stExpander"] { 
            border: 1px solid #D1D9E6 !important; 
            border-radius: 8px !important;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.04) !important; 
            background-color: #FFFFFF !important;
        }
        hr { border-color: #D1D9E6 !important; }
        [data-testid="stPlotlyChart"] > div { background-color: transparent !important; }
        </style>
    """, unsafe_allow_html=True)

if st.session_state.get("upload_mode") is not None:

    # サンプルデータ使用中のバッジ表示
    if st.session_state.get("is_sample_data", False):
        _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"
        if st.session_state.get("upload_mode") == "multi":
            msg = ui('🧪 **Using Multi-Study Sample Data (Mouse, 18 samples, 3 studies) — Demo only**\n\nThis dataset is for demonstration purposes only. Expression patterns are artificially constructed and do not represent real experimental data or biological dispersion.', lang,
                '🧪 **複数Study用サンプルデータを使用中（マウス、18サンプル、3 Study）— デモ専用**\n\nこのデータセットはデモ用です。発現パターンは人工的に作成されており、実際の実験データや生物学的なばらつきを表すものではありません。')
        else:
            msg = ui('🧪 **Using Sample Data (Mouse, 12 samples, 3 groups) — Demo only**\n\nThis dataset is for demonstration purposes only. Expression patterns are artificially constructed and do not represent real experimental data or biological dispersion.', lang, '🧪 **サンプルデータを使用中 (Mouse, 12 samples, 3 groups)**\n\nこのデータは機能デモ専用です。遺伝子発現パターンは人工的に設定されており、実際の実験データを代表するものではありません。')
        st.warning(msg)
        _sample_duplicate_rows = st.session_state.get("sample_duplicate_gene_rows_merged", 0)
        if st.session_state.get("upload_mode") == "single" and _sample_duplicate_rows:
            st.caption(ui(
                "Sample data: {count} repeated gene-symbol rows were summed before analysis.",
                lang,
                "サンプルデータ: 重複した遺伝子名の行 {count} 件を解析前に合算しました。",
                count=_sample_duplicate_rows,
            ))

def _atac_separator(label):
    return "\t" if label == "TSV" else ","


def _atac_uploaded_signature(uploaded_file, mode):
    if uploaded_file is None:
        return None
    return (
        mode, getattr(uploaded_file, "name", "uploaded"), getattr(uploaded_file, "size", None),
        brim_provenance.file_checksum(uploaded_file),
    )


def _atac_input_record(uploaded_file, mode):
    """Describe original ATAC bytes once per upload identity without retaining them."""
    return {
        "file_name": getattr(uploaded_file, "name", "uploaded"),
        "byte_size": getattr(uploaded_file, "size", None),
        "sha256": brim_provenance.file_checksum(uploaded_file),
        "source_mode": mode,
    }


def _atac_plot_caption(results, thresholds, unit, lang):
    """State the threshold, displayed count, and unit for an ATAC figure."""
    if thresholds is None:
        threshold_text = "thresholds unavailable"
    else:
        threshold_text = f"padj < {thresholds.get('padj')} and |log2FC| ≥ {thresholds.get('log2FoldChange')}"
    return ui(f"{threshold_text}; n={len(results)}; unit: {unit}.", lang,
              f"{threshold_text}; n={len(results)}; 解析単位: {unit}。")


def _render_atac_validation_summary(results, lang):
    """Render accepted-input diagnostics required by the Phase 2 ATAC UI."""
    st.subheader(ui("Validation summary", lang, "検証サマリー"))
    summary = st.columns(3)
    summary[0].metric(ui("Rows", lang, "行数"), len(results))
    summary[1].metric(ui("Valid peaks", lang, "有効peak数"), len(results))
    summary[2].metric(ui("Significant DAR", lang, "有意DAR数"), int(results["is_significant"].sum()))
    chroms = ", ".join(sorted(results["chrom"].astype(str).unique()))
    st.caption(ui(
        f"Chromosomes: {chroms}. Accepted input has no duplicate peak IDs, missing coordinates, or invalid coordinates.",
        lang, f"染色体: {chroms}。受理済み入力には重複peak ID、欠損座標、無効座標はありません。",
    ))
    st.caption(ui(f"log2FC direction: {int(results['log2FoldChange'].gt(0).sum())} positive, "
                  f"{int(results['log2FoldChange'].lt(0).sum())} negative.", lang,
                  f"log2FCの向き: 正 {int(results['log2FoldChange'].gt(0).sum())}、"
                  f"負 {int(results['log2FoldChange'].lt(0).sum())}。"))
    if results.attrs.get("samples_by_condition") is not None:
        st.caption(ui(f"Samples by condition: {results.attrs['samples_by_condition']}", lang,
                      f"群ごとのサンプル数: {results.attrs['samples_by_condition']}"))


def _render_atac_descriptive_views(results, edges, lang):
    """Render Phase 2 ATAC descriptive views without changing statistics."""
    thresholds = (st.session_state.get("atac_validation_report") or {}).get("thresholds")
    chromosome_counts = results.groupby(["chrom", "accessibility_direction"], dropna=False).size().reset_index(name="count")
    st.plotly_chart(px.bar(chromosome_counts, x="chrom", y="count", color="accessibility_direction", barmode="group",
                           title=ui("DAR counts by chromosome", lang, "染色体別DAR数")), width="stretch")
    st.caption(_atac_plot_caption(results, thresholds, "DAR peak", lang))
    direction_counts = results["accessibility_direction"].value_counts().rename_axis("direction").reset_index(name="count")
    st.plotly_chart(px.bar(direction_counts, x="direction", y="count",
                           title=ui("Opening and closing peaks", lang, "opening/closing peak数")), width="stretch")
    st.caption(_atac_plot_caption(results, thresholds, "DAR peak", lang))
    if edges is None or edges.empty:
        st.info(ui("Annotate peaks to view distance, annotation method, and mapping coverage.", lang,
                   "TSS距離、アノテーション方法、mapping coverageを表示するにはpeakをアノテーションしてください。"))
        return
    distances = edges.loc[edges["distance_to_tss"].notna()].copy()
    if not distances.empty:
        st.plotly_chart(px.histogram(distances, x="distance_to_tss", title=ui("Peak–TSS distance", lang, "peak–TSS距離")),
                        width="stretch")
        st.caption(_atac_plot_caption(distances, thresholds, "peak–gene edge", lang))
    methods = edges["mapping_method"].value_counts().rename_axis("method").reset_index(name="count")
    st.plotly_chart(px.bar(methods, x="method", y="count", title=ui("Annotation method", lang, "アノテーション方法")),
                    width="stretch")
    st.caption(_atac_plot_caption(edges, thresholds, "peak–gene edge", lang))
    mapped = int(edges["peak_id"].nunique())
    coverage = pd.DataFrame({"status": ["mapped", "unmapped"], "count": [mapped, len(results) - mapped]})
    st.plotly_chart(px.bar(coverage, x="status", y="count", title=ui("Mapping coverage", lang, "mapping coverage")),
                    width="stretch")
    st.caption(_atac_plot_caption(results, thresholds, "DAR peak", lang))


def _render_atac_pvalue_check(results, lang):
    """p-value distribution check: a skew toward 1 means the per-peak test is more conservative than its nominal level (cause not known)."""
    if "pvalue" not in results or not results["pvalue"].notna().any():
        return
    check = brim_atac_diagnostics.pvalue_distribution(results)
    severity, english, japanese = brim_atac_diagnostics.describe_pvalue_check(check)
    with st.expander(ui("Check the per-peak test (p-value distribution)", lang, "peak単位の検定の点検（p値の分布）"),
                     expanded=bool(check["skewed_toward_one"])):
        (st.warning if severity == "warning" else st.info)(ui(english, lang, japanese))
        metrics = st.columns(3)
        metrics[0].metric(ui("Peaks with a p-value", lang, "p値のあるpeak数"), check["n_with_pvalue"])
        metrics[1].metric(ui("Median p-value", lang, "p値の中央値"),
                          "-" if check["median_p"] is None else f"{check['median_p']:.3f}")
        metrics[2].metric(ui("Share below 0.5", lang, "0.5未満の割合"),
                          "-" if check["share_below_0_5"] is None else f"{check['share_below_0_5']:.0%}")
        frame = brim_atac_diagnostics.histogram_frame(check)
        figure = go.Figure()
        figure.add_trace(go.Bar(x=(frame["bin_start"] + frame["bin_end"]) / 2, y=frame["count"],
                                width=(frame["bin_end"] - frame["bin_start"]) * 0.9, marker_color="#1a73e8",
                                name=ui("peaks", lang, "peak数")))
        figure.add_hline(y=check["expected_per_bin_if_uniform"], line_dash="dash", line_color="#9aa0a6",
                         annotation_text=ui("uniform (no signal)", lang, "一様（信号なし）"))
        figure.update_layout(xaxis_title=ui("p-value", lang, "p値"), yaxis_title=ui("peaks", lang, "peak数"),
                             height=300, showlegend=False)
        st.plotly_chart(figure, width="stretch")
        st.caption(ui("Peaks that were not tested are left out. This check never changes a p-value.", lang,
                      "未検定のpeakは除いています。この点検はp値を変更しません。"))


def _bigwig_inputs(path_text, uploaded_files):
    """bigWig files named in the path box or uploaded: (sources, lines that are not existing files)."""
    sources, problems = [], []
    for line in str(path_text or "").splitlines():
        text = line.strip().strip('"').strip("'").strip()
        if not text:
            continue
        if not os.path.isfile(text):
            problems.append(text)
            continue
        info = os.stat(text)
        sources.append({"name": os.path.splitext(os.path.basename(text))[0], "file_name": os.path.basename(text),
                        "source": text, "kind": "path",
                        "fingerprint": ("path", os.path.abspath(text), info.st_size, info.st_mtime_ns)})
    for uploaded in uploaded_files or []:
        sources.append({"name": os.path.splitext(uploaded.name)[0], "file_name": uploaded.name, "source": uploaded,
                        "kind": "upload", "fingerprint": ("upload", getattr(uploaded, "file_id", uploaded.name), uploaded.getbuffer().nbytes)})
    return sources, problems


def _bigwig_sha256(source):
    """SHA-256 of a bigWig input, computed once per file (large files take seconds)."""
    cache = st.session_state.setdefault("atac_bigwig_hashes", {})
    key = source["fingerprint"]
    if key not in cache:
        if source["kind"] == "path":
            cache[key] = brim_bigwig.file_sha256(source["source"])
        else:
            cache[key] = hashlib.sha256(source["source"].getbuffer()).hexdigest()
    return cache[key]


def _atac_locus_figure(tracks, peaks, group_order, lang):
    """One filled step track per sample on a shared y axis, with the DAR peaks drawn underneath."""
    from plotly.subplots import make_subplots
    names = list(tracks.samples["sample"])
    rows_in_figure = len(names) + 1
    figure = make_subplots(rows=rows_in_figure, cols=1, shared_xaxes=True,
                           vertical_spacing=min(0.03, 0.5 / max(rows_in_figure - 1, 1)),
                           row_heights=[1.0] * len(names) + [0.45],
                           subplot_titles=[html_text(name) for name in names] + [ui("DAR peaks", lang, "DARのpeak")])
    colors = {group_order[0]: "#6b7280"}
    if len(group_order) > 1:
        colors[group_order[1]] = "#e69f00"
    top = max(tracks.y_max * 1.05, 1e-9)
    region = tracks.region
    for row, name in enumerate(names, start=1):
        track = tracks.table.loc[tracks.table["sample"] == name]
        group = track["group"].iloc[0]
        x = list(track["bin_start"]) + [int(track["bin_end"].iloc[-1])]
        y = list(track["signal"]) + [float(track["signal"].iloc[-1])]
        # File names and group names come from the user's files: they go in as data (escaped), never into the template.
        figure.add_trace(go.Scatter(x=x, y=y, mode="lines", line={"shape": "hv", "width": 1, "color": colors.get(group, "#6b7280")},
                                    fill="tozeroy", name=html_text(name), showlegend=False,
                                    customdata=[html_text(group)] * len(x),
                                    hovertemplate="%{fullData.name} (%{customdata})<br>%{x:,}<br>%{y:.3g}<extra></extra>"), row=row, col=1)
        figure.update_yaxes(range=[0, top], showticklabels=(row == 1), row=row, col=1)
    peak_row = len(names) + 1
    fills = {"opening": "#c0392b", "closing": "#2b6cb0", "not_significant": "#b0b0b0", "not_tested": "rgba(0,0,0,0)"}
    for peak in peaks.itertuples(index=False):
        figure.add_shape(type="rect", x0=peak.start, x1=peak.end, y0=0.2, y1=0.8, fillcolor=fills[peak.status],
                         line={"color": "#6b7280" if peak.status == "not_tested" else fills[peak.status], "width": 1,
                               "dash": "dot" if peak.status == "not_tested" else "solid"}, row=peak_row, col=1)
    if len(peaks):
        lfc = pd.to_numeric(peaks["log2FoldChange"], errors="coerce")
        padj = pd.to_numeric(peaks["padj"], errors="coerce") if "padj" in peaks else pd.Series(np.nan, index=peaks.index)
        text = [f"{html_text(pid)}<br>log2FC {l:.2f}<br>padj {p:.3g}<br>{status}" if pd.notna(l) and pd.notna(p)
                else f"{html_text(pid)}<br>{status}"
                for pid, l, p, status in zip(peaks["peak_id"], lfc, padj, peaks["status"])]
        figure.add_trace(go.Scatter(x=(peaks["start"] + peaks["end"]) / 2, y=[0.5] * len(peaks), mode="markers",
                                    marker={"size": 12, "opacity": 0}, hovertext=text, hoverinfo="text", showlegend=False),
                         row=peak_row, col=1)
    figure.update_yaxes(range=[0, 1], showticklabels=False, row=peak_row, col=1)
    figure.update_xaxes(range=[region["start"], region["end"]], tickformat=",d", row=peak_row, col=1,
                        title_text=ui("{chrom} position (bases)", lang, "{chrom} 上の位置（塩基）", chrom=html_text(region["chrom"])))
    figure.update_annotations(x=0, xanchor="left", font={"size": 11})
    figure.update_layout(height=140 * len(names) + 170, margin={"l": 50, "r": 10, "t": 30, "b": 40}, plot_bgcolor="white")
    return figure


def _render_atac_signal_tracks(results, edges, lang):
    """Signal tracks from the bigWig files you supply, around a gene or a region (descriptive; no test is run)."""
    with st.expander(ui("Signal tracks from bigWig files", lang, "bigWigファイルのシグナル表示"), expanded=False):
        st.caption(ui(
            "Draws the coverage of each sample around a gene or a region, with the DAR peaks underneath, to see whether a call "
            "rests on a clear shift in every replicate. BRIM sends nothing to any outside service. A file given by path is read "
            "in place: only the window you ask for is read to draw it, and each file is read once in full to record its SHA-256. "
            "An uploaded file is first sent in full to the computer that runs BRIM, so for large files use the path box.", lang,
            "遺伝子や領域の周辺で、各サンプルのカバレッジをDARのpeakと並べて描きます。差の判定が、すべての繰り返しではっきりした"
            "変化に基づくのかを見るためのものです。BRIMは外部のサービスへは何も送りません。パスで指定したファイルはその場で読み、"
            "描画のために読むのは指定した窓だけです（SHA-256を記録するため、各ファイルを1回だけ全体も読みます）。"
            "アップロードしたファイルは、まずBRIMを動かしているコンピュータへ全体が送られるため、大きなファイルにはパス入力を使ってください。"))
        path_text = st.text_area(
            ui("bigWig file paths (one per line)", lang, "bigWigファイルのパス（1行に1つ）"), key="atac_bw_paths", height=90,
            help=ui("For large files, paste the full path here instead of uploading (Windows: Shift + right-click, Copy as path).",
                    lang, "大きなファイルはアップロードせず、ここにフルパスを貼り付けてください（Windows: Shiftを押しながら右クリック→パスのコピー）。"))
        uploaded = st.file_uploader(ui("...or upload bigWig files", lang, "…またはbigWigファイルをアップロード"),
                                    type=["bw", "bigwig"], accept_multiple_files=True, key="atac_bw_upload")
        sources, problems = _bigwig_inputs(path_text, uploaded)
        for line in problems:
            st.warning(ui("Not an existing file: {path}", lang, "存在するファイルではありません: {path}", path=md_text(line)))
        if not sources:
            st.session_state["atac_locus_tracks"] = None
            st.info(ui("Add bigWig files to draw signal tracks.", lang, "シグナルを描くには、bigWigファイルを追加してください。"))
            return
        contrast = st.session_state.get("atac_contrast") or {}
        group_names = [str(contrast.get("reference") or "Reference"), str(contrast.get("test") or "Test")]
        metadata = st.session_state.get("atac_metadata")
        known = metadata["condition"].astype(str).to_dict() if metadata is not None and "condition" in metadata else {}
        st.markdown("**" + ui("Group of each file", lang, "各ファイルの群") + "**")
        st.caption(ui("Pre-filled only when the file name equals a sample name of the count matrix; otherwise choose.", lang,
                      "ファイル名がカウント表のサンプル名と一致するときだけ自動で入れます。それ以外は選んでください。"))
        unassigned = "-"
        chosen = []
        for index, source in enumerate(sources):
            start_at = group_names.index(known[source["name"]]) + 1 if known.get(source["name"]) in group_names else 0
            group = st.selectbox(md_text(source["name"]), [unassigned] + group_names, index=start_at,
                                 key=f"atac_bw_group_{index}_{source['name']}")
            if group != unassigned:
                chosen.append((source, group))
        if not chosen:
            st.session_state["atac_locus_tracks"] = None
            st.info(ui("Choose a group for at least one file.", lang, "少なくとも1つのファイルの群を選んでください。"))
            return
        chosen.sort(key=lambda pair: group_names.index(pair[1]))
        have_genes = edges is not None and not edges.empty and "gene_symbol" in edges
        modes = ["gene", "region"] if have_genes else ["region"]
        mode = st.radio(ui("Locus", lang, "表示する場所"), modes, horizontal=True, key="atac_bw_mode",
                        format_func=lambda value: {"gene": ui("A gene (its mapped peaks)", lang, "遺伝子（対応付けたpeak）"),
                                                   "region": ui("A region", lang, "領域")}[value])
        if not have_genes:
            st.caption(ui("Annotate the peaks to choose a gene by name.", lang, "遺伝子名で選ぶには、先にpeakをアノテーションしてください。"))
        columns = st.columns(3)
        bin_size = columns[0].select_slider(ui("Bin size (bases)", lang, "binの大きさ（塩基）"), options=[10, 25, 50, 100, 250, 500, 1000],
                                            value=brim_bigwig.DEFAULT_BIN_SIZE, key="atac_bw_bin")
        normalization = columns[1].selectbox(
            ui("Scaling", lang, "スケール補正"), list(brim_bigwig.NORMALIZATIONS), key="atac_bw_norm",
            format_func=lambda value: {"total_signal": ui("Equalize genome-wide signal", lang, "ゲノム全体の信号量をそろえる"),
                                       "none": ui("As delivered", lang, "そのまま")}[value])
        if mode == "gene":
            gene = columns[2].text_input(ui("Gene symbol", lang, "遺伝子シンボル"), key="atac_bw_gene").strip()
            padding = st.number_input(ui("Padding around the mapped peaks (bases)", lang, "対応付けたpeakの両側に足す幅（塩基）"),
                                      min_value=0, max_value=500_000, value=brim_bigwig.DEFAULT_PADDING, step=1_000, key="atac_bw_padding")
            if not gene:
                st.session_state["atac_locus_tracks"] = None
                st.info(ui("Type a gene symbol.", lang, "遺伝子シンボルを入力してください。"))
                return
        else:
            region_text = columns[2].text_input(ui("Region", lang, "領域"), key="atac_bw_region", placeholder="chr1:1,000,000-1,050,000").strip()
            if not region_text:
                st.session_state["atac_locus_tracks"] = None
                st.info(ui("Type a region such as chr1:1,000,000-1,050,000 (1-based, as in a genome browser).", lang,
                           "chr1:1,000,000-1,050,000 のように領域を入力してください（ゲノムブラウザと同じ1始まり）。"))
                return
        opened = []
        try:
            locus = (brim_bigwig.locus_for_gene(edges, gene, padding=int(padding)) if mode == "gene"
                     else brim_bigwig.parse_region(region_text))
            for source, group in chosen:
                reader = brim_bigwig.BigWigFile(source["source"], name=source["file_name"])
                opened.append(reader)
            samples = [brim_bigwig.TrackSample(source["name"], group, reader) for (source, group), reader in zip(chosen, opened)]
            tracks = brim_bigwig.read_locus_tracks(samples, locus["chrom"], locus["start"], locus["end"], bin_size=int(bin_size),
                                                   normalization=normalization)
            with st.spinner(ui("Fingerprinting the files (once per file)...", lang, "ファイルの指紋を計算中（ファイルごとに1回）...")):
                fingerprints = {source["name"]: _bigwig_sha256(source) for source, _group in chosen}
        except (brim_bigwig.BigWigError, OSError) as exc:
            st.session_state["atac_locus_tracks"] = None
            st.error(md_text(exc))
            return
        finally:
            for reader in opened:
                reader.close()
        peaks = brim_bigwig.peaks_in_region(results, locus["chrom"], locus["start"], locus["end"])
        tracks.samples["sha256"] = tracks.samples["sample"].map(fingerprints)
        st.session_state["atac_locus_tracks"] = {"tracks": tracks, "peaks": peaks, "peaks_digest": brim_bigwig.peaks_digest(peaks),
                                                 "locus": locus, "source_mode": mode}
        past_end = tracks.samples.loc[tracks.samples["past_chromosome_end_bases"] > 0, "sample"].tolist()
        if past_end:
            st.warning(ui("The window runs past the end of the chromosome in: {samples}. Check that the bigWig files and the peak table "
                          "are from the same genome build.", lang,
                          "窓が染色体の端を越えています（{samples}）。bigWigファイルとpeak表が同じゲノムビルドか確認してください。",
                          samples=", ".join(md_text(name) for name in past_end)))
        if (tracks.samples["covered_fraction"] == 0).all():
            st.warning(ui("None of the files has any signal entry in this window (chromosome names or genome build may not match).", lang,
                          "この窓にはどのファイルにも信号の記録がありません（染色体名かゲノムビルドが合っていない可能性があります）。"))
        group_order = list(dict.fromkeys(tracks.samples["group"]))
        st.plotly_chart(_atac_locus_figure(tracks, peaks, group_order, lang), width="stretch")
        st.caption(ui(
            "{chrom}:{start:,}-{end:,} (0-based start, end excluded); mean signal per {bin} bases; the same y axis for every sample; "
            "grey = {first}, orange = {second}. Peaks: red = significant opening, blue = significant closing, grey = not significant, "
            "dotted outline = not tested. Peaks drawn: {n}.", lang,
            "{chrom}:{start:,}-{end:,}（開始は0始まり、終了は含まない）。{bin}塩基ごとの平均信号。縦軸は全サンプル共通。"
            "灰色 = {first}、橙 = {second}。peak: 赤 = 有意なopening、青 = 有意なclosing、灰 = 有意でない、点線の枠 = 未検定。"
            "描いたpeak数: {n}。", chrom=md_text(locus["chrom"]), start=locus["start"], end=locus["end"], bin=int(bin_size),
            first=md_text(group_order[0]), second=md_text(group_order[1]) if len(group_order) > 1 else "-", n=len(peaks)))
        shown = tracks.samples[["sample", "group", "covered_fraction", "scale_factor", "window_max_signal"]].rename(columns={
            "covered_fraction": "covered_fraction_of_window", "window_max_signal": "window_max_after_scaling"})
        st.dataframe(shown, width="stretch", hide_index=True)
        if mode == "gene" and locus.get("n_peaks_other_chromosomes"):
            st.caption(ui("{n} peak(s) mapped to this gene lie on other chromosomes and are not in this window.", lang,
                          "この遺伝子に対応付けたpeakのうち{n}個は別の染色体にあり、この窓には含まれません。",
                          n=int(locus["n_peaks_other_chromosomes"])))
        for caveat, caveat_ja in zip(tracks.caveats, tracks.caveats_ja):
            st.caption(ui(caveat, lang, caveat_ja))
        download_button(ui("Download track values (CSV)", lang, "トラックの値をダウンロード（CSV）"),
                        tracks.table.pipe(csv_safe).to_csv(index=False, lineterminator="\n").encode("utf-8"),
                        file_name="BRIM_ATAC_locus_tracks.csv", mime="text/csv", key="atac_bw_download")


def _atac_set_test_inputs():
    """The DAR table and peak-gene edges a gene-set test reads, or (None, None) when not ready."""
    results = st.session_state.get("atac_results")
    edges = st.session_state.get("atac_peak_gene_edges")
    if results is None or edges is None or edges.empty or "gene_symbol" not in edges:
        return None, None
    return results, edges


def _atac_set_test_current(results, edges):
    """The stored gene-set test result if its inputs are still the live ones, else None (never show a stale result)."""
    stored = st.session_state.get("atac_set_test")
    if not isinstance(stored, dict) or stored.get("result") is None:
        return None
    if stored["result"].summary.get("inputs_digest") != brim_atac_sets.inputs_digest(results, edges):
        return None
    return stored["result"]


def _atac_set_test_gene_sets(source, species, lang):
    """Gene sets and their provenance record for the chosen source; shows a hint and returns (None, None) if not ready."""
    if source == "kegg":
        library = "KEGG_2019_Mouse" if species == "Mouse" else "KEGG_2021_Human"
        with open(resolve_gene_set(library), "rb") as library_file:
            data = library_file.read()
        gene_sets = brim_atac_sets.read_gmt_gene_sets(data)
        st.caption(ui(f"Bundled library {library} ({len(gene_sets)} pathways, evaluated locally; nothing is sent out).", lang,
                      f"同梱ライブラリ {library}（{len(gene_sets)}経路、手元で計算。外部には送信しません）。"))
        return gene_sets, {"kind": "bundled_library", "library": library, "n_sets": len(gene_sets),
                           "sha256": brim_provenance.file_checksum(data)}
    if source == "custom_list":
        name = st.text_input(ui("Gene set name", lang, "遺伝子セットの名前"), value="My gene set", key="atac_set_name")
        text = st.text_area(ui("Gene symbols (separate with spaces, commas or new lines)", lang,
                               "遺伝子シンボル（空白・カンマ・改行で区切る）"), key="atac_set_genes", height=110)
        genes = brim_atac_sets.parse_gene_list(text)
        if not genes:
            st.info(ui("Enter at least three gene symbols.", lang, "遺伝子シンボルを3個以上入力してください。"))
            return None, None
        label = name.strip() or "My gene set"
        return {label: genes}, {"kind": "pasted_list", "name": label, "n_genes": len(genes),
                                "sha256": brim_provenance.file_checksum("\n".join(genes).encode("utf-8"))}
    uploaded = st.file_uploader(ui("Gene-set file (GMT)", lang, "遺伝子セットファイル（GMT）"), type=["gmt", "txt"],
                                key="atac_set_gmt")
    if uploaded is None:
        st.info(ui("Upload a GMT file: one set per line, tab-separated (name, description, genes).", lang,
                   "GMTファイルをアップロードしてください（1行に1セット、タブ区切りで 名前・説明・遺伝子）。"))
        return None, None
    data = uploaded.getvalue()
    try:
        gene_sets = brim_atac_sets.read_gmt_gene_sets(data)
    except brim_atac_sets.AtacSetTestError as error:
        st.error(md_text(error))
        return None, None
    return gene_sets, {"kind": "uploaded_gmt", "file_name": getattr(uploaded, "name", None), "n_sets": len(gene_sets),
                       "sha256": brim_provenance.file_checksum(data)}


def _render_atac_set_test_plot(table, lang):
    """Observed mean log2 fold change of the best sets against the 95% range of equal-size random sets."""
    tested = table[table["status"] == "tested"].sort_values(["padj_sets", "empirical_p", "set_name"]).head(20)
    if tested.empty:
        return
    tested = tested.iloc[::-1]
    figure = go.Figure()
    set_labels = tested["set_name"].map(html_text)           # set names come from the user's file; plotly reads HTML in labels
    figure.add_trace(go.Scatter(
        x=tested["null_mean_log2FC"], y=set_labels, mode="markers", name=ui("random sets (95% range)", lang, "ランダムな集合（95%範囲）"),
        marker={"color": "#9aa0a6", "size": 6},
        error_x={"type": "data", "symmetric": False, "array": tested["null_high_log2FC"] - tested["null_mean_log2FC"],
                 "arrayminus": tested["null_mean_log2FC"] - tested["null_low_log2FC"], "color": "#9aa0a6", "thickness": 2},
    ))
    figure.add_trace(go.Scatter(
        x=tested["mean_log2FC"], y=set_labels, mode="markers", name=ui("observed set", lang, "実際の集合"),
        marker={"color": "#1a73e8", "size": 10},
    ))
    figure.update_layout(xaxis_title=ui("mean log2 fold change of accessibility", lang, "accessibilityのlog2倍率変化の平均"),
                         yaxis_title=None, height=max(260, 26 * len(tested) + 120), legend={"orientation": "h", "y": 1.08})
    st.plotly_chart(figure, width="stretch")


def _render_atac_set_test_result(result, lang):
    summary = result.summary
    settings = summary["settings"]
    table = result.table
    metrics = st.columns(3)
    metrics[0].metric(ui("Sets tested", lang, "検定した集合数"), summary["counts"]["sets_tested"])
    metrics[1].metric(ui("Background genes", lang, "背景遺伝子数"), summary["background_size"])
    metrics[2].metric(ui("Trend corrected", lang, "強度依存の補正"),
                      ui("yes", lang, "あり") if settings["correct_trend"] else ui("no", lang, "なし"))
    contrast = st.session_state.get("atac_contrast")
    if isinstance(contrast, dict) and contrast.get("test") and contrast.get("reference"):
        st.caption(ui("Fold change = {test} / {reference}.", lang, "倍率 = {test} / {reference}。",
                      test=md_text(contrast["test"]), reference=md_text(contrast["reference"])))
    group_sizes = (st.session_state["atac_results"].attrs.get("samples_by_condition") or {})
    if group_sizes and min(group_sizes.values()) < 3:
        st.warning(ui("Fewer than three samples in a group: treat every result here as exploratory.", lang,
                      "1群あたり3サンプル未満です。ここでの結果はすべて探索的なものとして扱ってください。"))
    _source_record = summary.get("gene_set_source") or {}
    st.caption(ui(
        "Run with: gene sets = {source}; {permutations:,} random sets; seed {seed}; at least {min_genes} genes per set; "
        "{distance}; {trend}.", lang,
        "実行条件: 遺伝子セット = {source}、ランダム集合 {permutations:,}個、乱数の種 {seed}、1集合あたり最小{min_genes}遺伝子、"
        "{distance}、{trend}。",
        source=md_text(_source_record.get("library") or _source_record.get("name") or _source_record.get("file_name")
                       or _source_record.get("kind") or "-"), permutations=settings["n_permutations"],
        seed=settings["seed"], min_genes=settings["min_genes"],
        distance=(ui("peaks within {d:,} bp of the TSS", lang, "TSSから{d:,}bp以内のpeak", d=settings["max_abs_distance_to_tss"])
                  if settings["max_abs_distance_to_tss"] is not None else ui("all distances", lang, "距離の制限なし")),
        trend=ui("trend removed", lang, "強度依存の補正あり") if settings["correct_trend"] else ui("no trend removal", lang, "強度依存の補正なし")))
    st.caption(ui(summary["background_definition"], lang, summary["background_definition_ja"]))
    st.caption(ui(summary["statistic_definition"], lang, summary["statistic_definition_ja"]))
    _testing = summary["multiple_testing"]
    st.caption(ui(_testing["note"], lang, _testing["note_ja"]))
    if _testing["n_sets_tested"]:
        _needed = _testing["sets_needed_at_floor_for_padj_below_reference"]
        _floor_text = (
            ui("The smallest possible p-value with {n:,} random sets is {floor:.2g}. With {m} sets tested, ", lang,
               "ランダム集合{n:,}個で得られる最小のp値は{floor:.2g}です。検定した集合が{m}個のとき、", n=settings["n_permutations"],
               floor=_testing["p_value_floor"], m=_testing["n_sets_tested"]))
        if _needed > 1:
            st.info(_floor_text + ui("if the other sets are not significant, {k} sets at that floor are needed before any padj "
                                     "falls below 0.05 (sets just above the floor can also do it). If every padj is above 0.05, "
                                     "more random sets may be needed before concluding that nothing is shifted.", lang,
                                     "ほかの集合が有意でないとき、padjが0.05を下回るには、その下限に達する集合が{k}個必要です"
                                     "（下限のすぐ上の集合でも下回ることがあります）。すべてのpadjが0.05より大きい場合は、"
                                     "何も動いていないと結論する前にランダム集合を増やす必要があるかもしれません。", k=_needed))
    st.caption(ui(summary["set_tests_are_new_tests"], lang,
                  "集合単位のp値は、peak倍率変化に対する新しい検定です。ATACやRNAのpadjとは別に計算し、これらと組み合わせることはありません。"))
    _corrected_suffix = ui(" (trend-corrected)", lang, "（強度補正後）") if settings["correct_trend"] else ""
    shown = table.sort_values(["padj_sets", "empirical_p", "set_name"], na_position="last").copy()
    shown["status"] = shown["status"].map({
        "tested": ui("tested", lang, "検定済み"), "too_few_genes": ui("too few genes", lang, "遺伝子数不足"),
        "empty_set": ui("empty set", lang, "空の集合")}).fillna(shown["status"])
    display = shown.rename(columns={
        "status": ui("Status", lang, "状態"),
        "set_name": ui("Set", lang, "集合"), "n_genes_with_peaks": ui("Genes with peaks", lang, "peakのある遺伝子数"),
        "n_peaks": ui("Peak-gene links", lang, "peak-遺伝子の対応数"),
        "fold_change": ui("Fold change", lang, "倍率") + _corrected_suffix,
        "null_mean_log2FC": ui("Random-set mean (log2)", lang, "ランダム集合の平均"),
        "mean_log2FC": ui("Mean log2 fold change", lang, "log2倍率変化の平均") + _corrected_suffix,
        "empirical_p": ui("p (permutation)", lang, "p値（並べ替え）"),
        "padj_sets": ui("padj (across sets)", lang, "padj（集合間）"),
    })
    keep = [ui("Set", lang, "集合"), ui("Status", lang, "状態"), ui("Genes with peaks", lang, "peakのある遺伝子数"),
            ui("Fold change", lang, "倍率") + _corrected_suffix, ui("p (permutation)", lang, "p値（並べ替え）"),
            ui("padj (across sets)", lang, "padj（集合間）"), ui("Mean log2 fold change", lang, "log2倍率変化の平均") + _corrected_suffix,
            ui("Random-set mean (log2)", lang, "ランダム集合の平均"), ui("Peak-gene links", lang, "peak-遺伝子の対応数")]
    st.dataframe(display[keep], width="stretch", hide_index=True)
    _render_atac_set_test_plot(table, lang)
    not_tested = int((table["status"] != "tested").sum())
    if not_tested:
        st.caption(ui(f"{not_tested} set(s) were not tested (fewer than {settings['min_genes']} genes with a tested peak, "
                      "or empty). They are not 'not significant'.", lang,
                      f"{not_tested}個の集合は検定していません（検定済みpeakのある遺伝子が{settings['min_genes']}個未満、または空）。"
                      "「有意でない」という意味ではありません。"))
    for caveat, caveat_ja in zip(summary["caveats"], summary["caveats_ja"]):
        st.caption("• " + ui(caveat, lang, caveat_ja))
    tested_names = table.loc[table["status"] == "tested", "set_name"].tolist()
    if tested_names:
        with st.expander(ui("Genes and peaks behind a set", lang, "集合の遺伝子とpeak")):
            chosen = st.selectbox(ui("Set", lang, "集合"), tested_names, key="atac_set_detail_choice")      # options are plain text
            st.dataframe(result.gene_detail[result.gene_detail["set_name"] == chosen], width="stretch", hide_index=True)
    download_button(ui("Download gene-set test table", lang, "集合検定の表をダウンロード"),
                    table.pipe(csv_safe).to_csv(index=False, lineterminator="\n").encode("utf-8"),
                    file_name="BRIM_ATAC_gene_set_tests.csv", mime="text/csv", key="atac_set_download_table")
    download_button(ui("Download genes and peaks", lang, "遺伝子とpeakの表をダウンロード"),
                    result.gene_detail.pipe(csv_safe).to_csv(index=False, lineterminator="\n").encode("utf-8"),
                    file_name="BRIM_ATAC_gene_set_test_genes.csv", mime="text/csv", key="atac_set_download_genes")


def _render_atac_gene_set_test(lang):
    """Exploratory gene-set accessibility test: does accessibility near all genes of a set shift together?"""
    results, edges = _atac_set_test_inputs()
    if results is None:
        return
    st.subheader(ui("Gene-set accessibility test (exploratory)", lang, "遺伝子セットのaccessibility検定（探索的）"))
    st.caption(ui(
        "With few replicates, individual peaks often do not reach significance. This asks a different question: does accessibility near "
        "all genes of a set shift together? It reports an association only. It is computed separately from the peak-level padj but "
        "from the same fold changes.", lang,
        "サンプル数が少ないと、個々のpeakは有意になりにくくなります。ここでは別の問いを立てます: 遺伝子セット全体で、"
        "近くのaccessibilityがそろって動いているか。関連を見るだけの探索的な結果です。peak単位のpadjとは別に計算しますが、"
        "同じ倍率変化を使っています。"))
    has_intensity = "baseMean" in results and bool(results["baseMean"].notna().any())
    source = st.radio(
        ui("Gene-set source", lang, "遺伝子セットの入力元"), ["kegg", "custom_list", "gmt"], horizontal=True, key="atac_set_source",
        format_func=lambda value: {"kegg": ui("Bundled KEGG pathways", lang, "同梱のKEGG経路"),
                                   "custom_list": ui("My gene list", lang, "自分の遺伝子リスト"),
                                   "gmt": ui("GMT file", lang, "GMTファイル")}[value])
    gene_sets, source_record = _atac_set_test_gene_sets(source, st.session_state.get("atac_species"), lang)
    columns = st.columns(2)
    correct_trend = columns[0].checkbox(
        ui("Remove the intensity-dependent trend first", lang, "先に、強度に依存する偏りを取り除く"),
        value=has_intensity, disabled=not has_intensity, key="atac_set_trend",
        help=ui("A depth or noise difference between the groups tilts fold changes with peak strength. This subtracts, "
                "for peaks of similar strength, the typical fold change, and keeps localized changes.", lang,
                "2群のリード深度やノイズの違いで、peakの強さに応じて倍率変化が傾くことがあります。"
                "強さの近いpeakの典型的な倍率変化を引いて、局所的な変化を残します。"))
    if not has_intensity:
        columns[0].caption(ui("This DAR table has no baseMean, so the correction is unavailable. Use a peak count matrix "
                              "(BRIM then records baseMean) or add a baseMean column.", lang,
                              "このDAR表にはbaseMeanが無いため、補正は使えません。peak count matrixを使うか（BRIMがbaseMeanを記録します）、"
                              "baseMean列を追加してください。"))
    ignore_case = columns[1].checkbox(
        ui("Ignore upper/lower case", lang, "大文字小文字を区別しない"),
        value=True, key="atac_set_ignore_case",
        help=ui("The bundled KEGG libraries store symbols in capitals; mouse symbols are mixed case. The conversion is "
                "recorded in the export.", lang,
                "同梱のKEGGライブラリは大文字で記録され、マウスの遺伝子名は大文字小文字が混在します。この変換は出力に記録されます。"))
    limit_distance = columns[1].checkbox(ui("Only peaks near the TSS", lang, "TSS近傍のpeakだけを使う"), value=False,
                                         key="atac_set_limit_distance")
    max_distance = None
    if limit_distance:
        max_distance = int(columns[1].number_input(ui("Maximum distance to the TSS (bp)", lang, "TSSまでの最大距離（bp）"),
                                                   min_value=0, value=50_000, step=1000, key="atac_set_max_distance"))
    permutations = int(columns[0].selectbox(ui("Random sets (permutations)", lang, "ランダム集合の数（並べ替え回数）"),
                                            [1000, 5000, 10_000, 20_000], index=2, key="atac_set_permutations"))
    seed = int(columns[0].number_input(ui("Random seed", lang, "乱数の種"), min_value=0, value=1, step=1, key="atac_set_seed"))
    min_genes = int(columns[1].number_input(ui("Minimum genes per set", lang, "1集合あたりの最小遺伝子数"), min_value=2,
                                            value=brim_atac_sets.DEFAULT_MIN_GENES, step=1, key="atac_set_min_genes"))
    if st.button(ui("Run gene-set test", lang, "遺伝子セット検定を実行"), key="atac_set_run", disabled=gene_sets is None):
        try:
            with st.spinner(ui("Running permutations...", lang, "並べ替えを実行中...")):
                st.session_state["atac_set_test"] = {"result": brim_atac_sets.run_atac_gene_set_tests(
                    results, edges, gene_sets, correct_trend=bool(correct_trend and has_intensity),
                    n_permutations=permutations, seed=seed, min_genes=min_genes, max_abs_distance_to_tss=max_distance,
                    match_case=not ignore_case, gene_set_source=source_record)}
        except brim_atac_sets.AtacSetTestError as error:
            st.session_state["atac_set_test"] = None
            st.error(md_text(error))
    stored_present = isinstance(st.session_state.get("atac_set_test"), dict)
    current = _atac_set_test_current(results, edges)
    if current is not None:
        _render_atac_set_test_result(current, lang)
    elif stored_present:
        st.session_state["atac_set_test"] = None
        st.warning(ui("The peaks or their gene mapping changed after this test ran. Run it again.", lang,
                      "このテストの実行後に、peakまたは遺伝子への対応付けが変わりました。もう一度実行してください。"))
    st.divider()


def _render_atac_results(lang):
    results = st.session_state.get("atac_results")
    if results is None:
        return
    if not p7_reference_current():
        st.warning(ui("Reference changed; annotate peaks again.", lang, "参照が変わったため、peakの対応付けを再実行してください。"))
    st.divider()
    st.subheader(ui("ATAC-seq results", lang, "ATAC-seq結果"))
    _render_atac_validation_summary(results, lang)
    warnings = results.attrs.get("warnings", [])
    for warning in warnings:
        st.warning(warning)
    significant = int(results["is_significant"].sum())
    not_tested_mask = results["padj_is_na"].astype(bool)
    if "lfc_is_na" in results:
        not_tested_mask = not_tested_mask | results["lfc_is_na"].astype(bool)
    not_tested = int(not_tested_mask.sum())
    metrics = st.columns(4)
    metrics[0].metric(ui("Peaks", lang, "peak数"), len(results))
    metrics[1].metric(ui("Significant", lang, "有意"), significant)
    metrics[2].metric(ui("Not tested", lang, "未検定"), not_tested)
    metrics[3].metric(ui("Mapped peaks", lang, "対応付け済みpeak"),
                      0 if st.session_state.get("atac_peak_gene_edges") is None
                      or "peak_id" not in st.session_state["atac_peak_gene_edges"]
                      else st.session_state["atac_peak_gene_edges"]["peak_id"].nunique())
    plot_data = results.copy()
    plot_data["minus_log10_padj"] = -np.log10(plot_data["padj"].clip(lower=np.finfo(float).tiny))
    figure = px.scatter(
        plot_data, x="log2FoldChange", y="minus_log10_padj",
        color="accessibility_direction", hover_name="peak_id",
        labels={"log2FoldChange": "log2 fold change", "minus_log10_padj": "-log10(padj)"},
    )
    st.plotly_chart(figure, width="stretch")
    download_figure_html(figure, "BRIM_ATAC_DAR_plot", "atac_dar_plot_html")
    st.caption(_atac_plot_caption(results, (st.session_state.get("atac_validation_report") or {}).get("thresholds"),
                                  "DAR peak", lang))
    st.dataframe(results, width="stretch")
    download_button(
        ui("Download DAR table", lang, "DAR表をダウンロード"), results.pipe(csv_safe).to_csv(index=False, lineterminator="\n").encode("utf-8"),
        file_name="BRIM_ATAC_DAR_results.csv", mime="text/csv", key="atac_download_dar",
    )
    edges = st.session_state.get("atac_peak_gene_edges")
    if edges is not None and edges.empty:
        st.warning(ui("No peak was mapped to any gene with the current annotation settings "
                      "(check the species/genome build, the distance limit, or provide a peak-gene mapping file).", lang,
                      "現在のアノテーション設定では、どのpeakも遺伝子に対応付けられませんでした"
                      "（種・ゲノムビルド、距離の上限、またはpeak–gene対応ファイルを確認してください）。"))
    elif edges is not None:
        st.subheader(ui("Peak–gene annotation", lang, "peak–geneアノテーション"))
        st.dataframe(edges, width="stretch")
        download_button(
            ui("Download peak–gene edges", lang, "peak–gene edgeをダウンロード"),
            edges.pipe(csv_safe).to_csv(index=False, lineterminator="\n").encode("utf-8"), file_name="BRIM_ATAC_peak_gene_edges.csv",
            mime="text/csv", key="atac_download_edges",
        )
    unmapped = st.session_state.get("atac_unmapped_peaks")
    if unmapped is not None:
        st.subheader(ui("Unmapped peaks", lang, "未対応付けpeak"))
        st.dataframe(unmapped, width="stretch")
    _render_atac_pvalue_check(results, lang)
    _render_atac_gene_set_test(lang)
    _render_atac_signal_tracks(results, edges, lang)
    _render_atac_descriptive_views(results, edges, lang)


def _render_atac_annotation_controls(lang):
    results = st.session_state.get("atac_results")
    if results is None:
        # These widgets are not drawn without results, and Streamlit drops the state of undrawn widgets; re-assigning
        # keeps the user's species/build/window across an ATAC reset instead of falling back to Human/hg38.
        for _key in ("atac_species", "atac_genome_build", "atac_upstream", "atac_downstream",
                     "atac_maximum_distance", "atac_user_mapping_separator", "atac_user_mapping_coordinate_system"):
            if _key in st.session_state:
                st.session_state[_key] = st.session_state[_key]
        return
    with st.expander(ui("Annotation settings", lang, "アノテーション設定"), expanded=False):
        species = st.radio(
            ui("Species", lang, "種"), ["Human", "Mouse"], horizontal=True, key="atac_species",
            on_change=reset_atac_species_mapping,
        )
        available_builds = ["hg38"] if species == "Human" else ["mm10"]
        build = st.selectbox(
            ui("Genome build (selected explicitly)", lang, "ゲノムビルド（明示選択）"),
            available_builds, key="atac_genome_build", on_change=reset_peak_mapping_results,
        )
        columns = st.columns(3)
        upstream = int(columns[0].number_input(ui("Promoter upstream (bp)", lang, "プロモーター上流（bp）"),
                                                 min_value=0, value=2000, step=100, key="atac_upstream",
                                                 on_change=reset_peak_mapping_results))
        downstream = int(columns[1].number_input(ui("Promoter downstream (bp)", lang, "プロモーター下流（bp）"),
                                                   min_value=0, value=500, step=100, key="atac_downstream",
                                                   on_change=reset_peak_mapping_results))
        maximum_distance = int(columns[2].number_input(ui("Nearest-TSS maximum distance (bp)", lang, "nearest TSS最大距離（bp）"),
                                                         min_value=0, value=100_000, step=10_000,
                                                         key="atac_maximum_distance", on_change=reset_peak_mapping_results))
        user_mapping = st.file_uploader(
            ui("Optional user-provided peak–gene mapping", lang, "任意のuser-provided peak–gene mapping"),
            type=["csv", "tsv", "txt"], key="atac_user_mapping_file",
        )
        user_mapping_separator = _atac_separator(st.selectbox(
            ui("User mapping delimiter", lang, "user mappingの区切り文字"), ["CSV", "TSV"],
            key="atac_user_mapping_separator", on_change=reset_peak_mapping_results,
        ))
        user_mapping_coordinates = st.selectbox(
            ui("User mapping coordinate system", lang, "user mappingの座標系"),
            ["peak_id", "0-based", "1-based"], key="atac_user_mapping_coordinate_system",
            format_func=lambda value: ui("Not applicable: standardized peak_id", lang, "該当なし: 標準化済みpeak_id")
            if value == "peak_id" else ("0-based half-open" if value == "0-based" else "1-based closed"),
            on_change=reset_peak_mapping_results,
        )
        user_signature = _atac_uploaded_signature(user_mapping, "peak_gene_mapping")
        if user_signature != st.session_state.get("atac_user_mapping_signature"):
            reset_peak_mapping_results()
            st.session_state["atac_user_mapping_signature"] = user_signature
            st.session_state["atac_user_mapping_provenance"] = (
                _atac_input_record(user_mapping, "peak_gene_mapping") if user_mapping is not None else None
            )
        id_reference = None
        if st.session_state.get("p7_id_mode", False):
            st.info(ui("Select the mouse mm10/M25 reference; matching IDs do not prove equal gene positions between releases.", lang,
                       "マウスmm10/M25の参照を選択してください。IDが一致しても参照版間の遺伝子位置が同一とは限りません。"))
            st.caption(ui("Select the bundled file: references/genome_annotations/mm10_genes.tsv.gz", lang,
                          "アプリのフォルダ内の references/genome_annotations/mm10_genes.tsv.gz を選んでください。"))
            id_reference = st.file_uploader(ui("Mouse M25 reference gzip", lang, "マウスM25参照ファイル（gzip）"), type=["gz"], key="p7_ref_upload",
                                            on_change=p7_reset_reference)
        if st.button(ui("Annotate peaks", lang, "peakをアノテーション"), key="atac_annotate"):
            try:
                if st.session_state.get("p7_id_mode", False):
                    p7_reset_reference()
                standardized, transform = brim_atac.standardize_chromosomes(results, build)
                standardized.attrs = results.attrs.copy()
                standardized.attrs["transforms"] = list(results.attrs.get("transforms", ())) + [asdict(transform)]
                if st.session_state.get("p7_id_mode", False):
                    import phase7_id_reference as p7_id_reference
                    if build != "mm10" or species != "Mouse" or id_reference is None or user_mapping is not None:
                        raise ValueError(ui("Select the mouse M25 reference and omit user mapping for this experiment.", lang,
                                            "マウスM25参照を選び、任意mappingを外してください。"))
                    prepared = p7_id_reference.prepare_mm10_snapshot(id_reference.getvalue())
                    genes = p7_id_reference.verified_gene_frame(prepared["eight_csv"], prepared["eight_sha256"])
                    genes.attrs["reference"] = {"build": "mm10", "release": "M25",
                                                "source_build": prepared["source_build"],
                                                "analysis_build": prepared["analysis_build"],
                                                "build_alias": "GRCm38 -> mm10 (no coordinate conversion)",
                                                "source_gzip_sha256": prepared["source_sha256"],
                                                "derived_six_sha256": prepared["six_sha256"],
                                                "id_map_sha256": prepared["id_map_sha256"],
                                                "derived_sha256": prepared["eight_sha256"],
                                                "transform": "explicit_ensembl_version_removal",
                                                "changed_rows": prepared["changed_rows"],
                                                "release_notice": "Matching identifiers do not prove equal gene positions or TSS across releases."}
                else:
                    genes = brim_atac.load_gene_annotation(build)
                user_edges = (
                    brim_atac.read_peak_gene_mapping(
                        user_mapping, user_mapping_separator, standardized,
                        None if user_mapping_coordinates == "peak_id" else user_mapping_coordinates,
                    ) if user_mapping is not None else None
                )
                promoter_edges = brim_atac.map_peaks_to_promoters(standardized, genes, upstream, downstream)
                nearest_edges = brim_atac.map_peaks_to_nearest_tss(standardized, genes, maximum_distance)
                edges = brim_atac.merge_peak_gene_evidence(user_edges, promoter_edges, nearest_edges)
                if st.session_state.get("p7_id_mode", False) and edges.empty:
                    raise ValueError(ui("No peak–gene mappings found. Check reference build, chromosome names, and mapping distance.", lang,
                                        "対応するpeakと遺伝子がありません。参照の版、染色体名、距離設定を確認してください。"))
                mapped = set() if edges.empty else set(edges["peak_id"])
                if not st.session_state.get("p7_id_mode", False):
                    st.session_state["atac_results"] = standardized
                st.session_state["atac_peak_gene_edges"] = edges
                st.session_state["atac_unmapped_peaks"] = standardized.loc[~standardized["peak_id"].isin(mapped)].copy()
                settings = {"species": species, "genome_build": build, "upstream": upstream,
                            "downstream": downstream, "max_distance": maximum_distance}
                st.session_state["atac_mapping_settings"] = settings
                st.session_state["atac_qc_summary"] = brim_atac.summarize_atac_qc(standardized, edges, settings)
                st.session_state["atac_reference_metadata"] = dict(genes.attrs["reference"])
                if st.session_state.get("p7_id_mode", False):
                    st.session_state["p7_reference_bytes"] = prepared["eight_csv"]
                    st.session_state["p7_reference_hash"] = prepared["eight_sha256"]
                    st.session_state["p7_reference_id_map"] = prepared["id_map_csv"]
                if user_edges is not None:
                    mapping_provenance = dict(st.session_state["atac_user_mapping_provenance"])
                    mapping_provenance.update({
                        "coordinate_system": user_edges.attrs["coordinate_system"],
                        "transform_log": user_edges.attrs["transforms"],
                        "matched_peaks": int(user_edges["peak_id"].nunique()),
                        "mapping_edges": int(len(user_edges)),
                    })
                    st.session_state["atac_applied_user_mapping"] = mapping_provenance
                    report = dict(st.session_state["atac_validation_report"])
                    report["user_mapping"] = mapping_provenance
                    st.session_state["atac_validation_report"] = report
                else:
                    st.session_state["atac_applied_user_mapping"] = None
                    _report = st.session_state.get("atac_validation_report")
                    if isinstance(_report, dict) and "user_mapping" in _report:
                        st.session_state["atac_validation_report"] = {k: v for k, v in _report.items() if k != "user_mapping"}
                if st.session_state.get("p7_id_mode", False):
                    st.session_state["atac_results"] = standardized
                if edges.empty:
                    st.warning(ui("Annotation finished, but no peak was mapped to any gene. Check the species, genome build, chromosome "
                                  "names and the mapping distance.", lang,
                                  "アノテーションは終了しましたが、遺伝子に対応付けられたpeakがありません。種・ゲノム版・染色体名・距離設定を確認してください。"))
                else:
                    st.success(ui("Peak annotation completed.", lang, "peakアノテーションが完了しました。"))
            except Exception as error:
                if st.session_state.get("p7_id_mode", False):
                    p7_reset_reference()
                    st.error(ui(f"Peak annotation failed: {error}", lang, f"peakの対応付けに失敗しました: {error}"))
                elif isinstance(error, brim_atac.ATACError):
                    st.error(str(error))
                elif (_file_message := friendly_file_error(error, lang)) is not None:
                    st.error(_file_message)
                else:
                    raise


def _render_atac_count_matrix_controls(uploaded_file, separator, lang):
    layout = st.radio(
        ui("Peak coordinate layout", lang, "peak座標形式"), ["index", "columns"], horizontal=True,
        format_func=lambda value: "chr:start-end index" if value == "index" else "chrom / start / end columns",
        key="atac_coordinate_layout", on_change=reset_atac_input,
    )
    coordinate_system = st.radio(
        ui("Input coordinate system", lang, "入力座標系"), ["0-based", "1-based"], horizontal=True,
        format_func=lambda value: "0-based half-open" if value == "0-based" else "1-based closed",
        key="atac_coordinate_system", on_change=reset_atac_input,
    )
    if st.button(ui("Load peak count matrix", lang, "peak count matrixを読み込む"), key="atac_load_counts"):
        try:
            counts = brim_atac.read_peak_count_matrix(uploaded_file, separator, layout, coordinate_system)
            st.session_state["atac_counts_df"] = counts
            st.session_state["atac_input_df"] = counts
            reset_atac_results()
            st.success(ui("Peak count matrix validated. Assign conditions below.", lang, "peak count matrixを検証しました。下で群を指定してください。"))
        except brim_atac.ATACError as error:
            st.error(str(error))
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            st.error(friendly_file_error(error, lang))
    counts = st.session_state.get("atac_counts_df")
    if counts is None:
        return
    sample_columns = [column for column in counts.columns if column not in {"peak_id", "chrom", "start", "end"}]
    st.caption(ui("Assign a condition to every ATAC sample.", lang, "すべてのATACサンプルに群を指定してください。"))
    # Pre-fill only from the RNA assignment of a sample with the same name.  Guessing by column
    # position could silently swap groups, so unmatched samples are left empty for the user.
    _rna_metadata = st.session_state.get("metadata")
    _rna_conditions = (_rna_metadata["condition"].astype(str).to_dict()
                       if st.session_state.get("upload_mode") == "single" and _rna_metadata is not None
                       and "condition" in _rna_metadata.columns else {})
    if any(sample in _rna_conditions for sample in sample_columns):
        st.caption(ui("Conditions were pre-filled from the RNA assignment of samples with the same name; samples without a match must be filled in.",
                      lang, "同じ名前のRNAサンプルの群割り当てを初期値にしました。一致しないサンプルは入力してください。"))
    assignments = {}
    for index, sample in enumerate(sample_columns):
        default = _rna_conditions.get(sample, "")
        assignments[sample] = st.text_input(sample, value=default, key=f"atac_condition_{sample}",
                                            on_change=reset_atac_results).strip()
    if not all(assignments.values()):
        st.warning(ui("Every sample needs a condition name.", lang, "すべてのサンプルに群名が必要です。"))
        return
    _mismatched = [sample for sample in sample_columns
                   if sample in _rna_conditions and assignments[sample] != _rna_conditions[sample]]
    if _mismatched:
        st.warning(ui("ATAC condition differs from the RNA assignment for samples with the same name: {samples}. "
                      "Make sure this is intended.", lang,
                      "同じ名前のサンプルで、ATACの群がRNAの割り当てと異なります: {samples}。意図したものか確認してください。",
                      samples=", ".join(_mismatched[:8]) + (" ..." if len(_mismatched) > 8 else "")))
    metadata = pd.DataFrame({"condition": pd.Series(assignments)})
    st.session_state["atac_metadata"] = metadata
    conditions = list(dict.fromkeys(metadata["condition"]))
    if len(conditions) < 2:
        st.warning(ui("At least two conditions are required for DAR.", lang, "DARには少なくとも2群が必要です。"))
        return
    contrast_columns = st.columns(2)
    reference = contrast_columns[0].selectbox(ui("Reference condition", lang, "基準群"), conditions,
                                                key="atac_reference_condition", on_change=reset_atac_results)
    test = contrast_columns[1].selectbox(ui("Test condition", lang, "比較群"), conditions,
                                          index=1, key="atac_test_condition", on_change=reset_atac_results)
    _render_atac_dar_run_controls(counts, metadata, reference, test, lang)


def _render_atac_dar_run_controls(counts, metadata, reference, test, lang):
    _selected_counts = metadata.loc[metadata["condition"].isin([reference, test]), "condition"].value_counts()
    _group_counts = {group: int(_selected_counts.get(group, 0)) for group in (reference, test)}
    _unavailable = reference == test or len(_group_counts) != 2 or min(_group_counts.values()) < 1 or sum(_group_counts.values()) <= 2
    if _unavailable:
        st.error(ui("Select two nonempty groups; 1 vs 1 cannot estimate dispersion. Add biological replicates.", lang,
                    "異なる2群を選んでください。1対1ではばらつきを推定できません。生物学的反復を追加してください。"))
    elif min(_group_counts.values()) < 3:
        st.warning(ui("At least one group has fewer than 3 samples. With n=1, within-group variability cannot be assessed; results are highly uncertain. Counts are assigned columns, not proof of independence. At least 3 per group are recommended.", lang,
                      "3検体未満の群があります。1検体の群では群内のばらつきを評価できず、結果は不確実です。表示数は列数であり独立性を保証しません。各群3検体以上を推奨します。"))
    normalization_labels = {
        None: ui("Select normalization…", lang, "正規化法を選択…"),
        "deseq2_median_of_ratios": "DESeq2 median-of-ratios",
        "total_reads_in_peaks": "Total reads in peaks",
        "user_supplied_size_factors": "User-supplied size factors",
    }
    normalization = st.selectbox(
        ui("Normalization (required)", lang, "正規化（必須）"), list(normalization_labels),
        format_func=normalization_labels.get, key="atac_normalization", on_change=reset_atac_results,
    )
    st.caption(ui("Median-of-ratios can be biased when accessibility changes globally; select it deliberately.", lang,
                  "accessibilityが全体的に変化する場合、median-of-ratiosは偏ることがあります。明示的に選択してください。"))
    prefilter = st.checkbox(ui("Enable pre-filter", lang, "事前フィルタを有効化"), value=False,
                             key="atac_prefilter_enabled", on_change=reset_atac_results)
    threshold = int(st.number_input(ui("Exclude peaks whose total count in the two compared groups is below", lang, "比較する2群のサンプルの合計countがこれ未満のpeakを除外"),
                                    min_value=0, value=10, key="atac_prefilter_total_count",
                                    disabled=not prefilter, on_change=reset_atac_results))
    threshold_columns = st.columns(2)
    padj_threshold = float(threshold_columns[0].number_input(ui("ATAC padj threshold", lang, "ATAC padj閾値"),
                                                               min_value=0.0, max_value=1.0, value=0.05,
                                                               key="atac_padj_threshold", on_change=reset_atac_results))
    lfc_threshold = float(threshold_columns[1].number_input(ui("ATAC |log2FC| threshold", lang, "ATAC |log2FC|閾値"),
                                                              min_value=0.0, value=1.0,
                                                              key="atac_lfc_threshold", on_change=reset_atac_results))
    factors = None
    if normalization == "user_supplied_size_factors":
        st.caption(ui("Provide a positive size factor for each sample.", lang, "各サンプルに正のsize factorを入力してください。"))
        factors = {sample: st.number_input(f"{sample} size factor", min_value=0.000001, value=1.0,
                                            key=f"atac_size_factor_{sample}", on_change=reset_atac_results)
                   for sample in metadata.index}
    if st.button(ui("Run DAR", lang, "DARを実行"), key="atac_run_dar", disabled=_unavailable):
        reset_atac_results()
        if normalization is None:
            st.error(ui("Select a normalization method before running DAR.", lang, "DAR実行前に正規化法を選択してください。"))
            return
        try:
            result = brim_atac.run_dar(
                counts, metadata, reference, test, normalization, n_cpus=safe_n_cpus(st.session_state.get("n_cores", 1)),
                padj_threshold=padj_threshold, lfc_threshold=lfc_threshold,
                prefilter_enabled=prefilter, prefilter_total_count=threshold, size_factors=factors,
                allow_single_replicate=True,
            )
            st.session_state["atac_results"] = result
            st.session_state["atac_validated_df"] = result
            st.session_state["atac_contrast"] = {"reference": reference, "test": test}
            st.session_state["atac_validation_report"] = {
                "source_mode": "count_matrix", "coordinate_system": st.session_state.get("atac_coordinate_system"),
                "column_map": None, "transforms": result.attrs.get("transforms", []),
                "thresholds": {"padj": padj_threshold, "log2FoldChange": lfc_threshold},
                "summary": {
                    "input_rows": len(counts), "valid_peaks": len(counts),
                    "result_peaks": len(result), "chromosomes": sorted(counts["chrom"].astype(str).unique()),
                    "duplicate_peak_ids": 0, "missing_coordinates": 0, "invalid_coordinates": 0,
                    "sample_size_warning": bool(result.attrs.get("sample_size_warning", False)),
                },
            }
            reset_peak_mapping_results()
            st.success(ui("DAR completed.", lang, "DARが完了しました。"))
        except Exception as error:
            st.error(ui(f"DAR failed: {error}", lang, f"DARに失敗しました: {error}"))


def _invalidate_dar_attempt():
    """Discard previous DAR-derived data while retaining the selected upload."""
    for key in ("atac_input_df", "atac_counts_df", "atac_metadata"):
        st.session_state[key] = None
    reset_atac_results()


def _render_atac_dar_table_controls(uploaded_file, separator, lang):
    try:
        uploaded_file.seek(0)
        source_columns = list(pd.read_csv(uploaded_file, sep=separator, nrows=0).columns)
    except Exception as error:
        _invalidate_dar_attempt()
        st.error(ui(f"Could not read DAR header: {error}", lang, f"DARヘッダーを読めません: {error}"))
        return
    st.caption(ui("Confirm a source column when automatic alias detection is insufficient.", lang,
                  "自動alias認識で不十分な場合は、元の列を明示指定してください。"))
    column_map = {}
    for target in ("chrom", "start", "end", "log2FoldChange", "padj"):
        selected = st.selectbox(target, ["Automatic"] + source_columns, key=f"atac_map_{target}",
                                on_change=reset_atac_results)
        if selected != "Automatic":
            column_map[target] = selected
    coordinate_system = st.radio(ui("Input coordinate system", lang, "入力座標系"), ["0-based", "1-based"],
                                 horizontal=True, key="atac_dar_coordinate_system", on_change=reset_atac_results)
    columns = st.columns(2)
    padj_threshold = float(columns[0].number_input(ui("ATAC padj threshold", lang, "ATAC padj閾値"), 0.0, 1.0, 0.05,
                                                     key="atac_dar_padj_threshold", on_change=reset_atac_results))
    lfc_threshold = float(columns[1].number_input(ui("ATAC |log2FC| threshold", lang, "ATAC |log2FC|閾値"), 0.0, value=1.0,
                                                    key="atac_dar_lfc_threshold", on_change=reset_atac_results))
    contrast_columns = st.columns(2)
    reference = contrast_columns[0].text_input(
        ui("Reference condition (required)", lang, "基準群（必須）"), key="atac_dar_reference_condition",
        on_change=reset_atac_results,
    ).strip()
    test = contrast_columns[1].text_input(
        ui("Test condition (required)", lang, "比較群（必須）"), key="atac_dar_test_condition",
        on_change=reset_atac_results,
    ).strip()
    st.caption(ui("Enter the exact DAR contrast labels. BRIM does not infer direction from a file name or reverse log2FC.", lang,
                  "DARのcontrastラベルを正確に入力してください。BRIMはファイル名から方向を推測せず、log2FCを反転しません。"
                  "ラベルは入力どおりに扱われます。reference/testを取り違えると増減が逆に解釈されますが、"
                  "データからは検出できません。元のDAR表・DEGの比較方向を確認してください。"))
    st.caption(ui("Existing peak IDs are preserved; after 1-based coordinate conversion they may differ from the converted coordinates.", lang,
                  "既存のpeak IDは保持されます。1-based座標の変換後、IDの座標表示と変換後の座標が一致しない場合があります。"))
    if st.button(ui("Validate DAR table", lang, "DAR表を検証"), key="atac_validate_dar"):
        _invalidate_dar_attempt()
        if not reference or not test or reference == test:
            st.error(ui("Reference and test conditions must be non-empty and different.", lang,
                        "基準群と比較群は空でなく、異なる名前にしてください。"))
            return
        try:
            result = brim_atac.read_dar_table(uploaded_file, separator, padj_threshold, lfc_threshold,
                                               coordinate_system, column_map or None)
            st.session_state["atac_input_df"] = result
            st.session_state["atac_validated_df"] = result
            st.session_state["atac_results"] = result
            st.session_state["atac_contrast"] = {"reference": reference, "test": test}
            st.session_state["atac_validation_report"] = {
                "source_mode": "dar_table", "coordinate_system": coordinate_system, "column_map": column_map,
                "transforms": result.attrs.get("transforms", []),
                "thresholds": {"padj": padj_threshold, "log2FoldChange": lfc_threshold},
                "summary": {
                    "input_rows": len(result), "valid_peaks": len(result), "result_peaks": len(result),
                    "chromosomes": sorted(result["chrom"].astype(str).unique()), "duplicate_peak_ids": 0,
                    "missing_coordinates": 0, "invalid_coordinates": 0, "sample_size_warning": False,
                },
            }
            reset_peak_mapping_results()
            st.success(ui("DAR table validated.", lang, "DAR表を検証しました。"))
        except Exception as error:
            _invalidate_dar_attempt()
            st.error(str(error))


def render_atac_ui(lang):
    """Render the Phase 2 ATAC-only UI using the Streamlit-free core module."""
    st.header(ui("ATAC-seq analysis", lang, "ATAC-seq解析"))
    st.caption(ui("Analyze ATAC-seq on its own here. After peaks are annotated and RNA DEG results exist, the Integration sub-tab appears.", lang,
                  "ATAC-seqをここで単独解析できます。peakをアノテーションし、RNAのDEG結果がそろうと「統合解析」サブタブが表示されます。"))
    mode = st.radio(
        ui("ATAC input mode", lang, "ATAC入力モード"), ["count_matrix", "dar_table"], horizontal=True,
        format_func=lambda value: ui("Peak count matrix", lang, "peak count matrix")
        if value == "count_matrix" else ui("Analyzed DAR table", lang, "解析済みDAR表"),
        key="atac_input_mode", on_change=reset_atac_input,
    )
    separator_label = st.selectbox(ui("File delimiter", lang, "区切り文字"), ["CSV", "TSV"], key="atac_separator",
                                    on_change=reset_atac_input)
    uploaded_file = st.file_uploader(ui("ATAC input file", lang, "ATAC入力ファイル"), type=["csv", "tsv", "txt"],
                                     key=f"atac_{mode}_file")
    signature = _atac_uploaded_signature(uploaded_file, mode)
    if signature != st.session_state.get("atac_uploaded_file_signature"):
        reset_atac_input()
        st.session_state["atac_uploaded_file_signature"] = signature
        if uploaded_file is not None:
            st.session_state["atac_input_provenance"] = _atac_input_record(uploaded_file, mode)
    if uploaded_file is None:
        st.info(ui("Upload a peak count matrix or an analyzed DAR table to begin.", lang,
                   "開始するにはpeak count matrixまたは解析済みDAR表をアップロードしてください。"))
        return
    separator = _atac_separator(separator_label)
    if mode == "count_matrix":
        _render_atac_count_matrix_controls(uploaded_file, separator, lang)
    else:
        _render_atac_dar_table_controls(uploaded_file, separator, lang)
    _render_atac_annotation_controls(lang)
    _render_atac_results(lang)


def _integration_species_name():
    """Translate the explicit RNA species metadata to the integration contract."""
    return {"hsa": "Human", "mmu": "Mouse"}.get(st.session_state.get("sp", {}).get("org"))


def _integration_thresholds():
    """Read the already selected RNA and ATAC thresholds without applying defaults."""
    atac = (st.session_state.get("atac_validation_report") or {}).get("thresholds") or {}
    return {
        "rna_padj": float(st.session_state.get("padj_t", 0.05)),
        "rna_lfc": float(st.session_state.get("lfc_t", 1.0)),
        "atac_padj": float(atac.get("padj", 0.05)),
        "atac_lfc": float(atac.get("log2FoldChange", 1.0)),
    }


def p7_comparison_context():
    """Collect the current explicit inputs for the experimental partial comparison."""
    import hashlib
    import pickle
    from p7_partial_adapter import capture_binding
    mapping = st.session_state.get("atac_mapping_settings") or {}
    reference = st.session_state.get("atac_reference_metadata") or {}
    rna_contrast = st.session_state.get("rna_contrast") or {}
    atac_contrast = st.session_state.get("atac_contrast") or {}
    rna = brim_multiomics.standardize_rna_results(st.session_state["deg_results"], "gene_id")
    peaks, edges = st.session_state["atac_results"], st.session_state["atac_peak_gene_edges"]
    data = st.session_state.get("p7_reference_bytes")
    digest = st.session_state.get("p7_reference_hash")
    id_map = st.session_state.get("p7_reference_id_map")
    if (type(id_map) is not bytes or
            hashlib.sha256(id_map).hexdigest() != reference.get("id_map_sha256")):
        raise ValueError("Reference ID mapping record is missing or changed")
    lineage_inputs = (st.session_state.get("counts_df"), st.session_state.get("qc_filtered_df"),
                      st.session_state.get("metadata"), st.session_state.get("rna_input_files"),
                      st.session_state.get("rna_id_mapping"), st.session_state.get("p7_candidate_upload_hash"),
                      st.session_state.get("atac_counts_df"), st.session_state.get("atac_metadata"),
                      st.session_state.get("atac_input_df"), st.session_state.get("atac_input_provenance"),
                      st.session_state.get("atac_validation_report"))
    lineage_digest = hashlib.sha256(pickle.dumps(lineage_inputs, protocol=5)).hexdigest()
    settings = {"genome_build": mapping.get("genome_build"), "reference_release": reference.get("release"),
                "max_distance": mapping.get("max_distance"), "promoter_upstream": mapping.get("upstream"),
                "promoter_downstream": mapping.get("downstream"), "thresholds": _integration_thresholds(),
                "ui_reference_sha256": reference.get("derived_sha256"),
                "prepared_reference_sha256": digest, "reference_metadata": dict(reference),
                "input_lineage_binding": lineage_digest}
    rc = (rna_contrast.get("reference"), rna_contrast.get("test"))
    ac = (atac_contrast.get("reference"), atac_contrast.get("test"))
    binding = capture_binding(data, rna, peaks, edges, settings, rc, ac)
    return data, digest, reference, rna, peaks, edges, settings, rc, ac, binding


def p7_current_partial():
    """Return a partial result only while its current inputs still match."""
    result = st.session_state.get("p7_partial_result")
    if result is None:
        return None
    try:
        if not st.session_state.get("p7_id_mode", False):
            raise ValueError("Identifier mode changed")
        context = p7_comparison_context()
        if context[-1] != result["binding"]:
            raise ValueError("Partial-comparison inputs changed")
    except Exception:
        st.session_state["p7_partial_result"] = None
        st.session_state["p7_partial_invalidated"] = True
        return None
    return result


def _integration_metadata(rna, gene_id_type):
    """Build explicit compatibility metadata; never parse display contrasts."""
    species = _integration_species_name()
    edges = st.session_state.get("atac_peak_gene_edges")
    atac_species = st.session_state.get("atac_species")
    edge_column = gene_id_type
    return {
        "rna": {
            "species": species, "genome_build": "not_applicable",
            "contrast": st.session_state.get("rna_contrast"),
            "gene_keys": rna["gene_key"].astype(str).tolist(),
        },
        "atac": {
            "species": atac_species, "genome_build": st.session_state.get("atac_genome_build"),
            "contrast": st.session_state.get("atac_contrast"),
            "gene_keys": brim_multiomics.edge_gene_keys(edges[edge_column], edge_column).tolist(),
        },
    }


def _integration_plot_data(genes, edges):
    """Choose the recorded representative peak for a gene-summary quadrant."""
    required = {"gene_key", "representative_peak_id", "integration_class", "rna_log2FoldChange",
                "rna_padj_is_na", "rna_lfc_is_na", "n_atac_tested_peaks", "accessibility_pattern"}
    if not required.issubset(genes.columns):
        return pd.DataFrame()
    representative = edges[["gene_key", "peak_id", "atac_log2FoldChange"]].drop_duplicates(
        ["gene_key", "peak_id"]
    )
    plot_data = genes.merge(
        representative, how="left", left_on=["gene_key", "representative_peak_id"],
        right_on=["gene_key", "peak_id"], validate="one_to_one",
    )
    return plot_data.loc[
        ~plot_data["rna_padj_is_na"].astype(bool)
        & ~plot_data["rna_lfc_is_na"].astype(bool)
        & plot_data["n_atac_tested_peaks"].gt(0)
        & plot_data["accessibility_pattern"].ne("mixed_accessibility")
        & plot_data["atac_log2FoldChange"].notna()
    ].copy()


def _integration_plot_exclusions(genes):
    """Return the complete, saved exclusion accounting for the quadrant."""
    unmapped_peaks = st.session_state.get("atac_unmapped_peaks")
    return {
        "both_not_tested": int((genes["integration_class"] == "both_not_tested").sum()),
        "rna_not_tested": int((genes["integration_class"] == "rna_not_tested").sum()),
        "atac_not_tested": int((genes["integration_class"] == "atac_not_tested").sum()),
        "mixed_accessibility": int((genes["integration_class"] == "mixed_accessibility").sum()),
        "rna_only_no_mapped_peak": int((genes["integration_class"] == "rna_only_no_mapped_peak").sum()),
        # RNA-non-significant genes with no tested peak are also left out of the quadrant (n_atac_tested_peaks > 0).
        "not_significant_no_mapped_peak": int(
            ((genes["integration_class"] == "not_significant") & genes["n_atac_tested_peaks"].le(0)).sum()
        ),
        # A count of PEAKS (not genes) that could not be placed on the genome; do not add it to the gene counts.
        "missing_atac_coordinates": 0 if unmapped_peaks is None else len(unmapped_peaks),
    }


def _tf_activity_inputs():
    """Return the stored TF activity matrix, its recorded run parameters and the sample condition labels.

    Without recorded run parameters (an older session) the activity result is not used by Level 2, so both
    the run and the staleness check see it as absent.
    """
    metadata = st.session_state.get("metadata")
    conditions = metadata["condition"] if metadata is not None and "condition" in metadata else None
    activity, meta = st.session_state.get("tf_collectri"), st.session_state.get("tf_collectri_meta")
    if meta is None:
        activity = None
    return activity, meta, conditions


def _tf_level2_fingerprints(genes):
    """Fingerprint the inputs of a stored Level 2 result, from the Level 1 run settings (not live widgets)."""
    settings = st.session_state["integration_settings"]
    activity, meta, conditions = _tf_activity_inputs()
    return brim_tf_integration.compute_fingerprints(
        genes, settings["thresholds"], settings["rna_contrast"], activity, meta, conditions
    )


def _current_tf_level2_runs(genes):
    """Return (runs, reason): the stored Level 2 runs only if their inputs are still current (I-6.2).

    ``reason`` is None when the runs are current, "input" when the Level 1 result changed and
    "activity" when only the TF activity result changed.  The stored state is not modified here.
    """
    runs = st.session_state.get("integration_tf_results")
    if not runs or st.session_state.get("integration_settings") is None:
        return None, None
    stored = next(iter(runs.values()))["fingerprints"]
    current = _tf_level2_fingerprints(genes)
    if stored["input_fingerprint"] != current["input_fingerprint"]:
        return None, "input"
    if stored["activity_fingerprint"] != current["activity_fingerprint"]:
        return None, "activity"
    return runs, None


def _current_peakset_fingerprint(settings):
    """The fingerprint of the peak sets the current ATAC results and Level 1 settings would produce."""
    dar = st.session_state.get("atac_results")
    if dar is None or settings is None:
        return None
    try:
        return brim_motif_import.build_peak_sets(
            dar, settings["thresholds"], settings["genome_build"], settings["species"]
        ).peakset_fingerprint
    except brim_motif_import.MotifImportError:
        return None


def _current_motif_state(genes):
    """Return (source, state, reason): the Level 3 state only while it is still current (nothing is modified here).

    A motif state is treated as absent when there is no current Level 2 result or when the peak sets it was bound to no
    longer match the current ATAC results and Level 1 settings (reason ``"level2"`` / ``"peakset"``).  Imports bound to a
    different peak set are left out of the returned state.
    """
    source = st.session_state.get("integration_motif_source")
    state = st.session_state.get("integration_motif_results")
    if source is None and state is None:
        return None, None, None
    runs, _stale = _current_tf_level2_runs(genes)
    if not runs:
        return None, None, "level2"
    fingerprint = _current_peakset_fingerprint(st.session_state.get("integration_settings"))
    if source is None or fingerprint is None or source["peakset_fingerprint"] != fingerprint:
        return None, None, "peakset"
    return source, brim_motif_import.keep_current_imports(state, fingerprint), None


def _tf_level2_display_table(table, lang, motif=None):
    """Prepare the Level 2 table for display: separate axes, "not run" markers, no combined score.

    ``motif`` is None (the Level 2 table as stored, the motif column reads "not run") or a dict with ``imports``,
    ``source_prepared`` and ``alpha`` (the motif columns of the joined view, one set per peak set).  The supported-axis
    count is the Level 2 count either way; the motif result never enters it.
    """
    shown = table.copy()
    not_run = ui("not run", lang, "未実行")
    columns = [
        "tf_symbol", "supported / evaluable axes",
        "n_targets_in_set", "n_targets_in_universe", "fold_enrichment", "target_enrichment_p",
        "target_enrichment_padj",
        "tf_expression_status", "tf_rna_log2FoldChange", "tf_rna_padj",
        "tf_activity_status", "tf_activity_score",
    ]
    if motif is None:
        columns.append("motif_status")
    else:
        shown = brim_motif_import.attach_motif_enrichment(
            shown, motif["imports"], brim_motif_import.PEAK_SETS, motif["alpha"], motif["source_prepared"]
        )
        for peak_set in brim_motif_import.PEAK_SETS:
            prefix = f"motif_{peak_set}_"
            mismatch = shown[prefix + "threshold_matches_current"].eq(False).fillna(False).astype(bool)
            other_background = shown[prefix + "background_differs_from_brim"].eq(True).fillna(False).astype(bool)
            shown[prefix + "note"] = [
                ", ".join(text for text, on in ((ui("threshold mismatch", lang, "閾値不一致"), bool(m)),
                                                (ui("other background", lang, "別の背景"), bool(o))) if on)
                for m, o in zip(mismatch, other_background)
            ]
            columns += [prefix + name for name in ("status", "padj", "motif_name", "match_status", "form", "note")]
    for column in ("tf_activity_status", "motif_status") + tuple(
            f"motif_{p}_status" for p in brim_motif_import.PEAK_SETS):
        if column in shown.columns:
            shown[column] = shown[column].replace({"not_run": not_run})
    shown["supported / evaluable axes"] = (
        shown["n_axes_supported"].astype(str) + " / " + shown["n_axes_evaluable"].astype(str)
    )
    return shown.loc[:, columns]


def _render_tf_level2_ui(genes, edges, lang):
    """Level 2 TF candidates (Phase 5): explicit run, three separate axes, motif axis shown as not run."""
    st.divider()
    st.subheader(ui("Level 2: TF candidates", lang, "レベル2: TF候補"))
    settings = st.session_state["integration_settings"]
    runs, stale_reason = _current_tf_level2_runs(genes)
    if stale_reason == "input":
        reset_tf_integration_results()
        st.warning(ui("Level 2 results were cleared because the Level 1 result changed; run Level 2 again.", lang,
                      "レベル1の結果が変わったため、レベル2の結果を消去しました。再実行してください。"))
    elif stale_reason == "activity":
        invalidate_tf_level2_results()
        st.warning(ui("Level 2 results were cleared because the TF Activity result changed; run Level 2 again.", lang,
                      "TF Activity結果が変わったため、レベル2の結果を消去しました。再実行してください。"))
    st.caption(ui(
        "Level 2 lists TF candidates from RNA-seq and curated regulatory databases, using the Level 1 gene sets. "
        "The three evidence columns stay separate.", lang,
        "レベル2は、レベル1の遺伝子集合をもとに、RNA-seqとキュレーション済み制御データベースからTF候補を示します。"
        "3つの根拠の列は分けて表示します。",
    ))
    blockers = []
    if settings.get("rna_gene_id_type") != "gene_symbol":
        blockers.append(ui("Level 2 needs Level 1 to be run with the gene symbol identifier.", lang,
                           "レベル2は、レベル1を遺伝子シンボルで実行した場合にのみ実行できます。"))
    if settings.get("species") not in ("Human", "Mouse"):
        blockers.append(ui("Level 2 supports Human and Mouse only.", lang, "レベル2はHumanとMouseのみ対応します。"))
    for message in blockers:
        st.info(message)
    universe = brim_tf_integration.describe_universe(genes)
    st.caption(ui(
        f"{universe['universe_definition']} Background size: {universe['universe_size']}; mapped and RNA-tested "
        f"(literal count): {universe['n_mapped_rna_tested']}; excluded because ATAC was not tested: "
        f"{universe['n_excluded_atac_not_tested']}; RNA-only without a mapped peak: "
        f"{universe['n_rna_only_no_mapped_peak']}; RNA not tested: {universe['n_rna_not_tested']}.", lang,
        f"{universe['universe_definition_ja']} 背景遺伝子数: {universe['universe_size']}; 対応付き・RNA検定済み"
        f"（字義どおりの件数）: {universe['n_mapped_rna_tested']}; ATAC未検定のため除外: "
        f"{universe['n_excluded_atac_not_tested']}; peak対応なしのRNAのみ: {universe['n_rna_only_no_mapped_peak']}; "
        f"RNA未検定: {universe['n_rna_not_tested']}。",
    ))
    controls = st.columns(3)
    set_name = controls[0].selectbox(ui("Gene set", lang, "遺伝子集合"), list(brim_tf_integration.SET_DEFINITIONS),
                                     key="tf_level2_set")
    min_targets = controls[1].slider(ui("Min. targets in the background per TF", lang, "TFごとの背景内ターゲット数の下限"),
                                     5, 30, 10, key="tf_level2_min_targets")
    alpha = controls[2].selectbox(ui("Target-enrichment padj threshold", lang, "標的濃縮のpadj閾値"),
                                  [0.01, 0.05, 0.1], index=1, key="tf_level2_alpha")
    activity, meta, _conditions = _tf_activity_inputs()
    if activity is None and st.session_state.get("tf_collectri") is not None:
        st.caption(ui("The stored TF Activity result has no recorded run parameters, so it is not used: the activity "
                      "column will show \"not run\". Run TF Activity again in Network → TF Activity, then run Level 2 again.", lang,
                      "保存されているTF Activity結果には実行時のパラメータの記録がないため使用しません。activity列は"
                      "「未実行」になります。ネットワーク→TF活性でTF Activityを再実行してから、レベル2を再実行してください。"))
    elif activity is None:
        st.caption(ui("TF Activity has not been run: the activity column will show \"not run\". Run TF Activity in "
                      "Network → TF Activity, then run Level 2 again.", lang,
                      "TF Activityが未実行のため、activity列は「未実行」になります。ネットワーク→TF活性でTF Activityを実行してから、"
                      "レベル2を再実行してください。"))
    if st.button(ui("Run Level 2 TF candidates", lang, "レベル2 TF候補を実行"), key="tf_level2_run",
                 disabled=bool(blockers)):
        organism = "human" if settings["species"] == "Human" else "mouse"
        if activity is not None and meta.get("organism") != organism:
            st.error(ui("TF Activity was estimated for a different species. Run TF Activity again in Network → TF Activity.", lang,
                        "TF Activityは別の生物種で推定されています。ネットワーク→TF活性で再実行してください。"))
        else:
            try:
                network = load_collectri_network(organism)
                rna_results = brim_multiomics.standardize_rna_results(st.session_state["deg_results"], "gene_symbol")
                run = brim_tf_integration.run_level2(
                    genes, set_name, network, rna_results, settings["thresholds"], settings["rna_contrast"],
                    activity, _conditions if activity is not None else None, min_targets, float(alpha),
                    network_source="collectri", activity_meta=meta if activity is not None else None,
                )
                run["network_info"] = {
                    "source": "collectri", "organism": organism, "n_edges": int(len(network)),
                    "file": f"references/tf_networks/collectri_{organism}.csv.gz",
                }
                stored = dict(st.session_state.get("integration_tf_results") or {})
                stored[set_name] = run
                st.session_state["integration_tf_results"] = stored
                provenance = dict(st.session_state.get("integration_provenance") or {})
                provenance["tf_level2"] = brim_tf_integration.build_tf_summary(stored, run["network_info"])
                st.session_state["integration_provenance"] = provenance
                log_analysis("Level 2 TF candidates", f"Gene set: {set_name}; CollecTRI; local network only.")
            except (brim_multiomics.IntegrationError, ValueError) as error:
                st.error(str(error))
    runs, _ = _current_tf_level2_runs(genes)
    motif_source, motif_state, _motif_reason = _current_motif_state(genes)
    motif_imports = (motif_state or {}).get("imports", {})
    st.markdown("**" + ui("Limitations", lang, "限界") + "**")
    limits = brim_tf_integration.LIMITATIONS_JA if lang == "ja" else brim_tf_integration.LIMITATIONS_EN
    limits = brim_motif_import.level2_limitations_for_display(limits, bool(motif_imports))
    st.markdown("\n".join(f"- {sentence}" for sentence in limits))
    run = (runs or {}).get(set_name)
    if run is None:
        st.info(ui("Level 2 has not been run for this gene set.", lang, "この遺伝子集合ではレベル2が未実行です。"))
        return
    if run["status"] == "empty_gene_set":
        st.warning(ui(run["message"], lang, run["message_ja"]))
        return
    if run["gene_set"]["small_gene_set_warning"]:
        st.warning(ui("Exploratory: fewer than 20 genes in the selected gene set.", lang,
                      "探索的: 選択した遺伝子集合が20遺伝子未満です。"))
    if set_name == "mixed_accessibility":
        st.info(ui(brim_integration_enrichment.DIRECTION_AGNOSTIC_NOTE, lang,
                   brim_integration_enrichment.DIRECTION_AGNOSTIC_NOTE_JA))
    st.caption(ui(run["bh_scope_note"], lang, run["bh_scope_note_ja"]) + " " + ui(
        f"Tests: {run['n_tests']}; TFs below the minimum target count (not tested): {run['n_tfs_below_min_targets']}; "
        f"genes in the set: {run['gene_set']['n_genes']} (removed outside the background: "
        f"{run['gene_set']['n_removed_outside_universe']}).", lang,
        f"検定数: {run['n_tests']}; ターゲット数が下限未満で検定しなかったTF: {run['n_tfs_below_min_targets']}; "
        f"集合の遺伝子数: {run['gene_set']['n_genes']}（背景外で除いた数: {run['gene_set']['n_removed_outside_universe']}）。",
    ))
    if motif_imports:
        motif_note = ui("The motif columns come from the result you imported in Level 3 (below); they are not counted in "
                        "the supported axes.", lang,
                        "motif列は、下のレベル3で取り込んだ結果です。支持軸数には数えません。")
    else:
        motif_note = ui("Motif enrichment: not run (Level 3, below, imports motif results from an external tool).", lang,
                        "motif濃縮: 未実行（下のレベル3で、外部ツールのmotif結果を取り込めます）。")
    st.caption(ui(
        "Activity 'separated_up/separated_down' is a descriptive rule without a p-value; about 10% of null TFs pass it "
        "with 3 vs 3 samples. ", lang,
        "activityの「separated_up/separated_down」はp値を伴わない記述的な規則で、3 vs 3では帰無のTFの約10%が通過します。",
    ) + motif_note + " " + ui("The number of supported axes is a sorting aid, not a statistic.", lang,
                              "支持軸数は並べ替えの補助であり、統計量ではありません。"))
    table = run["table"]
    st.caption(ui(
        "How to read the table: expression status — supported_up/supported_down = tested and past the RNA "
        "thresholds; not_significant = tested but below them; not_tested = DESeq2 gave NA (values are blank, this is "
        "not \"not significant\"); not_in_rna_results = the TF is not in the RNA table. Activity status — "
        "separated_up/separated_down = every test sample is above/below every reference sample; not_separated = "
        "the groups overlap; not_estimated = no usable score; insufficient_samples = fewer than 3 samples in a "
        "group; not run = TF Activity was not run.", lang,
        "表の読み方: 発現の状態 — supported_up/supported_down = 検定済みでRNAの閾値を満たす; not_significant = "
        "検定済みだが閾値未満; not_tested = DESeq2がNA（値は空欄。「有意でない」ではありません）; "
        "not_in_rna_results = RNA表にそのTFがない。activityの状態 — separated_up/separated_down = 比較群の全サンプルが"
        "基準群の全サンプルより高い/低い; not_separated = 群が重なる; not_estimated = 使えるスコアがない; "
        "insufficient_samples = いずれかの群が3サンプル未満; 未実行 = TF Activityを実行していない。",
    ))
    motif_view = None
    if motif_source is not None:
        motif_view = {"imports": motif_imports, "source_prepared": True,
                      "alpha": float(st.session_state.get("tf_level3_alpha", 0.05))}
    st.dataframe(_tf_level2_display_table(table, lang, motif_view), width="stretch")
    if table.empty:
        return
    tf_symbol = st.selectbox(ui("TF drill-down", lang, "TFの詳細"), list(table["tf_symbol"]), key="tf_level2_drill_tf")
    hits = table.loc[table["tf_symbol"] == tf_symbol, "targets_in_set"].iloc[0]
    st.dataframe(
        brim_tf_integration.get_tf_targets_in_set(tf_symbol, hits, load_collectri_network(run["network_info"]["organism"]), edges),
        width="stretch",
    )


def _motif_zip_bytes(bundle):
    """The MotifAnalysis files as one ZIP (built in memory; nothing is written to disk)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, text in bundle.items():
            archive.writestr(path, zip_entry_data(path, text))
    return buffer.getvalue()


def _motif_reference_symbols(organism):
    """Gene symbols a motif's TF can be matched to: the RNA symbols and the CollecTRI TFs."""
    rna = brim_multiomics.standardize_rna_results(st.session_state["deg_results"], "gene_symbol")
    return set(rna["gene_key"].astype(str)) | set(load_collectri_network(organism)["source"].astype(str))


def _store_tf_level3_provenance():
    """Refresh the tf_level3 provenance copy from the stored preparation and imports (its single source)."""
    source = st.session_state.get("integration_motif_source")
    provenance = dict(st.session_state.get("integration_provenance") or {})
    if source is None:
        provenance.pop("tf_level3", None)
    else:
        provenance["tf_level3"] = brim_motif_import.build_motif_summary(
            source, st.session_state.get("integration_motif_results"),
            float(st.session_state.get("tf_level3_alpha", 0.05)))
    st.session_state["integration_provenance"] = provenance


def _render_motif_import_form(peak_sets, settings, lang):
    """The result-import controls (a thin wrapper: the work is done by brim_motif_import.import_uploaded_result)."""
    st.markdown("**" + ui("2. Import the result", lang, "2. 結果を取り込む") + "**")
    peak_set = st.selectbox(ui("Peak set the result was calculated from", lang, "結果の計算に使ったpeak集合"),
                            list(brim_motif_import.PEAK_SETS), key="tf_level3_peak_set")
    tool = st.radio(ui("Result format", lang, "結果の形式"), ["homer_known", "generic"], horizontal=True,
                    key="tf_level3_tool",
                    format_func=lambda value: "HOMER knownResults.txt" if value == "homer_known"
                    else ui("Other CSV/TSV (choose the columns)", lang, "その他のCSV/TSV（列を選択）"))
    upload = st.file_uploader(ui("Motif result file", lang, "motif結果ファイル"), type=["txt", "tsv", "csv"],
                              key="tf_level3_file")
    column_map = None
    if tool == "generic" and upload is not None:
        try:
            columns = brim_motif_import.motif_file_columns(upload.getvalue())
        except brim_motif_import.MotifImportError as error:
            st.error(str(error))
            columns = []
        suggestion = brim_motif_import.suggest_column_map(columns)
        column_map = {}
        for key, label in (("motif_name", ui("Motif name column (required)", lang, "motif名の列（必須）")),
                           ("padj", ui("Adjusted p-value column", lang, "調整済みp値の列")),
                           ("pvalue", ui("p-value column", lang, "p値の列")),
                           ("enrichment_score", ui("Enrichment score column (optional)", lang, "濃縮スコアの列（任意）")),
                           ("peak_set", ui("Peak set column (optional)", lang, "peak集合の列（任意）"))):
            options = [""] + columns
            index = options.index(suggestion[key]) if suggestion.get(key) in options else 0
            chosen = st.selectbox(label, options, index=index, key=f"tf_level3_map_{key}")
            if chosen:
                column_map[key] = chosen
    analysis_source = st.radio(
        ui("Which files was the tool run on?", lang, "ツールを実行したファイル"), list(brim_motif_import.ANALYSIS_SOURCES),
        horizontal=True, key="tf_level3_analysis_source",
        format_func=lambda value: ui("The BED files BRIM wrote", lang, "BRIMが書き出したBEDファイル")
        if value == "brim_generated" else ui("Another file", lang, "別のファイル"))
    declared = None
    if analysis_source == "other_file":
        st.caption(ui("Enter the thresholds used for that file (they are not prefilled, so a difference can be detected).",
                      lang, "そのファイルに使った閾値を入力してください（食い違いを検出できるよう、初期値は入れていません）。"))
        columns_row = st.columns(2)
        declared_padj = columns_row[0].text_input(ui("ATAC padj threshold used", lang, "使ったATAC padj閾値"),
                                                  key="tf_level3_declared_padj")
        declared_lfc = columns_row[1].text_input(ui("ATAC |log2FC| threshold used", lang, "使ったATAC |log2FC|閾値"),
                                                 key="tf_level3_declared_lfc")
        declared = (declared_padj, declared_lfc)
    background = st.selectbox(
        ui("Background used by the tool", lang, "ツールが使った背景"), list(brim_motif_import.BACKGROUND_CHOICES),
        key="tf_level3_background",
        format_func=lambda value: {"brim_all_tested_peaks": ui("BRIM's all-tested-peaks background", lang, "BRIMの検定済み全peak背景"),
                                   "tool_default": ui("The tool's default background", lang, "ツール既定の背景"),
                                   "other": ui("Another background (describe it)", lang, "別の背景（説明を入力）")}[value])
    description = st.text_input(ui("Describe the background", lang, "背景の説明"), key="tf_level3_background_description") \
        if background == "other" else ""
    version_row = st.columns(2)
    tool_version = version_row[0].text_input(ui("Tool version (optional)", lang, "ツールの版（任意）"), key="tf_level3_tool_version")
    database = version_row[1].text_input(ui("Motif database (optional)", lang, "motifデータベース（任意）"), key="tf_level3_database")
    attested = st.checkbox(ui("The peak coordinates and the external tool's genome are the same build ({build}).", lang,
                              "peak座標と外部ツールのgenomeは同じbuild（{build}）です。", build=peak_sets.genome_build),
                           key="tf_level3_genome_attested")
    if st.button(ui("Import the motif result", lang, "motif結果を取り込む"), key="tf_level3_import"):
        if upload is None:
            st.error(ui("Choose a result file first.", lang, "先に結果ファイルを選択してください。"))
            return
        try:
            declaration = {"analysis_source": analysis_source, "genome_attested": attested, "background_choice": background,
                           "background_description": description, "tool_version": tool_version, "motif_database": database}
            if declared is not None:
                try:
                    declaration["declared_thresholds"] = {"atac_padj": float(declared[0]), "atac_lfc": float(declared[1])}
                except ValueError as error:
                    raise brim_motif_import.MotifImportError("Enter numbers for both thresholds.") from error
            organism = "human" if settings["species"] == "Human" else "mouse"
            new_state = brim_motif_import.import_uploaded_result(
                st.session_state.get("integration_motif_results"), peak_sets, upload.getvalue(), upload.name, tool,
                column_map, peak_set, declaration, _motif_reference_symbols(organism),
                datetime.datetime.now().isoformat(timespec="seconds"))
            st.session_state["integration_motif_results"] = new_state
            _store_tf_level3_provenance()
            log_analysis("Level 3 motif import", f"Peak set: {peak_set}; result imported from an external tool.")
            st.toast(ui("The motif result was imported.", lang, "motif結果を取り込みました。"))
        except (brim_motif_import.MotifImportError, ValueError) as error:
            st.error(str(error))
            return
        st.rerun()          # the Level 2 table above was drawn before this change; draw everything again


def _render_tf_level3_ui(genes, lang):
    """Level 3 (Phase 6): prepare BED files, show the command, import an external motif result. BRIM runs no tool."""
    runs, _ = _current_tf_level2_runs(genes)
    if not runs:
        return
    settings = st.session_state["integration_settings"]
    dar = st.session_state.get("atac_results")
    if dar is None:
        return
    st.divider()
    st.subheader(ui("Level 3: motif results from an external tool", lang, "レベル3: 外部ツールのmotif結果"))
    st.caption(ui(
        "BRIM does not scan sequences or run any tool. It writes BED files, shows a command you can run yourself outside "
        "BRIM, and imports the result you obtain.", lang,
        "BRIMは配列のスキャンも外部ツールの実行もしません。BEDファイルを書き出し、BRIMの外で実行できるコマンドを示し、"
        "得られた結果を取り込みます。"))
    _source, _state, reason = _current_motif_state(genes)
    if reason in ("peakset", "level2"):
        reset_motif_results()
        st.warning(ui("Level 3 results were cleared because the ATAC peak sets or the Level 2 result changed; prepare the "
                      "files and import again.", lang,
                      "ATACのpeak集合またはレベル2の結果が変わったため、レベル3の結果を消去しました。"
                      "ファイルを準備し直して、再度取り込んでください。"))
    try:
        peak_sets = brim_motif_import.build_peak_sets(dar, settings["thresholds"], settings["genome_build"], settings["species"])
    except brim_motif_import.MotifImportError as error:
        st.error(str(error))
        return
    counts = peak_sets.counts
    st.markdown("**" + ui("1. Prepare the files", lang, "1. ファイルを準備する") + "**")
    st.caption(ui(
        f"{brim_motif_import.BACKGROUND_DEFINITION} Background peaks: {counts['n_background']}; opening: {counts['n_opening']}; "
        f"closing: {counts['n_closing']}; not tested and excluded: {counts['n_not_tested_excluded']}. "
        f"{brim_motif_import.THRESHOLD_SOURCE_NOTE}", lang,
        f"{brim_motif_import.BACKGROUND_DEFINITION_JA} 背景peak数: {counts['n_background']}; opening: {counts['n_opening']}; "
        f"closing: {counts['n_closing']}; 未検定で除外: {counts['n_not_tested_excluded']}。"
        f"{brim_motif_import.THRESHOLD_SOURCE_NOTE_JA}"))
    for warning in peak_sets.warnings:
        st.warning(ui(warning["message"], lang, warning["message_ja"]))
    if st.button(ui("Prepare the motif analysis files", lang, "motif解析用ファイルを準備"), key="tf_level3_prepare"):
        generated_at = datetime.datetime.now().isoformat(timespec="seconds")
        bundle = brim_motif_import.build_motif_bundle(peak_sets, APP_VERSION, generated_at)
        st.session_state["integration_motif_source"] = brim_motif_import.prepared_source_record(
            peak_sets, bundle, generated_at, APP_VERSION)
        st.session_state["integration_motif_results"] = brim_motif_import.keep_current_imports(
            st.session_state.get("integration_motif_results"), peak_sets.peakset_fingerprint)
        _store_tf_level3_provenance()
        log_analysis("Level 3 motif files", "Prepared BED files; BRIM ran no external tool.")
        st.rerun()          # the Level 2 table above was drawn before this change; draw everything again
    source = st.session_state.get("integration_motif_source")
    if source is None:
        return
    bundle = brim_motif_import.build_motif_bundle(peak_sets, source["app_version"], source["generated_at"])
    download_button(ui("Download the motif analysis files (ZIP)", lang, "motif解析用ファイルをダウンロード（ZIP）"),
                       _motif_zip_bytes(bundle), "MotifAnalysis.zip", "application/zip", key="tf_level3_download")
    commands = brim_motif_import.build_homer_commands(peak_sets)
    if commands:
        st.caption(ui("Run these commands outside BRIM (-size 200 is an example value). The first line is needed only if the "
                      "genome is not installed yet and may download data.", lang,
                      "次のコマンドをBRIMの外で実行してください（-size 200は例です）。1行目はgenomeが未導入の場合のみ必要で、"
                      "データをダウンロードすることがあります。"))
        st.code("\n".join(commands), language="bash")
    else:
        reason_info = brim_motif_import.homer_unavailable_reason(peak_sets)
        st.info(ui(reason_info["message"], lang, reason_info["message_ja"]))
    st.caption(ui("Steps: 1) prepare the external tool by its official documentation and verify supported operating systems; "
                  "2) put the BED files in one folder; 3) run the commands; 4) import knownResults.txt below, choosing "
                  "opening or closing.", lang,
                  "手順: 1) 外部ツールをそのツールの公式文書に従って用意し、対応OSを確認; 2) BEDファイルを"
                  "1つのフォルダに置く; 3) コマンドを実行; 4) 下でknownResults.txtを、openingまたはclosingを選んで取り込む。"))
    _render_motif_import_form(peak_sets, settings, lang)
    imports = (st.session_state.get("integration_motif_results") or {}).get("imports", {})
    st.markdown("**" + ui("3. Imported results", lang, "3. 取り込んだ結果") + "**")
    alpha = st.selectbox(ui("Reported padj label threshold (display only)", lang, "報告padjの表示用の閾値（表示のみ）"),
                         [0.01, 0.05, 0.1], index=1, key="tf_level3_alpha")
    if not imports:
        st.info(ui("No motif result has been imported yet.", lang, "motif結果はまだ取り込まれていません。"))
    for peak_set in brim_motif_import.PEAK_SETS:
        imported = imports.get(peak_set)
        if imported is None:
            continue
        record = imported["record"]
        badges = []
        if record["threshold_matches_current"] is False:
            badges.append(ui("threshold mismatch", lang, "閾値不一致"))
        if record["background_differs_from_brim"]:
            badges.append(ui("other background", lang, "別の背景"))
        st.markdown(f"**{peak_set}** — {record['tool']} — {record['source_file']['file_name']}"
                    + (" — ⚠ " + ", ".join(badges) if badges else ""))
        for warning in record["warnings"]:
            st.warning(ui(warning["message"], lang, warning["message_ja"]))
        counts_r = record["counts"]
        st.caption(ui(
            f"Rows: {counts_r['n_rows']}; TFs: {counts_r['n_tfs']}; matched rows: {counts_r['n_rows_matched']}; partly "
            f"matched: {counts_r['n_rows_partially_matched']}; unmatched: {counts_r['n_rows_unmatched']}. "
            f"{brim_motif_import.SYMBOL_RULE_TEXT}", lang,
            f"行数: {counts_r['n_rows']}; TF数: {counts_r['n_tfs']}; 照合できた行: {counts_r['n_rows_matched']}; 一部照合: "
            f"{counts_r['n_rows_partially_matched']}; 未照合: {counts_r['n_rows_unmatched']}。"
            f"{brim_motif_import.SYMBOL_RULE_TEXT_JA}"))
        if imported["unmatched"]["unmatched"]:
            with st.expander(ui("Motif names that could not be matched", lang, "照合できなかったmotif名")):
                st.dataframe(pd.DataFrame(imported["unmatched"]["unmatched"]), width="stretch")
        st.dataframe(imported["tf_table"], width="stretch")
    if imports:
        _known_tables = [run["table"][["tf_symbol"]] for run in runs.values()
                         if run.get("status") == "executed" and not run["table"].empty]
        known = pd.concat(_known_tables, ignore_index=True) if _known_tables else pd.DataFrame({"tf_symbol": []})
        only = brim_motif_import.motif_only_tfs(known, imports, brim_motif_import.PEAK_SETS, float(alpha))
        if not only.empty:
            st.markdown("**" + ui("TFs found only in the motif result", lang, "motif結果にだけあるTF") + "**")
            st.dataframe(only, width="stretch")
    st.markdown("**" + ui("Limitations", lang, "限界") + "**")
    limits = brim_motif_import.LIMITATIONS_JA if lang == "ja" else brim_motif_import.LIMITATIONS_EN
    st.markdown("\n".join(f"- {sentence}" for sentence in limits))


def _render_tf_levels_ui(genes, edges, lang):
    """Level 2, then Level 3 (which needs a current Level 2 result)."""
    _render_tf_level2_ui(genes, edges, lang)
    _render_tf_level3_ui(genes, lang)


def _render_integration_ui(lang):
    """Render the Phase 4 Level 1, Phase 5 Level 2 and Phase 6 Level 3 integration controls and results."""
    if st.session_state.get("p7_id_mode", False) and (not p7_reference_current() or st.session_state.get("atac_peak_gene_edges") is None):
        return
    _edges_now = st.session_state.get("atac_peak_gene_edges")
    if _edges_now is None or _edges_now.empty:
        st.info(ui("Integration needs peak–gene edges. Annotate peaks first (at least one peak must map to a gene).", lang,
                   "統合解析にはpeak–gene対応が必要です。先にpeakをアノテーションしてください（少なくとも1つのpeakが遺伝子に対応する必要があります）。"))
        return
    st.header(ui("RNA–ATAC integration (Level 1)", lang, "RNA–ATAC統合解析（レベル1）"))
    st.caption(ui(
        "Compare expression and accessibility evidence. This view does not establish causation.", lang,
        "発現とaccessibilityの根拠を比較します。この表示は因果関係を示すものではありません。",
    ))
    st.caption(ui(
        "Level 1: RNA–ATAC comparison → Level 2: TF candidates (after Level 1) → "
        "Level 3 (motif): after Level 2, import results from an external tool.", lang,
        "レベル1: RNA–ATAC比較 → レベル2: TF候補（レベル1の後）→ "
        "レベル3（motif）: レベル2の後に、外部ツールの結果を取り込みます。",
    ))
    if st.session_state.get("p7_id_mode", False):
        gene_id_type = "gene_id"
        st.info(ui("RNA matching uses the retained Ensembl gene IDs.", lang, "RNAは保持したEnsembl遺伝子IDで照合します。"))
    else:
        gene_id_type = st.radio(
            ui("RNA identifier used for matching", lang, "照合に使うRNA識別子"),
            ["gene_symbol", "gene_id"], horizontal=True, key="integration_rna_gene_id_type",
            format_func=lambda value: ui("Gene symbol", lang, "遺伝子シンボル")
            if value == "gene_symbol" else ui("Gene ID", lang, "遺伝子ID"),
            on_change=reset_integration_results,
        )
    try:
        rna = brim_multiomics.standardize_rna_results(st.session_state["deg_results"], gene_id_type)
        metadata = _integration_metadata(rna, gene_id_type)
        compatibility = brim_multiomics.check_integration_compatibility(metadata["rna"], metadata["atac"])
    except brim_multiomics.IntegrationError as error:
        st.error(str(error))
        return
    st.subheader(ui("Compatibility check", lang, "互換性チェック"))
    metrics = st.columns(3)
    metrics[0].metric(ui("RNA genes", lang, "RNA遺伝子数"), compatibility.counts["n_rna_unique_genes"])
    metrics[1].metric(ui("Mapped ATAC genes", lang, "対応付け済みATAC遺伝子数"), compatibility.counts["n_atac_unique_mapped_genes"])
    metrics[2].metric(ui("Shared identifiers", lang, "共有識別子数"), compatibility.counts["n_shared_genes"])
    for error in compatibility.errors:
        st.error(error)
    for warning in compatibility.warnings:
        st.warning(ui(warning, lang, "統合は共有IDのみに基づきます。低い対応率はID種別、species、annotation release、または入力の不一致を示す可能性があります。結果を生物学的な欠如と解釈しないでください。"))
    thresholds = _integration_thresholds()
    if st.session_state.get("p7_id_mode", False):
        st.caption(ui("Experimental partial mapping comparison; not a formal validation result.", lang,
                      "対応付け方法の部分比較です。正式な実データ検証の結果ではありません。"))
        if st.button(ui("Compare peak-to-gene mappings (preview)", lang, "対応付け方法を部分比較"), key="p7_compare_preview"):
            st.session_state["p7_partial_result"] = None
            st.session_state["p7_partial_invalidated"] = False
            try:
                from p7_partial_adapter import compare_partial
                data, digest, reference_meta, partial_rna, peaks, full_edges, partial_settings, rc, ac, binding = p7_comparison_context()
                comparison = compare_partial(data, digest, reference_meta.get("derived_sha256"),
                                             partial_rna, peaks, full_edges, partial_settings, rc, ac)
                if p7_comparison_context()[-1] != binding:
                    raise ValueError("Inputs changed while comparing")
                provenance = {"result_type": "partial_comparison_not_formal_validation",
                              "reference": reference_meta, "rna_contrast": rc, "atac_contrast": ac,
                              "settings": partial_settings, "rna_id_transforms": partial_rna.attrs.get("transforms", []),
                              "rna_sources": st.session_state.get("rna_input_files"),
                              "atac_source": st.session_state.get("atac_input_provenance"),
                              "rna_warnings": list(st.session_state["deg_results"].attrs.get("warnings", [])),
                              "atac_warnings": list(st.session_state["atac_results"].attrs.get("warnings", [])),
                              "rna_samples_by_condition": st.session_state["deg_results"].attrs.get("samples_by_condition"),
                              "atac_samples_by_condition": st.session_state["atac_results"].attrs.get("samples_by_condition"),
                              "rna_sample_conditions": [
                                  {"sample": str(sample), "condition": str(row["condition"])}
                                  for sample, row in st.session_state["metadata"].iterrows()
                              ],
                              "atac_sample_conditions": (
                                  [{"sample": str(sample), "condition": str(row["condition"])}
                                   for sample, row in st.session_state["atac_metadata"].iterrows()]
                                  if isinstance(st.session_state.get("atac_metadata"), pd.DataFrame)
                                  else None
                              ),
                              "summary": comparison["summary"]}
                st.session_state["p7_partial_result"] = {
                    "binding": binding, "table": comparison["gene_comparison"],
                    "csv": comparison["gene_comparison"].pipe(csv_safe).to_csv(index=False, lineterminator="\n"),
                    "provenance_json": json.dumps(provenance, ensure_ascii=False, indent=2, allow_nan=False),
                }
            except (ValueError, TypeError, KeyError) as error:
                st.error(ui(f"Partial comparison unavailable: {error}", lang, f"部分比較を実行できません: {error}"))
        partial = p7_current_partial()
        if partial is None and st.session_state.get("p7_partial_invalidated", False):
            st.warning(ui("Inputs or settings changed; run the partial comparison again.", lang,
                          "入力や設定が変わったか確認できないため、部分比較を再実行してください。"))
        if partial is not None:
            st.dataframe(partial["table"], width="stretch")
            partial_zip = io.BytesIO()
            with zipfile.ZipFile(partial_zip, "w") as partial_archive:
                partial_archive.writestr("gene_comparison.csv", zip_entry_data("gene_comparison.csv", partial["csv"]))
                partial_archive.writestr("provenance.json", partial["provenance_json"])
            download_button(ui("Download partial comparison and conditions (ZIP)", lang,
                                  "部分比較の結果と条件をダウンロード（ZIP）"), partial_zip.getvalue(),
                               "partial_comparison.zip", "application/zip", key="p7_download_partial")
    st.caption(ui(
        "Thresholds — RNA: padj < {rp:.3g}, |log2FC| ≥ {rl:.3g}; ATAC: padj < {ap:.3g}, |log2FC| ≥ {al:.3g}.".format(
            rp=thresholds["rna_padj"], rl=thresholds["rna_lfc"], ap=thresholds["atac_padj"], al=thresholds["atac_lfc"]
        ), lang,
        "閾値 — RNA: padj < {rp:.3g}, |log2FC| ≥ {rl:.3g}; ATAC: padj < {ap:.3g}, |log2FC| ≥ {al:.3g}。".format(
            rp=thresholds["rna_padj"], rl=thresholds["rna_lfc"], ap=thresholds["atac_padj"], al=thresholds["atac_lfc"]
        ),
    ))
    if st.button(ui("Run Level 1 integration", lang, "レベル1統合を実行"), key="integration_run", disabled=not compatibility.compatible):
        try:
            integrated = brim_multiomics.integrate_peak_gene_edges(
                rna, st.session_state["atac_peak_gene_edges"], thresholds
            )
            classified = brim_multiomics.classify_integration_edges(integrated, thresholds)
            genes = brim_multiomics.summarize_integration_by_gene(classified, thresholds)
            settings = {
                "thresholds": thresholds, "rna_gene_id_type": gene_id_type,
                "rna_contrast": dict(st.session_state["rna_contrast"]),
                "atac_contrast": dict(st.session_state["atac_contrast"]),
                "species": metadata["rna"]["species"], "genome_build": metadata["atac"]["genome_build"],
            }
            summary = brim_multiomics.build_integration_summary(classified, genes, settings)
            plotted = _integration_plot_data(genes, classified)
            plot_exclusions = _integration_plot_exclusions(genes)
            summary["quadrant"] = {
                "unit": "gene_summary", "total_genes": int(len(genes)),
                "plotted_genes": int(len(plotted)), "exclusions": plot_exclusions,
            }
            # A new Level 1 result invalidates every downstream result (I-6.2): ORA, Level 2 and motif.
            reset_tf_integration_results()
            st.session_state["integration_edge_results"] = classified
            st.session_state["integration_gene_results"] = genes
            st.session_state["integration_settings"] = settings
            st.session_state["integration_summary"] = summary
            st.session_state["integration_provenance"] = {
                "compatibility": {
                    "counts": dict(compatibility.counts), "rates": dict(compatibility.rates),
                    "warnings": list(compatibility.warnings), "errors": list(compatibility.errors),
                },
                **settings, "quadrant": summary["quadrant"], "ora_history": [],
            }
            if st.session_state.get("p7_id_mode", False):
                st.session_state["integration_provenance"]["rna_id_transforms"] = list(rna.attrs.get("transforms", []))
                st.session_state["integration_provenance"]["reference_release_notice"] = (
                    "Matching identifiers do not prove equal gene positions or TSS across releases."
                )
            log_analysis("Level 1 RNA–ATAC integration", "Classified preserved peak–gene edges and gene summaries.")
            st.success(ui("Level 1 integration completed.", lang, "レベル1統合が完了しました。"))
        except brim_multiomics.IntegrationError as error:
            st.error(str(error))
    edges = st.session_state.get("integration_edge_results")
    genes = st.session_state.get("integration_gene_results")
    if edges is None or genes is None:
        return
    st.divider()
    st.subheader(ui("Integrated evidence", lang, "統合エビデンス"))
    class_counts = genes["integration_class"].value_counts().rename_axis("class").reset_index(name="genes")
    st.dataframe(class_counts, width="stretch")
    plot_data = _integration_plot_data(genes, edges)
    exclusion_counts = (st.session_state.get("integration_provenance") or {}).get(
        "quadrant", {}
    ).get("exclusions", _integration_plot_exclusions(genes))
    if not plot_data.empty:
        quadrant_settings = st.session_state.get("integration_settings") or {}
        quadrant_thresholds = quadrant_settings.get("thresholds") or _integration_thresholds()
        rna_contrast = quadrant_settings.get("rna_contrast") or {}
        atac_contrast = quadrant_settings.get("atac_contrast") or {}
        assigned = brim_quadrant.assign_quadrants(plot_data, quadrant_thresholds["rna_lfc"], quadrant_thresholds["atac_lfc"])
        quadrant_labels = {
            "x_title": ui("RNA change ({test} ÷ {reference}; log2 scale, labelled as fold)", lang,
                          "RNAの変化（{test} ÷ {reference}、log2目盛り・倍で表示）",
                          test=html_text(rna_contrast.get("test", "")), reference=html_text(rna_contrast.get("reference", ""))),
            "y_title": ui("ATAC change ({test} ÷ {reference}; log2 scale, labelled as fold)", lang,
                          "ATACの変化（{test} ÷ {reference}、log2目盛り・倍で表示）",
                          test=html_text(atac_contrast.get("test", "")), reference=html_text(atac_contrast.get("reference", ""))),
            "rna_up_atac_up": ui("RNA up, ATAC up", lang, "RNA増加・ATAC増加"),
            "rna_up_atac_down": ui("RNA up, ATAC down", lang, "RNA増加・ATAC減少"),
            "rna_down_atac_up": ui("RNA down, ATAC up", lang, "RNA減少・ATAC増加"),
            "rna_down_atac_down": ui("RNA down, ATAC down", lang, "RNA減少・ATAC減少"),
            "on_axis": ui("On an axis (fold change exactly 1)", lang, "軸上（変化が ×1 ちょうど）"),
            "rna": ui("RNA", lang, "RNA"), "atac": ui("ATAC (representative peak)", lang, "ATAC（代表peak）"),
            "rna_padj": ui("RNA padj", lang, "RNA padj"), "tested_peaks": ui("Tested peaks", lang, "検定済みpeak数"),
            "peak": ui("Representative peak", lang, "代表peak"), "class": ui("Class", lang, "分類"),
            "beyond": ui("past thresholds", lang, "閾値以上"),
        }
        only_beyond = st.checkbox(ui("Show only genes past both thresholds", lang, "両方の閾値を超えた遺伝子だけ表示"),
                                  value=False, key="integration_quadrant_only_beyond")
        figure = brim_quadrant.build_quadrant_figure(
            assigned, quadrant_thresholds["rna_lfc"], quadrant_thresholds["atac_lfc"], quadrant_labels,
            only_beyond=only_beyond,
            title=ui("Gene-summary RNA–ATAC quadrant", lang, "遺伝子ごとのRNA–ATAC四象限図"),
        )
        st.plotly_chart(figure, width="stretch")
        download_figure_html(figure, "BRIM_RNA_ATAC_quadrant", "integration_quadrant_html")
        st.caption(ui(
            "One point per gene: RNA against the ATAC value of its representative peak. Dashed lines mark the log2FC "
            "thresholds (RNA ±{rl:.3g}, ATAC ±{al:.3g}); points past both are solid, the others faded. The quadrant "
            "uses only the signs of the two fold changes, no p-value, and does not show cause and effect.", lang,
            "1遺伝子に1点。RNAと、その遺伝子の代表peakのATACを比べています。破線はlog2FCの閾値（RNA ±{rl:.3g}、ATAC ±{al:.3g}）で、"
            "両方を超える点は濃く、それ以外は薄く表示します。象限は2つの倍率の符号だけで決まり、p値は使わず、原因と結果は示しません。",
            rl=quadrant_thresholds["rna_lfc"], al=quadrant_thresholds["atac_lfc"]))
    else:
        st.info(ui("No tested, mapped, non-mixed gene summaries are available for the quadrant.", lang,
                   "quadrantに表示できる検定済み・対応付け済み・非mixedのgene summaryがありません。"))
    st.caption(ui(
        "Unit: gene summary; thresholds shown above; total genes: {total}; plotted: {drawn}; exclusions: {excluded}.".format(
            total=len(genes), drawn=len(plot_data), excluded=exclusion_counts
        ), lang,
        "解析単位: gene summary。閾値は上記。総遺伝子数: {total}; 描画数: {drawn}; 除外内訳: {excluded}。".format(
            total=len(genes), drawn=len(plot_data), excluded=exclusion_counts
        ),
    ))
    table_unit = st.radio(ui("Evidence-table unit", lang, "エビデンステーブルの単位"),
                          ["gene", "edge"], horizontal=True, key="integration_table_unit")
    source = genes if table_unit == "gene" else edges
    classes = sorted(source["integration_class"].dropna().unique())
    selected_classes = st.multiselect(ui("Show classes", lang, "表示するclass"), classes, default=classes,
                                      key="integration_class_filter")
    if table_unit == "edge":
        st.warning(ui("Each peak–gene edge is retained; one gene can therefore appear more than once.", lang,
                      "peak–gene edgeは保持されるため、同じgeneが複数回表示されることがあります。"))
    gene_filter_text = st.text_area(
        ui("Show only these genes (optional)", lang, "この遺伝子だけを表示（任意）"), key="integration_gene_filter", height=70,
        help=ui("Gene symbols separated by spaces, commas or new lines; upper/lower case is ignored. "
                "Every peak of a listed gene is kept.", lang,
                "遺伝子シンボルを空白・カンマ・改行で区切って入力します。大文字小文字は区別しません。"
                "指定した遺伝子のpeakはすべて表示されます。"))
    evidence_view = source.loc[source["integration_class"].isin(selected_classes)]
    listed_genes = brim_atac_sets.parse_gene_list(gene_filter_text)
    if listed_genes:
        evidence_view, genes_not_shown = brim_multiomics.filter_by_gene_symbols(evidence_view, listed_genes)
        if genes_not_shown:
            st.caption(ui("Not shown (absent from the table or hidden by the class filter): ", lang,
                          "表示されない遺伝子（表に無い、またはclassの絞り込みで除外）: ") + ", ".join(md_text(g) for g in genes_not_shown))
    st.dataframe(evidence_view, width="stretch")
    _evidence_filtered = bool(listed_genes) or set(selected_classes) != set(classes)
    if _evidence_filtered:
        st.caption(ui("The download is this table as filtered above ({shown} of {total} rows).", lang,
                      "ダウンロードされるのは、上の絞り込み後のこの表です（{total}行中{shown}行）。",
                      shown=len(evidence_view), total=len(source)))
    download_button(ui("Download this table", lang, "この表をダウンロード"),
                    evidence_view.pipe(csv_safe).to_csv(index=False, lineterminator="\n").encode("utf-8"),
                    file_name=f"BRIM_integration_{table_unit}_evidence{'_filtered' if _evidence_filtered else ''}.csv",
                    mime="text/csv", key="integration_evidence_download")
    if st.session_state.get("p7_id_mode", False):
        st.info(ui("Symbol-based enrichment and TF/motif integration are unavailable for this ID input.", lang,
                   "このID入力では遺伝子シンボルを使う濃縮解析とTF・motif解析は利用できません。"))
        return
    st.subheader(ui("Class-specific local ORA", lang, "class別ローカルORA"))
    available_classes = sorted(set(genes["integration_class"]).intersection(brim_integration_enrichment.ORA_CLASSES))
    if not available_classes:
        st.info(ui("No eligible Level 1 class is available for ORA.", lang, "ORA対象のレベル1classがありません。"))
        _render_tf_levels_ui(genes, edges, lang)
        return
    ora_class = st.selectbox(ui("Integration class", lang, "統合class"), available_classes, key="integration_ora_class")
    if st.button(ui("Run local ORA", lang, "ローカルORAを実行"), key="integration_run_ora"):
        try:
            ora_result = brim_integration_enrichment.run_class_ora(
                genes, ora_class, st.session_state["integration_settings"]["species"]
            )
            results = dict(st.session_state.get("integration_enrichment") or {})
            results[ora_class] = ora_result
            st.session_state["integration_enrichment"] = results
            provenance = dict(st.session_state.get("integration_provenance") or {})
            execution = {
                "integration_class": ora_class, "input_genes": ora_result["input_genes"],
                "background_genes": ora_result["background_genes"],
                "background_size": ora_result["background_size"],
                "background_definition": ora_result["background_definition"],
                "direction_note": ora_result["direction_note"], "warnings": ora_result["warnings"],
                "libraries": ora_result["history"],
            }
            provenance["ora_history"] = list(provenance.get("ora_history", [])) + [execution]
            st.session_state["integration_provenance"] = provenance
            log_analysis("Local integration ORA", f"Class: {ora_class}; local species-specific libraries only.")
        except brim_multiomics.IntegrationError as error:
            st.error(str(error))
    ora_result = (st.session_state.get("integration_enrichment") or {}).get(ora_class)
    if ora_result is not None:
        for warning in ora_result["warnings"]:
            st.warning(ui(warning, lang, "選択した遺伝子集合は20未満です。ORAは探索的に解釈してください。"))
        st.caption(ui(ora_result["independent_test_notice"], lang,
                      "ORAのpadjはRNA/ATACのpadjと結合しない、新しい独立した検定です。"))
        st.caption(ui(
            f"{ora_result['background_definition']} Background size: {ora_result['background_size']}; "
            f"input genes: {len(ora_result['input_genes'])}.", lang,
            f"{ora_result['background_definition_ja']} 背景遺伝子数: {ora_result['background_size']}; "
            f"入力遺伝子数: {len(ora_result['input_genes'])}。",
        ))
        if ora_result.get("direction_note"):
            st.info(ui(ora_result["direction_note"], lang, ora_result["direction_note_ja"]))
        for library_type, library_result in ora_result["libraries"].items():
            status = library_result["status"]
            if status == "executed":
                st.markdown(f"**{library_type}: {library_result['library']}**")
                st.dataframe(library_result["results"], width="stretch")
            elif status == "zero_overlap":
                st.info(ui(f"{library_type}: no local pathway overlaps were found.", lang,
                           f"{library_type}: ローカル経路との重複は見つかりませんでした。"))
            else:
                st.info(ui(library_result["reason"], lang, library_result.get("reason_ja", library_result["reason"])))
    _render_tf_levels_ui(genes, edges, lang)


tab_upload, tab_deg, tab_multiomics, tab_viz, tab_network, tab_meta, tab_export, tab_info = st.tabs([
    ui("Upload", lang), ui("DEG", lang), ui("Multi-omics", lang),
    ui("Visualization", lang), ui("Network", lang), ui("🔬 Meta", lang), ui("Export", lang), ui("Info", lang)
])

# TAB 1: UPLOAD
with tab_upload, tab_guard():
    _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"

    # ── Mode initialisation ──────────────────────────────────────────────
    if "upload_mode" not in st.session_state:
        st.session_state["upload_mode"] = None
    _mode = st.session_state["upload_mode"]

    # ── Mode selection cards ─────────────────────────────────────────────
    _card_col1, _card_col2 = st.columns(2)

    def _card_style(selected: bool) -> str:
        base = "background: white; border: 1px solid #E5E7EB; border-radius: 24px; padding: 48px 40px; box-shadow: 0 4px 24px rgba(0,0,0,0.08); min-height: 320px; display: flex; flex-direction: column;"
        if selected:
            base = base.replace("border: 1px solid #E5E7EB;", "border: 2px solid #4F6EF7;")
        return base

    _single_active = _mode == "single"
    _multi_active  = _mode == "multi"

    with _card_col1:
        with st.container():
            st.markdown(f"""
<div style='{_card_style(_single_active)}'>
  <div style='font-size:64px; margin-bottom:20px; text-align:left;'>🔬</div>
  <div style='font-weight:800; font-size:32px; color:#111827; margin-bottom:12px; text-align:left;'>Single Study</div>
  <div style='font-size:18px; color:#6B7280; line-height:1.6; margin-bottom:24px; text-align:left;'>
    {ui("Compare groups within a single experiment", lang, "1つの実験データを群間比較する")}
  </div>
</div>
""", unsafe_allow_html=True)
            if st.button(ui("→ Start with a Single Study", lang),
                         key="mode_single", width="stretch",
                         type="primary" if _single_active else "secondary"):
                if st.session_state.get("upload_mode") not in (None, "single"):
                    reset_rna_input_for_mode_switch()
                st.session_state["upload_mode"] = "single"
                st.rerun()

    with _card_col2:
        with st.container():
            st.markdown(f"""
<div style='{_card_style(_multi_active)}'>
  <div style='font-size:64px; margin-bottom:20px; text-align:left;'>📚</div>
  <div style='font-weight:800; font-size:32px; color:#111827; margin-bottom:12px; text-align:left;'>Multi Study</div>
  <div style='font-size:18px; color:#6B7280; line-height:1.6; margin-bottom:24px; text-align:left;'>
    {ui("Integrate and compare multiple experiments", lang, "複数の実験を統合して比較する")}
  </div>
</div>
""", unsafe_allow_html=True)
            if st.button(ui("→ Start with Multiple Studies", lang),
                         key="mode_multi", width="stretch",
                         disabled=st.session_state.get("p7_id_mode", False),
                         type="primary" if _multi_active else "secondary"):
                if st.session_state.get("upload_mode") not in (None, "multi"):
                    reset_rna_input_for_mode_switch()
                st.session_state["upload_mode"] = "multi"
                st.rerun()

    if _mode is not None:
        st.write("")

    def show_validation_card(df, is_jp):
        with st.container(border=True):
            st.markdown(ui('#### ✅ Data Validation Summary', lang, '#### ✅ データバリデーション結果'))
            
            # Integrated Metrics (Genes, Samples, Zero counts)
            m1, m2, m3 = st.columns(3)
            n_rows = df.shape[0]
            n_cols = df.shape[1]
            zero_rate = (df == 0).sum().sum() / df.size if df.size > 0 else 0
            
            m1.metric(ui('Genes', lang, '遺伝子数 / Genes'), f"{n_rows:,}")
            m2.metric(ui('Samples', lang, 'サンプル数 / Samples'), f"{n_cols}")
            m3.metric(ui('Zero rate', lang, 'ゼロ率 / Zero rate'), f"{zero_rate:.1%}")
            
            st.divider()
            
            c1, c2 = st.columns(2)
            
            # 0. Negative value check（DESeq2クラッシュの原因）
            _has_negative = (df.values < 0).any()
            if _has_negative:
                _n_neg = (df.values < 0).sum()
                c1.markdown(f"- 🚨 **{ui('Negative values', lang, '負値')}**: " + (
                    ui('{value_0:,} negative values detected. DESeq2 will crash. Please check your data.', lang, '{value_0:,}件の負値が含まれています。DESeq2はクラッシュします。データを確認してください。', value_0=_n_neg)
                ))
            else:
                c1.markdown(f"- ✅ **{ui('No negative values', lang, '負値なし')}**: {ui('OK', lang, '正常')}")

            # 0b. NA/NaN check
            _has_na = df.isnull().any().any()
            if _has_na:
                _n_na = df.isnull().sum().sum()
                c1.markdown(f"- 🚨 **{ui('Missing values (NA)', lang, '欠損値')}**: " + (
                    ui('{value_0:,} NA values detected. Please remove or fill with 0 before analysis.', lang, '{value_0:,}件のNAが含まれています。解析前に除去または0埋めしてください。', value_0=_n_na)
                ))
            else:
                c1.markdown(f"- ✅ **{ui('No missing values', lang, '欠損値なし')}**: {ui('OK', lang, '正常')}")

            # 1. Integer check
            is_int = np.issubdtype(df.values.dtype, np.integer) or (df.values == df.values.astype(int)).all()
            if is_int:
                c1.markdown(f"- ✅ **{ui('Data Type', lang, '数値形式')}**: {ui('Integers', lang, 'すべて整数です')}")
            else:
                c1.markdown(f"- ❌ **{ui('Data Type', lang, '数値形式')}**: " + (ui('Decimals detected. Please check if this is count data.', lang, '小数が含まれています。カウントデータか確認してください')))
            
            # 2. Duplicate check
            dups = df.index.duplicated().sum()
            if dups == 0 and st.session_state.get("sample_duplicate_gene_rows_merged", 0):
                dups = int(st.session_state["sample_duplicate_gene_rows_merged"])
            if dups == 0:
                c1.markdown(f"- ✅ **{ui('Duplicates', lang, '遺伝子名の重複')}**: {ui('None', lang, 'なし')}")
            else:
                c1.markdown(f"- ⚠️ **{ui('Duplicates', lang, '遺伝子名の重複')}**: " + (ui('Merged {value_0} duplicate genes', lang, '{value_0}件の重複遺伝子を自動統合しました', value_0=dups)))
            
            # 3. Sample name check
            invalid_cols = [c for c in df.columns if re.search(r'[^a-zA-Z0-9_.]', str(c)) or ' ' in str(c)]
            if not invalid_cols:
                c2.markdown(f"- ✅ **{ui('Sample Names', lang, 'サンプル名')}**: {ui('Clean', lang, '正常')}")
            else:
                c2.markdown(f"- ⚠️ **{ui('Sample Names', lang, 'サンプル名')}**: " + (ui('Contains spaces or symbols. Underscores recommended.', lang, 'スペースや記号が含まれています。アンダースコアへの置換を推奨します')))

    # ════════════════════════════════════════════════════════════════════
    #  SINGLE STUDY MODE
    # ════════════════════════════════════════════════════════════════════
    if _mode == "single":

        # Normalization
        _norm_label = ui("Normalization method", lang)
        _norm_opts = ["log1p", "CPM", "TPM", "VST"]
        _norm_sel = st.radio(_norm_label, _norm_opts, horizontal=True, key="norm_method")
        _previous_norm_method = st.session_state.get("analysis_norm_method")
        if _previous_norm_method is not None and _previous_norm_method != _norm_sel:
            st.session_state["tf_results"] = None
            st.session_state["tf_collectri"] = None
            st.session_state["tf_collectri_meta"] = None
            st.session_state["tf_dorothea"] = None
        st.session_state["analysis_norm_method"] = _norm_sel
        _norm_desc = {
            "log1p": ui("log1p(CPM) — A simple transformation for visualization and exploratory analysis. DEG uses raw counts; VST may be preferable for PCA or correlation depending on the dataset.", lang),
            "CPM": ui("Counts Per Million — library-size correction for visualization.", lang),
            "TPM": ui("Transcripts Per Million — gene-length correction for visualization. DEG uses raw counts; interpret cross-sample composition carefully.", lang),
            "VST": ui("Variance Stabilizing Transformation — a DESeq2-like PyDESeq2 transformation that may differ from the original DESeq2 implementation.", lang),
        }
        st.caption(_norm_desc[_norm_sel])
        
        # UI for Gene Length upload when TPM is selected
        if _norm_sel == "TPM":
            st.divider()
            st.markdown("#### 📏 " + (ui('Upload Gene Lengths', lang, '遺伝子長データのアップロード')))
            st.info(ui('TPM calculation requires gene lengths. Please upload a file with Gene IDs in the 1st column and lengths (bp, etc.) in the 2nd column.', lang, 'TPM計算には各遺伝子の長さ情報が必要です。1列目にGene ID、2列目に長さ（bp等）を持つファイル形式を想定しています。'))
            uploaded_lengths = st.file_uploader(ui("Gene lengths (CSV/TSV)", lang), type=["csv", "tsv", "txt"], key="lengths_uploader")
            if uploaded_lengths:
                lname = uploaded_lengths.name.lower()
                lsep = "\t" if lname.endswith((".tsv", ".txt")) else ","
                # ファイルの1行目を確認してheaderの有無を自動判定する
                # UI言語ではなくファイルの中身で判定する
                try:
                    len_df = read_gene_length_frame(uploaded_lengths, lsep)
                except (ValueError, TypeError) as _length_read_error:
                    st.session_state["gene_lengths"] = None
                    st.error(friendly_file_error(_length_read_error, lang) or ui("Invalid gene length data: {error}", lang, error=_length_read_error))
                    len_df = None
                # If no header, assume col 1 is ID, col 2 is length
                if len_df is None:
                    pass
                elif len(len_df.columns) >= 1:
                    try:
                        _validated_lengths = prepare_gene_lengths(select_length_column(len_df))
                    except ValueError as _length_error:
                        st.session_state["gene_lengths"] = None
                        st.error(ui("Invalid gene length data: {error}", lang, error=_length_error))
                    else:
                        st.session_state["gene_lengths"] = _validated_lengths
                        st.session_state["tf_results"] = None
                        st.session_state["tf_collectri"] = None
                        st.session_state["tf_collectri_meta"] = None
                        st.session_state["tf_dorothea"] = None
                        st.success(ui("✅ Gene lengths loaded for {count} genes.", lang,
                                      count=len(st.session_state['gene_lengths'])))
                else:
                    st.error(ui("Invalid gene length file format.", lang))
            elif st.session_state.get("gene_lengths") is None:
                st.warning(ui("⚠️ TPM requires gene length data. Please upload a gene length file above.", lang))
        elif st.session_state.get("gene_lengths") is not None:
            # The uploader is not on screen (and Streamlit has dropped its file), so lengths from an earlier dataset
            # must not be reused silently when TPM is selected again for new data.
            st.session_state["gene_lengths"] = None

        ul, ur = st.columns([1, 1], gap="large")
        with ul:
            btn_text = ui('🧪 Try with Sample Data', lang, '🧪 サンプルデータで試す')
            if st.button(btn_text, width="stretch", disabled=st.session_state.get("p7_id_mode", False)):
                with st.status(ui("🎩 Loading...", lang)) as status:
                    cdf, meta = generate_sample_data()
                    duplicate_rows_merged = int(cdf.index.duplicated().sum())
                    cdf = prepare_count_matrix(cdf)
                    reset_data_results()
                    st.session_state["rna_input_files"] = []
                    st.session_state["rna_input_notes"] = []
                    st.session_state["rna_id_mapping"] = []
                    st.session_state["external_service_events"] = []
                    st.session_state["counts_df"] = cdf
                    st.session_state["qc_filtered_df"] = cdf
                    st.session_state["metadata"] = meta
                    st.session_state["conditions"] = ["Control", "Treatment_A", "Treatment_B"]
                    # Seed the group-assignment widgets so they do not overwrite the sample metadata.
                    st.session_state["n_groups_input"] = 3
                    for _i, _name in enumerate(st.session_state["conditions"]):
                        st.session_state[f"gn_{_i}"] = _name
                    for _sample, _condition in meta["condition"].items():
                        st.session_state[f"gs_{_sample}"] = _condition
                    st.session_state["sp"] = SPECIES_MAP["Mouse (mmu)"]
                    st.session_state["is_sample_data"] = True
                    st.session_state["sample_duplicate_gene_rows_merged"] = duplicate_rows_merged
                    # Show validation for sample data too
                    st.session_state["last_validation_df"] = cdf
                    status.update(label=ui("✅ Sample data loaded ({genes} genes, 3 groups)", lang,
                                           "✅ サンプルデータを読み込みました（{genes}遺伝子、3群）",
                                           genes=len(cdf)), state="complete", expanded=False)
                st.rerun()

            st.divider()
            uploaded_counts = st.file_uploader(t("count_matrix", lang), type=["csv", "tsv", "txt"], key="upload_counts_file")
            if uploaded_counts and st.session_state.get("p7_id_mode", False):
                import hashlib
                from p7_rna_ids import validate_mouse_gene_ids
                from p7_id_counts import parse_id_counts
                separator = "\t" if uploaded_counts.name.lower().endswith((".tsv", ".txt")) else ","
                candidate_snapshot = uploaded_counts.getvalue()
                candidate_hash = (hashlib.sha256(candidate_snapshot).hexdigest(), separator, uploaded_counts.name)
                if candidate_hash != st.session_state.get("p7_candidate_upload_hash"):
                    p7_reset_rna_input()
                    st.session_state["p7_candidate_upload_hash"] = candidate_hash
                st.info(ui("Experimental mouse ID input (up to 50 MiB, 100,000 genes and 5 million counts).", lang,
                           "試験中のマウスID入力です（最大50 MiB、10万遺伝子、500万カウント値）。"))
                st.caption(ui("Use UTF-8 CSV/TSV: first column mouse Ensembl gene IDs, remaining columns sample counts. IDs must be unique after removing version numbers; counts must be nonnegative integers.", lang,
                              "UTF-8のCSVまたはTSVを使い、1列目にマウスのEnsembl遺伝子ID、以降に各検体のカウントを入れてください。版番号を除いたIDの重複は使えません。カウントは0以上の整数が必要です。"))
                if st.button(ui("Validate RNA IDs", lang, "RNAの遺伝子IDを確認して読み込む"), key="p7_validate_rna"):
                    p7_reset_rna_input()
                    st.session_state["p7_candidate_upload_hash"] = candidate_hash
                    try:
                        parsed = parse_id_counts(candidate_snapshot, "mouse", separator)
                        candidate_raw = pd.DataFrame(parsed["counts"], index=parsed["gene_ids"], columns=parsed["samples"])
                        validate_mouse_gene_ids(candidate_raw.index)
                        candidate_counts = prepare_count_matrix(candidate_raw)
                    except (ValueError, TypeError, pd.errors.ParserError) as error:
                        reason = str(error)
                        japanese_reasons = {
                            "bytes required within experimental size limit": "ファイルが50 MiBを超えています。",
                            "row count or width invalid": "遺伝子行数の上限超過、または列数が不一致です。",
                            "count cell limit exceeded": "カウント値の数が500万を超えています。",
                            "unsupported or duplicate gene ID": "遺伝子IDの形式が不正か、版番号を除いたIDが重複しています。",
                            "count must be nonnegative integer within experiment limit": "カウントは0以上の整数で、指定上限以下にしてください。",
                            "gene total exceeds experiment limit": "遺伝子ごとの合計が上限を超えています。",
                            "sample total exceeds experiment limit": "検体ごとの合計が上限を超えています。",
                            "zero library": "合計カウントが0の検体があります。",
                            "invalid input encoding or CSV": "文字コードまたはCSV/TSV形式を確認してください。",
                        }
                        explanation = japanese_reasons.get(reason, reason)
                        st.error(ui(f"RNA input could not be read: {reason}", lang, f"RNA入力を読み込めません: {explanation}"))
                    else:
                        st.session_state["p7_candidate_counts_df"] = candidate_counts
                        st.session_state["counts_df"] = candidate_counts.copy()
                        st.session_state["qc_filtered_df"] = candidate_counts.copy()
                        st.session_state["sp"] = SPECIES_MAP["Mouse (mmu)"]
                        st.session_state["rna_input_files"] = [{"file_name": uploaded_counts.name,
                                                                 "sha256": candidate_hash[0]}]
                        st.session_state["rna_id_mapping"] = [{"method": "retain_ensembl_gene_ids",
                                                               "transform": "none", "species": "mouse"}]
                        st.session_state["last_validation_df"] = candidate_counts.copy()
                        st.success(ui("RNA gene IDs retained without online conversion.", lang,
                                      "オンライン変換をせず、RNAの遺伝子IDを保持して読み込みました。"))
            elif uploaded_counts:
                sp_sel = st.selectbox(t("species", lang), list(SPECIES_MAP.keys()), key="species_sel")
                _selected_species = SPECIES_MAP[sp_sel]
                _loaded_species = st.session_state.get("sp") or {}
                if st.session_state.get("counts_df") is not None and _loaded_species.get("org") not in (None, _selected_species.get("org")):
                    st.warning(ui("The species selector now differs from the loaded data. Analyses keep using the species chosen at Load; "
                                  "click Load again to switch.", lang,
                                  "種の選択が読み込み済みデータと異なります。解析は読み込み時の種のままです。切り替えるには、もう一度「Load」を押してください。"))
                id_mode_sel = st.radio(t("gene_id_mode", lang), [t("gene_symbol_opt", lang), t("gene_ids_opt", lang)], key="gene_id_mode_sel")
                if id_mode_sel == t("gene_ids_opt", lang):
                    st.info(ui("Loading sends gene IDs to mygene.info for symbol mapping.", lang,
                               "読み込み時に遺伝子IDを mygene.info へ送信してsymbolに変換します。"))
                st.checkbox(
                    ui("Round non-integer counts (Salmon / RSEM estimated counts)", lang, "小数のカウントを整数に丸める（Salmon / RSEM の推定カウント）"),
                    key="round_estimated_counts",
                    help=ui("Estimated counts are not integers, which the DEG engine requires. Ticking this rounds every value to the "
                            "nearest integer when you click Load; the number of values changed is shown and recorded in the export.", lang,
                            "推定カウントは整数ではなく、DEG解析には整数が必要です。チェックすると、Load時にすべての値を最も近い整数に丸め、"
                            "変更した個数を表示してエクスポートにも記録します。"))
                if st.button(ui("Load", lang), type="primary"):
                    with st.status(ui("🎩 Processing...", lang), expanded=True) as status, service_input_attempt() as _load_services:
                        try:
                            name = uploaded_counts.name.lower()
                            sep = detect_count_separator(uploaded_counts, name)
                            _source_file = {"file_name": uploaded_counts.name,
                                            "sha256": brim_provenance.file_checksum(uploaded_counts)}
                            _load_mapping = []
                            raw_df = read_count_matrix_file(uploaded_counts, sep)
                            _input_notes = list(raw_df.attrs.get("input_notes", []))
                            if id_mode_sel == t("gene_ids_opt", lang):
                                ids = brim_multiomics.strip_ensembl_versions(pd.Series([str(idx).strip() for idx in raw_df.index], dtype=object)).tolist()
                                _load_services.append(external_service_record("mygene.info", "gene IDs", _source_file))
                                m = run_online_mapping(ids, "mouse" if _selected_species["org"]=="mmu" else "human", event=_load_services[-1])
                                _load_mapping.append({
                                    "file_name": uploaded_counts.name, "method": "mygene.info",
                                    "transform": "strip trailing version suffix; map IDs to symbols; retain unmatched IDs",
                                    "unique_ids": len(set(ids)), "matched_ids": len(m),
                                    "success_rate": len(m) / len(set(ids)) if ids else None,
                                })
                                if len(m) < len(set(ids)):
                                    st.warning(ui("Gene ID mapping matched {mapped} of {total} unique IDs. Unmapped IDs were retained unchanged.", lang,
                                                  mapped=len(m), total=len(set(ids))))
                                raw_df.index = [m.get(i, i) for i in ids]
                            if st.session_state.get("round_estimated_counts", False):
                                raw_df, _round_info = round_estimated_counts(raw_df)
                                if _round_info:
                                    _input_notes.append(("rounded_estimated_counts",
                                                         [str(_round_info["values_rounded"]), f"{_round_info['max_change']:.3f}"]))
                            _stripped_index = pd.Index([x.strip() if isinstance(x, str) else x for x in raw_df.index])
                            _upload_duplicate_rows = int(_stripped_index.duplicated().sum())
                            counts_df = prepare_count_matrix(raw_df)
                            _shape_note = count_matrix_shape_note(counts_df)
                            if _shape_note:
                                _input_notes.append(_shape_note)
                        except (ValueError, TypeError, pd.errors.ParserError) as _input_error:
                            status.update(label=ui("❌ Invalid count matrix", lang), state="error", expanded=True)
                            st.error(friendly_file_error(_input_error, lang) or ui("Invalid count matrix: {error}", lang, error=_input_error))
                        else:
                            for _event in _load_services:
                                _event["input_outcome"] = "accepted"
                            reset_data_results()
                            st.session_state["rna_input_files"] = [{**_source_file, **({"input_cleaning": [{"kind": k, "items": v} for k, v in _input_notes]} if _input_notes else {})}]
                            st.session_state["rna_input_notes"] = _input_notes
                            st.session_state["rna_id_mapping"] = _load_mapping
                            st.session_state["external_service_events"] = _load_services
                            st.session_state["counts_df"] = counts_df
                            st.session_state["qc_filtered_df"] = counts_df
                            st.session_state["sp"] = _selected_species
                            st.session_state["metadata"] = None
                            st.session_state["is_sample_data"] = False
                            st.session_state["sample_duplicate_gene_rows_merged"] = _upload_duplicate_rows
                            st.session_state["last_validation_df"] = counts_df
                            status.update(label="✅ Ready!", state="complete", expanded=False)
                            st.rerun()
            elif st.session_state.get("p7_id_mode", False):
                if st.session_state.get("p7_candidate_upload_hash") is not None:
                    p7_reset_rna_input()

        with ur:
            for _note_line in format_count_input_notes(st.session_state.get("rna_input_notes") or [], lang):
                st.warning(_note_line) if "transposed" in _note_line.lower() or "転置" in _note_line else st.info(_note_line)
            if st.session_state.get("last_validation_df") is not None:
                show_validation_card(st.session_state["last_validation_df"], _is_jp)
                if st.button(ui('Close Validation', lang, 'バリデーションを閉じる')):
                    del st.session_state["last_validation_df"]
                    st.rerun()

            if st.session_state["counts_df"] is not None:
                df = st.session_state["counts_df"]
                # Show standalone metrics only if validation card is closed to avoid duplication
                if st.session_state.get("last_validation_df") is None:
                    c1, c2, c3 = st.columns(3)
                    c1.metric(t("genes", lang), f"{df.shape[0]:,}")
                    c2.metric(t("samples", lang), f"{df.shape[1]:,}")
                    c3.metric(t("qc_zeros", lang), f"{(df == 0).sum().sum() / df.size:.1%}")
                st.dataframe(df.head(10), width="stretch")
                ng = st.number_input(t("n_groups", lang), 2, 6, 2, key="n_groups_input")
                gnames = [
                    st.text_input(ui("Group {number}", lang, number=i+1), f"G{i+1}", key=f"gn_{i}").strip()
                    for i in range(ng)
                ]
                if any(not group for group in gnames):
                    reset_data_results()      # results derived from the previous group names must not survive the detour
                    st.session_state["metadata"] = None
                    st.session_state["conditions"] = []
                    st.error(ui("Group names must not be empty.", lang))
                    raise TabHalt
                if len(set(gnames)) != len(gnames):
                    reset_data_results()
                    st.session_state["metadata"] = None
                    st.session_state["conditions"] = []
                    st.error(ui("Group names must be unique.", lang))
                    raise TabHalt
                # Renaming a group must carry its samples along; otherwise the selectboxes fall back to group 1.
                _previous_gnames = st.session_state.get("_previous_group_names")
                if _previous_gnames and len(_previous_gnames) == len(gnames):
                    _renamed = {old: new for old, new in zip(_previous_gnames, gnames) if old != new and old not in gnames}
                    for _sample in df.columns:
                        if st.session_state.get(f"gs_{_sample}") in _renamed:
                            st.session_state[f"gs_{_sample}"] = _renamed[st.session_state[f"gs_{_sample}"]]
                st.session_state["_previous_group_names"] = list(gnames)
                sample_map = {s: st.selectbox(ui("Assign {sample}", lang, sample=md_text(s)), gnames, key=f"gs_{s}") for s in df.columns}
                _new_metadata = pd.DataFrame.from_dict(
                    sample_map, orient="index", columns=["condition"]
                )
                _old_metadata = st.session_state.get("metadata")
                _condition_assignment_changed = (
                    _old_metadata is not None
                    and "condition" in _old_metadata.columns
                    and not _old_metadata["condition"].reindex(_new_metadata.index).equals(_new_metadata["condition"])
                )
                if _condition_assignment_changed:
                    _had_assignment_results = has_data_results()
                    reset_data_results()
                    if _had_assignment_results:
                        st.warning(ui("Analysis results were cleared because group assignments changed.", lang))
                if _old_metadata is not None:
                    for _metadata_column in _old_metadata.columns:
                        if _metadata_column != "condition":
                            _new_metadata[_metadata_column] = _old_metadata[_metadata_column].reindex(_new_metadata.index)
                st.session_state["metadata"] = _new_metadata
                st.session_state["conditions"] = list(dict.fromkeys(gnames))

                st.divider()
                with st.expander(
                    ui('➕ Additional variables (optional, for interaction analysis)', lang, '➕ 追加変数の設定（交互作用解析用・任意）'),
                    expanded=False
                ):
                    if _is_jp:
                        st.markdown("""
**何ができるか：**
遺伝子発現に影響する「条件以外の要因」をメタデータに追加できます。
この変数を使うと、DEGタブの **交互作用解析** で「treatmentの効果がageによってどう変わるか」を解析できます。

**具体例：**
- `age`（週齢・日齢） → 若いマウスと老齢マウスで薬の効き方が違う遺伝子を検出
- `sex`（性別） → 薬剤への応答が雄と雌で異なる遺伝子
- `weight`（体重） → 体重依存的な発現変動を解析

**設定方法：**
1. 追加する変数の数を選択（最大3つ）
2. 変数名を入力（例: `age`）
3. 各サンプルの値を入力（数値 or 文字列）
""")
                    else:
                        st.markdown(ui("""
**What you can do:**
Add covariates beyond 'condition' to your metadata.
These variables enable **Interaction Analysis** in the DEG tab — e.g., detecting genes whose treatment response differs by age.

**Examples:**
- `age` (weeks/days) → genes whose drug response differs between young and old mice
- `sex` (male/female) → genes whose drug response differs between the sexes
- `weight` (body weight) → detect weight-dependent expression changes

**How to set up:**
1. Choose the number of variables to add (max 3)
2. Enter a variable name (e.g., `age`)
3. Enter each sample's value (numeric or string)
""", lang))
                    _n_extra_vars = st.number_input(
                        ui('Number of additional variables', lang, '追加変数の数'),
                        min_value=0, max_value=3, value=0, step=1, key="n_extra_vars"
                    )
                    if _n_extra_vars > 0:
                        _extra_var_names = []
                        for _vi in range(int(_n_extra_vars)):
                            _vname = st.text_input(
                                ui('Variable name {value_0}', lang, '変数名 {value_0}', value_0=_vi + 1),
                                f"var{_vi+1}",
                                key=f"extra_var_name_{_vi}"
                            ).strip()
                            _extra_var_names.append(_vname)
                        _reserved_variable_names = {"condition", "batch", "sample_label"}
                        _invalid_variable_names = [
                            name for name in _extra_var_names
                            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name or "")
                            or name.lower() in _reserved_variable_names
                        ]
                        if len(set(_extra_var_names)) != len(_extra_var_names):
                            st.error(ui("Additional variable names must be unique.", lang))
                            raise TabHalt
                        if _invalid_variable_names:
                            st.error(ui("Additional variable names must start with a letter or underscore, contain only letters, numbers, and underscores, and must not use reserved names such as condition or batch.", lang))
                            raise TabHalt
                        if any(_extra_var_names):
                            st.markdown(
                                ui('**Enter values for each sample:**', lang, '**各サンプルの値を入力してください：**')
                            )
                            _extra_cols_data = {}
                            for _vname in _extra_var_names:
                                if not _vname:
                                    continue
                                _ncols = min(4, len(df.columns))
                                _vcols = st.columns(_ncols)
                                _var_vals = {}
                                for _si, _sname in enumerate(df.columns):
                                    with _vcols[_si % _ncols]:
                                        _var_vals[_sname] = st.text_input(
                                            f"{_sname}", "0",
                                            key=f"extra_var_{_vname}_{_sname}"
                                        )
                                _extra_cols_data[_vname] = _var_vals
                            _meta_updated = st.session_state["metadata"].copy()
                            for _vname, _vals in _extra_cols_data.items():
                                _meta_updated[_vname] = _meta_updated.index.map(_vals)
                                try:
                                    _meta_updated[_vname] = _meta_updated[_vname].astype(float)
                                except (ValueError, TypeError):
                                    pass
                            _interaction_columns_changed = not _meta_updated.equals(st.session_state["metadata"])
                            if _interaction_columns_changed:
                                st.session_state["ia_results"] = None
                                st.session_state["ia_all_term_results"] = {}
                                st.session_state["ia_coef_names"] = []
                                st.session_state["ia_lasso_genes"] = []
                            st.session_state["metadata"] = _meta_updated
                            st.dataframe(st.session_state["metadata"], width="stretch")
                            st.success(
                                ui('✅ {value_0} additional variable(s) configured.', lang, '✅ {value_0}個の追加変数が設定されました。', value_0=len(_extra_var_names))
                            )

                # Low-count filtering
                counts_to_use = df
                genes_removed = 0
                _filter_enabled = st.session_state.get("filter_enable", False)
                if _filter_enabled:
                    thresh = st.session_state["filter_min_count"]
                    m_samples = st.session_state["filter_min_samples"]
                    mask = (df >= thresh).sum(axis=1) >= m_samples
                    counts_to_use = df.loc[mask]
                    genes_removed = df.shape[0] - counts_to_use.shape[0]
                    st.session_state["last_filter_params"] = (thresh, m_samples, counts_to_use.shape[0])

                _filter_signature = (
                    bool(_filter_enabled),
                    int(st.session_state.get("filter_min_count", 0)) if _filter_enabled else None,
                    int(st.session_state.get("filter_min_samples", 0)) if _filter_enabled else None,
                    int(counts_to_use.shape[0]),
                )
                _previous_filter_signature = st.session_state.get("active_filter_signature")
                if _previous_filter_signature is not None and _previous_filter_signature != _filter_signature:
                    _had_filter_results = has_data_results()
                    reset_data_results()
                    if _had_filter_results:
                        st.warning(ui("Analysis results were cleared because the filtering settings changed.", lang))
                st.session_state["active_filter_signature"] = _filter_signature
                st.session_state["qc_filtered_df"] = counts_to_use
                if _filter_enabled and not any(e["action"] == "Low-count filtering applied" for e in st.session_state["analysis_log"]):
                    log_analysis("Low-count filtering applied", f"Threshold: {thresh}, Min samples: {m_samples}, Genes removed: {genes_removed}")

                if st.session_state.get("filter_enable", False):
                    st.info(ui("Filtering: {before:,} → {after:,} genes ({removed:,} removed)", lang,
                               before=df.shape[0], after=counts_to_use.shape[0], removed=genes_removed))

                if counts_to_use.empty:
                    st.error(ui("No genes remain after filtering. Relax the filtering settings before analysis.", lang))
                    raise TabHalt

                _zero_library_qc = counts_to_use.columns[counts_to_use.sum(axis=0) <= 0].astype(str).tolist()
                if _zero_library_qc:
                    st.error(ui("Samples with zero total counts cannot be analyzed: {samples}", lang,
                                samples=", ".join(_zero_library_qc)))
                    raise TabHalt

                show_id_mapping_notice()
                _meta_ready = st.session_state["metadata"]
                if _meta_ready is not None and _meta_ready["condition"].nunique() < 2:
                    st.warning(ui("Only one group has samples. Assign samples to at least two groups before running DEG.", lang))
                elif _meta_ready is not None:
                    st.success("✅ " + (ui("Data ready! Please go to the 'DEG' tab to run analysis.", lang, 'データ準備完了！上の『DEG Analysis』タブに移動して解析を実行してください。')))

                # QC Dashboard
                st.divider()
                st.subheader(ui("📊 QC Dashboard", lang))
                qc_df = st.session_state["qc_filtered_df"]
                _cur_norm = st.session_state.get("norm_method", "log1p")
                if _cur_norm not in ["log1p", "VST"]:
                    if _is_jp:
                        st.info(ui("💡 **log1p** or **VST** is recommended for PCA and correlation heatmap. Current: **{normalization}**",
                                   lang, normalization=_cur_norm))
                    else:
                        st.info(ui("💡 **log1p** or **VST** is recommended for PCA and correlation heatmap. Current: **{normalization}**",
                                   lang, normalization=_cur_norm))

                qct1, qct2 = st.tabs([ui("Library Size & Detected Genes", lang), ui("Correlation & PCA", lang)])
                with qct1:
                    lib_size = qc_df.sum(axis=0).reset_index()
                    lib_size.columns = ["Sample", "Total Reads"]
                    log_scale = st.checkbox(ui("Log scale (Library Size)", lang), value=False, key="qc_log_scale")
                    fig_lib = px.bar(lib_size, x="Sample", y="Total Reads", title="Library Size per Sample",
                                     template=plotly_template, color="Sample")
                    if log_scale:
                        fig_lib.update_layout(yaxis_type="log")
                    fig_lib.update_layout(font=dict(family=sel_font, size=fig_font_sz))
                    st.plotly_chart(fig_lib, width="stretch")
                    det_genes = (qc_df > 0).sum(axis=0).reset_index()
                    det_genes.columns = ["Sample", "Detected Genes"]
                    fig_det = px.bar(det_genes, x="Sample", y="Detected Genes", title="Detected Genes per Sample",
                                     template=plotly_template, color="Sample")
                    fig_det.update_layout(font=dict(family=sel_font, size=fig_font_sz))
                    st.plotly_chart(fig_det, width="stretch")

                with qct2:
                    _lib_size_qc = qc_df.sum(axis=0)
                    _cpm_qc = qc_df.div(_lib_size_qc, axis=1) * 1e6
                    log_qc = np.log1p(_cpm_qc)
                    st.caption(
                        ui('ℹ️ Correlation heatmap and PCA in this QC tab are always computed using **log1p(CPM)**, regardless of the normalization method selected in the Upload tab. That choice only affects display and downstream plots (Visualization, TF activity); DEG analysis always uses raw counts (DESeq2 median-of-ratios).', lang, 'ℹ️ このQCタブの相関ヒートマップとPCAは、アップロードタブで選んだ正規化方法に関わらず、常に **log1p(CPM)** で計算されます。その選択は可視化やTF活性などの表示用解析にだけ使われ、DEG解析は常に生カウント（DESeq2のmedian-of-ratios）で行います。')
                    )
                    corr_mat = log_qc.corr()
                    fig_corr = px.imshow(
                        corr_mat,
                        text_auto=".2f",
                        aspect="auto",
                        color_continuous_scale="RdBu_r",
                        color_continuous_midpoint=0,
                        zmin=-1,
                        zmax=1,
                        title="Sample Correlation Heatmap (log1p-CPM)",
                        template=plotly_template
                    )
                    fig_corr.update_layout(font=dict(family=sel_font, size=fig_font_sz))
                    st.plotly_chart(fig_corr, width="stretch")

                    # Top HVG（高分散遺伝子）でPCAを計算（DESeq2標準仕様に準拠）
                    _n_hvg = min(500, log_qc.shape[0])
                    _gene_var = log_qc.var(axis=1)
                    _hvg_idx = _gene_var.nlargest(_n_hvg).index
                    log_qc_hvg = log_qc.loc[_hvg_idx]
                    if min(log_qc_hvg.shape) < 2:
                        st.info(ui("PCA requires at least 2 samples and 2 genes. The PCA plot was skipped.", lang))
                    else:
                        pca_qc, coords_qc = fit_qc_pca(log_qc_hvg)
                        pca_df_qc = pd.DataFrame(coords_qc, columns=["PC1", "PC2"], index=qc_df.columns)
                        pca_df_qc["condition"] = st.session_state["metadata"]["condition"]
                        fig_pca_qc = px.scatter(pca_df_qc, x="PC1", y="PC2", color="condition",
                                                text=pca_df_qc.index, title=f"Sample PCA (Top {_n_hvg} HVG)",
                                                template=plotly_template)
                        fig_pca_qc.update_traces(textposition='top center')
                        exp_var = pca_qc.explained_variance_ratio_ * 100
                        fig_pca_qc.update_layout(
                            xaxis_title=f"PC1 ({exp_var[0]:.1f}%)",
                            yaxis_title=f"PC2 ({exp_var[1]:.1f}%)",
                            font=dict(family=sel_font, size=fig_font_sz)
                        )
                        st.plotly_chart(fig_pca_qc, width="stretch")
            else:
                st.info(t("upload_prompt", lang))

    # ════════════════════════════════════════════════════════════════════
    #  MULTI STUDY MODE
    # ════════════════════════════════════════════════════════════════════
    elif _mode == "multi" and not st.session_state.get("p7_id_mode", False):

        # ── Multi Study サンプルデータボタン ────────────────────────────
        _ms_btn_text = ui('🧪 Try Sample Data (Atopic / Psoriasis / AEW)', lang, '🧪 サンプルデータで試す（Atopic / Psoriasis / AEW）')
        if st.button(_ms_btn_text, width="stretch", key="multi_sample_btn"):
            with st.status(ui("🎩 Loading...", lang), expanded=True) as _msts:
                _msdata = generate_multi_study_sample_data()
                _merged_counts_list = []
                _merged_meta_list   = []
                _loaded_study_names = []
                for _sname2, _sd in _msdata.items():
                    _study_counts = prepare_count_matrix(_sd["counts"])
                    _study_meta = _sd["metadata"].copy()
                    _sample_rename = {
                        _sample: f"[{_sname2}] {_sample}" for _sample in _study_counts.columns
                    }
                    _study_counts = _study_counts.rename(columns=_sample_rename)
                    _study_meta.index = [_sample_rename[_sample] for _sample in _study_meta.index]
                    _study_meta["condition"] = [
                        f"[{_sname2}] {_group}" for _group in _study_meta["condition"]
                    ]
                    _study_meta["batch"] = _sname2
                    _merged_counts_list.append(_study_counts)
                    _merged_meta_list.append(_study_meta)
                    _loaded_study_names.append(_sname2)
                    st.write(ui("✅ {study}: {samples} samples, {genes} genes", lang,
                                study=_sname2, samples=_sd['counts'].shape[1], genes=_sd['counts'].shape[0]))
                _mc = pd.concat(_merged_counts_list, axis=1, join="outer").fillna(0).astype(int)
                _mm = pd.concat(_merged_meta_list, axis=0)
                _mconds = list(dict.fromkeys(_mm["condition"].tolist()))
                reset_data_results()
                st.session_state["rna_input_files"] = []
                st.session_state["rna_id_mapping"] = []
                st.session_state["external_service_events"] = []
                st.session_state["counts_df"]          = _mc
                st.session_state["qc_filtered_df"]     = _mc
                st.session_state["metadata"]           = _mm
                st.session_state["conditions"]         = _mconds
                st.session_state["multi_study_names"]  = _loaded_study_names
                st.session_state["sp"]                  = SPECIES_MAP["Mouse (mmu)"]
                st.session_state["upload_mode"]        = "multi"
                st.session_state["is_sample_data"]     = True
                st.session_state["sample_duplicate_gene_rows_merged"] = 0
                st.session_state["last_validation_df"] = _mc
                _msts.update(label=ui("✅ 3 studies loaded (Atopic / Psoriasis / AEW)", lang), state="complete", expanded=False)
            st.rerun()

        # ── File upload ──────────────────────────────────────────────────
        _multi_files = st.file_uploader(
            ui('📁 Count matrix files (one per study)', lang, '📁 カウント行列ファイル（Study ごとに1ファイル）'),
            type=["csv", "tsv", "txt"],
            accept_multiple_files=True,
            key="multi_files"
        )

        if _multi_files:
            # --- Added: Batch settings UI ---
            if len(_multi_files) > 1:
                _bc1, _bc2 = st.columns([3, 1])
                with _bc1:
                    st.info("💡 " + (ui('Apply settings (Species, ID mode) from the first study to all others.', lang, '最初のStudyの設定（種、IDモード）を他のすべてのStudyにコピーできます。')))
                with _bc2:
                    if st.button("✨ " + (ui('Apply to All', lang, '全Studyに適用')), key="multi_batch_apply", width="stretch"):
                        # Copy from _0 keys to _i keys
                        _base_sp = st.session_state.get("study_sp_0")
                        _base_id = st.session_state.get("study_idmode_0")
                        for _bi in range(1, len(_multi_files)):
                            st.session_state[f"study_sp_{_bi}"] = _base_sp
                            st.session_state[f"study_idmode_{_bi}"] = _base_id
                        st.rerun()

            _study_configs = []
            for _i, _f in enumerate(_multi_files):
                _default_name = _f.name.rsplit(".", 1)[0]
                with st.expander(f"📄 {_f.name}", expanded=True):
                    _sname  = st.text_input(ui('Study name', lang, 'Study 名 / Study name'),
                                            value=_default_name, key=f"study_name_{_i}")
                    _sp_sel = st.selectbox(ui('Species', lang, '種 / Species'),
                                           list(SPECIES_MAP.keys()), key=f"study_sp_{_i}")
                    _multi_id_mode_labels = {
                        "symbol": t("gene_symbol_opt", lang),
                        "ensembl": t("gene_ids_opt", lang),
                    }
                    _id_mode = st.radio(
                        ui('Gene ID mode', lang, 'Gene ID モード / Gene ID mode'),
                        ["symbol", "ensembl"], format_func=_multi_id_mode_labels.get,
                        horizontal=True, key=f"study_idmode_{_i}"
                    )
                    _ng = int(st.number_input(ui('Number of groups', lang, '群数 / Number of groups'),
                                              2, 6, 2, key=f"study_ng_{_i}"))
                    _default_gname_map = {0: "Control", 1: "Disease", 2: "Treatment_A", 3: "Treatment_B", 4: "Group_E", 5: "Group_F"}
                    _gnames = [st.text_input(ui("Group {number} name", lang, number=_j+1), _default_gname_map.get(_j, f"G{_j+1}"),
                                             key=f"study_gn_{_i}_{_j}") for _j in range(_ng)]

                    # Read columns for sample assignment
                    try:
                        _f.seek(0)
                        _fname_lower = _f.name.lower()
                        _sep_guess = detect_count_separator(_f, _fname_lower)
                        _sample_cols = read_count_sample_names(_f, _sep_guess)
                    except Exception:
                        _sample_cols = []

                    # Renaming a group must carry its samples along (as in single mode); otherwise every
                    # selectbox of the renamed group falls back to group 1.
                    _prev_gnames = st.session_state.get(f"_prev_study_gnames_{_i}")
                    if _prev_gnames and len(_prev_gnames) == len(_gnames):
                        _renamed_groups = {_o: _n for _o, _n in zip(_prev_gnames, _gnames) if _o != _n and _o not in _gnames}
                        for _sc_name in _sample_cols:
                            _state_key = f"study_gs_{_i}_{_sc_name}"
                            if st.session_state.get(_state_key) in _renamed_groups:
                                st.session_state[_state_key] = _renamed_groups[st.session_state[_state_key]]
                    st.session_state[f"_prev_study_gnames_{_i}"] = list(_gnames)
                    _sample_assign = {}
                    if _sample_cols:
                        st.markdown(ui('**Sample → group assignment**', lang, '**サンプル → 群割り当て / Sample → group assignment**'))
                        # 4列固定グリッドで整列
                        _n_cols = 4
                        for _row_start in range(0, len(_sample_cols), _n_cols):
                            _row_samples = _sample_cols[_row_start:_row_start + _n_cols]
                            _sa_cols = st.columns(_n_cols)
                            for _si, _sc_name in enumerate(_row_samples):
                                _sample_assign[_sc_name] = _sa_cols[_si].selectbox(
                                    _sc_name, _gnames, key=f"study_gs_{_i}_{_sc_name}"
                                )

                    _study_configs.append({
                        "file": _f, "name": _sname, "sp": SPECIES_MAP[_sp_sel],
                        "id_mode": _id_mode, "gnames": _gnames, "sample_assign": _sample_assign
                    })

            # ── Load All button ──────────────────────────────────────────
            if any(_cfg["id_mode"] == "ensembl" for _cfg in _study_configs):
                st.info(ui("Loading sends gene IDs to mygene.info for symbol mapping.", lang,
                           "読み込み時に遺伝子IDを mygene.info へ送信してsymbolに変換します。"))
            if st.button(ui("📥 Load All Studies", lang),
                         key="multi_load_btn", type="primary"):
                _study_names_for_load = [_cfg["name"].strip() for _cfg in _study_configs]
                if any(not _name for _name in _study_names_for_load):
                    st.error(ui("Study names must not be empty.", lang))
                    raise TabHalt
                if len(set(_study_names_for_load)) != len(_study_names_for_load):
                    st.error(ui("Study names must be unique.", lang))
                    raise TabHalt
                for _cfg, _clean_study_name in zip(_study_configs, _study_names_for_load):
                    _clean_group_names = [_group.strip() for _group in _cfg["gnames"]]
                    if any(not _group for _group in _clean_group_names):
                        st.error(ui("Group names must not be empty in study {study}.", lang,
                                    study=_clean_study_name))
                        raise TabHalt
                    if len(set(_clean_group_names)) != len(_clean_group_names):
                        st.error(ui("Group names must be unique within study {study}.", lang,
                                    study=_clean_study_name))
                        raise TabHalt
                    _group_name_map = dict(zip(_cfg["gnames"], _clean_group_names))
                    _cfg["name"] = _clean_study_name
                    _cfg["gnames"] = _clean_group_names
                    _cfg["sample_assign"] = {
                        _sample: _group_name_map[_group]
                        for _sample, _group in _cfg["sample_assign"].items()
                    }
                _species_orgs = {_cfg["sp"]["org"] for _cfg in _study_configs}
                if len(_species_orgs) != 1:
                    st.error(ui("All studies must use the same species for a combined analysis.", lang))
                    raise TabHalt

                _all_counts = []
                _all_meta   = []
                _all_conds  = []
                _loaded_names = []
                _multi_duplicate_rows = 0
                _load_sources = []
                _load_mapping = []

                with st.status(ui("🎩 Loading...", lang), expanded=True) as _sts, service_input_attempt() as _load_services:
                    for _cfg in _study_configs:
                        _f2 = _cfg["file"]
                        _load_sources.append({"file_name": _f2.name, "study": _cfg["name"],
                                              "sha256": brim_provenance.file_checksum(_f2)})
                        _f2.seek(0)
                        _fname2 = _f2.name.lower()
                        _sep2 = detect_count_separator(_f2, _fname2)
                        try:
                            _raw = read_count_matrix_file(_f2, _sep2)
                            _study_notes = list(_raw.attrs.get("input_notes", []))
                        except (ValueError, TypeError) as _input_error:
                            _sts.update(label=ui("❌ Invalid count matrix", lang), state="error", expanded=True)
                            st.error(ui("Invalid count matrix in {study}: {error}", lang,
                                        study=_cfg["name"], error=_input_error))
                            raise TabHalt

                        if _cfg["id_mode"] == "ensembl":
                            st.write(ui("🔗 Mapping Ensembl IDs for {study}...", lang, study=_cfg['name']))
                            _ids2 = brim_multiomics.strip_ensembl_versions(pd.Series([str(_x).strip() for _x in _raw.index], dtype=object)).tolist()
                            _org2 = "mouse" if _cfg["sp"]["org"] == "mmu" else "human"
                            _load_services.append(external_service_record("mygene.info", "gene IDs", _load_sources[-1]))
                            _map2 = run_online_mapping(_ids2, _org2, event=_load_services[-1])
                            _load_mapping.append({
                                "file_name": _f2.name, "study": _cfg["name"], "method": "mygene.info",
                                "transform": "strip trailing version suffix; map IDs to symbols; retain unmatched IDs",
                                "unique_ids": len(set(_ids2)), "matched_ids": len(_map2),
                                "success_rate": len(_map2) / len(set(_ids2)) if _ids2 else None,
                            })
                            if len(_map2) < len(set(_ids2)):
                                st.warning(ui("Gene ID mapping matched {mapped} of {total} unique IDs. Unmapped IDs were retained unchanged.", lang,
                                              mapped=len(_map2), total=len(set(_ids2))))
                            _raw.index = [_map2.get(_x, _x) for _x in _ids2]

                        _multi_duplicate_rows += int(pd.Index([_x.strip() if isinstance(_x, str) else _x for _x in _raw.index]).duplicated().sum())
                        try:
                            _cnt = prepare_count_matrix(_raw)
                            _shape_note = count_matrix_shape_note(_cnt)
                            if _shape_note:
                                _study_notes.append(_shape_note)
                        except (ValueError, TypeError) as _input_error:
                            _sts.update(label=ui("❌ Invalid count matrix", lang), state="error", expanded=True)
                            st.error(ui("Invalid count matrix in {study}: {error}", lang,
                                        study=_cfg["name"], error=_input_error))
                            raise TabHalt

                        _meta_rows = {}
                        _sample_rename = {}
                        for _s, _g in _cfg["sample_assign"].items():
                            if _s in _cnt.columns:
                                _internal_sample = f"[{_cfg['name']}] {_s}"
                                _internal_condition = f"[{_cfg['name']}] {_g}"
                                _sample_rename[_s] = _internal_sample
                                _meta_rows[_internal_sample] = {
                                    "condition": _internal_condition,
                                    "batch": _cfg["name"],
                                    "sample_label": _s,
                                }

                        if len(_sample_rename) != len(_cnt.columns):
                            _sts.update(label=ui("❌ Invalid count matrix", lang), state="error", expanded=True)
                            st.error(ui("Not all samples were assigned in study {study}.", lang,
                                        study=_cfg["name"]))
                            raise TabHalt
                        _cnt = _cnt.rename(columns=_sample_rename)

                        _meta_df = pd.DataFrame.from_dict(_meta_rows, orient="index")
                        if _study_notes:
                            _load_sources[-1]["input_cleaning"] = [{"kind": k, "items": v} for k, v in _study_notes]
                        for _note_line in format_count_input_notes(_study_notes, lang):
                            st.warning(f"{_cfg['name']}: {_note_line}")
                        _all_counts.append(_cnt)
                        _all_meta.append(_meta_df)
                        _all_conds.extend([f"[{_cfg['name']}] {_g}" for _g in _cfg["gnames"]])
                        _loaded_names.append(_cfg["name"])
                        st.write(ui("✅ {study}: {genes:,} genes × {samples} samples", lang,
                                    study=_cfg['name'], genes=_cnt.shape[0], samples=_cnt.shape[1]))

                    # A merge across studies that share few gene IDs (symbols vs Ensembl IDs, version suffixes) fills the
                    # other study with zeros and makes the studies separate in PCA for no biological reason.
                    if len(_all_counts) > 1:
                        _shared_all = set.intersection(*[set(map(str, _c.index)) for _c in _all_counts])
                        _smallest = min(len(_c.index) for _c in _all_counts)
                        if _smallest and len(_shared_all) / _smallest < 0.5:
                            st.warning(ui("Only {shared} gene IDs are shared by all studies ({percent:.0%} of the smallest study). The other studies' counts are filled with 0 for the rest; check that every study uses the same gene ID type (symbol vs Ensembl ID, version suffixes) and species.", lang,
                                          "全スタディで共通の遺伝子IDは{shared}個です（最小のスタディの{percent:.0%}）。残りは他スタディでカウント0として埋められます。全スタディで同じ種類の遺伝子ID（symbolかEnsembl ID、バージョン接尾辞）と種になっているか確認してください。",
                                          shared=len(_shared_all), percent=len(_shared_all) / _smallest))
                    # Merge
                    _merged_counts = pd.concat(_all_counts, axis=1, join="outer").fillna(0).astype(int)
                    _merged_meta   = pd.concat(_all_meta, axis=0)
                    _merged_conds  = list(dict.fromkeys(_all_conds))

                    if _merged_counts.columns.duplicated().any() or _merged_meta.index.duplicated().any():
                        _sts.update(label=ui("❌ Invalid count matrix", lang), state="error", expanded=True)
                        st.error(ui("Duplicate sample identifiers were detected after merging studies.", lang))
                        raise TabHalt

                    reset_data_results()
                    for _event in _load_services:
                        _event["input_outcome"] = "accepted"
                    st.session_state["rna_input_files"] = _load_sources
                    st.session_state["rna_id_mapping"] = _load_mapping
                    st.session_state["external_service_events"] = _load_services
                    st.session_state["counts_df"]        = _merged_counts
                    st.session_state["qc_filtered_df"]   = _merged_counts
                    st.session_state["metadata"]         = _merged_meta
                    st.session_state["conditions"]       = _merged_conds
                    st.session_state["multi_study_names"] = _loaded_names
                    st.session_state["sp"]               = _study_configs[0]["sp"]
                    st.session_state["upload_mode"]      = "multi"
                    st.session_state["is_sample_data"]   = False
                    st.session_state["sample_duplicate_gene_rows_merged"] = _multi_duplicate_rows
                    st.session_state["last_validation_df"] = _merged_counts

                    _sts.update(label=f"✅ {len(_loaded_names)} studies loaded!", state="complete", expanded=False)

                st.success(ui("✅ Loaded {count} studies", lang, count=len(_loaded_names)))
                st.rerun()

        if st.session_state.get("last_validation_df") is not None:
            show_validation_card(st.session_state["last_validation_df"], _is_jp)
            if st.button(ui('Close Validation', lang, 'バリデーションを閉じる'), key="multi_close_v"):
                del st.session_state["last_validation_df"]
                st.rerun()

        # ── Post-load summary ────────────────────────────────────────────
        if st.session_state.get("counts_df") is not None and st.session_state.get("multi_study_names"):
            _df_m = st.session_state["counts_df"]
            _meta_m = st.session_state["metadata"]
            if st.session_state.get("last_validation_df") is None:
                _mc1, _mc2, _mc3 = st.columns(3)
                _mc1.metric(ui('Genes', lang, '遺伝子数 / Genes'),        f"{_df_m.shape[0]:,}")
                _mc2.metric(ui('Samples', lang, 'サンプル数 / Samples'),  f"{_df_m.shape[1]:,}")
                _mc3.metric(ui('Zero rate', lang, 'ゼロ率 / Zero rate'),  f"{(_df_m == 0).sum().sum() / _df_m.size:.1%}")
            st.dataframe(_df_m.head(10), width="stretch")
            st.subheader(ui('📦 Samples per Study', lang, '📦 Study ごとのサンプル数 / Samples per Study'))
            st.dataframe(
                _meta_m["batch"].value_counts().rename_axis("Study").reset_index(name="Samples"),
                width="stretch"
            )
            show_id_mapping_notice()
            st.success("✅ " + (ui("Data ready! Please go to the 'DEG' tab to run analysis.", lang, 'データ準備完了！上の『DEG Analysis』タブに移動して解析を実行してください。')))

# TAB 2: DEG
with tab_multiomics, tab_guard():
    st.checkbox(ui("Keep Ensembl gene IDs for multi-omics (experimental)", lang,
                   "統合解析用にEnsembl遺伝子IDを保持する（試験中）"),
                key="p7_id_mode", on_change=p7_switch_id_mode,
                help=ui("Changing this setting clears RNA input and dependent results.", lang,
                        "切り替えるとRNA入力と関連する解析結果は消去されます。"))
    def _integration_inputs_ready():
        return (st.session_state.get("deg_results") is not None
                and st.session_state.get("atac_results") is not None
                and st.session_state.get("atac_peak_gene_edges") is not None)

    _integration_ready = _integration_inputs_ready()
    _multi_tabs = st.tabs(
        [ui("ATAC-seq", lang, "ATAC-seq")]
        + ([ui("Integration", lang, "統合解析")] if _integration_ready else [])
    )
    atac_tab = _multi_tabs[0]
    with atac_tab:
        render_atac_ui(lang)
    if _integration_inputs_ready() != _integration_ready:
        # The ATAC handlers just created or cleared the peak-gene edges: redraw so the Integration
        # sub-tab appears (or disappears) immediately instead of one interaction later.
        st.rerun()
    if _integration_ready:
        with _multi_tabs[1]:
            _render_integration_ui(lang)


with tab_deg, tab_guard():
    _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"
    if st.session_state["counts_df"] is None:
        if _is_jp:
            st.info("💡 **データがありません**\n\nまずは **アップロード** タブでカウント行列をアップロードし、メタデータを設定してください。")
        else:
            st.info(ui("💡 **Empty State**\n\nPlease upload a count matrix and set metadata in the **Upload** tab first.", lang))
    else:
        dl, dr = st.columns([1, 2])
        with dl:
            with st.expander(ui("⚙️ Plot Settings", lang), expanded=True):
                _threshold_col1, _threshold_col2 = st.columns(2)
                _threshold_col1.metric(t("logfc_threshold", lang), f"{lfc_t:.2f}")
                _threshold_col2.metric(t("pval_threshold", lang), f"{padj_t:.3f}")
                st.caption(ui("Change DEG thresholds in the sidebar.", lang))
                up_color = st.color_picker(ui("Up color", lang), st.session_state.get("up_color", "#E64B35"), key="deg_upc_in")
                down_color = st.color_picker(ui("Down color", lang), st.session_state.get("down_color", "#4DBBD5"), key="deg_dnc_in")
                st.session_state["up_color"] = up_color
                st.session_state["down_color"] = down_color

            with st.expander(ui("About DEG analysis", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
**DESeq2** は負の二項分布モデルに基づく差次発現解析の標準的な手法です。正規化・分散推定・仮説検定を一貫して行います。

- **log2FoldChange**: Test群 / Reference群の発現比（log2スケール）
- **padj**: Benjamini-Hochberg法による多重検定補正済みp値
- 各群3サンプル以上を推奨します。1対1では分散を推定できません。
- Cook's distanceによる外れ値の判定や置換は、検体数などの条件に依存します。
- DEG解析では、選択した2群のサンプルだけを用いて分散を推定し、他のStudyや条件はモデルへ含めません。
""")
                else:
                    st.markdown(ui("""
**DESeq2** is the standard method for differential expression analysis based on a negative binomial distribution model. It performs normalization, dispersion estimation, and hypothesis testing in a unified framework.

- **log2FoldChange**: expression ratio of Test / Reference group (log2 scale)
- **padj**: p-value corrected for multiple testing using the Benjamini-Hochberg method
- At least 3 samples per group are recommended. Dispersion cannot be estimated for 1 vs 1.
- Cook's distance outlier filtering or replacement depends on the number of samples and other conditions.
- DEG analysis estimates dispersion using only the two selected groups; other studies and conditions are excluded from the model.
""", lang))
# ── 解析制御ロジック ──────────────────────────────────────────
            _meta_ctrl = st.session_state.get("metadata")
            _upload_mode_ctrl = st.session_state.get("upload_mode", "single")
            _min_samples_per_group = 0
            _group_sample_counts = {}
            if _meta_ctrl is not None:
                for _cond in st.session_state.get("conditions", []):
                    _n = (_meta_ctrl["condition"] == _cond).sum()
                    _group_sample_counts[_cond] = _n
                _min_samples_per_group = min(_group_sample_counts.values()) if _group_sample_counts else 0
            _deg_res_ctrl = st.session_state.get("deg_results")
            _n_sig_degs = 0
            if _deg_res_ctrl is not None:
                # BUG FIX: バグ① & バグ⑨ / A-1
                _n_sig_degs = int(significant_mask(_deg_res_ctrl, padj_t, lfc_t).sum())
            _n_studies = len(st.session_state.get("multi_study_names", []))

            conds = st.session_state["conditions"]
            _meta_deg = st.session_state.get("metadata")
            _upload_mode_deg = st.session_state.get("upload_mode", "single")

            if _upload_mode_deg == "multi" and _meta_deg is not None and "batch" in _meta_deg.columns:
                # Study別にグループ化して表示
                _study_cond_map = {}
                for _c in conds:
                    _batches = _meta_deg.loc[_meta_deg["condition"] == _c, "batch"].unique().tolist()
                    _b_label = _batches[0] if _batches else "Unknown"
                    if _b_label not in _study_cond_map:
                        _study_cond_map[_b_label] = []
                    _study_cond_map[_b_label].append(_c)

                # Study選択 → その中の群を選択
                _study_sel = st.selectbox(
                    ui('Select Study', lang, 'Study を選択 / Select Study'),
                    list(_study_cond_map.keys()),
                    key="deg_study_sel", on_change=reset_selected_rna_contrast
                )
                _conds_in_study = _study_cond_map[_study_sel]
                ref = st.selectbox(t("ref_group", lang), _conds_in_study, key="deg_ref_multi", on_change=reset_selected_rna_contrast)
                test = st.selectbox(t("test_group", lang), [c for c in _conds_in_study if c != ref], key="deg_test_multi", on_change=reset_selected_rna_contrast)

                if len(_conds_in_study) < 2:
                    st.warning("⚠️ " + (ui('This study has only one group. Please select another study.', lang, 'このStudyには群が1つしかありません。別のStudyを選んでください。')))
            else:
                ref = st.selectbox(t("ref_group", lang), conds, key="deg_ref_single", on_change=reset_selected_rna_contrast)
                test = st.selectbox(t("test_group", lang), [c for c in conds if c != ref], key="deg_test_single", on_change=reset_selected_rna_contrast)
            
            max_cores = multiprocessing.cpu_count()
            if max_cores <= 1:
                n_cores = 1
                st.metric(ui("Number of CPU cores (Parallel Processing)", lang), 1)
            else:
                n_cores = st.slider(
                    ui("Number of CPU cores (Parallel Processing)", lang),
                    1, max_cores, min(4, max_cores), key="deg_n_cpus",
                    help=ui("Multiple CPU cores can accelerate PyDESeq2 analysis.", lang),
                )
            st.session_state["n_cores"] = n_cores
            
            # サンプル数警告バッジ
            _selected_sample_counts = {group: int(_group_sample_counts.get(group, 0)) for group in (ref, test)}
            _selected_min = min(_selected_sample_counts.values())
            _deg_unavailable = _selected_min < 1 or sum(_selected_sample_counts.values()) <= 2
            if _deg_unavailable:
                st.error(ui("Both groups need samples, and 1 vs 1 cannot estimate dispersion. Add biological replicates.", lang,
                            "各群にサンプルが必要です。1対1ではばらつきを推定できません。生物学的反復を追加してください。"))
            elif _selected_min < 3:
                st.warning(ui("At least one group has fewer than 3 samples. With n=1, within-group variability cannot be assessed; results are highly uncertain. Counts are assigned columns, not proof of independent biological samples. At least 3 per group are recommended.", lang,
                              "3サンプル未満の群があります。1検体の群では群内のばらつきを評価できず、結果の不確実性が大きくなります。表示数は割り当て列数であり、生物学的独立性を保証しません。各群3検体以上を推奨します。"))
            # Multi Studyモードで異なるStudy間の比較警告
            if _upload_mode_ctrl == "multi" and _meta_ctrl is not None and "batch" in _meta_ctrl.columns:
                _ref_batch  = _meta_ctrl.loc[_meta_ctrl["condition"] == ref,  "batch"].unique().tolist() if ref  in _meta_ctrl["condition"].values else []
                _test_batch = _meta_ctrl.loc[_meta_ctrl["condition"] == test, "batch"].unique().tolist() if test in _meta_ctrl["condition"].values else []
                if _ref_batch and _test_batch and set(_ref_batch) != set(_test_batch):
                    st.error("⛔ " + (ui('Cross-study comparison is not recommended ({value_0} vs {value_1}). Please compare groups within the same study.', lang, '異なるStudy間の直接比較は推奨されません（{value_0} vs {value_1}）。同一Study内の群を選択してください。', value_0=_ref_batch[0], value_1=_test_batch[0])))
            _analyze_disabled = _deg_unavailable
            if st.button(ui("Analyze", lang), type="primary", disabled=_analyze_disabled, key="deg_analyze_btn"):
                reset_selected_rna_contrast()
                meta = st.session_state["metadata"]
                counts_per_group = meta[meta["condition"].isin([ref, test])]["condition"].value_counts()
                if len(counts_per_group) != 2 or counts_per_group.sum() <= 2:
                    st.error(ui("Both groups need samples, and 1 vs 1 cannot estimate dispersion.", lang,
                                "各群にサンプルが必要です。1対1ではばらつきを推定できません。"))
                else:
                    try:
                        with st.status(ui("🎩 Running DEG analysis...", lang), expanded=True) as status:
                            data_to_analyze = active_counts_df()
                            res = run_deg(data_to_analyze, st.session_state["metadata"], ref, test, n_cpus=n_cores)
                            reset_contrast_results()
                            st.session_state["deg_results"] = res
                            st.session_state["last_contrast"] = f"{test} vs {ref}"
                            st.session_state["rna_contrast"] = {"reference": ref, "test": test}
                            log_analysis_replacing("DEG", f"Contrast: {test} vs {ref}, padj threshold {padj_t}, |log2FC| threshold {lfc_t}, "
                                                   f"Up: {int(up_mask(res, padj_t, lfc_t).sum())}, Down: {int(down_mask(res, padj_t, lfc_t).sum())}")
                            status.update(label="Analysis Complete!", state="complete", expanded=False)
                        st.balloons()
                        st.success("✅ " + (ui("Analysis complete! Check results in the 'Visualization' or 'Network' tab.", lang, '解析完了！『可視化』または『ネットワーク』タブで結果を確認してください。')))
                        st.rerun()
                    except Exception as e:
                        st.session_state["deg_results"] = None
                        st.session_state["rna_contrast"] = None
                        st.error("⛔ " + (ui('Analysis failed; check the sample counts and input data. Details: {value_0}', lang, '解析に失敗しました。検体数や入力データを確認してください。詳細: {value_0}', value_0=e)))
        with dr:
            if st.session_state["deg_results"] is not None:
                res = st.session_state["deg_results"]
                st.success(ui("Contrast: {contrast}", lang, contrast=md_text(st.session_state['last_contrast'])))
                for warning in res.attrs.get("warnings", []):
                    st.warning(warning)
                st.caption(ui("Note: for genes with very low counts, PyDESeq2 (used here) may report somewhat larger standard errors and p-values than R DESeq2 because it does not apply a lower bound to the expected count in the Wald test. In addition, its dispersion trend fit differs slightly from R DESeq2 and can give dispersions a few percent lower, which may shift the log2 fold change of very low-count genes slightly. Treat results for very low-count genes with caution.", lang,
                              "注意: カウントが非常に少ない遺伝子では、ここで使うPyDESeq2はWald検定で期待カウントの下限処理を行わないため、R版DESeq2より標準誤差とp値がやや大きく出ることがあります。また、ばらつきの傾向線の当てはめがR版DESeq2と少し異なり、ばらつきが数%低く出ることがあるため、極端に低カウントの遺伝子のlog2FCがわずかに変わる場合があります。極端に低カウントの遺伝子の結果は慎重に解釈してください。"))
                up = int(up_mask(res, padj_t, lfc_t).sum())
                dn = int(down_mask(res, padj_t, lfc_t).sum())
                st.metric(ui("Up", lang), up); st.metric(ui("Down", lang), dn)
                st.dataframe(
                    res.head(100),
                    column_config={
                        "log2FoldChange": st.column_config.NumberColumn("log2FC", format="%.3f"),
                        "padj": st.column_config.NumberColumn("padj", format="%.2e"),
                        "pvalue": st.column_config.NumberColumn("p-value", format="%.2e"),
                        "stat": st.column_config.NumberColumn("stat", format="%.3f"),
                        "baseMean": st.column_config.NumberColumn("Base Mean", format="%.1f"),
                    },
                    width="stretch"
                )
                if len(res) > 100:
                    st.caption(ui("Showing the top 100 of {total:,} genes; the full table is in the Export tab.", lang,
                                  "上位100遺伝子を表示しています（全{total:,}遺伝子）。全結果はExportタブから取得できます。", total=len(res)))
                
                # Removed Volcano and MA plots from here (available in Visualization tab)

        # 複数コントラスト一括実行
        st.divider()
        _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"
        if _is_jp:
            st.subheader("⚡ 複数コントラスト一括実行")
            st.markdown("実行するペアをチェックして「一括実行」ボタンを押してください。")
        else:
            st.subheader(ui("⚡ Batch DEG Analysis", lang))
            st.markdown(ui("Select the contrasts to run and click 'Run All Selected'.", lang))

        _conds_batch = st.session_state.get("conditions", [])
        _all_pairs = [
            (r, t)
            for i, r in enumerate(_conds_batch)
            for t in _conds_batch[i+1:]
            if _group_sample_counts.get(r, 0) >= 1 and _group_sample_counts.get(t, 0) >= 1
            and _group_sample_counts.get(r, 0) + _group_sample_counts.get(t, 0) > 2
        ]
        if any(_group_sample_counts.get(r, 0) == 1 and _group_sample_counts.get(t, 0) == 1
               for i, r in enumerate(_conds_batch) for t in _conds_batch[i+1:]):
            st.info(ui("1 vs 1 comparisons are excluded because dispersion cannot be estimated.", lang,
                       "1対1の比較は、ばらつきを推定できないため一括実行から除外します。"))
        if any(min(_group_sample_counts.get(r, 0), _group_sample_counts.get(t, 0)) < 3 for r, t in _all_pairs):
            st.warning(ui("Comparisons with fewer than 3 samples per group are uncertain; with n=1 within-group variability cannot be assessed. Counts are assigned columns, not proof of independent samples.", lang,
                          "3検体未満の群を含む比較は不確実です。1検体の群では群内のばらつきを評価できません。表示数は列数であり、独立性を保証しません。"))
        # Multi Studyモードの場合、同一Study内のペアのみに絞り込む
        if _upload_mode_ctrl == "multi" and _meta_ctrl is not None and "batch" in _meta_ctrl.columns:
            def _same_study(r, t):
                rb = _meta_ctrl.loc[_meta_ctrl["condition"] == r, "batch"].unique()
                tb = _meta_ctrl.loc[_meta_ctrl["condition"] == t, "batch"].unique()
                return set(rb) == set(tb)
            _all_pairs = [(_r, _t) for _r, _t in _all_pairs if _same_study(_r, _t)]
            if _is_jp:
                st.info("💡 Multi Studyモード：同一Study内のペアのみ表示しています。")
            else:
                st.info(ui("💡 Multi Study mode: showing only within-study pairs.", lang))
        if len(_all_pairs) >= 2:
            _selected_pairs = []
            _batch_cols = st.columns(min(3, len(_all_pairs)))
            for _pi, (_pr, _pt) in enumerate(_all_pairs):
                with _batch_cols[_pi % 3]:
                    if st.checkbox(f"{md_text(_pt)} vs {md_text(_pr)}", value=True, key=f"batch_chk_{_pr}_{_pt}"):
                        _selected_pairs.append((_pr, _pt))

            if st.button(ui('⚡ Run All Selected', lang, '⚡ 選択したペアを一括実行'), type="primary", key="batch_run_btn"):
                if not _selected_pairs:
                    st.warning(ui('Please select at least one pair.', lang, '少なくとも1つのペアを選択してください。'))
                else:
                    _batch_results = {}
                    _batch_provenance = {}
                    _batch_failures = []
                    _data_batch = active_counts_df()
                    st.session_state["analysis_log"] = [e for e in st.session_state["analysis_log"] if e["action"] != "Batch DEG"]
                    with st.status(ui("🎩 Running batch analysis for {count} pairs...", lang,
                                      count=len(_selected_pairs)), expanded=True) as _batch_status:
                        for _br, _bt in _selected_pairs:
                            st.write(f"⏳ {md_text(_bt)} vs {md_text(_br)}...")
                            try:
                                _res_batch = run_deg(_data_batch, st.session_state["metadata"], _br, _bt, n_cpus=st.session_state.get("n_cores", 1))
                                _contrast_key = f"{_bt}_vs_{_br}"
                                _batch_results[_contrast_key] = _res_batch
                                _contrast_studies = st.session_state["metadata"].loc[
                                    st.session_state["metadata"]["condition"].isin([_br, _bt]), "batch"
                                ].dropna().unique().tolist() if "batch" in st.session_state["metadata"].columns else []
                                _batch_provenance[_contrast_key] = _contrast_studies[0] if len(_contrast_studies) == 1 else None
                                _up = int(up_mask(_res_batch, padj_t, lfc_t).sum())
                                _dn = int(down_mask(_res_batch, padj_t, lfc_t).sum())
                                st.write(f"✅ {md_text(_bt)} vs {md_text(_br)}: Up={_up}, Down={_dn}")
                                log_analysis("Batch DEG", f"Contrast: {_bt} vs {_br}, padj threshold {padj_t}, |log2FC| threshold {lfc_t}, Up: {_up}, Down: {_dn}")
                            except Exception as _be:
                                _batch_failures.append({"contrast": f"{_bt}_vs_{_br}", "error": short_error(_be)})
                                st.write(f"❌ {md_text(_bt)} vs {md_text(_br)}: {md_text(short_error(_be))}")
                                log_analysis("Batch DEG", f"FAILED: {_bt} vs {_br}: {short_error(_be)}")
                        if _batch_failures:
                            _batch_status.update(label=ui("{failed} of {total} contrasts failed", lang, failed=len(_batch_failures),
                                                          total=len(_selected_pairs)), state="error", expanded=True)
                        else:
                            _batch_status.update(label=ui("Done", lang, "完了"), state="complete", expanded=False)

                    st.session_state["batch_deg_failures"] = _batch_failures
                    if _batch_results:                                  # an all-failed run keeps the previous results
                        st.session_state["batch_deg_results"] = _batch_results
                        st.session_state["batch_deg_provenance"] = _batch_provenance
                    st.session_state["lfc_meta_matrix"] = None
                    st.session_state["venn_deg_sets"] = None
                    st.session_state["venn_v_sel"] = None
                    st.session_state["venn_enr_kegg"] = None
                    st.session_state["venn_enr_go"] = None

            for _failed in st.session_state.get("batch_deg_failures") or []:
                st.error(ui("Batch contrast failed and is not in the results: {name} ({error})", lang,
                            name=md_text(_failed["contrast"]), error=md_text(_failed["error"])))
            if st.session_state.get("batch_deg_results"):
                st.markdown("---")
                if _is_jp:
                    st.markdown("**一括実行結果のダウンロード**")
                else:
                    st.markdown(ui("**Download Batch Results**", lang))
                for _contrast_name, _res_dl in st.session_state["batch_deg_results"].items():
                    for _warning in _res_dl.attrs.get("warnings", []):
                        st.warning(f"{md_text(_contrast_name)}: {md_text(_warning)}")
                    download_button(
                        f"📥 {_contrast_name}.csv",
                        _res_dl.pipe(csv_safe).to_csv(lineterminator="\n"),
                        f"{_contrast_name}.csv",
                        help=ui("CSV does not include sample information; use the ZIP to keep it with the results.", lang,
                                "CSVには検体数や警告が含まれません。結果と一緒に保存するにはZIPを使ってください。"),
                        key=f"dl_batch_{_contrast_name}"
                    )
                    _batch_bundle = io.BytesIO()
                    with zipfile.ZipFile(_batch_bundle, "w", zipfile.ZIP_DEFLATED) as _batch_zip:
                        _batch_zip.writestr("results.csv", zip_entry_data("results.csv", _res_dl.pipe(csv_safe).to_csv(lineterminator="\n")))
                        _batch_zip.writestr("sample_information.json", json.dumps(
                            {"contrast": _contrast_name, "samples_by_condition": _res_dl.attrs.get("samples_by_condition"),
                             "warnings": _res_dl.attrs.get("warnings", [])}, ensure_ascii=False, indent=2))
                    download_button(f"📦 {_contrast_name} results and sample information",
                                       _batch_bundle.getvalue(), f"{_contrast_name}_results.zip",
                                       mime="application/zip", key=f"dl_batch_info_{_contrast_name}")
                
                # UpSet Plot for batch DEG comparison
                if len(st.session_state["batch_deg_results"]) >= 2:
                    st.divider()
                    _up_title = ui('📊 UpSet Plot (DEG Overlap Across Contrasts)', lang, '📊 UpSet Plot（コントラスト間DEG比較）')
                    st.subheader(_up_title)
                    
                    _dir_label = ui('Direction filter', lang, '方向フィルター')
                    _dir_ids = ["up", "down", "both"]
                    _dir_labels = {
                        "up": ui("Up", lang),
                        "down": ui("Down", lang),
                        "both": ui("Both", lang),
                    }
                    _upset_dir = st.radio(
                        _dir_label, _dir_ids, format_func=_dir_labels.get,
                        horizontal=True, index=2, key="upset_dir"
                    )
                    
                    _upset_lbl = ui('Plot', lang, 'プロット')
                    if st.button(_upset_lbl, key="upset_run_btn"):
                        try:
                            _upset_sets = {}
                            for _cn, _rd in st.session_state["batch_deg_results"].items():
                                _rd_clean = _rd.dropna(subset=["padj", "log2FoldChange"])
                                if _upset_dir == "up":
                                    _genes = set(select_genes(_rd_clean, padj_t, lfc_t, "up"))
                                elif _upset_dir == "down":
                                    _genes = set(select_genes(_rd_clean, padj_t, lfc_t, "down"))
                                else:  # Both
                                    _genes = set(select_genes(_rd_clean, padj_t, lfc_t, "all"))
                                _upset_sets[_cn] = _genes
                            
                            # BUG FIX: バグ③
                            # Collect all genes with their membership
                            _all_genes = sorted(set.union(*_upset_sets.values()) if _upset_sets else set())
                            _memberships = [
                                [_cn for _cn, _gs in _upset_sets.items() if _gene in _gs]
                                for _gene in _all_genes
                            ]
                            _memberships = [m for m in _memberships if m]  # remove empty
                            
                            if _memberships:
                                _fig_upset = draw_upset_figure(_memberships)
                                if _fig_upset is None:
                                    st.info(ui('UpSet needs at least two groups that contain DEGs.', lang, 'UpSetプロットには、DEGを含むグループが2つ以上必要です。'))
                                else:
                                    st.pyplot(_fig_upset)
                                    plt.close(_fig_upset)
                            else:
                                st.warning(ui('No DEGs found with current thresholds.', lang, '共通DEGが見つかりませんでした。'))
                        except ImportError:
                            st.error("pip install upsetplot が必要です / Please run: pip install upsetplot")
        else:
            if _is_jp:
                st.info("一括実行には3条件以上が必要です。")
            else:
                st.info(ui("Batch analysis requires 3 or more conditions.", lang))

        # Multi-group set comparison
        if (not st.session_state.get("p7_id_mode", False)
                and st.session_state.get("conditions") and len(st.session_state["conditions"]) >= 3):
            st.divider()
            st.subheader(t("venn_title", lang))
            others = [c for c in st.session_state["conditions"] if c != ref]
            v_sel = st.multiselect(t("venn_groups_sel", lang), others, default=others[:2], key="venn_groups_sel_ms")

            # 方向フィルター（UP/DOWN/Both）
            _venn_dir_ids = ["up", "down", "both"]
            _venn_dir_labels = {
                "up": ui("Up only", lang),
                "down": ui("Down only", lang),
                "both": ui("Both (Up + Down)", lang),
            }
            _venn_dir = st.radio(
                ui('Direction filter', lang, '変動方向フィルター'),
                _venn_dir_ids,
                format_func=_venn_dir_labels.get,
                index=2,
                horizontal=True,
                key="venn_dir_filter",
                help=(
                    ui("Selecting 'Both' includes genes that are UP in one group and DOWN in another as shared DEGs. For KEGG/GO analysis, it is recommended to separate UP and DOWN genes.", lang, '「両方」を選ぶと、UPとDOWNが逆の遺伝子も共通DEGとして扱われます。KEGGやGO解析に使う場合はUP・DOWNを分けることを推奨します。')
                )
            )
            plot_type_venn = st.radio(ui("Plot type", lang), ["Venn", "UpSet"], horizontal=True, key="venn_plot_type")

            if st.session_state.get("upload_mode") == "multi":
                if st.session_state.get("batch_deg_results"):
                    if _is_jp:
                        st.info("💡 Multi Studyモード：一括実行済みのDEG結果を使用してVennを描画します。")
                    else:
                        st.info(ui("💡 Multi Study mode: Venn will use the already-computed batch DEG results.", lang))
                else:
                    if _is_jp:
                        st.warning("⚠️ 先に上の「選択したペアを一括実行」で各StudyのDEGを実行してください。")
                    else:
                        st.warning(ui("⚠️ Please run 'Run All Selected' above before drawing the Venn diagram.", lang))

            _venn_signature = (st.session_state.get("upload_mode", "single"), str(ref), tuple(v_sel), str(_venn_dir))
            if st.button(t("venn_run_btn", lang)) and len(v_sel) >= 2:
                try:
                    _upload_mode_venn = st.session_state.get("upload_mode", "single")
                    _batch_res = st.session_state.get("batch_deg_results", {})

                    if _upload_mode_venn == "multi":
                        # Multi Study mode: use already-computed batch_deg_results.  Never fall through to the
                        # single-study branch: it would run a cross-study contrast (study fully confounded with group).
                        # Match v_sel group names to contrast keys (e.g. "AD_vs_Control")
                        _deg_sets_new = {}
                        _missing = []
                        for _g in v_sel:
                            # Find a contrast key that starts with this group name
                            _candidates = [k for k in _batch_res if k.startswith(f"{_g}_vs_")]
                            _matched_key = (f"{_g}_vs_{ref}" if f"{_g}_vs_{ref}" in _batch_res
                                            else _candidates[0] if len(_candidates) == 1 else None)
                            if _matched_key:
                                _res_vs = _batch_res[_matched_key]
                                if _venn_dir == "up":
                                    _venn_genes = set(select_genes(_res_vs, padj_t, lfc_t, "up"))
                                elif _venn_dir == "down":
                                    _venn_genes = set(select_genes(_res_vs, padj_t, lfc_t, "down"))
                                else:
                                    _venn_genes = set(select_genes(_res_vs, padj_t, lfc_t, "all"))
                                _deg_sets_new[_g] = _venn_genes
                            else:
                                _missing.append(_g)

                        if _missing:
                            _warn_msg = (
                                ui("DEG results not found for: {value_0}. Please run 'Run All Selected' first.", lang, '以下のグループのDEG結果が見つかりません: {value_0}。先に「選択したペアを一括実行」で一括DEGを実行してください。', value_0=', '.join(_missing))
                            )
                            st.warning(_warn_msg)
                        if len(_deg_sets_new) >= 2:
                            st.session_state["venn_deg_sets"] = _deg_sets_new
                            st.session_state["venn_v_sel"]    = list(_deg_sets_new.keys())
                            st.session_state["venn_signature"] = _venn_signature
                        elif not _missing:
                            st.warning(ui("At least two groups with DEG results are needed.", lang, "DEG結果のあるグループが2つ以上必要です。"))
                    else:
                        # Single Study mode: run DEG on the fly as before
                        data_to_analyze = active_counts_df()
                        _deg_sets_new = {}
                        for g in v_sel:
                            _res_g = run_deg(data_to_analyze, st.session_state["metadata"], ref, g)
                            if _venn_dir == "up":
                                _deg_sets_new[g] = set(select_genes(_res_g, padj_t, lfc_t, "up"))
                            elif _venn_dir == "down":
                                _deg_sets_new[g] = set(select_genes(_res_g, padj_t, lfc_t, "down"))
                            else:
                                _deg_sets_new[g] = set(select_genes(_res_g, padj_t, lfc_t, "all"))
                        st.session_state["venn_deg_sets"] = _deg_sets_new
                        st.session_state["venn_v_sel"]    = v_sel
                        st.session_state["venn_signature"] = _venn_signature

                except Exception as e:
                    st.error(ui("Venn/UpSet error: {error}", lang, error=e))

            # ── 描画・遺伝子テーブル・KEGG/GO ────────────────────────────
            if st.session_state.get("venn_deg_sets") and st.session_state.get("venn_signature") != _venn_signature:
                st.session_state["venn_deg_sets"] = None
                st.session_state["venn_v_sel"] = None
                st.session_state["venn_enr_kegg"] = None
                st.session_state["venn_enr_go"] = None
                st.info(ui("The reference, groups or direction changed since the diagram was generated. Click the generate button again.", lang,
                           "基準群・群の選択・方向が変わりました。もう一度生成ボタンを押してください。"))
            if (st.session_state.get("venn_deg_sets") and st.session_state.get("venn_v_sel")
                    and len([k for k in st.session_state["venn_deg_sets"] if k in st.session_state["venn_v_sel"]]) >= 2):
                from itertools import combinations as _combs
                _deg_sets = {k: v for k, v in st.session_state["venn_deg_sets"].items()
                             if k in st.session_state["venn_v_sel"]}
                _venn_groups = list(_deg_sets.keys())
                _all_union   = sorted(set.union(*_deg_sets.values())) if _deg_sets else []

                # ── Venn / UpSet 描画 ────────────────────────────────────
                if plot_type_venn == "Venn" and len(_deg_sets) <= 3:
                    import math as _math, random as _random
                    import plotly.graph_objects as _go_v
                    _random.seed(42)

                    _vc_pos = {
                        2: [(0.38, 0.5), (0.62, 0.5)],
                        3: [(0.38, 0.62), (0.62, 0.62), (0.5, 0.38)],
                    }
                    _vc_colors = [
                        ("rgba(255,120,120,0.35)", "rgba(255,80,80,0.8)"),
                        ("rgba(120,180,255,0.35)", "rgba(60,140,255,0.8)"),
                        ("rgba(120,220,120,0.35)", "rgba(60,180,60,0.8)"),
                    ]
                    _n_v = len(_deg_sets)
                    _positions = _vc_pos[_n_v]
                    _R = 0.21

                    _fig_vp = _go_v.Figure()

                    for _ci, (_gn, (_cx, _cy)) in enumerate(zip(_venn_groups, _positions)):
                        _th = [i * 2 * _math.pi / 100 for i in range(101)]
                        _fill, _line = _vc_colors[_ci]
                        _fig_vp.add_trace(_go_v.Scatter(
                            x=[_cx + _R * _math.cos(t) for t in _th],
                            y=[_cy + _R * _math.sin(t) for t in _th],
                            fill="toself", fillcolor=_fill,
                            line=dict(color=_line, width=2),
                            mode="lines", hoverinfo="skip",
                            showlegend=False,
                        ))
                        # BUG FIX: バグ② / A-2
                        _angle = [_math.pi*5/6, _math.pi/6, -_math.pi/2][_ci % 3]
                        _lx = _cx + (_R + 0.07) * _math.cos(_angle)
                        _ly = _cy + (_R + 0.07) * _math.sin(_angle)
                        _fig_vp.add_annotation(x=_lx, y=_ly, text=f"<b>{_gn}</b>",
                                               showarrow=False, font=dict(size=13))

                    _gx, _gy, _gnames, _gcols = [], [], [], []
                    _dot_colors = {
                        1: ["rgba(255,80,80,0.85)", "rgba(60,140,255,0.85)", "rgba(60,180,60,0.85)"],
                        2: "rgba(255,180,50,0.9)",
                        3: "rgba(180,80,220,0.9)",
                    }
                    for _gene in _all_union:
                        _in = [_g for _g in _venn_groups if _gene in _deg_sets[_g]]
                        _ni = len(_in)
                        if _ni == 1:
                            _idx = _venn_groups.index(_in[0])
                            _cx, _cy = _positions[_idx]
                            _angle = _random.uniform(0, 2 * _math.pi)
                            _rad   = _random.uniform(0.01, 0.10)
                            _gx.append(_cx + _rad * _math.cos(_angle))
                            _gy.append(_cy + _rad * _math.sin(_angle))
                            _gcols.append(_dot_colors[1][_idx])
                        elif _ni == _n_v:
                            _cx_c = sum(p[0] for p in _positions) / _n_v
                            _cy_c = sum(p[1] for p in _positions) / _n_v
                            _gx.append(_cx_c + _random.uniform(-0.03, 0.03))
                            _gy.append(_cy_c + _random.uniform(-0.03, 0.03))
                            _gcols.append(_dot_colors[3] if _n_v == 3 else _dot_colors[2])
                        else:
                            _idxs = [_venn_groups.index(_g) for _g in _in]
                            _cx_m = sum(_positions[_i][0] for _i in _idxs) / 2
                            _cy_m = sum(_positions[_i][1] for _i in _idxs) / 2
                            _gx.append(_cx_m + _random.uniform(-0.02, 0.02))
                            _gy.append(_cy_m + _random.uniform(-0.02, 0.02))
                            _gcols.append(_dot_colors[2])
                        _gnames.append(_gene)

                    _fig_vp.add_trace(_go_v.Scatter(
                        x=_gx, y=_gy, mode="markers",
                        marker=dict(size=9, color=_gcols, line=dict(width=1, color="white")),
                        text=_gnames,
                        hovertemplate="<b>%{text}</b><extra></extra>",
                        name="Genes",
                    ))

                    _fig_vp.update_layout(
                        xaxis=dict(visible=False, range=[0, 1]),
                        yaxis=dict(visible=False, range=[0, 1], scaleanchor="x"),
                        plot_bgcolor="white", height=500,
                        margin=dict(l=20, r=20, t=30, b=20),
                        template=plotly_template,
                    )
                    st.plotly_chart(_fig_vp, width="stretch")
                else:
                    try:
                        _memb = [[g for g in _deg_sets if gene in _deg_sets[g]] for gene in _all_union]
                        
                        if not _deg_sets or all(len(v) == 0 for v in _deg_sets.values()):
                            st.warning(ui('No DEGs found with current thresholds.', lang, '現在の閾値ではDEGが見つかりませんでした。')) # A-3
                        else:
                            _fig_us = draw_upset_figure([m for m in _memb if m])
                            if _fig_us is None:
                                st.info(ui('UpSet needs at least two groups that contain DEGs.', lang, 'UpSetプロットには、DEGを含むグループが2つ以上必要です。'))
                            else:
                                st.pyplot(_fig_us)
                                plt.close(_fig_us)
                    except ImportError:
                        st.error(ui("pip install upsetplot", lang))

                # ── 遺伝子所属マトリックス作成 ───────────────────────────
                _rows = []
                for _gene in _all_union:
                    _row = {"Gene": _gene}
                    for _g in _venn_groups:
                        _row[_g] = "✅" if _gene in _deg_sets[_g] else ""
                    _in_groups = [_g for _g in _venn_groups if _gene in _deg_sets[_g]]
                    _row["Groups"] = " & ".join(sorted(_in_groups))      # same order as the region filter below
                    _rows.append(_row)
                _member_df = pd.DataFrame(_rows)

                # ── 領域フィルタ UI ──────────────────────────────────────
                st.divider()
                st.markdown("#### 🧬 " + (ui('Gene List — select a region to run KEGG / GO', lang, '遺伝子一覧 / 領域を選んでKEGG・GO解析が可能')))

                _filter_opts = (
                    ["All"] +
                    _venn_groups +
                    [" & ".join(sorted([_a, _b])) for _a, _b in _combs(_venn_groups, 2)] +
                    ([" & ".join(sorted(_venn_groups))] if len(_venn_groups) == 3 else [])
                )
                # ラベルを日本語/英語で
                _filter_labels = {
                    "All": ui('All genes', lang, 'All（全遺伝子）'),
                    " & ".join(sorted(_venn_groups)): "🔴 " + (ui('Common to all 3 groups', lang, '3群共通') if len(_venn_groups) == 3
                                                         else ui('Common to both groups', lang, '2群共通')),
                }
                _filter_sel = st.selectbox(
                    ui('Select region', lang, '領域を選択 / Select region'),
                    _filter_opts,
                    format_func=lambda x: _filter_labels.get(x, x),
                    key="venn_gene_filter"
                )

                # フィルタ適用
                if _filter_sel == "All":
                    _filtered_df = _member_df
                elif " & " in _filter_sel:
                    _sel_groups = _filter_sel.split(" & ")
                    # 選択した群全員に属する遺伝子（かつ他群には属さない場合はExclusive、Allは共通）
                    _filtered_df = _member_df[
                        _member_df["Groups"] == " & ".join(sorted(_sel_groups))
                    ]
                else:
                    _filtered_df = _member_df[_member_df[_filter_sel] == "✅"]

                st.caption(f"{ui('Selected', lang, '選択中')}: **{_filter_sel}** — {len(_filtered_df)} genes")
                st.dataframe(_filtered_df, width="stretch", height=250)

                # CSVダウンロード
                download_button(
                    "📥 " + (ui('Download gene list (CSV)', lang, '遺伝子一覧をCSVでダウンロード')),
                    _filtered_df.pipe(csv_safe).to_csv(index=False, lineterminator="\n"),
                    "venn_gene_list.csv", "text/csv",
                    key="dl_venn_genes"
                )

                # ── 選択領域でKEGG / GO ─────────────────────────────────
                st.divider()
                _sel_genes = _filtered_df["Gene"].tolist()
                _n_sel = len(_sel_genes)

                if _n_sel == 0:
                    st.warning("⚠️ " + (ui('No genes in this region.', lang, 'この領域に遺伝子がありません。')))
                else:
                    st.markdown(f"#### 🔬 " + (ui('Pathway Analysis for: {value_0} — {value_1} genes', lang, '選択領域（{value_0}）の経路解析 — {value_1} genes', value_0=_filter_sel, value_1=_n_sel)))
                    _venn_enr_col1, _venn_enr_col2 = st.columns(2)

                    # KEGG
                    with _venn_enr_col1:
                        if st.button(ui("🧬 KEGG", lang), type="primary", key="venn_kegg_btn", width="stretch"):
                            try:
                                with st.status(ui("🎩 Running KEGG analysis...", lang)):
                                    st.session_state["venn_enr_kegg"] = run_overrepresentation(
                                        _sel_genes,
                                        st.session_state["sp"]["gene_sets_kegg"],
                                        active_counts_df().index.tolist(),
                                    )
                            except Exception as _e:
                                st.error(ui("KEGG error: {error}", lang, error=_e))

                        if st.session_state.get("venn_enr_kegg") is not None:
                            _vk_df = st.session_state["venn_enr_kegg"].head(10)
                            _fig_vk = px.bar(
                                _vk_df, x="Combined Score", y="Term", orientation="h",
                                color="Adjusted P-value",
                                color_continuous_scale=st.session_state.get("enr_cmap", "Viridis_r"),
                                title=f"Top 10 KEGG ({_filter_sel})",
                                template=plotly_template
                            )
                            _fig_vk.update_layout(yaxis={"categoryorder": "total ascending", "title": ""}, font=dict(size=11))
                            st.plotly_chart(_fig_vk, width="stretch")
                            download_button(
                                ui("📥 KEGG CSV", lang), _vk_df.pipe(csv_safe).to_csv(index=False, lineterminator="\n"),
                                "venn_kegg.csv", "text/csv", key="dl_venn_kegg"
                            )

                    # GO
                    with _venn_enr_col2:
                        if st.button(ui("🌿 GO", lang), type="primary", key="venn_go_btn", width="stretch"):
                            try:
                                with st.status(ui("🎩 Running GO analysis...", lang)):
                                    st.session_state["venn_enr_go"] = run_overrepresentation(
                                        _sel_genes,
                                        st.session_state["sp"]["gene_sets_go"],
                                        active_counts_df().index.tolist(),
                                    )
                            except Exception as _e:
                                st.error(ui("GO error: {error}", lang, error=_e))

                        if st.session_state.get("venn_enr_go") is not None:
                            _vg_df = st.session_state["venn_enr_go"].head(10)
                            _fig_vg = px.bar(
                                _vg_df, x="Combined Score", y="Term", orientation="h",
                                color="Adjusted P-value",
                                color_continuous_scale=st.session_state.get("enr_cmap", "Viridis_r"),
                                title=f"Top 10 GO ({_filter_sel})",
                                template=plotly_template
                            )
                            _fig_vg.update_layout(yaxis={"categoryorder": "total ascending", "title": ""}, font=dict(size=11))
                            st.plotly_chart(_fig_vg, width="stretch")
                            download_button(
                                ui("📥 GO CSV", lang), _vg_df.pipe(csv_safe).to_csv(index=False, lineterminator="\n"),
                                "venn_go.csv", "text/csv", key="dl_venn_go"
                            )

    # ── Interaction Analysis (Advanced) ─────────────────────────
    st.divider()
    with st.expander(
        ui('🔬 Interaction Analysis (Advanced)', lang, '🔬 交互作用解析（Advanced）'),
        expanded=False
    ):
        if _is_jp:
            st.markdown("""
ある変数（例: age, batch）によって、別の変数（treatment）の効果がどのように変調されるかを解析します。

**デザイン式:** `~ var1 + condition + var1:condition`

**必要条件:**
- メタデータに交互作用変数が必要（連続数値またはカテゴリ変数に対応）
- 連続変数: 各群4サンプル以上が必須（6以上を推奨）。カテゴリ変数: 条件×水準の各セルに2サンプル以上が必須（3以上を推奨）。このパネルのpadj・LFC閾値はサイドバーとは独立です
- 出力は交互作用項（`var1:condition`）の結果のみ表示
""")
        else:
            st.markdown(ui("""
Identifies genes whose response to treatment is modulated by another variable (e.g., age, batch).

**Design formula:** `~ var1 + condition + var1:condition`

**Requirements:**
- Metadata must contain an interaction variable (continuous numeric or categorical)
- Continuous variable: at least 4 samples per group (6+ recommended); categorical variable: at least 2 per condition×level cell (3+ recommended). This panel has its own padj and LFC thresholds, independent of the sidebar.
- Output shows only the interaction term results
""", lang))

        _meta_ia = st.session_state.get("metadata")
        _counts_ia = active_counts_df()

        if _meta_ia is None or _counts_ia is None:
            st.info("💡 " + (ui('Please upload data in the Upload tab first.', lang, 'まずアップロードタブでデータをアップロードしてください。')))
        else:
            _interaction_reserved_columns = {"condition", "batch", "sample_label"}
            _extra_cols = [c for c in _meta_ia.columns if c not in _interaction_reserved_columns]
            if not _extra_cols:
                st.warning("⚠️ " + (
                    ui("Metadata must have columns other than 'condition'. Please add an interaction variable (e.g., age).", lang, "メタデータに'condition'以外の列が必要です。交互作用変数（age等）を追加してください。")
                ))
            else:
                _ia_col1, _ia_col2 = st.columns(2)
                with _ia_col1:
                    _ia_var = st.selectbox(
                        ui('Interaction variable', lang, '交互作用変数'),
                        _extra_cols,
                        key="ia_var_sel"
                    )
                    # 変数タイプの自動判定（数値かどうか）
                    _ia_var_vals = _meta_ia[_ia_var].dropna()
                    try:
                        _ia_var_vals.astype(float)
                        _ia_var_is_numeric_default = True
                    except (ValueError, TypeError):
                        _ia_var_is_numeric_default = False

                    _ia_var_type_labels = dict(zip(
                        ("numeric", "categorical"),
                        ui(['Continuous (numeric)', 'Categorical (factor)'], lang, ['連続変数（numeric）', 'カテゴリ変数（factor）'])
                    ))
                    _ia_var_type = st.radio(
                        ui('Variable type', lang, '変数タイプ'),
                        ["numeric", "categorical"], format_func=_ia_var_type_labels.get,
                        index=0 if _ia_var_is_numeric_default else 1,
                        horizontal=True,
                        key="ia_var_type"
                    )
                    _ia_use_numeric = _ia_var_type == "numeric"

                    # カテゴリ変数の場合のみ参照水準選択UIを表示
                    if not _ia_use_numeric:
                        _ia_var_levels = sorted(_meta_ia[_ia_var].dropna().astype(str).unique().tolist())
                        _ia_ref_level = st.selectbox(
                            ui('Reference level of interaction variable', lang, '参照水準（Reference level）'),
                            _ia_var_levels,
                            index=0,
                            key="ia_ref_level_sel",
                            help=(
                                ui("This level is used as the baseline. Other levels are compared against it. Choose the biologically meaningful baseline (e.g., 'young').", lang, 'この水準を基準として他の水準との交互作用効果を計算します。生物学的に「対照」となる群（例: young）を選んでください。')
                            )
                        )
                        # 参照水準以外の水準を表示（これらが係数として生成される）
                        _ia_other_levels = [l for l in _ia_var_levels if l != _ia_ref_level]
                        _ia_coefficients = ", ".join(
                            [f'`{_ia_var}[T.{level}]:condition[T.{{test}}]`' for level in _ia_other_levels]
                        )
                        st.caption(ui("📌 Coefficients to be generated: {coefficients}", lang,
                                      coefficients=_ia_coefficients))
                    else:
                        _ia_ref_level = None

                with _ia_col2:
                    _ia_conditions = st.session_state.get("conditions", [])
                    if (
                        st.session_state.get("upload_mode") == "multi"
                        and "batch" in _meta_ia.columns
                    ):
                        _ia_studies = _meta_ia["batch"].dropna().unique().tolist()
                        _ia_selected_study = st.selectbox(
                            ui("Select Study", lang), _ia_studies, key="ia_study_sel"
                        )
                        _ia_conditions = _meta_ia.loc[
                            _meta_ia["batch"] == _ia_selected_study, "condition"
                        ].dropna().unique().tolist()
                    _ia_ref = st.selectbox(
                        ui("Reference condition", lang),
                        _ia_conditions,
                        key="ia_ref_sel"
                    )
                    _ia_test = st.selectbox(
                        ui("Test condition", lang),
                        [c for c in _ia_conditions if c != _ia_ref],
                        key="ia_test_sel"
                    )

                _design_preview = f"~ {_ia_var} + condition + {_ia_var}:condition"
                st.code(_design_preview, language="r")

                # 変数タイプに応じた注意書き
                if _ia_use_numeric:
                    st.info(
                        ui('📐 **Continuous mode**: The variable is treated as numeric. Tests whether the treatment effect changes linearly with the variable (e.g., age). Suitable for detecting monotonic trends.', lang, '📐 **連続変数モード**: 年齢などを数値のまま扱い、「処置効果が変数の増加とともに線形に変化するか」を検定します。単調増加・減少トレンドの検出に適しています。')
                    )
                else:
                    st.info(
                        ui('🏷️ **Categorical mode**: The variable is treated as discrete groups. Tests whether the treatment effect differs between groups. Suitable when group boundaries are biologically meaningful.', lang, '🏷️ **カテゴリ変数モード**: 変数を独立した群として扱い、「各群で処置効果が異なるか」を検定します。生物学的に意味のある区切りがある場合に適しています。')
                    )

                _ia_meta_selected = _meta_ia.loc[
                    _meta_ia["condition"].isin([_ia_ref, _ia_test]), ["condition", _ia_var]
                ].dropna()
                _ia_can_run = True
                if _ia_use_numeric:
                    _ia_group_counts = _ia_meta_selected["condition"].value_counts()
                    _ia_group_variation = _ia_meta_selected.groupby("condition")[_ia_var].nunique()
                    _ia_can_run = (
                        len(_ia_group_counts) == 2
                        and int(_ia_group_counts.min()) >= 4
                        and len(_ia_group_variation) == 2
                        and int(_ia_group_variation.min()) >= 2
                    )
                    if not _ia_can_run:
                        st.error(ui("Continuous interaction analysis requires at least 4 samples and at least 2 distinct numeric values in each condition.", lang))
                    elif int(_ia_group_counts.min()) < 6:
                        st.warning(ui("At least 6 samples per condition are recommended for continuous interaction analysis.", lang))
                else:
                    _ia_cell_counts = pd.crosstab(
                        _ia_meta_selected["condition"], _ia_meta_selected[_ia_var].astype(str)
                    ).reindex(index=[_ia_ref, _ia_test], fill_value=0)
                    _ia_can_run = (
                        _ia_cell_counts.shape[1] >= 2
                        and not _ia_cell_counts.empty
                        and int(_ia_cell_counts.min().min()) >= 2
                    )
                    if not _ia_can_run:
                        st.error(ui("Categorical interaction analysis requires at least 2 samples in every condition × level cell and at least 2 levels.", lang))
                    elif int(_ia_cell_counts.min().min()) < 3:
                        st.warning(ui("At least 3 samples in every condition × level cell are recommended.", lang))

                _ia_padj = st.number_input(
                    ui('padj threshold', lang, 'padj閾値'),
                    0.0, 1.0, 0.05, 0.005, key="ia_padj_t"
                )
                _ia_lfc = st.number_input(
                    ui('LFC threshold', lang, 'LFC閾値'),
                    0.0, 5.0, 0.5, 0.1, key="ia_lfc_t"
                )

                if st.button(
                    ui('▶ Run Interaction Analysis', lang, '▶ 交互作用解析を実行'),
                    type="primary", key="ia_run_btn", disabled=not _ia_can_run
                ):
                    try:
                        from pydeseq2.dds import DeseqDataSet
                        from pydeseq2.ds import DeseqStats

                        _meta_sub = _meta_ia[_meta_ia["condition"].isin([_ia_ref, _ia_test])].copy()
                        _counts_sub = _counts_ia.T.loc[_meta_sub.index]
                        _meta_sub["condition"] = pd.Categorical(
                            _meta_sub["condition"].astype(str),
                            categories=[str(_ia_ref), str(_ia_test)],
                        )

                        # 変数タイプに応じて変換を切り替える
                        if _ia_use_numeric:
                            # 連続変数：数値型のまま渡す（傾きの線形変化を検定）
                            try:
                                _meta_sub[_ia_var] = _meta_sub[_ia_var].astype(float)
                            except (ValueError, TypeError):
                                st.error(
                                    ui("⛔ Could not convert '{value_0}' to numeric. Switch to Categorical mode or ensure all values are numbers.", lang, '⛔ 「{value_0}」を数値に変換できませんでした。カテゴリ変数モードに切り替えるか、値を数値にしてください。', value_0=_ia_var)
                                )
                                raise TabHalt
                        else:
                            # カテゴリ変数：参照水準を明示的に指定してCategorical型に変換
                            # pandas Categorical の categories の最初の要素が参照水準になる
                            _ia_var_str = _meta_sub[_ia_var].astype(str)
                            _all_levels = sorted(_ia_var_str.unique().tolist())
                            if _ia_ref_level and str(_ia_ref_level) in _all_levels:
                                # 指定した参照水準を先頭に、残りをアルファベット順で並べる
                                _ordered_levels = [str(_ia_ref_level)] + [
                                    l for l in _all_levels if l != str(_ia_ref_level)
                                ]
                            else:
                                # フォールバック：アルファベット順
                                _ordered_levels = _all_levels
                            _meta_sub[_ia_var] = pd.Categorical(
                                _ia_var_str,
                                categories=_ordered_levels
                            )

                        with st.status(
                            ui('🎩 Running interaction analysis...', lang, '🎩 交互作用解析中...'),
                            expanded=True
                        ):
                            _dds_ia = DeseqDataSet(
                                counts=_counts_sub,
                                metadata=_meta_sub,
                                design=f"~ {_ia_var} + condition + {_ia_var}:condition",
                                refit_cooks=True,
                                n_cpus=st.session_state.get("n_cores", 1)
                            )
                            _dds_ia.deseq2()

                            # デザイン行列の列名から全係数名を取得
                            # dds.obsm["design_matrix"].columns が公式の取得方法
                            try:
                                _all_coef_names = list(_dds_ia.obsm["design_matrix"].columns)
                            except Exception:
                                # フォールバック: result_names() を試みる
                                try:
                                    _all_coef_names = list(_dds_ia.result_names())
                                except Exception:
                                    _all_coef_names = []

                            if not _all_coef_names:
                                st.error(
                                    ui('⛔ Could not retrieve design matrix coefficient names.', lang, '⛔ デザイン行列の係数名を取得できませんでした。')
                                )
                                raise TabHalt

                            st.write("🔍 利用可能な係数名 / Available coefficients:")
                            st.code("\n".join(_all_coef_names))

                            # 交互作用項の係数名を抽出
                            # PyDESeq2の命名規則例:
                            #   カテゴリ: "age[T.old]:condition[T.Treatment]"
                            #   連続変数: "age:condition[T.Treatment]"
                            # 変数名とconditionを両方含む係数を交互作用項として抽出
                            # Interceptと純粋な主効果は除外する
                            _ia_coef_names = [
                                c for c in _all_coef_names
                                if (
                                    ":" in c  # interaction terms only; main effects never contain ":"
                                    and _ia_var.lower() in c.lower()
                                    and "condition" in c.lower()
                                    and "intercept" not in c.lower()
                                )
                            ]

                            # 連続変数モードでも交互作用項が見つからない場合はエラーで止める
                            # （主効果へのフォールバックは「交互作用解析」の名称と矛盾するため）

                            if not _ia_coef_names:
                                st.error(
                                    ui('⛔ No interaction term coefficients found. Available coefficients: {value_0}', lang, '⛔ 交互作用項の係数が見つかりませんでした。利用可能な係数: {value_0}', value_0=_all_coef_names)
                                )
                                raise TabHalt

                            # 各交互作用項を個別に検定
                            _ia_results_dict = {}
                            for _coef in _ia_coef_names:
                                try:
                                    # PyDESeq2の name引数で交互作用係数を直接指定
                                    _stat_ia = DeseqStats(
                                        _dds_ia,
                                        name=_coef,
                                        n_cpus=st.session_state.get("n_cores", 1)
                                    )
                                    _stat_ia.summary()
                                    _res_coef = _stat_ia.results_df.copy()
                                    _res_coef["padj_is_na"] = _res_coef["padj"].isna()
                                    _res_coef["lfc_is_na"] = _res_coef["log2FoldChange"].isna()
                                    _res_coef["padj"] = _res_coef["padj"].fillna(1.0)
                                    _res_coef["log2FoldChange"] = _res_coef["log2FoldChange"].fillna(0.0)
                                    _ia_results_dict[_coef] = _res_coef
                                    st.write(ui("✅ Coefficient: {coefficient}", lang, coefficient=_coef))
                                except Exception as _coef_e:
                                    st.warning(f"⚠️ {_coef}: {_coef_e}")

                            if not _ia_results_dict:
                                st.error(
                                    ui('⛔ All interaction term tests failed.', lang, '⛔ 全ての交互作用項の検定に失敗しました。')
                                )
                                raise TabHalt

                            # 全項の結果を保存
                            # 表示用の代表結果：項が1つならそのまま、複数なら最初の項を代表とする
                            # （各項は後のUI選択で切り替え可能）
                            _first_coef = list(_ia_results_dict.keys())[0]
                            st.session_state["ia_results"] = _ia_results_dict[_first_coef]
                            st.session_state["ia_all_term_results"] = _ia_results_dict
                            st.session_state["ia_coef_names"] = list(_ia_results_dict.keys())
                            log_analysis(
                                "Interaction Analysis",
                                f"Var: {_ia_var}, Terms: {list(_ia_results_dict.keys())}, Contrast: {_ia_test} vs {_ia_ref}"
                            )

                        st.rerun()

                    except Exception as _ia_e:
                        st.error(ui("Interaction analysis error: {error}", lang, error=_ia_e))

                if st.session_state.get("ia_results") is not None:
                    # 複数交互作用項がある場合は選択UIを表示
                    _ia_coef_list = st.session_state.get("ia_coef_names", [])
                    _ia_all_terms = st.session_state.get("ia_all_term_results", {})
                    if len(_ia_coef_list) > 1:
                        _selected_term = st.selectbox(
                            ui('Select interaction term to display', lang, '表示する交互作用項を選択'),
                            _ia_coef_list,
                            key="ia_term_sel"
                        )
                        st.caption(
                            ui('📌 Showing: `{value_0}`  \nEach term represents the interaction effect at a different level of the variable.', lang, '📌 現在表示中: `{value_0}`  \n各項は変数の異なる水準での交互作用効果を表します。', value_0=_selected_term)
                        )
                        _res_show = _ia_all_terms.get(_selected_term, st.session_state["ia_results"])
                    else:
                        _res_show = st.session_state["ia_results"]
                    _sig_ia = _res_show[significant_mask(_res_show, _ia_padj, _ia_lfc)]
                    _ia_up = (_sig_ia["log2FoldChange"] > 0).sum()
                    _ia_dn = (_sig_ia["log2FoldChange"] < 0).sum()

                    _r1, _r2, _r3 = st.columns(3)
                    _r1.metric(ui("Significant genes", lang), len(_sig_ia))
                    _r2.metric(ui("Up", lang), _ia_up)
                    _r3.metric(ui("Down", lang), _ia_dn)

                    st.dataframe(
                        _sig_ia.sort_values("padj"),
                        column_config={
                            "padj": st.column_config.NumberColumn("padj", format="%.2e"),
                            "pvalue": st.column_config.NumberColumn("p-value", format="%.2e"),
                            "log2FoldChange": st.column_config.NumberColumn("log2FC", format="%.3f"),
                        },
                        width="stretch"
                    )
                    download_button(
                        "📥 " + (ui('Download interaction results CSV', lang, '交互作用解析結果 CSV')),
                        _sig_ia.pipe(csv_safe).to_csv(lineterminator="\n"),
                        "interaction_results.csv",
                        key="dl_ia_btn"
                    )

                    # ── 可視化セクション ─────────────────────────────────
                    st.divider()
                    st.markdown("### 📊 " + (ui('Visualization', lang, '可視化')))

                    _viz_tabs = st.tabs([
                        "🔥 " + (ui('Heatmap', lang, 'ヒートマップ')),
                        "📈 " + (ui('Interaction Line Plot', lang, 'Interaction Line Plot')),
                        "🎯 " + (ui('LFC Scatter', lang, 'LFC Scatter')),
                    ])

                    _norm_ia = normalize_counts(
                        st.session_state["counts_df"],
                        st.session_state.get("norm_method", "log1p"),
                        st.session_state.get("gene_lengths")
                    )
                    _meta_viz = st.session_state["metadata"]
                    _ia_var_viz = st.session_state.get("ia_var_sel", "")

                    # ── Tab 1: Heatmap ────────────────────────────────────
                    with _viz_tabs[0]:
                        if len(_sig_ia) == 0:
                            st.info(ui('No significant genes found.', lang, '有意な遺伝子がありません。'))
                        else:
                            if len(_sig_ia) <= 5:
                                _top_n_ia = len(_sig_ia)
                                st.metric(ui('Top N genes', lang, '表示遺伝子数'), _top_n_ia)
                            else:
                                _top_n_ia = st.slider(
                                    ui('Top N genes', lang, '表示遺伝子数'),
                                    5, min(50, len(_sig_ia)), min(20, len(_sig_ia)),
                                    key="ia_hm_n"
                                )
                            _top_genes_ia = _sig_ia.sort_values("padj").head(_top_n_ia).index.tolist()
                            _top_genes_ia = [g for g in _top_genes_ia if g in _norm_ia.index]

                            # サンプルをグループ順に並べる
                            _sample_order = []
                            if _ia_var_viz and _ia_var_viz in _meta_viz.columns:
                                for _v in sorted(_meta_viz[_ia_var_viz].unique()):
                                    for _c in [_ia_ref, _ia_test]:
                                        _mask = (
                                            (_meta_viz["condition"] == _c) &
                                            (_meta_viz[_ia_var_viz] == _v)
                                        )
                                        _sample_order += _meta_viz[_mask].index.tolist()
                            else:
                                _sample_order = _meta_viz.index.tolist()

                            _hm_data = _norm_ia.loc[_top_genes_ia, _sample_order]
                            _hm_z = _hm_data.subtract(_hm_data.mean(axis=1), axis=0).divide(
                                _hm_data.std(axis=1).replace(0, 1), axis=0
                            )
                            _fig_ia_hm = px.imshow(
                                _hm_z,
                                aspect="auto",
                                color_continuous_scale="RdBu_r",
                                color_continuous_midpoint=0,
                                template=plotly_template,
                                title="Interaction Heatmap (Z-score)",
                                labels={"x": "Sample", "y": "Gene", "color": "Z-score"}
                            )
                            _fig_ia_hm.update_layout(
                                font=dict(family=st.session_state.get("selected_font", "sans-serif")),
                                height=max(400, len(_top_genes_ia) * 18)
                            )
                            st.plotly_chart(_fig_ia_hm, width="stretch")

                    # ── Tab 2: Interaction Line Plot ──────────────────────
                    with _viz_tabs[1]:
                        if len(_sig_ia) == 0:
                            st.info(ui('No significant genes found.', lang, '有意な遺伝子がありません。'))
                        else:
                            # なげなわ選択遺伝子があればそれをデフォルトに使う
                            _lasso_default = st.session_state.get("ia_lasso_genes", [])
                            _valid_lasso = [g for g in _lasso_default if g in _sig_ia.index]
                            _fallback_default = _sig_ia.sort_values("padj").head(4).index.tolist()
                            _line_default = _valid_lasso[:8] if _valid_lasso else _fallback_default
                            _line_genes_key = f"ia_line_genes_{st.session_state.get('ia_line_genes_key', 0)}"
                            _line_genes = st.multiselect(
                                ui('Select genes (max 8)', lang, '遺伝子を選択（最大8個）'),
                                _sig_ia.sort_values("padj").index.tolist(),
                                default=_line_default,
                                max_selections=8,
                                key=_line_genes_key
                            )
                            if _line_genes and _ia_var_viz and _ia_var_viz in _meta_viz.columns:
                                _line_rows = []
                                for _g in _line_genes:
                                    if _g not in _norm_ia.index:
                                        continue
                                    for _s in _meta_viz.index:
                                        _line_rows.append({
                                            "Gene": _g,
                                            "Sample": _s,
                                            "Expression": _norm_ia.loc[_g, _s],
                                            "condition": _meta_viz.loc[_s, "condition"],
                                            _ia_var_viz: str(_meta_viz.loc[_s, _ia_var_viz])
                                        })
                                _line_df = pd.DataFrame(_line_rows)
                                _line_mean = _line_df.groupby(
                                    ["Gene", "condition", _ia_var_viz]
                                )["Expression"].mean().reset_index()

                                _fig_ia_line = px.line(
                                    _line_mean,
                                    x="condition",
                                    y="Expression",
                                    color=_ia_var_viz,
                                    facet_col="Gene",
                                    facet_col_wrap=min(4, len(_line_genes)),
                                    markers=True,
                                    template=plotly_template,
                                    title="Interaction Line Plot (mean expression)",
                                    category_orders={"condition": [_ia_ref, _ia_test]}
                                )
                                _fig_ia_line.update_layout(
                                    font=dict(family=st.session_state.get("selected_font", "sans-serif")),
                                    height=400 if len(_line_genes) <= 4 else 700
                                )
                                st.plotly_chart(_fig_ia_line, width="stretch")
                            else:
                                st.info(
                                    ui('Select genes and ensure interaction variable is set.', lang, '遺伝子と交互作用変数を選択してください。')
                                )

                    # ── Tab 3: LFC Scatter ────────────────────────────────
                    with _viz_tabs[2]:
                        if _ia_var_viz and _ia_var_viz in _meta_viz.columns:
                            _var_vals_unique = sorted(_meta_viz[_ia_var_viz].unique())
                            if len(_var_vals_unique) >= 2:
                                from itertools import combinations as _lfc_combs
                                _lfc_pairs = list(_lfc_combs(_var_vals_unique, 2))

                                # 全遺伝子・全カテゴリのLFCを事前計算
                                _lfc_all = {}
                                for _vval in _var_vals_unique:
                                    _vval_str = str(_vval)
                                    _lfc_all[_vval_str] = {}
                                    for _g in _res_show.index:
                                        if _g not in _norm_ia.index:
                                            continue
                                        _ctrl_s = _meta_viz[
                                            (_meta_viz["condition"] == _ia_ref) &
                                            (_meta_viz[_ia_var_viz] == _vval)
                                        ].index
                                        _trt_s = _meta_viz[
                                            (_meta_viz["condition"] == _ia_test) &
                                            (_meta_viz[_ia_var_viz] == _vval)
                                        ].index
                                        if len(_ctrl_s) > 0 and len(_trt_s) > 0:
                                            _lfc_all[_vval_str][_g] = (
                                                _norm_ia.loc[_g, _trt_s].mean() -
                                                _norm_ia.loc[_g, _ctrl_s].mean()
                                            )

                                st.caption(
                                    "💡 " + (
                                        ui('Lasso or box-select dots to send selected genes to the Line Plot. Choose lasso or box tool from the top-right toolbar.', lang, 'なげなわ/ボックスでドットを囲むと選択遺伝子がLine Plotに反映されます。右上のツールバーでlassoまたはboxを選択してください。')
                                    )
                                )

                                # セッションステートの初期化
                                if "ia_lasso_genes" not in st.session_state:
                                    st.session_state["ia_lasso_genes"] = []

                                for (_va, _vb) in _lfc_pairs:
                                    _va_str = str(_va)
                                    _vb_str = str(_vb)
                                    _col_va = f"LFC_{_va_str}"
                                    _col_vb = f"LFC_{_vb_str}"
                                    _genes_both = [
                                        _g for _g in _res_show.index
                                        if _g in _lfc_all.get(_va_str, {}) and _g in _lfc_all.get(_vb_str, {})
                                    ]
                                    if not _genes_both:
                                        continue
                                    _lfc_df = pd.DataFrame({
                                        "Gene": _genes_both,
                                        _col_va: [_lfc_all[_va_str][_g] for _g in _genes_both],
                                        _col_vb: [_lfc_all[_vb_str][_g] for _g in _genes_both],
                                    })
                                    _lfc_df["significant"] = _lfc_df["Gene"].isin(_sig_ia.index)
                                    _fig_lfc = px.scatter(
                                        _lfc_df,
                                        x=_col_va,
                                        y=_col_vb,
                                        color="significant",
                                        hover_name="Gene",
                                        color_discrete_map={True: "#E64B35", False: "#7f8c8d"},
                                        template=plotly_template,
                                        title=f"LFC Scatter: {_ia_var_viz} {_va_str} vs {_vb_str}",
                                        labels={
                                            _col_va: f"LFC ({_ia_var_viz}={_va_str})",
                                            _col_vb: f"LFC ({_ia_var_viz}={_vb_str})"
                                        }
                                    )
                                    _lim = max(
                                        _lfc_df[_col_va].abs().max(),
                                        _lfc_df[_col_vb].abs().max()
                                    ) * 1.1
                                    _fig_lfc.add_shape(
                                        type="line",
                                        x0=-_lim, y0=-_lim,
                                        x1=_lim, y1=_lim,
                                        line=dict(dash="dash", color="gray", width=1)
                                    )
                                    _fig_lfc.update_layout(
                                        font=dict(family=st.session_state.get("selected_font", "sans-serif")),
                                        height=500,
                                        dragmode="lasso"
                                    )

                                    # streamlit-plotly-eventsが使える場合はなげなわ選択を有効化
                                    if _HAS_PLOTLY_EVENTS:
                                        _selected_points = _plotly_events(
                                            _fig_lfc,
                                            select_event=True,
                                            override_height=520,
                                            key=f"lasso_{_va_str}_{_vb_str}"
                                        )
                                        if _selected_points:
                                            _selected_genes = []
                                            for _pt in _selected_points:
                                                _pt_idx = _pt.get("pointIndex")
                                                if _pt_idx is not None and _pt_idx < len(_lfc_df):
                                                    _selected_genes.append(_lfc_df.iloc[_pt_idx]["Gene"])
                                            if _selected_genes:
                                                st.session_state["ia_lasso_genes"] = _selected_genes
                                                st.session_state["ia_line_genes_key"] = st.session_state.get("ia_line_genes_key", 0) + 1
                                                st.rerun()
                                    else:
                                        st.plotly_chart(_fig_lfc, width="stretch")
                                        if st.session_state.get("ia_lasso_genes"):
                                            st.info(
                                                ui('💡 To enable lasso selection, run `pip install streamlit-plotly-events`.', lang, '💡 なげなわ選択を有効にするには `pip install streamlit-plotly-events` を実行してください。')
                                            )

                                    st.divider()

                                # なげなわ選択遺伝子のクリア
                                if st.session_state.get("ia_lasso_genes"):
                                    if st.button(
                                        ui('🗑️ Clear selection', lang, '🗑️ 選択をクリア'),
                                        key="ia_lasso_clear"
                                    ):
                                        st.session_state["ia_lasso_genes"] = []
                                        st.rerun()

                        else:
                            st.info(
                                ui('No interaction variable set. Please configure additional variables in the Upload tab.', lang, '交互作用変数が設定されていません。アップロードタブで追加変数を設定してください。')
                            )


# TAB 3: VISUALIZATION
with tab_viz, tab_guard():
    _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"
    if st.session_state["deg_results"] is None:
        if _is_jp:
            st.info("💡 **解析結果がありません**\n\nまずは **DEG Analysis** タブで差次発現解析（Analyze）を実行してください。")
        else:
            st.info(ui("💡 **Empty State**\n\nPlease run differential expression analysis in the **DEG** tab first.", lang))
    else:

        def render_plot_settings(key_suffix):
            with st.expander(ui("⚙️ Plot Settings", lang), expanded=False):
                _dynamic_fonts = list(dict.fromkeys([app_font_name] + FONTS))
                f_c1, f_c2 = st.columns(2)
                with f_c1:
                    sel_font = st.selectbox(ui("Font", lang), _dynamic_fonts, index=_dynamic_fonts.index(st.session_state.get("selected_font", "sans-serif")), key=f"viz_font_{key_suffix}")
                    img_format = st.selectbox(ui("Export format", lang), ["png", "pdf", "svg"], index=["png", "pdf", "svg"].index(st.session_state.get("img_format", "png")), key=f"viz_fmt_{key_suffix}")
                    img_dpi = st.selectbox(ui("DPI", lang), [300, 600], index=[300, 600].index(st.session_state.get("img_dpi", 300)), key=f"viz_dpi_{key_suffix}")
                with f_c2:
                    up_color = st.color_picker("Up color", st.session_state.get("up_color", "#E64B35"), key=f"viz_upc_{key_suffix}")
                    down_color = st.color_picker("Down color", st.session_state.get("down_color", "#4DBBD5"), key=f"viz_dnc_{key_suffix}")
                fig_width = st.slider(ui("Width (px)", lang), 400, 1600, st.session_state.get("fig_width", 800), 50, key=f"viz_w_{key_suffix}")
                fig_height = st.slider(ui("Height (px)", lang), 300, 1200, st.session_state.get("fig_height", 500), 50, key=f"viz_h_{key_suffix}")
                fig_font_sz = st.slider(ui("Font size (pt)", lang), 8, 28, st.session_state.get("fig_font_sz", 12), 1, key=f"viz_sz_{key_suffix}")
                
                st.session_state["selected_font"] = sel_font
                st.session_state["img_format"] = img_format
                st.session_state["img_dpi"] = img_dpi
                st.session_state["up_color"] = up_color
                st.session_state["down_color"] = down_color
                st.session_state["fig_width"] = fig_width
                st.session_state["fig_height"] = fig_height
                st.session_state["fig_font_sz"] = fig_font_sz

                if st.session_state.get("conditions"):
                    with st.container():
                        st.markdown("**" + ui("Group Colors", lang) + "**")
                        _conds = st.session_state["conditions"]
                        _palette = sns.color_palette("husl", len(_conds)).as_hex()
                        _custom_colors = st.session_state.get("custom_cond_colors", {})
                        for i, cond in enumerate(_conds):
                            _custom_colors[cond] = st.color_picker(f"Color for {md_text(cond)}", _custom_colors.get(cond, _palette[i]), key=f"viz_c_{cond}_{key_suffix}")
                        st.session_state["custom_cond_colors"] = _custom_colors
                
                with st.container():
                    st.markdown("**" + ui("Analysis Plot Colors", lang) + "**")
                    _ecmap_opts = ["Viridis_r", "Plasma_r", "Magma_r", "Inferno_r", "Cividis_r"]
                    _hcmap_opts = ["RdBu_r", "Spectral_r", "RdGy_r", "RdYlBu_r"]      # all valid Plotly colour scales
                    enr_cmap = st.selectbox(ui("Enrichment Scale", lang), _ecmap_opts, index=_ecmap_opts.index(st.session_state.get("enr_cmap", "Viridis_r")), key=f"viz_ecmap_{key_suffix}")
                    hm_cmap = st.selectbox(ui("Heatmap Scale", lang), _hcmap_opts, index=_hcmap_opts.index(st.session_state.get("hm_cmap")) if st.session_state.get("hm_cmap") in _hcmap_opts else 0, key=f"viz_hcmap_{key_suffix}")
                    st.session_state["enr_cmap"] = enr_cmap
                    st.session_state["hm_cmap"] = hm_cmap
            return sel_font, img_format, img_dpi, up_color, down_color, fig_width, fig_height, fig_font_sz

        lfc_t, padj_t = st.session_state["deg_t"]
        v_tab, m_tab, h_tab, gp_tab = st.tabs(
            [ui("Volcano", lang), ui("MA Plot", lang), ui("Heatmap", lang), ui("Gene Plot", lang)]
        )
        def get_img_bytes(fig, fmt, dpi):
            """Plotly図を画像バイト列に変換。

            Rendering through kaleido costs seconds per figure and every widget interaction reruns the whole
            script, so the bytes are cached per (figure content, format, dpi) and the cache is kept small.
            """
            cache = st.session_state.setdefault("_figure_image_cache", {})
            try:
                cache_key = hashlib.sha1(
                    (fig.to_json() + f"|{fmt}|{dpi}").encode("utf-8", errors="replace")).hexdigest()
            except Exception:
                cache_key = None
            if cache_key is not None and cache_key in cache:
                return cache[cache_key]
            try:
                image = fig.to_image(format=fmt, scale=dpi/72)
            except Exception as e:
                st.error(ui("Export error: {error}", lang, error=e))
                return None
            if cache_key is not None:
                if len(cache) >= 24:
                    cache.pop(next(iter(cache)))
                cache[cache_key] = image
            return image


        plotly_config = {
            'toImageButtonOptions': {
                'format': img_format,
                'filename': 'bulk_rnaseq_plot',
                'height': None,
                'width': None,
                'scale': img_dpi / 72
            },
            'displaylogo': False
        }

        with v_tab:
            sel_font, img_format, img_dpi, up_color, down_color, fig_width, fig_height, fig_font_sz = render_plot_settings("v")
            # 遺伝子検索（Volcanoタブ内に移動）
            with st.expander("🔍 " + (ui('Highlight a Gene', lang, '遺伝子をハイライト')), expanded=False):
                sc1, sc2 = st.columns([3, 1])
                all_genes = sorted(st.session_state["counts_df"].index.tolist())
                q_gene = sc1.selectbox(t("gene_search_placeholder", lang), [""] + all_genes, key="search_q")
                if sc2.button(t("search_btn", lang), type="primary") and q_gene:
                    st.session_state["viz_highlight"] = q_gene
            with st.expander(ui("About Volcano Plot", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
Volcano Plot は log2FoldChange（x軸）と統計的有意性 −log10(padj)（y軸）を同時に示します。右上が有意な上昇発現、左上が有意な下降発現です。

- 横の破線が padj 閾値、縦の破線が LFC 閾値を示します
- 遺伝子検索で特定の遺伝子を星印でハイライトできます
- 点をホバーすると遺伝子名・統計値を確認できます
""")
                else:
                    st.markdown(ui("""
The Volcano Plot displays log2FoldChange (x-axis) and statistical significance −log10(padj) (y-axis) simultaneously. Genes in the upper-right are significantly up-regulated; upper-left are significantly down-regulated.

- Dashed lines indicate the padj threshold (horizontal) and LFC threshold (vertical)
- Use the gene search box to highlight a specific gene with a star marker
- Hover over any point to view gene name and statistics
""", lang))
            if _drop_untested_rows(st.session_state["deg_results"], ("padj_is_na", "lfc_is_na")).empty:
                st.info(ui('No genes could be tested (every gene has a missing padj or log2FC), so there is nothing to plot.', lang, '検定できた遺伝子がない（全遺伝子でpadjまたはlog2FCが欠損）ため、描画する点がありません。'))
            else:
                hl = st.session_state.get("search_q", "")
                fig_v = plot_volcano_plotly(st.session_state["deg_results"], padj_t, lfc_t, up_color, down_color, template=plotly_template, font=sel_font, highlight_gene=hl, font_size=fig_font_sz)
                fig_v.update_layout(width=fig_width, height=fig_height, font=dict(family=sel_font, size=fig_font_sz))
                try:
                    event = st.plotly_chart(fig_v, width="stretch", config=plotly_config, on_select="rerun")
                    sel_pts = []
                    if isinstance(event, dict):
                        sel_pts = event.get("selection", {}).get("points", [])
                    elif hasattr(event, "selection"):
                        sel_pts = getattr(event.selection, "points", [])
                
                    sel_genes = []
                    for pt in sel_pts:
                        if isinstance(pt, dict) and "hovertext" in pt: sel_genes.append(pt["hovertext"])
                        elif hasattr(pt, "hovertext"): sel_genes.append(pt.hovertext)
                
                    if sel_genes:
                        st.success(ui("🎯 Lasso selection ({count} genes): {genes}...", lang,
                                      count=len(sel_genes), genes=", ".join(md_text(str(g)) for g in sel_genes[:10])))
                        st.session_state["custom_gene_list"] = sel_genes
                except TypeError:
                    st.plotly_chart(fig_v, width="stretch", config=plotly_config)
                img_v = get_img_bytes(fig_v, img_format, img_dpi)
                if img_v: download_button(f"{t('dl_plot', lang)} ({img_format.upper()})", img_v, f"volcano.{img_format}", key="dl_v_btn")
                download_figure_html(fig_v, "volcano", "dl_v_html", plotly_config)
        
        with m_tab:
            sel_font, img_format, img_dpi, up_color, down_color, fig_width, fig_height, fig_font_sz = render_plot_settings("m")
            with st.expander(ui("About MA Plot", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
MA Plot は平均発現量（baseMean、x軸・log スケール）と log2FoldChange（y軸）の関係を示します。

- 低発現遺伝子ほどLFCがばらつく傾向があり、フィルタリングの参考になります
- y=0 の破線からの乖離が大きいほど発現変動が大きい遺伝子です
- Volcano Plot と併用することで解析の信頼性を確認できます
""")
                else:
                    st.markdown(ui("""
The MA Plot shows mean expression (baseMean, x-axis, log scale) vs. log2FoldChange (y-axis).

- Low-expression genes tend to show higher LFC variance — useful for filtering decisions
- Greater deviation from the y=0 dashed line indicates larger expression change
- Use alongside the Volcano Plot to verify analysis reliability
""", lang))
            hl = st.session_state.get("search_q", "")
            fig_m = plot_ma_plotly(st.session_state["deg_results"], padj_t, lfc_t, up_color, down_color, template=plotly_template, font=sel_font, highlight_gene=hl, font_size=fig_font_sz)
            fig_m.update_layout(width=fig_width, height=fig_height, font=dict(family=sel_font, size=fig_font_sz))
            st.plotly_chart(fig_m, width="stretch", config=plotly_config)
            img_m = get_img_bytes(fig_m, img_format, img_dpi)
            if img_m: download_button(f"{t('dl_plot', lang)} ({img_format.upper()})", img_m, f"ma_plot.{img_format}", key="dl_m_btn")
            download_figure_html(fig_m, "ma_plot", "dl_m_html", plotly_config)



        # — NEW: Heatmap tab
        with h_tab:
            sel_font, img_format, img_dpi, up_color, down_color, fig_width, fig_height, fig_font_sz = render_plot_settings("h")
            with st.expander(ui("About DEG Heatmap", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
有意DEGの上位N遺伝子について、全サンプルの正規化発現量（現在の設定に連動）を表示します。推奨: **log1p** または **VST**。

- 表示遺伝子数はスライダーで調整できます（デフォルト: 上位50遺伝子）
- padj でソートされた上位遺伝子が選択されます
- 高解像度なFigureとして出力可能です
""")
                else:
                    st.markdown(ui("""
Displays normalized expression of the top N significant DEGs across all samples (linked to current normalization setting). Recommended: **log1p** or **VST**.

- Number of genes shown is adjustable via slider (default: top 50 genes)
- Genes are selected by sorting on padj (most significant first)
- Output can be saved as high-resolution figures
""", lang))
            res_h = st.session_state["deg_results"]
            norm_cnt = normalize_counts(st.session_state["counts_df"], st.session_state.get("norm_method", "log1p"), st.session_state.get("gene_lengths"))
            top_n_h = st.slider(ui("Top N genes", lang), 10, 200, 50, key="heatmap_n")
            
            # --- 追加: 表示モードの選択 ---
            _hm_mode_ids = ["sample", "group"]
            _hm_mode_labels = {
                "sample": ui("Per Sample", lang),
                "group": ui("Group Average", lang),
            }
            hm_mode = st.radio(
                ui("Display Mode", lang), _hm_mode_ids, format_func=_hm_mode_labels.get,
                horizontal=True, key="hm_display_mode"
            )
            
            # Select top N by padj
            _sig_h = res_h.loc[select_genes(res_h, padj_t, lfc_t, "all")]
            _sig_h = _sig_h.assign(_abs_lfc=_sig_h["log2FoldChange"].abs())
            _sig_h = _sig_h.sort_values(["padj", "_abs_lfc"], ascending=[True, False], kind="mergesort")
            top_genes = [g for g in _sig_h.head(top_n_h).index if g in norm_cnt.index]
            if top_genes:
                hm_df = norm_cnt.loc[top_genes]
                
                # --- 追加: 群平均計算ロジック ---
                if hm_mode == "group":
                    meta_h = st.session_state["metadata"]
                    hm_df = hm_df.T.groupby(meta_h["condition"]).mean().T

                # Z-score normalise per gene
                _hm_sd = hm_df.std(axis=1)
                _hm_sd = _hm_sd.mask(_hm_sd <= 1e-9 * (1 + hm_df.abs().mean(axis=1)), 1.0)      # constant genes -> z = 0, not noise
                hm_z = hm_df.subtract(hm_df.mean(axis=1), axis=0).divide(_hm_sd, axis=0)
                _hm_norm_label_map = {
                    "log1p": "log1p(CPM)-normalised",
                    "CPM":   "CPM-normalised",
                    "TPM":   "log1p(CPM)-normalised (TPM unavailable)" if st.session_state.get("_tpm_fallback") else "TPM-normalised",
                    "VST":   "log1p(CPM)-normalised (VST unavailable)" if st.session_state.get("_vst_fallback") else "VST-normalised",
                }
                _hm_norm_label = _hm_norm_label_map.get(
                    st.session_state.get("norm_method", "log1p"), "normalised"
                )
                fig_h = px.imshow(
                    hm_z,
                    aspect="auto",
                    color_continuous_scale=st.session_state.get("hm_cmap", "RdBu_r"),
                    color_continuous_midpoint=0,
                    template=plotly_template,
                    title=f"Top {len(top_genes)} genes by padj — Z-scored {_hm_norm_label} counts",
                    labels={"x": "Sample", "y": "Gene", "color": "Z-score"},
                )
                fig_h.update_layout(
                    font=dict(family=sel_font, size=fig_font_sz),
                    width=fig_width, height=max(fig_height, len(top_genes) * 14)
                )
                fig_h.update_yaxes(tickfont_size=max(6, 130 // max(1, len(top_genes))))
                st.plotly_chart(fig_h, width="stretch", config=plotly_config)
                img_h = get_img_bytes(fig_h, img_format, img_dpi)
                if img_h:
                    download_button(ui("📥 Download heatmap ({format})", lang, format=img_format.upper()),
                                       img_h, f"heatmap.{img_format}", key="dl_h_btn")
                download_figure_html(fig_h, "heatmap", "dl_h_html", plotly_config)
            else:
                st.info("ℹ️ " + (ui("No significant DEGs found. Try decreasing 'log2FC threshold' (e.g. 0.5) or increasing 'padj threshold' (e.g. 0.1) in the sidebar and rerun.", lang, '有意なDEGが見つかりませんでした。左サイドバーの「log2FC 閾値」を小さく（例: 0.5）、「padj閾値」を大きく（例: 0.1）してから再実行してみてください。')))

        # — NEW: Gene Plot tab
        with gp_tab:
            sel_font, img_format, img_dpi, up_color, down_color, fig_width, fig_height, fig_font_sz = render_plot_settings("gp")
            with st.expander(ui("About Gene Plot", lang), expanded=False):
                if _is_jp:
                    st.markdown("""複数の遺伝子を選択してパネル表示（Facet）が可能です。最大12遺伝子まで推奨。

**推奨正規化方法:** log1p または CPM
- **log1p**: 外れ値の影響を抑えた汎用的な可視化に適しています
- **CPM**: ライブラリサイズの違いが大きいサンプル間比較に適しています
""")
                else:
                    st.markdown(ui("""Select multiple genes for panel (facet) display. Up to 12 genes recommended.

**Recommended normalization:** log1p or CPM
- **log1p**: suitable for general visualization, reduces the effect of outliers
- **CPM**: suitable for comparing samples with large differences in library size
""", lang))

            norm_gp = normalize_counts(st.session_state["counts_df"], st.session_state.get("norm_method", "log1p"), st.session_state.get("gene_lengths"))
            meta_gp = st.session_state["metadata"]
            all_g_list = sorted(norm_gp.index.tolist())
            
            gp_genes = st.multiselect(ui("Select genes", lang), all_g_list,
                                      default=[st.session_state.get("search_q")] if st.session_state.get("search_q") in all_g_list else [all_g_list[0]] if all_g_list else [],
                                      max_selections=12, key="gp_genes_multisel")
            
            _gp_type_ids = ["box", "violin"]
            _gp_type_labels = {
                "box": ui("Boxplot", lang),
                "violin": ui("Violin", lang),
            }
            gp_type = st.radio(
                ui("Plot type", lang), _gp_type_ids, format_func=_gp_type_labels.get,
                horizontal=True, key="gp_type_radio"
            )
            
            if gp_genes:
                # NCBI Links (Chip-style for all selected genes)
                _sp_name = st.session_state.get("sp", {}).get("org", "mouse")
                links_html = "".join([
                    f'<a href="{html_text(ncbi_gene_url(g, _sp_name))}" target="_blank" rel="noopener noreferrer" style="text-decoration: none;">'
                    f'<span style="background-color: rgba(79, 110, 247, 0.1); color: #4F6EF7; padding: 2px 10px; border-radius: 15px; margin-right: 6px; font-size: 12px; border: 1px solid rgba(79, 110, 247, 0.2); display: inline-block; margin-bottom: 8px; font-weight: 500;">'
                    f'{html_text(g)} ↗️</span></a>'
                    for g in gp_genes
                ])
                st.markdown(f'<div style="margin-top: 10px; margin-bottom: 5px;">{links_html}</div>', unsafe_allow_html=True)

                # Data preparation (Melt)
                expr_data = norm_gp.loc[gp_genes].T.reset_index()
                expr_data.columns = ["Sample"] + gp_genes
                expr_data["condition"] = expr_data["Sample"].map(meta_gp["condition"])

                _norm_label_map = {
                    "log1p": "log1p(CPM)",
                    "CPM":   "CPM",
                    "TPM":   "log1p(CPM) (TPM unavailable)" if st.session_state.get("_tpm_fallback") else "TPM",
                    "VST":   "log1p(CPM) (VST unavailable)" if st.session_state.get("_vst_fallback") else "VST-normalized counts",
                }
                _y_label = _norm_label_map.get(
                    st.session_state.get("norm_method", "log1p"), "Normalized counts"
                )

                melted = expr_data.melt(id_vars=["Sample", "condition"], var_name="Gene", value_name=_y_label)
                
                cond_palette = st.session_state.get("custom_cond_colors", {})
                
                # Dynamic height based on number of genes (rows)
                n_rows = (len(gp_genes) - 1) // 3 + 1
                dynamic_height = max(fig_height, 300 * n_rows)

                if gp_type == "box":
                    fig_gp = px.box(melted, x="condition", y=_y_label, color="condition",
                                    facet_col="Gene", facet_col_wrap=3, facet_row_spacing=0.1,
                                    points="all", hover_data=["Sample"],
                                    color_discrete_map=cond_palette, template=plotly_template,
                                    title="Multi-Gene Panel Plot")
                else:
                    fig_gp = px.violin(melted, x="condition", y=_y_label, color="condition",
                                       facet_col="Gene", facet_col_wrap=3,
                                       box=True, points="all", hover_data=["Sample"],
                                       color_discrete_map=cond_palette, template=plotly_template,
                                       title="Multi-Gene Panel Plot")

                fig_gp.update_layout(font=dict(family=sel_font, size=fig_font_sz), 
                                     width=fig_width, height=dynamic_height, showlegend=True)
                fig_gp.for_each_annotation(lambda a: a.update(text=f"<b>{a.text.split('=', 1)[-1]}</b>")) # 遺伝子名を太字に
                
                st.plotly_chart(fig_gp, width="stretch", config=plotly_config)
                img_gp = get_img_bytes(fig_gp, img_format, img_dpi)
                if img_gp:
                    file_name_gp = f"gene_plot_panel.{img_format}"
                    download_button(ui("📥 Download ({format})", lang, format=img_format.upper()),
                                       img_gp, file_name_gp, key="dl_gp_btn")
                download_figure_html(fig_gp, "gene_plot_panel", "dl_gp_html", plotly_config)

# TAB 4: NETWORK
with tab_network, tab_guard():
    _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"
    if st.session_state.get("p7_id_mode", False):
        st.info(ui("Gene-symbol enrichment, networks and TF/deconvolution are unavailable for ID input.", lang,
                   "ID入力では遺伝子シンボルを使う濃縮・ネットワーク・TF・細胞組成解析は利用できません。"))
    elif st.session_state["deg_results"] is None:
        if _is_jp:
            st.info("💡 **解析結果がありません**\n\nまずは **DEG Analysis** タブで差次発現解析（Analyze）を実行してください。")
        else:
            st.info(ui("💡 **Empty State**\n\nPlease run differential expression analysis in the **DEG** tab first.", lang))
    else:
        # --- 🎨 Figure Settings (Tab-local) ---
        with st.expander(ui("🎨 Figure Settings", lang), expanded=False):
            _dynamic_fonts = list(dict.fromkeys([app_font_name] + FONTS))
            f_c1, f_c2 = st.columns(2)
            with f_c1:
                sel_font = st.selectbox(ui("Font", lang), _dynamic_fonts, index=_dynamic_fonts.index(st.session_state.get("selected_font", "sans-serif")), key="net_font")
                img_format = st.selectbox(ui("Export format", lang), ["png", "pdf", "svg"], index=["png", "pdf", "svg"].index(st.session_state.get("img_format", "png")), key="net_fmt")
                img_dpi = st.selectbox(ui("DPI", lang), [300, 600], index=[300, 600].index(st.session_state.get("img_dpi", 300)), key="net_dpi")
            with f_c2:
                up_color = st.color_picker("Up color", st.session_state.get("up_color", "#E64B35"), key="net_upc")
                down_color = st.color_picker("Down color", st.session_state.get("down_color", "#4DBBD5"), key="net_dnc")
            fig_width = st.slider(ui("Width (px)", lang), 400, 1600, st.session_state.get("fig_width", 800), 50, key="net_w")
            fig_height = st.slider(ui("Height (px)", lang), 300, 1200, st.session_state.get("fig_height", 500), 50, key="net_h")
            fig_font_sz = st.slider(ui("Font size (pt)", lang), 8, 28, st.session_state.get("fig_font_sz", 12), 1, key="net_sz")
            
            st.session_state["selected_font"] = sel_font
            st.session_state["img_format"] = img_format
            st.session_state["img_dpi"] = img_dpi
            st.session_state["up_color"] = up_color
            st.session_state["down_color"] = down_color
            st.session_state["fig_width"] = fig_width
            st.session_state["fig_height"] = fig_height
            st.session_state["fig_font_sz"] = fig_font_sz

            if st.session_state.get("conditions"):
                with st.container():
                    st.markdown("**" + ui("Group Colors", lang) + "**")
                    _conds = st.session_state["conditions"]
                    _palette = sns.color_palette("husl", len(_conds)).as_hex()
                    _custom_colors = st.session_state.get("custom_cond_colors", {})
                    for i, cond in enumerate(_conds):
                        _custom_colors[cond] = st.color_picker(f"Color for {md_text(cond)}", _custom_colors.get(cond, _palette[i]), key=f"net_c_{cond}")
                    st.session_state["custom_cond_colors"] = _custom_colors
            
            with st.container():
                st.markdown("**" + ui("Analysis Plot Colors", lang) + "**")
                _ecmap_opts = ["Viridis_r", "Plasma_r", "Magma_r", "Inferno_r", "Cividis_r"]
                _hcmap_opts = ["RdBu_r", "Spectral_r", "RdGy_r", "RdYlBu_r"]      # all valid Plotly colour scales
                enr_cmap = st.selectbox(ui("Enrichment Scale", lang), _ecmap_opts, index=_ecmap_opts.index(st.session_state.get("enr_cmap", "Viridis_r")), key="net_ecmap")
                hm_cmap = st.selectbox(ui("Heatmap Scale", lang), _hcmap_opts, index=_hcmap_opts.index(st.session_state.get("hm_cmap")) if st.session_state.get("hm_cmap") in _hcmap_opts else 0, key="net_hcmap")
                st.session_state["enr_cmap"] = enr_cmap
                st.session_state["hm_cmap"] = hm_cmap

        # Use variables from session state
        sel_font = st.session_state["selected_font"]
        img_format = st.session_state["img_format"]
        img_dpi = st.session_state["img_dpi"]
        up_color = st.session_state["up_color"]
        down_color = st.session_state["down_color"]
        fig_width = st.session_state["fig_width"]
        fig_height = st.session_state["fig_height"]
        fig_font_sz = st.session_state["fig_font_sz"]

        st.header(ui("Network & Functional Analysis", lang))
        # Request 2: Reorganize into Category Radios
        nt1_k, nt1_g, nt1_gsea, nt2, nt_corr, nt3, nt4 = st.tabs([
            ui("🔬 KEGG", lang), ui("🔬 GO", lang), ui("🔬 GSEA", lang),
            ui("🔗 STRING", lang), ui("🔗 Correlation", lang),
            ui("🧫 TF Activity", lang), ui("🧫 Deconvolution", lang)
        ])

        _gene_set_filter_ids = ["all", "up", "down", "custom"]
        _gene_set_filter_labels = {
            "all": ui("All", lang),
            "up": ui("UP Only", lang),
            "down": ui("DOWN Only", lang),
            "custom": ui("Lasso Selected (Custom)", lang),
        }

        with nt1_k:
            st.subheader(ui("KEGG Pathway Enrichment", lang))
            with st.expander(ui("About KEGG enrichment", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
**KEGG (Kyoto Encyclopedia of Genes and Genomes)** は代謝経路・シグナル伝達経路を収録した代表的なデータベースです。  
選択した有意DEGリストをKEGG経路と照合し、**Enrichr (GSEApy)** を用いて過剰表現解析を行います。

- **Combined Score** = ln(*p*-value) × z-score（大きいほど有意）
- **Adjusted P-value** で補正済み
- Up/Down/All の方向で遺伝子セットを絞り込めます
""")
                else:
                    st.markdown(ui("""
**KEGG (Kyoto Encyclopedia of Genes and Genomes)** is a major database of metabolic and signaling pathways. Significant DEGs are tested for over-representation against KEGG pathway gene sets using **Enrichr (GSEApy)**.

- **Combined Score** = ln(p-value) × z-score (higher = more significant)
- **Adjusted P-value** is multiple-testing corrected
- Gene sets can be filtered by direction: Up / Down / All
""", lang))
            direction_k = st.selectbox(
                ui("Gene set", lang), _gene_set_filter_ids,
                format_func=_gene_set_filter_labels.get, key="k_dir"
            )
            if _n_sig_degs == 0:
                st.info("ℹ️ " + (ui("No significant DEGs found. Try decreasing 'log2FC threshold' (e.g. 0.5) or increasing 'padj threshold' (e.g. 0.1) in the sidebar and rerun.", lang, '有意なDEGが見つかりませんでした。左サイドバーの「log2FC 閾値」を小さく（例: 0.5）、「padj閾値」を大きく（例: 0.1）してから再実行してみてください。')))
            _kegg_disabled = (_deg_res_ctrl is None or _n_sig_degs == 0)
            if st.button(ui("Fetch Pathways", lang), type="primary", disabled=_kegg_disabled):
                st.session_state["enr_kegg"] = None            # a failed or empty fetch must not leave the previous table on screen
                try:
                    res_deg = st.session_state["deg_results"]
                    if direction_k == "up":
                        sig_genes = select_genes(res_deg, padj_t, lfc_t, "up")
                    elif direction_k == "down":
                        sig_genes = select_genes(res_deg, padj_t, lfc_t, "down")
                    elif direction_k == "custom":
                        sig_genes = st.session_state.get("custom_gene_list", [])
                    else:
                        sig_genes = select_genes(res_deg, padj_t, lfc_t, "all")

                    if not sig_genes:
                        st.warning(ui("No significant genes found for the selected direction.", lang))
                    else:
                        with st.status(ui("🎩 Running KEGG analysis...", lang)):
                            st.session_state["enr_kegg"] = run_overrepresentation(
                                sig_genes,
                                st.session_state["sp"]["gene_sets_kegg"],
                                active_counts_df().index.tolist(),
                            )
                        st.session_state["enr_kegg_direction"] = direction_k
                        log_analysis("KEGG Run", f"Direction: {direction_k}, Genes: {len(sig_genes)}")
                except Exception as e: st.error(ui("KEGG error: {error}", lang, error=e))
            
            if st.session_state["enr_kegg"] is not None:
                st.divider()
                k_c1, k_c2 = st.columns(2)
                with k_c1:
                    top_n_k = st.slider(t("top_n_paths", lang), 5, 50, 10, key="k_top_n")
                with k_c2:
                    pt_k = st.selectbox(t("plot_type", lang), ["bar", "dot"], format_func=lambda _i: t("bar_plot" if _i == "bar" else "dot_plot", lang), key="k_pt")
                
                df = st.session_state["enr_kegg"].head(top_n_k)
                _direction_k_label = _gene_set_filter_labels.get(st.session_state.get("enr_kegg_direction"), "")
                if pt_k == "bar":
                    fig = px.bar(df, x='Combined Score', y='Term', orientation='h', title=f"Top {top_n_k} KEGG ({_direction_k_label})",
                                 color='Adjusted P-value', color_continuous_scale=st.session_state.get("enr_cmap", "Viridis_r"), template=plotly_template)
                    fig.update_layout(yaxis={'categoryorder':'total ascending', 'title': ''}, font=dict(family=sel_font, size=fig_font_sz))
                else:
                    fig = plot_enrich_dot_plotly(df, f"Top {top_n_k} KEGG ({_direction_k_label})", plotly_template, sel_font, fig_font_sz)
                
                st.plotly_chart(fig, width="stretch", config=plotly_config)
                download_figure_html(fig, "kegg_plot", "dl_kegg_html", plotly_config)
                img = get_img_bytes(fig, img_format, img_dpi)
                if isinstance(img, bytes):
                    download_button(f"{t('dl_plot', lang)} ({img_format.upper()})", img, f"kegg_plot.{img_format}", key="dl_kegg_btn")
                else:
                    st.error(f"⚠️ {t('format', lang)}: {img_format.upper()} Error. Kaleido needs a restart.")
                
                st.write(ui("### KEGG Data Table (Top {count})", lang, count=top_n_k))
                st.dataframe(
                    df,
                    column_config={
                        "Adjusted P-value": st.column_config.NumberColumn("padj", format="%.2e"),
                        "P-value": st.column_config.NumberColumn("p-value", format="%.2e"),
                        "Odds Ratio": st.column_config.NumberColumn(format="%.2f"),
                        "Combined Score": st.column_config.NumberColumn(format="%.2f"),
                    },
                    width="stretch"
                )
        with nt1_g:
            st.subheader(ui("GO Biological Process", lang))
            with st.expander(ui("About GO enrichment", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
**GO (Gene Ontology) Biological Process** は遺伝子が関与する生物学的プロセスを階層的に分類したオントロジーです。  
**Enrichr (GSEApy)** を用いて過剰表現解析（ORA）を実行します。

- KEGGより粒度が細かく、細胞内シグナルや分子機能レベルの解釈に適しています
- 同様にCombined Score / Adjusted P-valueで評価
- Up/Down/All の方向でフィルタ可能
""")
                else:
                    st.markdown(ui("""
**GO (Gene Ontology) Biological Process** is a hierarchical ontology classifying the biological processes genes are involved in. Over-representation analysis (ORA) is performed using **Enrichr (GSEApy)**.

- Provides finer resolution than KEGG — well-suited for interpreting intracellular signaling and molecular functions
- Results are evaluated using Combined Score and Adjusted P-value
- Gene sets can be filtered by direction: Up / Down / All
""", lang))
            direction_g = st.selectbox(
                ui("Gene set", lang), _gene_set_filter_ids,
                format_func=_gene_set_filter_labels.get, key="g_dir"
            )
            if _n_sig_degs == 0:
                st.info("ℹ️ " + (ui("No significant DEGs found. Try decreasing 'log2FC threshold' (e.g. 0.5) or increasing 'padj threshold' (e.g. 0.1) in the sidebar and rerun.", lang, '有意なDEGが見つかりませんでした。左サイドバーの「log2FC 閾値」を小さく（例: 0.5）、「padj閾値」を大きく（例: 0.1）してから再実行してみてください。')))
            _go_disabled = (_deg_res_ctrl is None or _n_sig_degs == 0)
            if st.button(ui("Fetch GO Terms", lang), type="primary", disabled=_go_disabled):
                st.session_state["enr_go"] = None            # a failed or empty fetch must not leave the previous table on screen
                try:
                    res_deg = st.session_state["deg_results"]
                    if direction_g == "up":
                        sig_genes = select_genes(res_deg, padj_t, lfc_t, "up")
                    elif direction_g == "down":
                        sig_genes = select_genes(res_deg, padj_t, lfc_t, "down")
                    elif direction_g == "custom":
                        sig_genes = st.session_state.get("custom_gene_list", [])
                    else:
                        sig_genes = select_genes(res_deg, padj_t, lfc_t, "all")

                    if not sig_genes:
                        st.warning(ui("No significant genes found for the selected direction.", lang))
                    else:
                        with st.status(ui("🎩 Running GO analysis...", lang)):
                            st.session_state["enr_go"] = run_overrepresentation(
                                sig_genes,
                                st.session_state["sp"]["gene_sets_go"],
                                active_counts_df().index.tolist(),
                            )
                        st.session_state["enr_go_direction"] = direction_g
                        log_analysis("GO Run", f"Direction: {direction_g}, Genes: {len(sig_genes)}")
                except Exception as e: st.error(ui("GO error: {error}", lang, error=e))
            
            if st.session_state["enr_go"] is not None:
                st.divider()
                g_c1, g_c2 = st.columns(2)
                with g_c1:
                    top_n_g = st.slider(t("top_n_terms", lang), 5, 50, 10, key="g_top_n")
                with g_c2:
                    pt_g = st.selectbox(t("plot_type", lang), ["bar", "dot"], format_func=lambda _i: t("bar_plot" if _i == "bar" else "dot_plot", lang), key="g_pt")
                
                df = st.session_state["enr_go"].head(top_n_g)
                _direction_g_label = _gene_set_filter_labels.get(st.session_state.get("enr_go_direction"), "")
                if pt_g == "bar":
                    fig = px.bar(df, x='Combined Score', y='Term', orientation='h', title=f"Top {top_n_g} GO ({_direction_g_label})",
                                 color='Adjusted P-value', color_continuous_scale=st.session_state.get("enr_cmap", "Viridis_r"), template=plotly_template)
                    fig.update_layout(yaxis={'categoryorder':'total ascending', 'title': ''}, font=dict(family=sel_font, size=fig_font_sz))
                else:
                    fig = plot_enrich_dot_plotly(df, f"Top {top_n_g} GO ({_direction_g_label})", plotly_template, sel_font, fig_font_sz)
                
                st.plotly_chart(fig, width="stretch", config=plotly_config)
                download_figure_html(fig, "go_plot", "dl_go_html", plotly_config)
                img = get_img_bytes(fig, img_format, img_dpi)
                if isinstance(img, bytes):
                    download_button(f"{t('dl_plot', lang)} ({img_format.upper()})", img, f"go_plot.{img_format}", key="dl_go_btn")
                else:
                    st.error(f"⚠️ {t('format', lang)}: {img_format.upper()} Error. Kaleido needs a restart.")
                
                st.write(ui("### GO Data Table (Top {count})", lang, count=top_n_g))
                st.dataframe(df, width="stretch")
        with nt1_gsea:
            st.subheader(ui("Preranked GSEA", lang))
            with st.expander(ui("About GSEA", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
**Gene Set Enrichment Analysis (GSEA)** は、全遺伝子を −log10(p値) × sign(log2FC) でランク付けし、遺伝子セット内の遺伝子が上位または下位に集中しているかを評価します。  
ORA（過剰表現解析）とは異なり、閾値で切り捨てることなく全遺伝子を使用するため、微弱だが一貫したシグナルを検出できます。

- **NES (Normalized Enrichment Score)**: 正値＝上位ランク（up-regulated）、負値＝下位ランク（down-regulated）
- **FDR q-value**: ≤ 0.25 が一般的な有意閾値
- 本実装は **GSEApy prerank** を使用し、ランク指標には −log10(p値) × sign(log2FC) を採用（統計的有意性と効果量を両方反映）
""")
                else:
                    st.markdown(ui("""
**Gene Set Enrichment Analysis (GSEA)** ranks all genes by −log10(p-value) × sign(log2FC) and tests whether genes in a gene set are concentrated at the top or bottom of the ranking. Unlike ORA, no threshold cutoff is applied — all genes are used, enabling detection of weak but consistent signals.

- **NES (Normalized Enrichment Score)**: positive = enriched at top (up-regulated); negative = enriched at bottom (down-regulated)
- **FDR q-value**: ≤ 0.25 is the conventional significance threshold
- This implementation uses **GSEApy prerank** with KEGG gene sets, ranked by −log10(p-value) × sign(log2FC), reflecting both statistical significance and effect direction
""", lang))
            _gsea_disabled = _deg_res_ctrl is None
            if _gsea_disabled:
                st.warning("⚠️ " + (ui('Please run DEG analysis first.', lang, '先にDEG解析を実行してください。')))
            if st.button(ui("Calculate GSEA", lang), type="primary", disabled=_gsea_disabled):
                try:
                    import gseapy as gp
                    res_deg = st.session_state["deg_results"]
                    # ランクスコア: -log10(pvalue) × sign(log2FC)
                    # Wald statのみより統計的有意性と効果量を両方反映できる
                    res_deg_rank = res_deg.copy()
                    res_deg_rank['pvalue'] = res_deg_rank['pvalue'].replace(0, 1e-300).fillna(1.0)
                    res_deg_rank['log2FoldChange'] = res_deg_rank['log2FoldChange'].fillna(0.0)
                    res_deg_rank['score'] = (
                        -np.log10(res_deg_rank['pvalue']) * 
                        np.sign(res_deg_rank['log2FoldChange'])
                    )
                    rank = res_deg_rank[['score']].sort_values('score', ascending=False).reset_index()
                    rank.columns = ['gene_name', 'score']
                    if rank['score'].nunique() < 2:
                        # gseapy's Rust core panics (a BaseException that `except Exception` misses) on a constant ranking.
                        raise ValueError(ui("All genes have the same rank score (no usable p-values or log2FC), so GSEA cannot rank them.", lang,
                                            "全遺伝子のランクスコアが同じ（利用できるp値やlog2FCがない）ため、GSEAで順位付けできません。"))
                    
                    with st.status(ui("🎩 Running GSEA...", lang), expanded=True):
                        # prerank実行（詳細プロットのために結果オブジェクトを丸ごと保存）
                        pre_res = gp.prerank(
                            rnk=rank,
                            gene_sets=resolve_gene_set(st.session_state["sp"]["gene_sets_kegg"]),
                            outdir=None,
                        )
                        st.session_state["gsea_results"] = pre_res.res2d
                        st.session_state["gsea_object"] = pre_res
                    st.balloons()
                    st.rerun()
                except Exception as e:
                    st.error(ui("GSEA error: {error}", lang, error=e))
            
            if st.session_state["gsea_results"] is not None:
                st.divider()
                gs_c1, gs_c2 = st.columns(2)
                with gs_c1:
                    top_n_gs = st.slider(t("top_n_paths", lang), 5, 50, 10, key="gs_top_n")
                with gs_c2:
                    pt_gs = st.selectbox(t("plot_type", lang), ["bar", "dot"], format_func=lambda _i: t("bar_plot" if _i == "bar" else "dot_plot", lang), key="gs_pt")
                
                df = st.session_state["gsea_results"].head(top_n_gs)
                if pt_gs == "bar":
                    fig = plot_gsea_bar_plotly(df, f"Top {top_n_gs} GSEA Pathways (Bar)", plotly_template, sel_font, fig_font_sz)
                else:
                    fig = plot_gsea_dot_plotly(df, f"Top {top_n_gs} GSEA Pathways (Dot)", plotly_template, sel_font, fig_font_sz)
                
                st.plotly_chart(fig, width="stretch", config=plotly_config)
                download_figure_html(fig, "gsea_plot", "dl_gsea_html", plotly_config)
                img = get_img_bytes(fig, img_format, img_dpi)
                if isinstance(img, bytes):
                    download_button(f"{t('dl_plot', lang)} ({img_format.upper()})", img, f"gsea_plot.{img_format}", key="dl_gsea_btn")
                else:
                    st.error(f"⚠️ {t('format', lang)}: {img_format.upper()} Error. Kaleido needs a restart.")
                
                st.write(ui("### GSEA Data Table (Top {count})", lang, count=top_n_gs))
                st.dataframe(df, width="stretch")
                
        with nt2:
            st.subheader(t("tab_string", lang))
            _string_flavor_ids = ["confidence", "evidence", "actions"]
            _string_flavor_labels = {
                "confidence": ui("Confidence", lang),
                "evidence": ui("Evidence", lang),
                "actions": ui("Actions", lang),
            }
            string_flavor = st.radio(
                ui("Network Flavor", lang), _string_flavor_ids,
                format_func=_string_flavor_labels.get, horizontal=True, key="network_flavor_radio",
                help=ui("Confidence uses line width; Evidence colors links by evidence type.", lang)
            )
            with st.expander(ui("About STRING network", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
**STRING** は実験的・計算的に予測されたタンパク質間相互作用（PPI）を収録するデータベースです。  
有意DEGのうち上位最大30遺伝子を用いてインタラクションネットワークを取得・可視化します。

- エッジの太さが相互作用スコア（信頼度）を反映
- ネットワークは **STRING-db API** からリアルタイム取得（インターネット接続必須）
- 遺伝子名が HGNC シンボルであることを確認してください
""")
                else:
                    st.markdown(ui("""
**STRING** is a database of experimentally and computationally predicted protein-protein interactions (PPI). The top 30 significant DEGs are used to fetch and visualize an interaction network.

- Edge thickness reflects interaction confidence score
- The network is fetched in real time from the **STRING-db API** (internet connection required)
- Gene names must be in HGNC symbol format
""", lang))
            _string_disabled = (_deg_res_ctrl is None or _n_sig_degs == 0)
            if _string_disabled:
                st.info("ℹ️ " + (ui("No significant DEGs found. Try decreasing 'log2FC threshold' (e.g. 0.5) or increasing 'padj threshold' (e.g. 0.1) in the sidebar and rerun.", lang, '有意なDEGが見つかりませんでした。左サイドバーの「log2FC 閾値」を小さく（例: 0.5）、「padj閾値」を大きく（例: 0.1）してから再実行してみてください。')))
            st.info(ui("Fetching a network sends the gene list to string-db.org.", lang,
                       "ネットワーク取得時に遺伝子リストを string-db.org へ送信します。"))
            if st.button(t("string_run_btn", lang), disabled=_string_disabled):
                res_deg = st.session_state["deg_results"]
                # Use top DEGs for network
                sig_genes = select_genes(res_deg, padj_t, lfc_t, "all")
                if not sig_genes:
                    st.warning(ui("No significant genes for network construction.", lang))
                else:
                    with st.status(ui("🎩 Fetching network...", lang)):
                        _service_event = external_service_record("string-db.org", "gene list")
                        st.session_state["external_service_events"].append(_service_event)
                        img_s = get_string_network_img(sig_genes, st.session_state["sp"]["string_id"], flavor=string_flavor, event=_service_event)
                    if img_s:
                        st.image(img_s, caption="STRING Interaction Network (Top Genes)")
                        download_button(ui("📥 Download STRING Network Image", lang), img_s, "string_network.png", key="dl_string_btn")
                    else:
                        st.error(ui("Could not fetch STRING network. Check internet or species ID.", lang))
            st.warning(t("string_tip", lang))
        with nt3:
            st.subheader(ui("TF Activity Estimation", lang))

            with st.expander(ui("About TF Activity Estimation", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
転写因子（TF）の活性を遺伝子発現データから推定します。TFそのものの発現量ではなく、標的遺伝子群の発現パターンから間接的に活性を算出するため、発現変動が小さいTFも捕えられます。

**CollecTRI** は実験的に検証されたTF-標的遺伝子の相互作用を収録したデータベースです。エビデンスの質が高い一方、収録TF数は少ない傾向があります。

**DoRothEA** はconfidence levelによってフィルタリングできるデータベースです。Aが最も厳格で実験的証拠に基づき、B→C→Dの順に予測ベースの低信頼性インタラクションが含まれます。なお、マウスデータに対するDoRothEAのカバレッジはCollecTRIと比較して限定的です。結果のTF数が少ない場合はConfidence levelをABCまで広げることを検討してください。

**ULM（univariate linear model）** は各TFを独立に評価し、高速で解釈しやすい結果が得られます。  
**MLM（multivariate linear model）** は全TFを同時にモデル化し、TF間の共線性を考慮したより保守的な推定が可能です。

⚠️ **注意**: 出力されるのは各サンプルの**相対的な活性スコア**であり、群間の統計的有意差（p値）ではありません。群間の差を統計的に検定したい場合は、出力CSVのスコアを用いて別途t検定・Mann-Whitney検定などを実施してください。
""")
                else:
                    st.markdown(ui("""
Estimates transcription factor (TF) activity from gene expression data. Rather than using TF expression levels directly, activity is inferred from the expression patterns of target gene sets — enabling detection of TFs with small expression changes.

**CollecTRI** contains experimentally validated TF–target interactions. It offers high-confidence evidence but covers fewer TFs.

**DoRothEA** supports confidence-level filtering. Level A is the most stringent (experimental evidence only); B, C, and D progressively include lower-confidence, prediction-based interactions. Note: DoRothEA coverage for mouse data is limited compared to CollecTRI. If few TFs are returned, consider expanding the confidence level to ABC.

**ULM (univariate linear model)** evaluates each TF independently — fast and easy to interpret.  
**MLM (multivariate linear model)** models all TFs simultaneously, accounting for collinearity and producing more conservative estimates.

⚠️ **Note**: The output represents **relative activity scores** per sample, not statistical significance between groups (no p-values). To statistically test differences between groups, export the score CSV and perform t-tests or Mann-Whitney tests separately.
""", lang))

            # — Controls
            tf_c1, tf_c2, tf_c3 = st.columns(3)
            with tf_c1:
                method_sel     = st.selectbox(ui("Method", lang), ["ULM", "MLM"], key="tf_method")
            with tf_c2:
                dorothea_level_sel = st.selectbox(ui("DoRothEA confidence", lang), ["A", "AB", "ABC", "ABCD"], key="tf_dorothea_level")
            with tf_c3:
                min_targets    = st.slider(ui("Min. targets per TF", lang), 5, 30, 10, key="tf_min_n")
            
            if st.session_state.get("norm_method") in ["CPM", "TPM"]:
                st.caption(
                    ui("ℹ️ CPM/TPM data will be log(x+1) transformed before TF activity "
                    "estimation, as decoupleR requires log-scale input.", lang)
                )

            _n_total_samples = st.session_state["counts_df"].shape[1] if st.session_state.get("counts_df") is not None else 0
            _tf_disabled = _deg_res_ctrl is None
            if _n_total_samples < 6:
                st.warning("⚠️ " + (ui('Only {value_0} samples. TF Activity estimation recommends 6+ samples for reliable results.', lang, 'サンプル数が{value_0}件です。TF Activity推定は6サンプル以上を推奨します（結果が不安定になる場合があります）。', value_0=_n_total_samples)))
            if _tf_disabled:
                st.warning("⚠️ " + (ui('Please run DEG analysis first.', lang, '先にDEG解析を実行してください。')))
            if st.button(ui("Estimate TF Activity", lang), type="primary", disabled=_tf_disabled):
                for _stale_tf in ("tf_collectri", "tf_collectri_meta", "tf_dorothea"):
                    st.session_state[_stale_tf] = None            # a failed re-run must not leave the old method's results exportable
                st.session_state["tf_run_notes"] = []
                try:
                    sp_org   = st.session_state.get("sp", {}).get("org", "hsa")
                    organism = "human" if sp_org == "hsa" else "mouse"
                    _norm_method_tf = st.session_state.get("norm_method", "log1p")
                    _raw_norm = normalize_counts(st.session_state["counts_df"], _norm_method_tf, st.session_state.get("gene_lengths"))
                    # For TF activity, ensure log scale regardless of normalization choice
                    _tpm_computed = _norm_method_tf == "TPM" and not st.session_state.get("_tpm_fallback")
                    if _norm_method_tf == "CPM" or _tpm_computed:
                        norm_mat = np.log1p(_raw_norm).T
                    else:
                        norm_mat = _raw_norm.T  # log1p, VST and the TPM fallback are already log-scale

                    with st.status(ui("🎩 Estimating TF activity...", lang), expanded=True) as status:
                        # ── decoupler v2.x API ──────────────────────────────
                        st.write(ui("⏳ Step 1/3: Loading CollecTRI network...", lang))
                        net_collectri = load_collectri_network(organism)
                        
                        st.write(ui("⏳ Step 2/3: Loading DoRothEA network...", lang))
                        levels        = list(dorothea_level_sel)  # e.g. ['A','B']
                        net_dorothea  = load_dorothea_network(organism, levels=levels)

                        st.write(ui("🎩 Step 3/3: Calculating activities using {method} (this may take a few minutes)...",
                                    lang, method=method_sel))
                        acts_c, _, method_c = infer_tf_activity(
                            norm_mat, net_collectri, method_sel, min_targets
                        )
                        acts_d, _, method_d = infer_tf_activity(
                            norm_mat, net_dorothea, method_sel, min_targets
                        )
                        fallback_resources = [
                            name for name, actual in (("CollecTRI", method_c), ("DoRothEA", method_d))
                            if actual == "ULM fallback"
                        ]
                        if fallback_resources:
                            _fallback_note = ui(
                                "MLM could not uniquely estimate some TFs in {resources}; BRIM safely used ULM for those network results.",
                                lang,
                                resources=", ".join(fallback_resources),
                            )
                            st.warning(_fallback_note)
                            st.session_state["tf_run_notes"].append(_fallback_note)      # survives the st.rerun() below
                        
                        status.update(label="✅ TF Activity Estimation Complete!", state="complete", expanded=False)

                    st.session_state["tf_collectri"] = acts_c
                    # Run-time parameters for Level 2 provenance; the widgets above can change after the run.
                    st.session_state["tf_collectri_meta"] = {
                        "method_requested": method_sel, "method_used": method_c, "tmin": int(min_targets),
                        "normalization": _norm_method_tf, "organism": organism, "network": "collectri",
                    }
                    st.session_state["tf_dorothea"]  = acts_d

                    if acts_d.shape[1] < 5:
                        st.warning(
                            ui("DoRothEA returned fewer than 5 TFs for this dataset. "
                            "This is expected for mouse data — consider expanding the confidence level (e.g. ABC) "
                            "or using CollecTRI results as the primary reference.", lang)
                        )
                    log_analysis(
                        "TF Activity",
                        f"Requested method: {method_sel}, CollecTRI method: {method_c}, "
                        f"DoRothEA method: {method_d}, DoRothEA level: {dorothea_level_sel}, "
                        f"organism: {organism}",
                    )
                    st.rerun()
                except ImportError:
                    st.error(ui("`decoupler` is not installed. Run: `pip install decoupler`", lang))
                except Exception as e:
                    st.error(ui("TF activity error: {error}", lang, error=e))

            # — Results
            if st.session_state["tf_collectri"] is not None:
                for _tf_note in st.session_state.get("tf_run_notes") or []:
                    st.warning(_tf_note)
                acts_c = st.session_state["tf_collectri"]
                acts_d = st.session_state["tf_dorothea"]
                res_c_tab, res_d_tab, res_cons_tab, res_diff_tab = st.tabs(
                    [ui("CollecTRI", lang), ui("DoRothEA", lang), ui("Consensus", lang), ui("Group difference", lang, "群の差")]
                )

                with res_diff_tab:
                    _tf_contrast = st.session_state.get("rna_contrast") or {}
                    _tf_meta = st.session_state.get("metadata")
                    if not _tf_contrast or _tf_meta is None or "condition" not in _tf_meta.columns:
                        st.info(ui("Run the DEG analysis first. The two groups of that comparison are used here.", lang,
                                   "先にDEG解析を実行してください。ここではその比較の2群を使います。"))
                    else:
                        _ref_group, _test_group = _tf_contrast["reference"], _tf_contrast["test"]
                        _diff_network = st.radio(ui("TF network", lang, "TFネットワーク"), ["CollecTRI", "DoRothEA"],
                                                 horizontal=True, key="tf_diff_network")
                        try:
                            diff_df, _n_ref, _n_test = compare_tf_activity(
                                acts_c if _diff_network == "CollecTRI" else acts_d,
                                _tf_meta["condition"], _ref_group, _test_group,
                            )
                        except ValueError as _diff_error:
                            st.warning(ui("The group difference cannot be shown: {error}", lang,
                                          "群の差を表示できません: {error}", error=md_text(_diff_error)))
                        else:
                            st.caption(ui(
                                "Difference = mean activity in {test} (n={n_test}) minus mean activity in {reference} (n={n_ref}). "
                                "A positive value means higher in {test}. No statistical test is run, so there are no p-values.",
                                lang,
                                "差 = {test}（n={n_test}）の平均活性 − {reference}（n={n_ref}）の平均活性。"
                                "プラスは{test}で高いことを示します。統計検定はしていないため、p値はありません。",
                                test=md_text(_test_group), reference=md_text(_ref_group), n_test=_n_test, n_ref=_n_ref,
                            ))
                            if min(_n_ref, _n_test) < 3:
                                st.warning(ui(
                                    "A group has fewer than 3 samples. Use this ranking to pick candidates to check, "
                                    "not as evidence of a change.", lang,
                                    "3サンプル未満の群があります。この順位は変化の証拠ではなく、次に確かめる候補選びに使ってください。"))
                            if diff_df.empty:
                                st.info(ui("No TF has a usable score in both groups.", lang,
                                           "両方の群で値がそろうTFがありません。"))
                            else:
                                _top_diff = diff_df.head(20).sort_values("difference", ascending=False)
                                fig_diff = go.Figure(go.Bar(
                                    x=_top_diff["difference"], y=_top_diff["TF"], orientation="h",
                                    marker_color=["#b2182b" if value > 0 else "#2166ac" for value in _top_diff["difference"]],
                                ))
                                fig_diff.update_layout(
                                    template=plotly_template,
                                    title=(f"TF activity: {html_text(_test_group)} − {html_text(_ref_group)} "
                                           f"({_diff_network}, {len(_top_diff)} largest differences)"),
                                    xaxis_title="Difference in mean activity score",
                                    yaxis=dict(autorange="reversed", title="", type="category", dtick=1),    # name every bar
                                    font=dict(family=sel_font, size=fig_font_sz), width=fig_width, height=max(fig_height, 500),
                                )
                                st.plotly_chart(fig_diff, width="stretch", config=plotly_config)
                                download_figure_html(fig_diff, "tf_difference", "dl_tf_diff_html", plotly_config)
                                img_diff = get_img_bytes(fig_diff, img_format, img_dpi)
                                if isinstance(img_diff, bytes):
                                    download_button(ui("Download plot", lang), img_diff, f"tf_difference.{img_format}",
                                                    key="dl_tf_diff_btn")
                                st.dataframe(diff_df, width="stretch", hide_index=True)
                                _diff_export = diff_df.copy()
                                _diff_export.insert(1, "test_group", str(_test_group))
                                _diff_export.insert(2, "reference_group", str(_ref_group))
                                download_button(ui("Download CSV (group difference)", lang, "CSVをダウンロード（群の差）"),
                                                _diff_export.pipe(csv_safe).to_csv(index=False, lineterminator="\n"),
                                                f"tf_difference_{_diff_network.lower()}.csv", "text/csv", key="dl_tf_diff_csv")

                # Heatmap helper
                def _tf_heatmap(acts, title_str):
                    top_tfs = acts.abs().mean(axis=0).nlargest(20).index.tolist()
                    fig_tf  = px.imshow(
                        acts[top_tfs].T,
                        aspect="auto",
                        color_continuous_scale=st.session_state.get("hm_cmap", "RdBu_r"),
                        color_continuous_midpoint=0,
                        template=plotly_template,
                        title=title_str,
                        labels={"x": "Sample", "y": "TF", "color": "Activity score"},
                    )
                    fig_tf.update_layout(font=dict(family=sel_font, size=fig_font_sz), width=fig_width, height=max(fig_height, 500))
                    return fig_tf

                with res_c_tab:
                    st.caption(ui("{count} TFs estimated (CollecTRI)", lang, count=acts_c.shape[1]))
                    fig_c_tf = _tf_heatmap(acts_c, "TF Activity — CollecTRI (top 20 by mean |activity|)")
                    st.plotly_chart(fig_c_tf, width="stretch", config=plotly_config)
                    download_figure_html(fig_c_tf, "tf_collectri", "dl_ctr_html", plotly_config)
                    img_c_tf = get_img_bytes(fig_c_tf, img_format, img_dpi)
                    if img_c_tf:
                        download_button(ui("Download plot", lang), img_c_tf, f"tf_collectri.{img_format}", key="dl_ctr_btn")
                    download_button(ui("Download CSV (CollecTRI)", lang),
                                       acts_c.pipe(csv_safe).to_csv(lineterminator="\n"), "tf_collectri.csv", "text/csv", key="dl_ctr_csv")

                with res_d_tab:
                    st.caption(ui("{count} TFs estimated (DoRothEA)", lang, count=acts_d.shape[1]))
                    if acts_d.shape[1] < 5:
                        st.warning(ui("Too few TFs to display a meaningful heatmap. Try expanding the DoRothEA confidence level.", lang))
                    else:
                        fig_d_tf = _tf_heatmap(acts_d, "TF Activity — DoRothEA (top 20 by mean |activity|)")
                        st.plotly_chart(fig_d_tf, width="stretch", config=plotly_config)
                        download_figure_html(fig_d_tf, "tf_dorothea", "dl_dtr_html", plotly_config)
                        img_d_tf = get_img_bytes(fig_d_tf, img_format, img_dpi)
                        if img_d_tf:
                            download_button(ui("Download plot", lang), img_d_tf, f"tf_dorothea.{img_format}", key="dl_dor_btn")
                    download_button(ui("Download CSV (DoRothEA)", lang),
                                       acts_d.pipe(csv_safe).to_csv(lineterminator="\n"), "tf_dorothea.csv", "text/csv", key="dl_dor_csv")

                with res_cons_tab:
                    shared_tfs = sorted(set(acts_c.columns) & set(acts_d.columns))
                    if len(shared_tfs) < 3:
                        st.warning(
                            ui("Not enough shared TFs between CollecTRI and DoRothEA to generate a consensus plot. "
                            "This is common with mouse data and strict confidence levels.", lang)
                        )
                    else:
                        mean_c = acts_c[shared_tfs].mean(axis=0).rename("CollecTRI")
                        mean_d = acts_d[shared_tfs].mean(axis=0).rename("DoRothEA")
                        cons_df = pd.concat([mean_c, mean_d], axis=1).reset_index().rename(columns={"index": "TF"})

                        fig_scatter = px.scatter(
                            cons_df, x="CollecTRI", y="DoRothEA", hover_name="TF",
                            template=plotly_template,
                            title="Consensus: mean TF activity (CollecTRI vs DoRothEA)"
                        )
                        _rng = max(cons_df[["CollecTRI", "DoRothEA"]].abs().max().max(), 0.1)
                        fig_scatter.add_shape(type="line",
                            x0=-_rng, y0=-_rng, x1=_rng, y1=_rng,
                            line=dict(dash="dash", color="gray", width=1))
                        fig_scatter.update_layout(font=dict(family=sel_font, size=fig_font_sz))
                        st.plotly_chart(fig_scatter, width="stretch", config=plotly_config)

                        top_shared = cons_df.set_index("TF").abs().mean(axis=1).nlargest(20).index.tolist()
                        hm_data    = pd.concat([
                            acts_c[top_shared].T.rename(columns=lambda s: f"CTR|{s}"),
                            acts_d[top_shared].T.rename(columns=lambda s: f"DOR|{s}")
                        ], axis=1)
                        fig_cons_hm = px.imshow(
                            hm_data,
                            aspect="auto",
                            color_continuous_scale="RdBu_r",
                            color_continuous_midpoint=0,
                            template=plotly_template,
                            title="Shared TF activity — CollecTRI (CTR|) vs DoRothEA (DOR|)"
                        )
                        fig_cons_hm.update_layout(font=dict(family=sel_font, size=fig_font_sz), width=fig_width, height=max(fig_height, 500))
                        st.plotly_chart(fig_cons_hm, width="stretch", config=plotly_config)
                        img_cons = get_img_bytes(fig_cons_hm, img_format, img_dpi)
                        if img_cons:
                            download_button(ui("Download consensus heatmap", lang), img_cons,
                                               f"tf_consensus.{img_format}", key="dl_cons_btn")
        with nt4:
            st.subheader(ui("Cell-type Scoring / Deconvolution", lang))
            with st.expander(ui("About Cell-type Scoring", lang), expanded=False):
                if _is_jp:
                    st.markdown("""
バルクRNA-seqデータから各サンプルの細胞型シグナルを推定します。

**利用可能な参照行列:**
- **mMCP-counter**: マウスデータ専用。マーカー遺伝子の中央値スコアを使用（回帰なし）。引用: Petitprez et al., Genome Medicine (2020)
- **LM22 / カスタムCSV**: LM22（Newman et al. 2015）など検証済みの発現量行列をCSVでアップロード。Nu-SVRによる混合比推定を行います。行=遺伝子、列=細胞型の形式で用意してください。
- **外部参照（references/フォルダ）**: アプリと同じディレクトリの `references/` フォルダに置いたCSVファイルを自動的に読み込みます。

⚠️ **注意**: Nu-SVRによる推定は「バルク発現量 ＝ 各細胞型の発現量 × 細胞割合の線形和」を前提とします。この前提が成立する**検証済みの発現量行列（LM22等）**を使用してください。マーカーリストのみから作成した参照行列では数学的前提が成立しません。

本実装は統計的信頼性（permutationによるp値）を推定しません。結果の解釈には注意してください。
""")
                else:
                    st.markdown(ui("""
Estimates cell-type signals for each sample from bulk RNA-seq data.

**Available reference matrices:**
- **mMCP-counter**: Designed for mouse data. Uses median marker gene scores (no regression). Citation: Petitprez et al., Genome Medicine (2020)
- **LM22 / Custom CSV**: Upload a validated expression matrix such as LM22 (Newman et al. 2015). Nu-SVR is used to estimate cell-type fractions. Format: rows = genes, columns = cell types.
- **External references (references/ folder)**: CSV files placed in the `references/` directory alongside the app are automatically loaded.

⚠️ **Important**: Nu-SVR assumes a linear mixture model: bulk expression = Σ (cell-type expression × fraction). Only use **validated expression matrices (e.g. LM22)** that satisfy this assumption. Reference matrices constructed from marker lists alone do not satisfy this mathematical prerequisite.

This implementation does not estimate statistical confidence (no permutation-based p-values).
""", lang))

            # — Controls
            _external_ref_options = [f"📁 {k}" for k in _EXTERNAL_REFS.keys()]
            _all_ref_options = (
                ["mMCP-counter (Mouse recommended 🐭)"]
                + _external_ref_options
                + ["Upload LM22 or custom CSV"]
            )
            ref_choice = st.radio(
                ui("Reference matrix", lang),
                _all_ref_options,
                key="decon_ref_choice"
            )
            normalize = st.checkbox(ui("Normalize fractions to sum to 1 per sample", lang), value=True, key="decon_norm")

            # 読み込み失敗した外部参照ファイルがあれば警告表示
            if _FAILED_REFS:
                for _fname, _ferr in _FAILED_REFS:
                    st.warning(
                        ui('⚠️ Failed to load external reference: `{value_0}.csv` — {value_1}', lang, '⚠️ 外部参照ファイルの読み込みに失敗しました: `{value_0}.csv` — {value_1}', value_0=_fname, value_1=_ferr)
                    )

            ref_df_upload = None
            if ref_choice == "Upload LM22 or custom CSV":
                up_ref = st.file_uploader(ui("Reference CSV (rows=genes, columns=cell types)", lang),
                                          type=["csv"], key="decon_ref_upload")
                if up_ref is not None:
                    try:
                        ref_df_upload = pd.read_csv(up_ref, index_col=0)
                    except (ValueError, pd.errors.ParserError) as _ref_error:
                        st.error(friendly_file_error(_ref_error, lang) or ui("Invalid reference file: {error}", lang, error=_ref_error))
                        raise TabHalt

            _n_total_samples = st.session_state["counts_df"].shape[1] if st.session_state.get("counts_df") is not None else 0
            _decon_disabled = st.session_state.get("counts_df") is None
            if _n_total_samples < 6:
                st.warning("⚠️ " + (ui('Only {value_0} samples. Deconvolution recommends 6+ samples for reliable cell type estimation.', lang, 'サンプル数が{value_0}件です。デコンボリューションは6サンプル以上を推奨します（サンプル数が少ないと細胞型推定の精度が低下します）。', value_0=_n_total_samples)))
            if st.button(ui("Deconvolve", lang), type="primary", disabled=_decon_disabled):
                try:
                    from sklearn.svm import NuSVR

                    # Build or load reference DataFrame
                    ref_dict = None
                    is_builtin = False
                    if ref_choice == "mMCP-counter (Mouse recommended 🐭)":
                        # mMCP-counter: マーカー遺伝子の中央値スコアで計算
                        st.info(ui("🐭 mMCP-counter is designed for mouse data. Gene names must be in 'Cd8a' format. Output is abundance score, not fraction. Citation: Petitprez et al., Genome Medicine (2020)", lang, '🐭 mMCP-counter はマウスデータ専用です。遺伝子名が Cd8a 形式（先頭大文字）である必要があります。出力は割合ではなく存在量スコアです。引用: Petitprez et al., Genome Medicine (2020)'))
                        counts_decon = st.session_state["counts_df"].copy()
                        lib_sizes = counts_decon.sum(axis=0)
                        expr_data = np.log1p(counts_decon.div(lib_sizes, axis=1) * 1e6)
                        scores = {}
                        for cell_type, markers in MMCP_COUNTER_MARKERS.items():
                            available = [g for g in markers if g in expr_data.index]
                            if len(available) >= 2:
                                scores[cell_type] = expr_data.loc[available].median(axis=0)
                            else:
                                scores[cell_type] = np.nan
                        ciber_df = pd.DataFrame(scores, index=counts_decon.columns)
                        _unscored = [c for c in ciber_df.columns if ciber_df[c].isna().all()]
                        ciber_df = ciber_df.drop(columns=_unscored)
                        if ciber_df.shape[1] == 0:
                            st.session_state["ciber_results"] = None
                            st.error(ui("No cell type could be scored: fewer than 2 marker genes matched for every cell type. "
                                        "Check that gene names are mouse symbols such as 'Cd8a'.", lang))
                            raise TabHalt
                        st.session_state["decon_unscored"] = _unscored
                        st.session_state["decon_result_ref"] = ref_choice
                        st.session_state["ciber_results"] = ciber_df
                        log_analysis("Deconvolution", "Reference: mMCP-counter (mouse)")
                        st.rerun()

                    elif ref_choice.startswith("📁 "):
                        _ext_key = ref_choice[2:].strip()
                        if _ext_key in _EXTERNAL_REFS:
                            ref_df_used = _EXTERNAL_REFS[_ext_key].copy()
                            ref_df_used.index = ref_df_used.index.str.strip()
                            is_builtin = False
                            st.info(ui("📁 External reference loaded: {name} ({genes} genes × {cell_types} cell types)",
                                       lang, name=_ext_key, genes=ref_df_used.shape[0],
                                       cell_types=ref_df_used.shape[1]))
                        else:
                            st.error(ui("Reference file not found: {name}", lang, name=_ext_key))
                            raise TabHalt


                    else:
                        if ref_df_upload is None:
                            st.error(ui("Please upload a reference CSV first.", lang))
                            raise TabHalt
                        ref_df_upload.index = ref_df_upload.index.str.strip()
                        ref_df_used = ref_df_upload.astype(float)


                                        
                    # 堅牢な共通遺伝子抽出
                    counts_decon = st.session_state["counts_df"].copy()
                    counts_decon.index = counts_decon.index.str.strip()
                    ref_df_used.index = ref_df_used.index.str.strip()
                    ref_df_used = ref_df_used[~ref_df_used.index.duplicated(keep="first")]   # a repeated reference gene breaks the fit
                    
                    common_genes = counts_decon.index.intersection(ref_df_used.index)
                    
                    if len(common_genes) < 5:
                        st.error("⛔ " + (ui("Only {value_0} genes match the reference. Ensure gene names are in 'CD8A' format for human or 'Cd8a' for mouse.", lang, 'リファレンスと一致する遺伝子が {value_0} 件しかありません。マウスデータなら「Cd8a」、ヒトデータなら「CD8A」形式の遺伝子名になっているか確認してください。', value_0=len(common_genes))))
                    else:
                        X = ref_df_used.loc[common_genes].values.astype(float)
                        results = {}

                        # Normalize to log-CPM for deconvolution input to reduce library size bias
                        lib_sizes = counts_decon.sum(axis=0)
                        counts_norm_decon = counts_decon.div(lib_sizes, axis=1) * 1e6

                        with st.status(ui("🎩 Running deconvolution ({count} samples)...", lang,
                                          count=len(counts_decon.columns))):
                            for sample in counts_decon.columns:
                                y = counts_norm_decon.loc[common_genes, sample].values.astype(float)
                                svr = NuSVR(kernel="linear", nu=0.5)
                                svr.fit(X, y)
                                coefs = np.maximum(svr.coef_[0], 0)
                                if normalize and coefs.sum() > 0:
                                    coefs = coefs / coefs.sum()
                                results[sample] = coefs

                        ciber_df = pd.DataFrame(results, index=ref_df_used.columns).T
                        st.session_state["decon_unscored"] = []
                        st.session_state["decon_result_ref"] = ref_choice
                        st.session_state["ciber_results"] = ciber_df
                        log_analysis("Deconvolution",
                                     f"Reference: {ref_choice}, genes overlap: {len(common_genes)}, normalize: {normalize}")
                        st.rerun()

                except Exception as e:
                    st.error(ui("Deconvolution error: {error}", lang, error=e))

            # — Results
            if st.session_state["ciber_results"] is not None:
                ciber_df = st.session_state["ciber_results"]
                _is_builtin_res = st.session_state.get("decon_result_ref", st.session_state.get("decon_ref_choice", "")).startswith("mMCP")
                if st.session_state.get("decon_unscored"):
                    st.warning(ui("Cell types not scored (fewer than 2 marker genes found in your data): {names}", lang,
                                  names=", ".join(map(str, st.session_state["decon_unscored"]))))
                _res_label = "Relative scores" if _is_builtin_res else "Estimated fractions"
                st.caption(ui("{label} for {samples} samples, {cell_types} cell types", lang,
                              label=_res_label, samples=ciber_df.shape[0], cell_types=ciber_df.shape[1]))

                # Attach condition info for coloring
                meta_dc = st.session_state.get("metadata")
                if meta_dc is not None:
                    ciber_plot = ciber_df.copy()
                    ciber_plot.index.name = "Sample"
                    ciber_plot = ciber_plot.reset_index().melt(id_vars="Sample",
                                                                var_name="Cell type",
                                                                value_name="Value")
                    _viz_title = "Immune cell score" if _is_builtin_res else "Cell-type abundance"
                    _y_axis_label = "Score" if _is_builtin_res else "Fraction"
                    
                    fig_decon = px.bar(
                        ciber_plot, x="Sample", y="Value", color="Cell type",
                        barmode="group" if _is_builtin_res else "stack",
                        template=plotly_template,
                        title=_viz_title,
                        labels={"Value": _y_axis_label}
                    )
                    fig_decon.update_layout(font=dict(family=sel_font, size=fig_font_sz),
                                            width=fig_width, height=fig_height,
                                            xaxis_tickangle=-40)
                    st.plotly_chart(fig_decon, width="stretch", config=plotly_config)
                    img_dc = get_img_bytes(fig_decon, img_format, img_dpi)
                    if img_dc:
                        download_button(ui("Download plot", lang), img_dc,
                                           f"celltype_viz.{img_format}", key="dl_dc_btn")

                _dl_label = "Download CSV (scores)" if _is_builtin_res else "Download CSV (fractions)"
                _dl_filename = "deconvolution_scores.csv" if _is_builtin_res else "deconvolution_fractions.csv"
                download_button(_dl_label,
                                   ciber_df.pipe(csv_safe).to_csv(lineterminator="\n"), _dl_filename,
                                   "text/csv", key="dl_dc_csv")
                st.dataframe(
                    ciber_df,
                    column_config={col: st.column_config.NumberColumn(format="%.3f") for col in ciber_df.columns},
                    width="stretch"
                )
        with nt_corr:
            if st.session_state.get("counts_df") is None:
                if st.session_state.get("lang_display", "日本語") == "日本語":
                    st.info("💡 **データがありません**\n\nまず **アップロード** タブでデータをアップロードしてください。")
                else:
                    st.info(ui("💡 **No data available**\n\nPlease upload data in the **Upload** tab first.", lang))
            else:
                st.subheader(ui('🔗 Gene Correlation Analysis', lang, '🔗 Gene Correlation Analysis'))
                with st.expander(ui("About Gene Correlation Analysis", lang), expanded=False):
                    if _is_jp:
                        st.markdown("""
2つの遺伝子の発現量の相関を散布図で可視化します。Pearson・Spearman相関係数とp値を表示します。

**推奨正規化方法:** log1p または VST
- **log1p**: 可視化や探索的解析に使いやすい簡便法です
- **VST**: 分散が安定しやすく、相関解析やPCAで有用なことがあります。適切性はサンプル数, 外れ値, バッチ効果, 研究目的に依存します
""")
                    else:
                        st.markdown(ui("""
Visualize the correlation between two genes as a scatter plot. Displays Pearson and Spearman correlation coefficients with p-values.

**Recommended normalization:** log1p or VST
- **log1p**: a simple and convenient choice for visualization and exploratory analysis
- **VST**: often useful for correlation analysis and PCA because variance is more stable, but suitability depends on sample size, outliers, batch effects, and study design
""", lang))

                _norm_corr = normalize_counts(st.session_state["counts_df"], st.session_state.get("norm_method", "log1p"), st.session_state.get("gene_lengths"))
                _all_genes_corr = sorted(_norm_corr.index.tolist())
                _cc1, _cc2 = st.columns(2)
                _gene_a = _cc1.selectbox(ui("Gene A", lang), _all_genes_corr, key="corr_gene_a")
                _gene_b = _cc2.selectbox(ui("Gene B", lang), _all_genes_corr, index=min(1, len(_all_genes_corr)-1), key="corr_gene_b")
                _corr_method = st.radio(ui("Correlation method", lang), ["Pearson", "Spearman"], horizontal=True, key="corr_method")

                _n_total_samples = st.session_state["counts_df"].shape[1] if st.session_state.get("counts_df") is not None else 0
                if _n_total_samples < 6:
                    st.warning("⚠️ " + (ui('Only {value_0} samples. Correlation analysis recommends 6+ samples (10+ samples are often preferable for more stable estimates). Results may be unreliable with fewer samples.', lang, 'サンプル数が{value_0}件です。相関解析は6サンプル以上を推奨します（6未満では相関係数・p値の信頼性が低下します。安定した推定には10サンプル以上が望ましいです）。', value_0=_n_total_samples)))
                if _gene_a != _gene_b and _gene_a in _norm_corr.index and _gene_b in _norm_corr.index:
                    _expr_a = _norm_corr.loc[_gene_a]
                    _expr_b = _norm_corr.loc[_gene_b]
                    _corr_df = pd.DataFrame({
                        "Sample": _norm_corr.columns,
                        _gene_a: _expr_a.values,
                        _gene_b: _expr_b.values,
                    })
                    if st.session_state.get("metadata") is not None:
                        _corr_df["condition"] = _corr_df["Sample"].map(st.session_state["metadata"]["condition"])
                        _color_col = "condition"
                    else:
                        _color_col = None

                    if _expr_a.nunique(dropna=True) < 2 or _expr_b.nunique(dropna=True) < 2:
                        _r, _p = np.nan, np.nan
                        st.warning(ui("Correlation is undefined because at least one selected gene has constant expression.", lang))
                    elif _corr_method == "Pearson":
                        _r, _p = stats.pearsonr(_expr_a, _expr_b)
                    else:
                        _r, _p = stats.spearmanr(_expr_a, _expr_b)

                    _corr_defined = bool(np.isfinite(_r) and np.isfinite(_p))
                    _corr_title_stat = f"{_corr_method} r = {_r:.3f}, p = {_p:.2e}" if _corr_defined else f"{_corr_method} r = n/a"
                    _fig_corr = px.scatter(
                        _corr_df, x=_gene_a, y=_gene_b,
                        color=_color_col,
                        hover_data=["Sample"],
                        template=plotly_template,
                        title=f"{_gene_a} vs {_gene_b}  |  {_corr_title_stat}"
                    )
                    _fig_corr.update_layout(font=dict(family=sel_font, size=fig_font_sz), width=fig_width, height=fig_height)
                    st.plotly_chart(_fig_corr, width="stretch", config=plotly_config)

                    _rc1, _rc2, _rc3 = st.columns(3)
                    _rc1.metric(f"{_corr_method} r", f"{_r:.4f}" if _corr_defined else "n/a")
                    _rc2.metric(ui("p-value", lang), f"{_p:.2e}" if _corr_defined else "n/a")
                    _rc3.metric(ui("Significant", lang), ("Yes ✅" if _p < 0.05 else "No ❌") if _corr_defined else "n/a")

                    _img_corr = get_img_bytes(_fig_corr, img_format, img_dpi)
                    _corr_file_stem = re.sub(r"[^\w.\-]+", "_", f"correlation_{_gene_a}_{_gene_b}")[:120]
                    if _img_corr:
                        download_button(ui("📥 Download ({format})", lang, format=img_format.upper()),
                                           _img_corr, f"{_corr_file_stem}.{img_format}", key="dl_corr_btn")
                else:
                    st.info(ui('Please select two different genes for Gene A and Gene B.', lang, 'Gene A と Gene B に異なる遺伝子を選択してください。/ Please select two different genes.'))

# TAB 5: META-ANALYSIS
with tab_meta, tab_guard():
    _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"
    _batch = st.session_state.get("batch_deg_results", {})
    _batch_provenance = st.session_state.get("batch_deg_provenance", {})
    _meta_block_reason = None
    if len(_batch) >= 2:
        _provenance_values = [_batch_provenance.get(name) for name in _batch]
        if any(study is None for study in _provenance_values):
            _meta_block_reason = ui("Study provenance is missing: meta-analysis combines contrasts from independent studies, "
                                    "so load the data in Multiple Studies mode and run Batch DEG there.", lang)
        elif len(set(_provenance_values)) != len(_provenance_values):
            _meta_block_reason = ui("Meta-analysis requires one contrast per independent study. Select only one contrast from each study and rerun Batch DEG.", lang)
    
    _n_studies_meta   = len(st.session_state.get("multi_study_names", []))
    _n_contrasts_meta = len(st.session_state.get("batch_deg_results", {}))

    if _meta_block_reason is not None:
        st.error(_meta_block_reason)
    elif len(_batch) < 2:
        st.info(
            ui('💡 Please run 2 or more contrasts in the DEG tab first', lang, '💡 DEGタブで2つ以上のコントラストを一括実行してください')
        )
    else:
        _contrast_names = list(_batch.keys())
        _n_contrasts = len(_contrast_names)
        padj_t  = st.session_state.get("padj_t",  0.05)
        lfc_t   = st.session_state.get("lfc_t",   1.0)

        # ---- 2-2. LFC/padj integrated matrices ----
        _lfc_frames  = []
        _padj_frames = []
        _pval_frames = []
        for _cn, _rd in _batch.items():
            _lfc_col = _rd["log2FoldChange"]
            if "lfc_is_na" in _rd:      # an untested gene carries a placeholder LFC of 0; it is not a measured zero
                _lfc_col = _lfc_col.mask(_rd["lfc_is_na"].astype(bool))
            _lfc_frames.append(_lfc_col.rename(_cn).to_frame())
            _padj_frames.append(_rd[["padj"]].rename(columns={"padj": _cn}))
            _pval_frames.append(_rd[["pvalue"]].rename(columns={"pvalue": _cn}))
        _lfc_mat  = pd.concat(_lfc_frames,  axis=1, join="outer")
        _padj_mat = pd.concat(_padj_frames, axis=1, join="outer")
        _pval_mat = pd.concat(_pval_frames, axis=1, join="outer")

        # ---- 2-2.1 Calculate Meta-p (Fisher's method) ----
        _n_studies = len(set(_batch_provenance[name] for name in _contrast_names))
        _flipped = opposite_orientation_contrasts(_contrast_names)
        if _flipped:
            st.warning(ui("Some contrasts compare the same two groups in opposite directions ({names}). Their log2 fold changes have opposite signs, so genes can be dropped as direction-inconsistent. Re-assign the group order of one study so that all contrasts use the same reference.", lang,
                          "同じ2群が逆向きで比較されているコントラストがあります（{names}）。log2FCの符号が逆になり、方向不一致として除外される遺伝子が出ます。全コントラストで基準群が揃うように、いずれかのStudyの群の順序を入れ替えてください。",
                          names=", ".join(_flipped)))
        _min_studies = max(2, min(_n_studies, 2))
        
        # 最低_min_studies以上のスタディで検出された遺伝子のみ統合
        _detected_in_n = _pval_mat.notna().sum(axis=1)
        # LFC方向の一貫性チェック
        # Vectorised over genes (a row-wise apply took ~30 s at 60,000 genes x 6 contrasts on every rerun).
        _signs = np.sign(_lfc_mat.reindex(_pval_mat.index))
        _direction_consistent = (_signs.max(axis=1) == _signs.min(axis=1)) | (_signs.notna().sum(axis=1) < 2)
        _p_count = _pval_mat.notna().sum(axis=1)
        _fisher_stat = -2.0 * np.log(_pval_mat.clip(lower=np.finfo(float).tiny)).sum(axis=1, skipna=True)
        _integrated_p = pd.Series(stats.chi2.sf(_fisher_stat, 2 * _p_count.clip(lower=1)), index=_pval_mat.index)
        _integrated_p[_p_count < 2] = np.nan

        # BH補正は実際に統合した遺伝子（統合p値があり、検出スタディ数が足りる遺伝子）だけを母数にする
        _meta_padj_series = bh_over_combined(_integrated_p, _detected_in_n >= _min_studies)

        # 補正後に生物学的フィルタを適用
        # 方向が一致しない遺伝子・検出スタディ数が不足する遺伝子はNaNに設定
        _meta_padj_series[~_direction_consistent] = np.nan
        _meta_padj_series[_detected_in_n < _min_studies] = np.nan

        _padj_mat['meta_padj'] = _meta_padj_series.values

        # ---- 2-3. Filtering UI ----
        st.header(ui('🔬 Meta-Analysis', lang, '🔬 メタ解析（複数コントラスト統合）'))
        st.warning(
            ui("⚠️ **Statistical note**: Fisher's method for combining p-values requires that each contrast is **statistically independent**. Combining contrasts that share a common control group within the same study (e.g., Drug A vs Control and Drug B vs Control) violates this independence assumption and inflates false positives. **Use only across independent studies.**", lang, '⚠️ **統計的注意**: Fisher法によるp値統合は、各コントラストのp値が**統計的に独立**であることを前提とします。同一Study内で共通のコントロール群を持つコントラスト（例：Drug A vs Control と Drug B vs Control）を統合すると、独立性の前提が破綻し偽陽性が増加します。**独立した別々のStudy間でのみ使用してください。**')
        )
        _mc1, _mc2, _mc3 = st.columns(3)
        with _mc1:
            _meta_dir_ids = ["up", "down", "both"]
            _meta_dir_labels = {
                "up": ui("Up", lang),
                "down": ui("Down", lang),
                "both": ui("Both", lang),
            }
            _meta_dir = st.radio(
                ui('Direction', lang, '方向フィルター'),
                _meta_dir_ids, format_func=_meta_dir_labels.get,
                index=2, horizontal=True, key="meta_dir"
            )
        with _mc2:
            _meta_min_n = st.slider(
                ui('Min contrasts (significant)', lang, '有意コントラスト数（最少）'),
                1, _n_contrasts, min(2, _n_contrasts), key="meta_min_n"
            )
        with _mc3:
            if _n_studies == 2:
                _min_studies_ui = 2
                st.metric(ui('Min. studies detected', lang, '最低検出スタディ数'), 2)
            else:
                _min_studies_ui = st.slider(
                    ui('Min. studies detected', lang, '最低検出スタディ数'),
                    min_value=2,
                    max_value=_n_studies,
                    value=min(2, _n_studies),
                    key="meta_min_studies"
                )
            _meta_padj_t = st.number_input(
                ui('Meta padj threshold', lang, '統合p値の閾値'),
                0.0, 1.0, 0.05, 0.005, key="meta_padj_t"
            )
            _meta_run = st.button(ui('Plot', lang, 'プロット'), key="meta_plot_btn", type="primary", width="stretch")
        
        # 母数は統合した遺伝子のみ（検出スタディ数の条件を含む）
        _meta_padj_ui_series = bh_over_combined(_integrated_p, _detected_in_n >= _min_studies_ui)

        # 補正後に方向不一致・min_studies_uiの条件でNaN化（フィルタは補正後）
        _meta_padj_ui_series[~_direction_consistent] = np.nan
        _meta_padj_ui_series[_detected_in_n < _min_studies_ui] = np.nan

        _padj_mat['meta_padj'] = _meta_padj_ui_series.values

        # Download full LFC matrix (unfiltered) containing meta_padj
        _export_meta = pd.concat([_lfc_mat, _padj_mat[['meta_padj']]], axis=1)
        st.session_state["lfc_meta_matrix"] = _export_meta.copy()
        download_button(
            ui('📥 Download LFC Matrix CSV', lang, '📥 LFC統合マトリクス CSV'),
            _export_meta.pipe(csv_safe).to_csv(lineterminator="\n"),
            "lfc_integrated_matrix.csv",
            key="meta_dl_lfc"
        )

        if _meta_run:
            # ---- 2-4. Filter ----
            _sig_bool = pd.DataFrame(index=_padj_mat.index)
            for _cn in _contrast_names:
                _p  = _padj_mat[_cn].fillna(1.0)
                _lf = _lfc_mat[_cn].fillna(0.0)
                _up_c, _down_c = direction_masks(_lf, _p, padj_t, lfc_t)
                _sig_bool[_cn] = _up_c if _meta_dir == "up" else _down_c if _meta_dir == "down" else (_up_c | _down_c)

            _n_sig = _sig_bool.sum(axis=1)
            # 統合p値の条件を追加
            _is_meta_sig = _padj_mat['meta_padj'].fillna(1.0) < _meta_padj_t
            _keep  = _n_sig[(_n_sig >= _meta_min_n) & _is_meta_sig].index

            if len(_keep) == 0:
                st.warning(
                    ui('No genes met the specified criteria.', lang, '指定された条件で有意な遺伝子が見つかりませんでした。')
                )
            else:
                _lfc_filt = _lfc_mat.loc[_keep]

                # ---- 2-5. LFC Heatmap ----
                _heat_h = max(400, len(_keep) * 18)
                _fig_heat = go.Figure(go.Heatmap(
                    z=_lfc_filt.values.tolist(),
                    x=_lfc_filt.columns.tolist(),
                    y=_lfc_filt.index.tolist(),
                    colorscale="RdBu_r",
                    zmid=0,
                    connectgaps=False,
                ))
                _fig_heat.update_layout(
                    title=(ui('🔥 LFC Integrated Heatmap', lang, '🔥 LFC統合ヒートマップ')),
                    height=_heat_h,
                    yaxis={"tickfont": {"size": 9}},
                    xaxis_title="Contrast",
                    yaxis_title="Gene",
                    font=dict(family=sel_font, size=fig_font_sz),
                    template=plotly_template,
                )
                st.plotly_chart(_fig_heat, width="stretch")

                # ---- 2-6. Venn / UpSet (自動切替) ----
                st.divider()
                _deg_sets = {
                    _cn: set(_sig_bool.loc[_keep][_sig_bool.loc[_keep][_cn]].index)
                    for _cn in _contrast_names
                }
                _dir_label = _meta_dir_labels[_meta_dir]

                if _n_contrasts <= 3:
                    _plot_mode_meta = "Venn"
                    st.caption("💡 " + (ui('≤3 contrasts → showing Venn diagram.', lang, 'コントラスト数が3以下のためVenn図を表示します。')))
                else:
                    _plot_mode_meta = "UpSet"
                    st.caption("💡 " + (ui('≥4 contrasts → showing UpSet plot.', lang, 'コントラスト数が4以上のためUpSet図を表示します。')))

                if not _deg_sets or all(len(v) == 0 for v in _deg_sets.values()):
                    st.warning(ui('No DEGs found with current thresholds.', lang, '現在の閾値ではDEGが見つかりませんでした。')) # A-11
                else:
                    if _plot_mode_meta == "Venn":
                        # Venn
                        try:
                            import matplotlib_venn
                            _fig_v, _ax_v = plt.subplots(figsize=(7, 5))
                            _sets_list = [_deg_sets[c] for c in _contrast_names]
                            if _n_contrasts == 2:
                                matplotlib_venn.venn2(_sets_list, set_labels=_contrast_names, ax=_ax_v)
                            else:
                                matplotlib_venn.venn3(_sets_list, set_labels=_contrast_names, ax=_ax_v)
                            _ax_v.set_title(f"Venn — {_dir_label}")
                            st.pyplot(_fig_v)
                            plt.close(_fig_v)
                        except ImportError:
                            st.error("pip install matplotlib-venn が必要です / Please run: pip install matplotlib-venn")
                    else:
                        # UpSet
                        try:
                            _all_g = sorted(set.union(*_deg_sets.values()))
                            _membs = [
                                [_cn for _cn in _contrast_names if _g in _deg_sets[_cn]]
                                for _g in _all_g
                            ]
                            _membs = [m for m in _membs if m]
                            if _membs:
                                _fig_up = draw_upset_figure(_membs, figsize=(14, 6))
                                if _fig_up is None:
                                    st.info(ui('UpSet needs at least two groups that contain DEGs.', lang, 'UpSetプロットには、DEGを含むグループが2つ以上必要です。'))
                                else:
                                    _fig_up.suptitle(f"UpSet — {_dir_label}", y=1.02)
                                    st.pyplot(_fig_up)
                                    plt.close(_fig_up)
                        except ImportError:
                            st.error("pip install upsetplot が必要です / Please run: pip install upsetplot")

# TAB 6: EXPORT
with tab_export:
    if (st.session_state["deg_results"] is not None or st.session_state.get("atac_results") is not None
            or st.session_state.get("batch_deg_results")):
        st.subheader(ui("📦 Package Export", lang))
        export_files = collect_all_results()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for f, d in export_files.items():
                z.writestr(f, zip_entry_data(f, d))
        download_button(
            ui("📦 Download Results ZIP", lang),
            buf.getvalue(),
            "results.zip",
            "application/zip",
            key="dl_zip_btn"
        ) # A-16
        
        st.divider()
        st.subheader(ui("📝 Reproducibility", lang))
        download_button(t("dl_report", lang), export_files["Provenance/manifest.json"],
                           "manifest.json", "application/json")
        download_button(ui("Download provenance (Markdown)", lang, "Provenanceをダウンロード (Markdown)"),
                           export_files["Provenance/manifest.md"], "manifest.md", "text/markdown")
    else:
        _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"
        if _is_jp:
            st.info("💡 **出力するデータがありません**\n\nまずは **DEG** または **ATAC-seq** で解析を実行して結果を生成してください。")
        else:
            st.info(ui("💡 **No data to export**\n\nPlease run analysis in the **DEG** or **ATAC-seq** tab to generate results first.", lang))

# TAB 6: INFO
with tab_info:
    _is_jp = st.session_state.get("lang_display", "日本語") == "日本語"
    st.header(t("tab_info", lang))
    st.divider()
    st.subheader(ui("Environment & Versions", lang))
    
    # Collect package versions
    def get_pkg_version(pkg_name):
        try:
            import importlib.metadata
            return importlib.metadata.version(pkg_name)
        except Exception:
            return "N/A"

    env_data = {
        "App Version": APP_VERSION,
        "Python": sys.version.split()[0],
        "OS": platform.system() + " " + platform.release(),
        "Streamlit": get_pkg_version("streamlit"),
        "PyDESeq2": get_pkg_version("pydeseq2"),
        "Plotly": get_pkg_version("plotly"),
        "Pandas": get_pkg_version("pandas"),
        "NumPy": get_pkg_version("numpy"),
        "scikit-learn": get_pkg_version("scikit-learn"),
        "GSEApy": get_pkg_version("gseapy"),
        "kaleido": get_pkg_version("kaleido"),
    }
    
    ver_cols = st.columns(3)
    for i, (k, v) in enumerate(env_data.items()):
        ver_cols[i % 3].metric(k, v)


    st.divider()
    st.info(t("notebook_desc", lang))
    if st.session_state.get("p7_previous_analysis_log"):
        with st.expander("Previous analysis history (separate from current results)"):
            for entry in st.session_state["p7_previous_analysis_log"]:
                st.write(f"{entry['time']} — {md_text(entry['action'])}")
                st.write(md_text(entry["details"]))
    if not st.session_state["analysis_log"]:
        st.write(ui('No analysis history yet. Please run an analysis.', lang, '履歴がありません。解析を実行してください。')) # BUG FIX: バグ⑧
    else:
        for entry in st.session_state["analysis_log"]:
            with st.expander(f"[{entry['time']}] {md_text(entry['action'])}", expanded=True):
                st.markdown(md_text(entry["details"]))
        
        _notebook_md = build_analysis_notebook()  # the Info tab needs only the log, not the whole ZIP
        if _notebook_md is not None:
            download_button(t("dl_notebook", lang), _notebook_md, "Analysis_Notebook.md")

    # ─── References ─────────────────────────────────────────────
    st.divider()
    st.subheader(ui("📚 References", lang))
    if _is_jp:
        st.write("本アプリの解析は以下のツールとデータベースに支えられています。論文発表の際は、使用した機能に応じて該当する文献を引用してください。")
    else:
        st.write(ui("This application relies on the following tools and databases. Please cite the respective publications based on the features you used.", lang))
    with st.expander(ui("Show all references", lang), expanded=False):
        st.markdown(ui("""
#### 1. Differential Expression Analysis (DEG)
- **PyDESeq2**: Muzellec, L. et al., *Bioinformatics* (2023). [DOI: 10.1093/bioinformatics/btad547](https://doi.org/10.1093/bioinformatics/btad547)
- **DESeq2**: Love, M. I. et al., *Genome Biology* (2014). [DOI: 10.1186/s13059-014-0550-8](https://doi.org/10.1186/s13059-014-0550-8)

#### 2. Pathway & Gene Set Enrichment Analysis (KEGG, GO, GSEA)
- **GSEApy**: Fang, Z. et al., *Bioinformatics* (2022). [DOI: 10.1093/bioinformatics/btac757](https://doi.org/10.1093/bioinformatics/btac757)
- **Enrichr**: Kuleshov, M. V. et al., *Nucleic Acids Research* (2016). [DOI: 10.1093/nar/gkw377](https://doi.org/10.1093/nar/gkw377)
- **GSEA**: Subramanian, A. et al., *PNAS* (2005). [DOI: 10.1073/pnas.0506580102](https://doi.org/10.1073/pnas.0506580102)

#### 3. Transcription Factor Activity
- **decoupleR**: Badia-i-Mompel, A. et al., *Bioinformatics Advances* (2022). [DOI: 10.1093/bioadv/vbac016](https://doi.org/10.1093/bioadv/vbac016)
- **CollecTRI**: Müller-Dott, S. et al., *Nucleic Acids Research* (2023). [DOI: 10.1093/nar/gkad841](https://doi.org/10.1093/nar/gkad841)
- **DoRothEA**: Garcia-Alonso, L. et al., *Genome Research* (2019). [DOI: 10.1101/gr.240663.118](https://doi.org/10.1101/gr.240663.118)

#### 4. Immune Deconvolution
- **CIBERSORT / Nu-SVR**: Newman, A. M. et al., *Nature Methods* (2015). [DOI: 10.1038/nmeth.3337](https://doi.org/10.1038/nmeth.3337)

#### 5. Protein-Protein Interaction Network
- **STRING**: Szklarczyk, D. et al., *Nucleic Acids Research* (2023). [DOI: 10.1093/nar/gkac1000](https://doi.org/10.1093/nar/gkac1000)
""", lang))
