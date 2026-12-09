"""Random walks over the RNA + ATAC + integration pipeline; stored results must always match their inputs.

Setup runs the whole pipeline once (RNA DEG, ATAC counts -> DAR, peak annotation, Level 1 integration) on the
bundled sample data, then random perturbations hit every stage.  After each step the cross-stage invariants are
checked.  Seeds are fixed and the step log is part of every failure message, so a failure replays exactly.
"""
import io
import random
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "Bulk_RNAseq_Analyzer.py"
SAMPLES = ROOT / "sample_data"
STEPS = 9
SEEDS = (1, 2, 3, 4, 5, 6)
KINDS = ("button", "selectbox", "radio", "slider", "number_input", "checkbox", "text_input")


@pytest.fixture(autouse=True)
def _atac_uploader(monkeypatch):
    original = st.file_uploader

    def upload(label, *args, **kwargs):
        served = {"atac_count_matrix_file": "BRIM_ATAC_bulk_matched_peak_counts.csv",
                  "atac_user_mapping_file": "BRIM_ATAC_bulk_matched_peak_gene_mapping.csv"}
        if kwargs.get("key") in served:                      # the sample peaks are mouse; this mapping links them to mouse genes
            handle = io.BytesIO((SAMPLES / served[kwargs["key"]]).read_bytes())
            handle.name = served[kwargs["key"]]
            return handle
        if label in {"ATAC input file", "ATAC入力ファイル"}:
            return None
        return original(label, *args, **kwargs)

    monkeypatch.setattr(st, "file_uploader", upload)


def _widget(app, key):
    for kind in KINDS:
        try:
            return getattr(app, kind)(key=key)
        except Exception:
            continue
    return None


def _ss(app, key):
    try:
        return app.session_state[key]
    except KeyError:
        return None


def _fingerprint(frame):
    return None if frame is None else (tuple(frame.shape), int(pd.util.hash_pandas_object(frame.astype(str), index=True).sum()))


def _members(metadata, contrast):
    if metadata is None or not contrast:
        return None
    return {s: g for s, g in metadata["condition"].items() if g in (contrast["reference"], contrast["test"])}


def _click(app, key):
    widget = _widget(app, key)
    if widget is None or getattr(widget, "disabled", False):
        return False
    widget.click()
    return True


def _set(app, key, value):
    widget = _widget(app, key)
    if widget is None or getattr(widget, "disabled", False):
        return False
    try:
        widget.set_value(value)
    except Exception:
        return False
    return True


def _build_pipeline(app):
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run(timeout=180)
    app.button(key="mode_single").click().run(timeout=180)
    [sample_button] = [b for b in app.button if "Sample Data" in b.label]
    sample_button.click().run(timeout=180)
    app.button(key="deg_analyze_btn").click().run(timeout=180)
    app.button(key="atac_load_counts").click().run(timeout=180)
    app.selectbox(key="atac_normalization").set_value("deseq2_median_of_ratios").run(timeout=180)
    app.button(key="atac_run_dar").click().run(timeout=180)
    _widget(app, "atac_species").set_value("Mouse").run(timeout=180)           # the RNA sample data is mouse
    app.button(key="atac_annotate").click().run(timeout=180)
    app.button(key="integration_run").click().run(timeout=180)


def _random_step(app, rnd):
    """Pick and perform one action; return its description or None when it was not applicable."""
    choices = [
        ("click", "deg_analyze_btn"), ("click", "atac_run_dar"), ("click", "atac_annotate"),
        ("click", "integration_run"), ("click", "atac_run_dar"), ("click", "integration_run"),
        ("set", "sb_lfc_t", rnd.choice([0.0, 0.5, 1.0, 2.0])),
        ("set", "sb_padj_t", rnd.choice([0.01, 0.05, 0.1])),
        ("set", "atac_normalization", rnd.choice(["deseq2_median_of_ratios", "total_reads_in_peaks"])),
        ("set", "atac_padj_threshold", rnd.choice([0.01, 0.05, 0.1])),
        ("set", "atac_lfc_threshold", rnd.choice([0.5, 1.0, 2.0])),
        ("set", "atac_upstream", rnd.choice([0, 1000, 2000, 5000])),
        ("set", "atac_downstream", rnd.choice([0, 500, 1000])),
        ("set", "atac_maximum_distance", rnd.choice([10000, 100000])),
        ("set", "atac_species", rnd.choice(["Human", "Mouse"])),
        ("set", "atac_reference_condition", rnd.choice(["Control", "Treatment_A", "Treatment_B"])),
        ("set", "atac_test_condition", rnd.choice(["Control", "Treatment_A", "Treatment_B"])),
        ("set", "atac_prefilter_enabled", rnd.choice([True, False])),
        ("rerun",),
    ]
    keys = [w.key for w in app.text_input if w.key and w.key.startswith("atac_condition_")]
    if keys:
        choices += [("set", rnd.choice(keys), rnd.choice(["Control", "Treatment_A", "Treatment_B"]))] * 3
    action = rnd.choice(choices)
    if action[0] == "click" and not _click(app, action[1]):
        return None
    if action[0] == "set" and not _set(app, action[1], action[2]):
        return None
    app.run(timeout=180)
    return action


def _violations(app, snap):
    if app.exception:
        return ["EXCEPTION: " + " | ".join(str(e.value)[:200] for e in app.exception)]
    problems = []
    deg, atac, edges = _ss(app, "deg_results"), _ss(app, "atac_results"), _ss(app, "atac_peak_gene_edges")
    integration = _ss(app, "integration_edge_results")
    report = _ss(app, "atac_validation_report") or {}

    if deg is None and _ss(app, "rna_contrast") is not None:
        problems.append("rna_contrast is set while deg_results is None")

    if atac is None:
        for key in ("atac_peak_gene_edges", "integration_edge_results", "atac_contrast", "atac_validation_report"):
            if _ss(app, key) is not None:
                problems.append(f"{key} present while atac_results is None")
        snap.pop("atac", None)
    else:
        contrast = _ss(app, "atac_contrast")
        if contrast is None:
            problems.append("atac_results present but atac_contrast is None")
        else:
            now = {"counts": _fingerprint(_ss(app, "atac_counts_df")), "norm": _ss(app, "atac_normalization"),
                   "members": _members(_ss(app, "atac_metadata"), contrast)}
            if snap.get("atac_id") != id(atac):
                snap.update(atac_id=id(atac), atac=now)
            else:
                for field in now:
                    if now[field] != snap["atac"][field]:
                        problems.append(f"STALE atac_results: {field} changed since the DAR was computed")
        thresholds = report.get("thresholds")
        if thresholds and report.get("source_mode") == "count_matrix":
            widgets = (_ss(app, "atac_padj_threshold"), _ss(app, "atac_lfc_threshold"))
            if None not in widgets and widgets != (thresholds["padj"], thresholds["log2FoldChange"]):
                problems.append(f"STALE atac_results thresholds {thresholds} != widgets {widgets}")

    if edges is not None:
        settings = _ss(app, "atac_mapping_settings") or {}
        live = {"upstream": _ss(app, "atac_upstream"), "downstream": _ss(app, "atac_downstream"),
                "max_distance": _ss(app, "atac_maximum_distance")}
        if any(v is not None and settings.get(k) != v for k, v in live.items()):
            problems.append(f"STALE edges: mapping settings {settings} != widgets {live}")
        if settings.get("species") != _ss(app, "atac_species"):
            problems.append(f"STALE edges: species {settings.get('species')} != widget {_ss(app, 'atac_species')}")

    if integration is None:
        for key in ("integration_gene_results", "integration_summary", "integration_settings"):
            if _ss(app, key) is not None:
                problems.append(f"{key} present while integration_edge_results is None")
        snap.pop("integration", None)
    else:
        settings = _ss(app, "integration_settings")
        if deg is None or atac is None or edges is None:
            problems.append("integration results present without RNA, ATAC and edges")
        elif settings is not None:
            if settings["rna_contrast"] != _ss(app, "rna_contrast"):
                problems.append("STALE integration: RNA contrast changed")
            if settings["atac_contrast"] != _ss(app, "atac_contrast"):
                problems.append("STALE integration: ATAC contrast changed")
            th = settings["thresholds"]
            if th["rna_padj"] != float(_ss(app, "padj_t")) or th["rna_lfc"] != float(_ss(app, "lfc_t")):
                problems.append(f"STALE integration: RNA thresholds {th} vs sidebar")
            key = (_fingerprint(deg), _fingerprint(atac), _fingerprint(edges))
            if snap.get("integration_id") != id(integration):
                snap.update(integration_id=id(integration), integration=key)
            elif snap["integration"] != key:
                problems.append("STALE integration: RNA/ATAC/edge inputs were replaced but the integration was kept")
    return problems


@pytest.mark.parametrize("seed", SEEDS)
def test_random_atac_sequences_never_leave_stale_results(seed):
    rnd = random.Random(seed)
    app = AppTest.from_file(str(APP), default_timeout=180)
    _build_pipeline(app)
    assert _ss(app, "integration_edge_results") is not None, "setup pipeline did not reach the integration"
    snap, log = {}, []
    assert not _violations(app, snap)
    for _ in range(STEPS):
        action = _random_step(app, rnd)
        if action is None:
            continue
        log.append(action)
        problems = _violations(app, snap)
        assert not problems, f"seed {seed}: {problems}\nsteps: {log}"
