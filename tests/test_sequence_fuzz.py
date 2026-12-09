"""Random walks over RNA-side user actions; after every step the stored results must still match their inputs.

Found by the 2026-12-08 sequence hunt (stale DEG results after a group-name error, after Single/Multi switches,
after a Study change).  Seeds are fixed and the action log is part of every failure message, so a failure replays.
"""
import random
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "Bulk_RNAseq_Analyzer.py"
KINDS = ("button", "selectbox", "radio", "slider", "number_input", "checkbox", "text_input")
STEPS = 12
SEEDS = (1, 2, 3, 4, 5, 6)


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
    return None if frame is None else (tuple(frame.shape), int(pd.util.hash_pandas_object(frame, index=True).sum()))


def _membership(app, contrast):
    metadata = _ss(app, "metadata")
    if metadata is None or not contrast:
        return None
    return {sample: group for sample, group in metadata["condition"].items()
            if group in (contrast["reference"], contrast["test"])}


def _actions(app, rnd):
    """Weighted towards the risky moves: analysing, then renaming/duplicating groups and switching modes."""
    options = [("click", "deg_analyze_btn")] * 4 + [("click", "mode_single"), ("click", "mode_multi"), ("rerun",),
               ("lang", rnd.choice(["English", "日本語"])),
               ("set", "n_groups_input", rnd.choice([2, 3, 4])),
               ("set", "sb_lfc_t", rnd.choice([0.0, 0.5, 1.0, 2.0])),
               ("set", "sb_padj_t", rnd.choice([0.01, 0.05, 0.1])),
               ("set", "filter_enable", rnd.choice([True, False])),
               ("set", "filter_min_count", rnd.choice([0, 10, 200]))]
    # group-name edits: a clash or a blank name stops the script; the rename that follows must not revive old results
    index = rnd.randrange(3)
    options += [("set", f"gn_{index}", rnd.choice(["Control", "Treatment_A", "Treatment_B", "X"]))] * 2
    options += [("clash_then_rename", index, rnd.choice(["Control", "Treatment_A", ""]), rnd.choice(["Q", "R"]))] * 3
    samples = [w.key for w in app.selectbox if w.key and w.key.startswith("gs_")]
    if samples:
        key = rnd.choice(samples)
        options += [("set", key, rnd.choice(list(_widget(app, key).options)))] * 2
    for key in ("deg_ref_single", "deg_test_single"):
        widget = _widget(app, key)
        if widget is not None and len(widget.options):
            options += [("set", key, rnd.choice(list(widget.options)))] * 2
    return rnd.choice(options)


def _apply(app, action):
    kind = action[0]
    if kind == "click":
        widget = _widget(app, action[1])
        if widget is None or getattr(widget, "disabled", False):
            return False
        widget.click()
    elif kind == "set":
        widget = _widget(app, action[1])
        if widget is None or getattr(widget, "disabled", False):
            return False
        try:
            widget.set_value(action[2])
        except Exception:
            return False
    elif kind == "clash_then_rename":
        _, index, clash, fresh = action
        for value in (clash, fresh):
            widget = _widget(app, f"gn_{index}")
            if widget is None:
                return False
            widget.set_value(value)
            app.run(timeout=120)
        return True
    elif kind == "lang":
        app.session_state["language_selector"] = action[1]
        app.session_state["lang_display"] = action[1]
    app.run(timeout=120)
    return True


def _violations(app, snapshot):
    problems = []
    if app.exception:
        return ["EXCEPTION: " + " | ".join(str(e.value)[:200] for e in app.exception)]
    if _ss(app, "counts_df") is not None and _ss(app, "metadata") is None:
        return problems                                       # invalid group names: the script stopped by design
    deg, contrast = _ss(app, "deg_results"), _ss(app, "rna_contrast")
    if deg is None:
        snapshot.clear()
        if contrast is not None:
            problems.append("rna_contrast is set while deg_results is None")
        return problems
    if contrast is None or _ss(app, "last_contrast") != f"{contrast['test']} vs {contrast['reference']}":
        problems.append(f"last_contrast {_ss(app, 'last_contrast')!r} does not match rna_contrast {contrast}")
        return problems
    active = _ss(app, "qc_filtered_df") if _ss(app, "qc_filtered_df") is not None else _ss(app, "counts_df")
    current = {"counts": _fingerprint(_ss(app, "counts_df")), "active": _fingerprint(active),
               "members": _membership(app, contrast)}
    if snapshot.get("id") != id(deg):
        snapshot.update(id=id(deg), inputs=current, contrast=dict(contrast))
    else:
        for field in ("counts", "active", "members"):
            if current[field] != snapshot["inputs"][field]:
                problems.append(f"STALE deg_results: {field} changed since the result was computed")
    if active is not None and not set(map(str, deg.index)) <= set(map(str, active.index)):
        problems.append("deg_results contains genes that are not in the active counts")
    conditions = _ss(app, "conditions") or []
    if contrast["reference"] not in conditions or contrast["test"] not in conditions:
        problems.append(f"result contrast {contrast} names a group that no longer exists: {conditions}")
    return problems


@pytest.mark.parametrize("seed", SEEDS)
def test_random_action_sequences_never_leave_stale_results(seed):
    rnd = random.Random(seed)
    app = AppTest.from_file(str(APP), default_timeout=120)
    app.session_state["lang_display"] = "English"
    app.session_state["language_selector"] = "English"
    app.run(timeout=120)
    log = [("click", "mode_single")]
    app.button(key="mode_single").click().run(timeout=120)
    [sample_button] = [b for b in app.button if "Sample Data" in b.label]
    sample_button.click().run(timeout=120)
    log.append(("click", "Sample Data"))
    snapshot = {}
    _apply(app, ("click", "deg_analyze_btn"))
    log.append(("click", "deg_analyze_btn"))
    assert not _violations(app, snapshot)
    for _ in range(STEPS):
        action = _actions(app, rnd)
        if not _apply(app, action):
            continue
        log.append(action)
        problems = _violations(app, snapshot)
        assert not problems, f"seed {seed}: {problems}\nsteps: {log}"
