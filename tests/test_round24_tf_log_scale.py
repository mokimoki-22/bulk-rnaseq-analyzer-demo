"""TF activity gets log-scale expression exactly once, whatever the normalization setting."""

import numpy as np
import pandas as pd
import pytest

import brim_tf_networks
from rna_support import capture_downloads, result_app, small_counts
from test_rna_export import flagged_results


def _log_cpm(counts):
    return np.log1p(counts / counts.sum() * 1e6)


def _log_tpm(counts, lengths):
    rate = counts.div(lengths / 1000.0, axis=0)
    return np.log1p(rate / rate.sum() * 1e6)


@pytest.mark.parametrize(
    "norm_method, with_lengths",
    [("log1p", False), ("CPM", False), ("TPM", True), ("TPM", False)],
    ids=["log1p", "cpm", "tpm", "tpm_without_gene_lengths"],
)
def test_tf_input_is_log_transformed_exactly_once(monkeypatch, norm_method, with_lengths):
    counts = small_counts()[0]
    lengths = pd.Series(np.linspace(500.0, 4000.0, len(counts)), index=counts.index)
    received = []

    def record(matrix, *args, **kwargs):
        received.append(matrix.copy())
        raise RuntimeError("the input is all this test needs")

    monkeypatch.setattr(brim_tf_networks, "load_collectri_network", lambda *a, **k: None)
    monkeypatch.setattr(brim_tf_networks, "load_dorothea_network", lambda *a, **k: None)
    monkeypatch.setattr(brim_tf_networks, "infer_tf_activity", record)

    app = result_app(flagged_results())
    app.session_state["norm_method"] = norm_method
    if with_lengths:
        app.session_state["gene_lengths"] = lengths

    with capture_downloads():
        app.run()
        next(button for button in app.button if button.label == "Estimate TF Activity").click().run()

    assert not app.exception
    assert len(received) == 1, [error.value for error in app.error]
    expected = _log_tpm(counts, lengths) if with_lengths else _log_cpm(counts)
    pd.testing.assert_frame_equal(received[0], expected.T, check_dtype=False, check_names=False)
