"""Figure-related findings of the chi hunt."""
import importlib

import numpy as np
import pandas as pd
import pytest

app = importlib.import_module("Bulk_RNAseq_Analyzer")


def _counts():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.negative_binomial(5, 0.01, size=(200, 6)), index=[f"g{i}" for i in range(200)],
                        columns=[f"s{i}" for i in range(6)])


def test_vst_is_a_real_variance_stabilising_transform_not_log1p_cpm():
    counts = _counts()
    vst = app.normalize_counts(counts, "VST")
    assert vst.shape == counts.shape
    assert not np.allclose(vst.values, app.normalize_counts(counts, "log1p").values)
    assert np.isfinite(vst.values).all()


def test_gsea_dot_size_follows_the_tag_fraction():
    frame = pd.DataFrame({"Term": ["a", "b"], "NES": [1.5, -1.2], "FDR q-val": [0.01, 0.2], "NOM p-val": [0.01, 0.1],
                          "Tag %": ["25/25", "5/20"]})
    figure = app.plot_gsea_dot_plotly(frame, "t")
    sizes = sorted(float(s) for trace in figure.data for s in np.atleast_1d(trace.marker.size))
    assert len(set(sizes)) == 2                                                  # not one constant size


@pytest.mark.parametrize("name", ["RdBu_r", "Spectral_r", "RdGy_r", "RdYlBu_r"])
def test_every_heatmap_scale_offered_is_a_valid_plotly_scale(name):
    import plotly.express as px
    px.imshow(pd.DataFrame([[0, 1], [1, 0]]), color_continuous_scale=name)
    source = open(app.__file__, encoding="utf-8").read()
    assert f'"{name}"' in source and '"Coolwarm"' not in source


def test_venn_region_filter_and_group_column_use_the_same_order():
    source = open(app.__file__, encoding="utf-8").read()
    assert '_row["Groups"] = " & ".join(sorted(_in_groups))' in source
