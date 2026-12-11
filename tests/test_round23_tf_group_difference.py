"""TF activity can be compared between the two groups of the DEG contrast."""

import numpy as np
import pandas as pd
import pytest

from brim_tf_networks import compare_tf_activity
from rna_support import capture_downloads, result_app, small_counts
from test_rna_export import flagged_results


@pytest.fixture(autouse=True)
def downloads():
    """Capture download payloads; this also skips the slow static image rendering."""
    with capture_downloads() as captured:
        yield captured


def _scores():
    # "Big" is high in every sample but barely changes; "Rise" and "Fall" are what the comparison is about.
    return pd.DataFrame(
        {
            "Big": [9.0, 9.0, 9.0, 9.1, 9.1, 9.1],
            "Rise": [0.0, 0.2, 0.4, 2.0, 2.2, 2.4],
            "Fall": [1.0, 1.0, 1.0, -2.0, -2.0, -2.0],
        },
        index=small_counts()[0].columns,
    )


def _conditions():
    return small_counts()[1]["condition"]


def test_tfs_are_ranked_by_the_size_of_the_change_not_of_the_activity():
    table, n_reference, n_test = compare_tf_activity(_scores(), _conditions(), "control", "treated")

    assert (n_reference, n_test) == (3, 3)
    assert table["TF"].tolist() == ["Fall", "Rise", "Big"]
    assert table["difference"].tolist() == pytest.approx([-3.0, 2.0, 0.1])
    rise = table.set_index("TF").loc["Rise"]
    assert rise["mean_reference"] == pytest.approx(0.2)
    assert rise["mean_test"] == pytest.approx(2.2)
    assert rise["score_treated_3"] == pytest.approx(2.4)


def test_swapping_reference_and_test_flips_the_sign():
    table, _, _ = compare_tf_activity(_scores(), _conditions(), "treated", "control")

    assert table.set_index("TF").loc["Rise", "difference"] == pytest.approx(-2.0)


def test_samples_of_a_third_group_are_ignored_even_without_a_score():
    scores = _scores()
    scores.loc["other_1"] = [np.nan, 100.0, 100.0]
    conditions = pd.concat([_conditions(), pd.Series({"other_1": "other"})])

    table, _, _ = compare_tf_activity(scores, conditions, "control", "treated")

    assert set(table["TF"]) == {"Big", "Rise", "Fall"}
    assert "score_other_1" not in table.columns
    assert table.set_index("TF").loc["Rise", "difference"] == pytest.approx(2.0)


def test_a_tf_without_a_score_in_a_compared_sample_is_left_out():
    scores = _scores()
    scores.loc["treated_2", "Fall"] = np.inf

    table, _, _ = compare_tf_activity(scores, _conditions(), "control", "treated")

    assert table["TF"].tolist() == ["Rise", "Big"]


def test_a_missing_group_or_sample_is_an_error():
    with pytest.raises(ValueError, match="at least one sample"):
        compare_tf_activity(_scores(), _conditions(), "control", "absent")
    with pytest.raises(ValueError, match="treated_3"):
        compare_tf_activity(_scores().drop(index="treated_3"), _conditions(), "control", "treated")


def _app(language="English", contrast=True):
    app = result_app(flagged_results(), language=language)
    app.session_state["tf_collectri"] = _scores()
    app.session_state["tf_dorothea"] = _scores()[["Rise", "Fall"]]
    if contrast:
        app.session_state["rna_contrast"] = {"reference": "control", "test": "treated"}
    return app


def _text(payload):
    return payload.decode("utf-8-sig") if isinstance(payload, bytes) else payload.lstrip("﻿")


def test_the_view_states_the_direction_and_offers_the_table(downloads):
    app = _app()
    app.run()

    assert not app.exception
    labels = [tab.label for tab in app.tabs]
    assert "Group difference" in labels and labels.index("Group difference") == labels.index("Consensus") + 1   # added last: RNA-only default tab unchanged
    assert any("mean activity in treated (n=3)" in caption.value for caption in app.caption)
    assert not any("fewer than 3 samples" in warning.value for warning in app.warning)
    lines = _text(downloads["tf_difference_collectri.csv"]).splitlines()
    assert lines[0].startswith("TF,test_group,reference_group,difference,")
    assert [line.split(",")[:3] for line in lines[1:]] == [
        [name, "treated", "control"] for name in ("Fall", "Rise", "Big")
    ]


def test_the_view_follows_the_selected_network(downloads):
    app = _app()
    app.run()
    app.radio(key="tf_diff_network").set_value("DoRothEA").run()

    assert not app.exception
    lines = _text(downloads["tf_difference_dorothea.csv"]).splitlines()
    assert [line.split(",")[0] for line in lines[1:]] == ["Fall", "Rise"]


@pytest.mark.parametrize(
    "language, tab, phrase",
    [("English", "Group difference", "fewer than 3 samples"), ("日本語", "群の差", "3サンプル未満")],
)
def test_the_view_warns_when_a_group_has_only_two_samples(language, tab, phrase):
    app = _app(language)
    metadata = small_counts()[1]
    metadata.loc[["control_3", "treated_3"], "condition"] = "other"
    app.session_state["metadata"] = metadata

    app.run()

    assert not app.exception
    assert tab in [item.label for item in app.tabs]
    assert any(phrase in warning.value for warning in app.warning)


def test_the_view_without_a_comparison_says_what_to_do():
    app = _app(contrast=False)

    app.run()

    assert not app.exception
    assert any("Run the DEG analysis first" in info.value for info in app.info)
