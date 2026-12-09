"""TF pipeline edge cases found by the omicron hunt: empty results, unrelated samples."""
import numpy as np
import pandas as pd
import pytest

import brim_tf_integration as tf
import tf_support


def _run(min_targets, scores=None):
    state = tf_support.synthetic_tf_level1_state()
    return tf.run_level2(state["summary"], "concordant_all", state["network"], state["rna_results"], state["thresholds"],
                         state["contrast"], state["activity_scores"] if scores is None else scores,
                         state["metadata"]["condition"], min_targets, 0.05)


@pytest.mark.parametrize("min_targets", [61, 100])
def test_no_tf_reaching_the_minimum_targets_is_an_empty_result_not_an_error(min_targets):
    result = _run(min_targets)
    table = result["table"] if isinstance(result, dict) else result
    assert table.empty


def test_nonfinite_score_in_an_unrelated_sample_does_not_hide_the_activity():
    state = tf_support.synthetic_tf_level1_state()
    scores = state["activity_scores"].copy()
    conditions = state["metadata"]["condition"]
    other = [s for s in scores.index if conditions.get(s) not in (state["contrast"]["reference"], state["contrast"]["test"])]
    if not other:                                              # fixture has only the two contrast groups: add a third sample
        extra = scores.iloc[[0]].copy()
        extra.index = ["extra_sample"]
        scores = pd.concat([scores, extra])
        other = ["extra_sample"]
        metadata = state["metadata"].copy()
        metadata.loc["extra_sample", "condition"] = "Other"
        conditions = metadata["condition"]
    else:
        conditions = state["metadata"]["condition"]
    scores.loc[other, :] = np.nan
    result = tf.run_level2(state["summary"], "concordant_all", state["network"], state["rna_results"], state["thresholds"],
                           state["contrast"], scores, conditions, 5, 0.05)
    table = result["table"] if isinstance(result, dict) else result
    assert (table["tf_activity_status"] != "not_estimated").any()
