"""p-value distribution check for ATAC DAR tables (brim_atac_diagnostics) without Streamlit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import brim_atac_diagnostics as diagnostics
from brim_atac_diagnostics import ATACDiagnosticError, pvalue_distribution


def _table(p, lfc_is_na=None):
    frame = pd.DataFrame({"pvalue": p})
    frame["lfc_is_na"] = False if lfc_is_na is None else lfc_is_na
    return frame


def _from_deciles(counts):
    """Deterministic p-values: ``counts[i]`` evenly spaced values inside the i-th tenth of (0, 1)."""
    pieces = [(i + (np.arange(c) + 0.5) / c) / 10 for i, c in enumerate(counts)]
    return np.concatenate(pieces)


def test_uniform_p_values_are_not_flagged():
    p = np.random.default_rng(0).uniform(size=20_000)
    check = pvalue_distribution(_table(p))
    assert check["status"] == "no_skew_detected" and check["skewed_toward_one"] is False
    assert check["share_below_0_5"] == pytest.approx(0.5, abs=0.02)
    assert check["median_p"] == pytest.approx(0.5, abs=0.02)
    assert sum(check["bin_counts"]) == 20_000 and len(check["bin_counts"]) == 20


def test_a_real_signal_on_top_of_a_null_is_not_flagged():
    rng = np.random.default_rng(1)
    p = np.concatenate([rng.uniform(size=18_000), rng.beta(0.2, 1.0, size=2_000)])
    check = pvalue_distribution(_table(p))
    assert check["status"] == "no_skew_detected" and check["share_below_0_5"] > 0.5
    assert check["share_below_0_05"] > 0.05


def test_p_values_piled_toward_one_are_flagged():
    p = np.sqrt(np.random.default_rng(2).uniform(size=20_000))          # density 2p: only 25% below 0.5
    check = pvalue_distribution(_table(p))
    assert check["status"] == "skewed_toward_one" and check["skewed_toward_one"] is True
    assert check["share_below_0_5"] == pytest.approx(0.25, abs=0.02)
    assert check["binomial_p_below_half"] < 1e-100 and check["share_above_0_95"] > 0.09


def test_a_tiny_deviation_is_not_flagged_even_with_many_peaks():
    # 49% below 0.5 with 500,000 peaks is statistically significant but too small to call the test too strict.
    p = np.concatenate([np.full(245_000, 0.25), np.full(255_000, 0.75)])
    check = pvalue_distribution(_table(p))
    assert check["binomial_p_below_half"] < diagnostics.SKEW_BINOMIAL_P
    assert check["share_below_0_5"] == pytest.approx(0.49) and check["status"] == "no_skew_detected"


def test_decile_shaped_skews_are_flagged_and_a_mild_one_is_not():
    # Hand-made histograms (peaks per tenth of 0-1), shaped like the skew a too-strict test leaves: few small p-values.
    strong = [400, 600, 800, 1000, 1200, 1800, 2400, 3000, 4200, 4600]                     # 20% below 0.5
    moderate = [1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600, 2600, 2200]               # 40% below 0.5
    mild = [1900, 1950, 1980, 2000, 2070, 2000, 2000, 2050, 2050, 2000]                    # 49.5% below 0.5
    for counts, expected_share, flagged in ((strong, 0.20, True), (moderate, 0.40, True), (mild, 0.495, False)):
        check = pvalue_distribution(_table(_from_deciles(counts)))
        assert check["share_below_0_5"] == pytest.approx(expected_share, abs=0.001)
        assert check["skewed_toward_one"] is flagged


def test_untested_peaks_and_missing_p_values_are_left_out_and_counted():
    p = np.random.default_rng(3).uniform(size=3_000)
    table = _table(p, lfc_is_na=np.r_[np.ones(100, dtype=bool), np.zeros(2_900, dtype=bool)])
    table.loc[100:149, "pvalue"] = np.nan
    table.loc[150, "pvalue"] = np.inf
    check = pvalue_distribution(table)
    assert check["n_peaks"] == 3_000 and check["n_with_pvalue"] == 2_849 and check["n_without_pvalue"] == 151


def test_too_few_peaks_and_no_p_values_have_their_own_status():
    few = pvalue_distribution(_table(np.random.default_rng(4).uniform(size=500)))
    assert few["status"] == "too_few_peaks" and few["median_p"] is not None and few["skewed_toward_one"] is False
    none = pvalue_distribution(_table(np.full(2_000, np.nan)))
    assert none["status"] == "no_pvalues" and none["median_p"] is None
    assert pvalue_distribution(_table(np.sqrt(np.random.default_rng(5).uniform(size=900))), min_peaks=500)["status"] == \
        "skewed_toward_one"


def test_invalid_input_is_rejected():
    with pytest.raises(ATACDiagnosticError, match="pvalue column"):
        pvalue_distribution(pd.DataFrame({"padj": [0.1]}))
    with pytest.raises(ATACDiagnosticError, match="between 0 and 1"):
        pvalue_distribution(_table([0.2, 1.5]))
    with pytest.raises(ATACDiagnosticError, match="n_bins"):
        pvalue_distribution(_table([0.2]), n_bins=1)
    with pytest.raises(ATACDiagnosticError, match="min_peaks"):
        pvalue_distribution(_table([0.2]), min_peaks=0)


def test_messages_name_the_share_and_never_claim_calibration_is_proven():
    skewed = pvalue_distribution(_table(np.sqrt(np.random.default_rng(6).uniform(size=5_000))))
    severity, english, japanese = diagnostics.describe_pvalue_check(skewed)
    assert severity == "warning" and "25%" in english and "25%" in japanese
    assert "no significant peak" in english and "遺伝子セット" in japanese
    ok = pvalue_distribution(_table(np.random.default_rng(7).uniform(size=5_000)))
    severity, english, japanese = diagnostics.describe_pvalue_check(ok)
    assert severity == "info" and "not proof" in english and "証明ではありません" in japanese
    for table in (_table(np.random.default_rng(8).uniform(size=50)), _table(np.full(5, np.nan))):
        severity, english, japanese = diagnostics.describe_pvalue_check(pvalue_distribution(table))
        assert severity == "info" and english and japanese


def test_histogram_frame_and_streamlit_free_module():
    import inspect
    check = pvalue_distribution(_table(np.random.default_rng(9).uniform(size=4_000)), n_bins=10)
    frame = diagnostics.histogram_frame(check)
    assert list(frame.columns) == ["bin_start", "bin_end", "count", "expected_if_uniform"] and len(frame) == 10
    assert frame["count"].sum() == 4_000 and frame["expected_if_uniform"].iloc[0] == pytest.approx(400)
    source = inspect.getsource(diagnostics)
    assert "streamlit" not in source and "session_state" not in source


# --- audit follow-ups: the rule is one-sided, strict at 0.5, and its thresholds are arguments -----------------------------

def test_the_binomial_part_of_the_rule_is_one_sided():
    # 423 of 1000 below 0.5: one-sided p = 6.3e-7 (flagged); a two-sided p would be 1.25e-6 and miss it.
    p = np.array([0.25] * 423 + [0.75] * 577)
    check = pvalue_distribution(_table(p))
    assert check["binomial_p_below_half"] == pytest.approx(6.2546e-7, rel=1e-3)
    assert check["share_below_0_5"] == pytest.approx(0.423) and check["skewed_toward_one"] is True


def test_a_p_value_of_exactly_one_half_is_not_counted_as_below_half():
    p = np.concatenate([np.full(600, 0.5), np.linspace(0.51, 0.99, 600)])
    check = pvalue_distribution(_table(p))
    assert check["share_below_0_5"] == 0.0 and check["skewed_toward_one"] is True


def test_the_skew_thresholds_are_keyword_arguments_and_recorded():
    p = np.random.default_rng(9).uniform(size=5_000) ** 0.944             # about 48% below 0.5
    default = pvalue_distribution(_table(p))
    assert default["settings"]["skew_share_below_half"] == diagnostics.SKEW_SHARE_BELOW_HALF
    strict = pvalue_distribution(_table(p), skew_share_below_half=0.5, skew_binomial_p=0.5)
    assert strict["settings"]["skew_share_below_half"] == 0.5 and strict["settings"]["skew_binomial_p"] == 0.5
    assert strict["skewed_toward_one"] is True and default["skewed_toward_one"] is False
    for bad in ({"skew_share_below_half": 0.0}, {"skew_share_below_half": 0.6}, {"skew_binomial_p": 1.0}, {"skew_binomial_p": 0.0}):
        with pytest.raises(ATACDiagnosticError):
            pvalue_distribution(_table(p), **bad)


def test_the_skew_message_does_not_claim_a_cause_or_a_requirement_every_valid_test_meets():
    skewed = pvalue_distribution(_table(np.sqrt(np.random.default_rng(6).uniform(size=5_000))))
    _, english, japanese = diagnostics.describe_pvalue_check(skewed)
    assert "cannot tell them apart" in english and "common with very few" not in english and "at least 50% are expected" not in english
    assert "区別できません" in japanese and "可能性が高く" not in japanese
