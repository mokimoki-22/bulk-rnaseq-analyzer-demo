# BRIM validation on simulated ground truth

Generated 2026-12-09 by `validation/generate_validation_report.py` (seeds: 5; Python 3.12.0; PyDESeq2 0.5.4).

All data are simulated, so the true answer is known. Counts are negative-binomial with a DESeq2-style dispersion trend (`0.10 + 1.0/mean`, log-normal scatter 0.30), log-normal base means (median about 150), and per-sample library-size variation (log sd 0.30), unless stated. Calls use BRIM's rule: padj < 0.05 and |log2FC| >= the stated LFC threshold; NaN means not tested. Cells show mean (min-max) across seeds.

**What this shows:** BRIM recovers planted effects, controls false positives and keeps directions right under negative-binomial assumptions. **What it does not show:** accuracy on real data, whose noise is not exactly negative-binomial, or agreement with other software (see `validation/synthetic_deseq2_comparison.py` for an optional comparison with R DESeq2 when R is installed).

## 1. RNA differential expression (`run_deg`, 1500 genes)

| Scenario | Genes called | Sensitivity | False discovery proportion | False positive rate | Wrong-direction calls | LFC correlation | LFC bias | Null p<0.05 rate |
|---|---|---|---|---|---|---|---|---|
| No true difference (null), 4 vs 4 | 0.2 (0.0-1.0) | n/a | n/a | 0.000 (0.000-0.001) | 0.000 (0.000-0.000) | n/a | n/a | 0.054 (0.043-0.065) |
| Null, strong library-size differences (sd 0.8) | 0.6 (0.0-3.0) | n/a | n/a | 0.000 (0.000-0.002) | 0.000 (0.000-0.000) | n/a | n/a | 0.056 (0.047-0.063) |
| 10% planted, |log2FC| 2, 3 vs 3 | 147.4 (143.0-150.0) | 0.912 (0.893-0.933) | 0.072 (0.063-0.088) | 0.008 (0.007-0.010) | 0.000 (0.000-0.000) | 0.974 (0.968-0.980) | -0.007 (-0.092-0.070) | 0.058 (0.054-0.064) |
| 10% planted, |log2FC| 2, 4 vs 4 | 148.4 (145.0-153.0) | 0.949 (0.933-0.967) | 0.040 (0.028-0.052) | 0.004 (0.003-0.006) | 0.000 (0.000-0.000) | 0.981 (0.974-0.986) | -0.020 (-0.061-0.024) | 0.058 (0.047-0.073) |
| 10% planted, |log2FC| 2, 6 vs 6 | 149.6 (148.0-151.0) | 0.983 (0.967-0.993) | 0.015 (0.000-0.027) | 0.002 (0.000-0.003) | 0.000 (0.000-0.000) | 0.986 (0.980-0.989) | 0.010 (-0.010-0.056) | 0.057 (0.046-0.062) |
| 10% planted, |log2FC| 1, 4 vs 4 (LFC threshold 0.5) | 73.6 (71.0-80.0) | 0.441 (0.400-0.480) | 0.101 (0.054-0.155) | 0.005 (0.003-0.008) | 0.000 (0.000-0.000) | 0.919 (0.892-0.936) | -0.007 (-0.065-0.049) | 0.056 (0.044-0.073) |
| 10% planted, |log2FC| 1, 12 vs 12 (LFC threshold 0.5) | 147.0 (144.0-152.0) | 0.935 (0.920-0.953) | 0.046 (0.027-0.068) | 0.005 (0.003-0.007) | 0.000 (0.000-0.000) | 0.977 (0.972-0.980) | -0.021 (-0.047-0.010) | 0.056 (0.048-0.065) |
| 10% planted, |log2FC| 0.5, 4 vs 4 (LFC threshold 0) | 3.6 (0.0-11.0) | 0.016 (0.000-0.053) | 0.321 (0.000-1.000) | 0.001 (0.000-0.002) | 0.000 (0.000-0.000) | 0.778 (0.756-0.792) | -0.011 (-0.056-0.033) | 0.056 (0.047-0.064) |

In null experiments nothing can be discovered, so the discovery columns are n/a: read *Genes called* (false calls, expected near 0 out of 1500) and the p-value column (should be near 0.05). The 0.5-fold row shows the power limit: at 4 vs 4 BRIM calls almost nothing, so the few calls it makes carry a noisy false-discovery proportion.

## 2. ATAC differential accessibility (`run_dar`, 1200 peaks)

| Normalization, scenario | Peaks called | Sensitivity | False discovery proportion | False positive rate | Wrong-direction calls | LFC correlation | Null p<0.05 rate |
|---|---|---|---|---|---|---|---|
| deseq2_median_of_ratios, null | 0.2 (0.0-1.0) | n/a | n/a | 0.000 (0.000-0.001) | 0.000 (0.000-0.000) | n/a | 0.058 (0.052-0.066) |
| deseq2_median_of_ratios, 10% planted, |log2FC| 2 | 116.2 (107.0-121.0) | 0.937 (0.892-0.958) | 0.032 (0.000-0.050) | 0.004 (0.000-0.006) | 0.000 (0.000-0.000) | 0.979 (0.974-0.985) | 0.052 (0.048-0.057) |
| total_reads_in_peaks, null | 0.2 (0.0-1.0) | n/a | n/a | 0.000 (0.000-0.001) | 0.000 (0.000-0.000) | n/a | 0.058 (0.051-0.066) |
| total_reads_in_peaks, 10% planted, |log2FC| 2 | 117.6 (110.0-121.0) | 0.937 (0.908-0.958) | 0.044 (0.009-0.058) | 0.005 (0.001-0.006) | 0.000 (0.000-0.000) | 0.979 (0.974-0.985) | 0.064 (0.057-0.077) |

## 3. RNA x ATAC integration (end to end, one peak per gene, 1200 genes)

Gene-level designs were planted independently in RNA and ATAC (70 concordant activation, 70 concordant repression, 40 discordant open/down, 40 discordant closed/up, 50 RNA only, 50 ATAC only, rest null). Rows are the planted truth; columns are BRIM's class. Counts are summed over seeds.

| planted \ called | atac_only | concordant_activation | concordant_repression | discordant_closed_up | discordant_open_down | not_significant | rna_only_on_mapped_peak |
|---|---|---|---|---|---|---|---|
| atac_only | 242 | 2 | 0 | 0 | 0 | 6 | 0 |
| concordant_activation | 8 | 331 | 0 | 0 | 0 | 1 | 10 |
| concordant_repression | 17 | 0 | 319 | 0 | 0 | 0 | 14 |
| discordant_closed_up | 7 | 0 | 0 | 186 | 0 | 0 | 7 |
| discordant_open_down | 4 | 0 | 0 | 0 | 188 | 0 | 8 |
| null | 22 | 0 | 0 | 0 | 0 | 4347 | 31 |
| rna_only | 0 | 0 | 0 | 0 | 0 | 4 | 246 |

Read the table for two things: the diagonal (recovery) and cells where a planted two-modality class is called as a *different* two-modality class (should be 0). Misses appear as a single-modality call (`atac_only` / `rna_only_on_mapped_peak`) because one of the two modalities fell below the power limit.

_Report generated in 247 s._
