"""Gene-set-level ATAC accessibility shift tests.

With two samples per group no single peak can reach significance, so a "0 differential
peaks" result says little.  This module asks a different question: does accessibility near
the genes of a set move together?  It does so with a permutation test on the mean peak
log2 fold change of the set's genes, and it can first remove the intensity-dependent trend
that a depth difference between libraries leaves in the fold changes.

This module is Streamlit-free (AGENTS.md I-3.1).  It takes DataFrames plus explicit
settings and returns DataFrames or plain dictionaries; no threshold or seed is read from
global state (I-3.2).  See ``docs/atac_gene_set_test_design_20261210.md`` for the decisions
and the invariants checked.

The set-level p-values are new tests on the peak fold changes.  They are never combined
with, or presented as a continuation of, any RNA or ATAC padj (I-1.2, I-1.6).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from brim_atac import ATACError

DEFAULT_PERMUTATIONS = 10_000
MIN_PERMUTATIONS = 100
MAX_PERMUTATIONS = 200_000
DEFAULT_TREND_BINS = 50
MIN_PEAKS_PER_TREND_BIN = 100
MIN_TESTED_PEAKS_FOR_TREND = 2 * MIN_PEAKS_PER_TREND_BIN
DEFAULT_MIN_GENES = 3
MIN_UNIVERSE_GENES = 20
_FLOAT_TOLERANCE = 1e-12

STATISTIC_DEFINITION = (
    "Set statistic: mean over the set's genes of each gene's mean peak log2 fold change "
    "(test vs reference). Null: the same statistic for random gene sets of equal size drawn "
    "from the background. Two-sided empirical p-value; Benjamini-Hochberg across the tested sets."
)
STATISTIC_DEFINITION_JA = (
    "集合の統計量: 集合に含まれる遺伝子ごとの「対応するpeakのlog2倍率変化の平均」を、さらに遺伝子間で平均した値。"
    "帰無分布: 背景遺伝子から同じ大きさの集合をランダムに選んだときの同じ統計量。両側の経験的p値で、"
    "検定できた集合全体にBenjamini-Hochberg補正を行います。"
)
BACKGROUND_DEFINITION = (
    "Background: genes with at least one tested ATAC peak mapped (after the distance limit, if any). "
    "Genes without a tested peak are not in the background."
)
BACKGROUND_DEFINITION_JA = (
    "背景遺伝子: 検定済みのATAC peakが1つ以上対応付いた遺伝子（距離の上限を設けた場合はその後）。"
    "検定済みpeakが1つも無い遺伝子は背景に含まれません。"
)


CAVEATS = (
    "Genes are drawn as independent units; genes that share peaks or sit in one cluster move together, "
    "which makes the p-value optimistic.",
    "Sets of equal size share one random null, so their p-values are not independent of each other.",
    "A shift in accessibility is an association; it does not show what caused it.",
)
CAVEATS_JA = (
    "遺伝子は互いに独立なものとして選んでいます。peakを共有する遺伝子や、同じ領域に並ぶ遺伝子はそろって動くため、p値はやや楽観的になります。",
    "同じ大きさの集合は同じランダム集合の分布を共有するため、それらのp値は互いに独立ではありません。",
    "accessibilityの変化は関連を示すだけで、その原因を示すものではありません。",
)


class AtacSetTestError(ATACError):
    """Raised when a gene-set ATAC test cannot run with the supplied inputs."""

    code = "ATAC_SET_TEST_INVALID"


@dataclass(frozen=True)
class AtacSetTestResult:
    """Result of :func:`run_atac_gene_set_tests`.

    ``table`` has one row per input gene set; ``gene_detail`` keeps the path back from every
    tested set gene to its source peaks (AGENTS.md I-2.1); ``summary`` records the settings,
    the background definition and size (I-1.5), and the counts of what was dropped.
    """

    table: pd.DataFrame
    gene_detail: pd.DataFrame
    summary: dict[str, Any]


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise AtacSetTestError(f"{label} is missing required columns: {', '.join(missing)}.")


def _as_bool_flags(series: pd.Series, label: str) -> pd.Series:
    if series.isna().any():
        raise AtacSetTestError(f"{label} must not contain missing values.")
    if series.dtype == bool:
        return series
    allowed = {True, False, 0, 1}
    if not set(series.unique()).issubset(allowed):
        raise AtacSetTestError(f"{label} must contain only True/False values.")
    return series.astype(bool)


def remove_intensity_trend(
    dar: pd.DataFrame,
    *,
    intensity_column: str = "baseMean",
    n_bins: int = DEFAULT_TREND_BINS,
) -> pd.Series:
    """Subtract the median log2 fold change of equally sized intensity bins from each peak.

    A difference in sequencing depth or signal-to-noise between the two groups tilts the
    fold change with peak strength (weak peaks drift one way, strong peaks the other).
    Subtracting the median fold change of peaks of similar strength removes that shared trend
    and re-centres the bulk of peaks on zero; a real, localized change survives.

    Peaks are ranked by ``intensity_column`` and cut into equal-count bins (ties are broken by
    row order, so the result is deterministic).  The number of bins is capped so every bin keeps
    at least ``MIN_PEAKS_PER_TREND_BIN`` tested peaks.  Peaks that are not tested
    (``lfc_is_na``) or lack a finite intensity get NaN: a missing value is "not corrected", not
    zero.  Returns a Series aligned with ``dar.index``.
    """
    _require_columns(dar, ["log2FoldChange", "lfc_is_na", intensity_column], "DAR table")
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 2:
        raise AtacSetTestError("n_bins must be an integer of at least 2.")
    lfc = pd.to_numeric(dar["log2FoldChange"], errors="coerce")
    intensity = pd.to_numeric(dar[intensity_column], errors="coerce")
    lfc_is_na = _as_bool_flags(dar["lfc_is_na"], "lfc_is_na")
    usable = ~lfc_is_na & np.isfinite(lfc) & np.isfinite(intensity)
    if not usable.any():
        raise AtacSetTestError(
            f"Trend correction needs a finite '{intensity_column}' for the tested peaks, but none was found. "
            "Supply a DAR table computed by BRIM (which records baseMean), or turn the correction off."
        )
    if int(usable.sum()) < MIN_TESTED_PEAKS_FOR_TREND:
        raise AtacSetTestError(
            f"Trend correction needs at least {MIN_TESTED_PEAKS_FOR_TREND} tested peaks with an intensity value "
            f"(found {int(usable.sum())}). Turn the correction off for a table this small."
        )
    effective_bins = max(2, min(n_bins, int(usable.sum()) // MIN_PEAKS_PER_TREND_BIN))
    ranks = intensity[usable].rank(method="first")
    bin_index = pd.qcut(ranks, effective_bins, labels=False)
    bin_median = lfc[usable].groupby(bin_index).transform("median")
    corrected = pd.Series(np.nan, index=dar.index, dtype=float)
    corrected[usable] = lfc[usable] - bin_median
    corrected.attrs["trend_bins_used"] = effective_bins
    return corrected


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values for an array without NaN."""
    count = len(p_values)
    order = np.argsort(p_values, kind="mergesort")
    scaled = p_values[order] * count / np.arange(1, count + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    result = np.empty(count)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def _null_means(values: np.ndarray, size: int, n_permutations: int, seed: int) -> np.ndarray:
    """Means of ``n_permutations`` random subsets of ``size`` values (without replacement).

    The generator is seeded by (seed, size) only, so a set's p-value does not depend on which
    other sets were tested.  Sets of equal size share one null: each p-value stays valid by
    itself, but those p-values are not independent of one another.
    """
    rng = np.random.default_rng([int(seed), int(size)])
    population = len(values)
    if size * size <= 2 * population:
        # Rejection sampling: draw with replacement and redraw every row that repeats a gene.  All
        # orderings of a duplicate-free draw are equally likely, so each subset is equally likely.
        # It is only used while a row is duplicate-free with probability above about 37 percent.
        picks = rng.integers(0, population, size=(n_permutations, size))
        repeated = np.flatnonzero(_rows_with_repeats(picks))
        while repeated.size:
            picks[repeated] = rng.integers(0, population, size=(repeated.size, size))
            repeated = repeated[_rows_with_repeats(picks[repeated])]
        return values[picks].mean(axis=1)
    return np.fromiter(
        (values[rng.choice(population, size=size, replace=False)].mean() for _ in range(n_permutations)),
        dtype=float, count=n_permutations,
    )


def _rows_with_repeats(picks: np.ndarray) -> np.ndarray:
    """True for each row of ``picks`` that contains the same index twice."""
    ordered = np.sort(picks, axis=1)
    return (ordered[:, 1:] == ordered[:, :-1]).any(axis=1)


def inputs_digest(dar: pd.DataFrame, edges: pd.DataFrame, *, gene_column: str = "gene_symbol",
                  intensity_column: str = "baseMean") -> str:
    """SHA-256 over the DAR and edge columns a gene-set test reads.

    A stored result is current only while this digest of the live tables still equals the one
    recorded in its summary; otherwise the inputs changed after the test ran (I-6.2).
    """
    pieces = []
    for frame, columns in ((dar, ["peak_id", "log2FoldChange", "lfc_is_na", intensity_column]),
                           (edges, ["peak_id", gene_column, "distance_to_tss"])):
        present = [column for column in columns if column in frame.columns]
        hashed = pd.util.hash_pandas_object(frame[present], index=False).to_numpy().tobytes()
        pieces.append(",".join(present) + ":" + hashlib.sha256(hashed).hexdigest())
    return hashlib.sha256("|".join(pieces).encode("utf-8")).hexdigest()


def parse_gene_list(text: str) -> list[str]:
    """Split pasted text on whitespace, commas and semicolons into unique gene symbols (order kept)."""
    return list(dict.fromkeys(token for token in re.split(r"[\s,;]+", text or "") if token))


def read_gmt_gene_sets(content: str | bytes, *, max_sets: int = 20_000) -> dict[str, list[str]]:
    """Read a GMT file: ``name<TAB>description<TAB>gene<TAB>gene ...`` (an Enrichr ``gene,score`` suffix is dropped).

    Blank lines and lines starting with ``#`` are skipped.  Duplicate set names, a file without any
    set, or text that is not UTF-8 raise :class:`AtacSetTestError` with a message the user can act on.
    """
    if isinstance(content, bytes):
        try:
            content = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise AtacSetTestError("The GMT file is not UTF-8 text; re-save it as UTF-8.") from error
    gene_sets: dict[str, list[str]] = {}
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        name = fields[0].strip()
        if len(fields) < 2 or not name:
            raise AtacSetTestError(f"GMT line {line_number} needs tab-separated fields: name, description, genes.")
        if name in gene_sets:
            raise AtacSetTestError(f"GMT set name appears twice: {name} (line {line_number}).")
        genes = [field.split(",")[0].strip() for field in fields[2:]]
        gene_sets[name] = list(dict.fromkeys(gene for gene in genes if gene))
        if len(gene_sets) > max_sets:
            raise AtacSetTestError(f"The GMT file has more than {max_sets} gene sets; split it.")
    if not gene_sets:
        raise AtacSetTestError("The GMT file contains no gene sets.")
    return gene_sets


def _validate_gene_sets(gene_sets: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    if not isinstance(gene_sets, Mapping) or not gene_sets:
        raise AtacSetTestError("Provide at least one gene set (a mapping of set name to gene symbols).")
    cleaned: dict[str, list[str]] = {}
    for name, genes in gene_sets.items():
        label = str(name).strip()
        if not label:
            raise AtacSetTestError("Gene set names must not be empty.")
        if label in cleaned:
            raise AtacSetTestError(f"Duplicate gene set name after trimming spaces: {label}.")
        if isinstance(genes, str):
            raise AtacSetTestError(f"Gene set '{label}' must be a list of gene symbols, not a single string.")
        symbols = [str(gene).strip() for gene in genes if gene is not None and str(gene).strip()]
        cleaned[label] = list(dict.fromkeys(symbols))
    return cleaned


def run_atac_gene_set_tests(
    dar: pd.DataFrame,
    edges: pd.DataFrame,
    gene_sets: Mapping[str, Sequence[str]],
    *,
    correct_trend: bool,
    n_permutations: int,
    seed: int,
    min_genes: int = DEFAULT_MIN_GENES,
    max_abs_distance_to_tss: int | None = None,
    intensity_column: str = "baseMean",
    n_trend_bins: int = DEFAULT_TREND_BINS,
    gene_column: str = "gene_symbol",
    match_case: bool = True,
    gene_set_source: Mapping[str, Any] | None = None,
) -> AtacSetTestResult:
    """Test whether accessibility near each gene set shifts together between two groups.

    ``dar`` is a standardized DAR table (``peak_id``, ``log2FoldChange``, ``lfc_is_na`` and,
    for the trend correction, ``baseMean``).  ``edges`` is the peak--gene table BRIM builds
    (``peak_id``, ``distance_to_tss`` and ``gene_column``); every edge is used as mapped, so one
    peak can serve several genes and a gene keeps all its peaks (I-2.1).  Peaks with
    ``lfc_is_na`` are not tested and never enter a statistic (I-1.1).

    A gene's value is the mean of its peaks' log2 fold changes (after the optional trend
    correction).  This is a set-level summary only: it is never used to give a gene an
    opening/closing direction (I-1.4).  A gene set with fewer than ``min_genes`` genes in the
    background is reported as ``too_few_genes`` and is not tested.

    Gene symbols are matched exactly after trimming spaces.  With ``match_case=False`` both sides
    are upper-cased first (some bundled libraries store symbols in capitals); that conversion and
    the number of symbols it merged are recorded in the summary (I-2.2).  ``gene_set_source`` is a
    JSON-compatible description of where the sets came from and is copied into the summary.
    """
    _require_columns(dar, ["peak_id", "log2FoldChange", "lfc_is_na"], "DAR table")
    _require_columns(edges, ["peak_id", gene_column, "distance_to_tss"], "Peak-gene edge table")
    if not isinstance(n_permutations, int) or isinstance(n_permutations, bool) \
            or not MIN_PERMUTATIONS <= n_permutations <= MAX_PERMUTATIONS:
        raise AtacSetTestError(f"n_permutations must be an integer between {MIN_PERMUTATIONS} and {MAX_PERMUTATIONS}.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise AtacSetTestError("seed must be a non-negative integer.")
    if not isinstance(min_genes, int) or isinstance(min_genes, bool) or min_genes < 2:
        raise AtacSetTestError("min_genes must be an integer of at least 2.")
    if max_abs_distance_to_tss is not None and (
            isinstance(max_abs_distance_to_tss, bool) or max_abs_distance_to_tss < 0):
        raise AtacSetTestError("max_abs_distance_to_tss must be None or a non-negative number of base pairs.")
    if dar["peak_id"].duplicated().any():
        raise AtacSetTestError("DAR peak_id values must be unique.")
    sets = _validate_gene_sets(gene_sets)

    lfc = pd.to_numeric(dar["log2FoldChange"], errors="coerce")
    lfc_is_na = _as_bool_flags(dar["lfc_is_na"], "lfc_is_na")
    tested = ~lfc_is_na & np.isfinite(lfc)
    value = lfc.where(tested)
    trend_bins_used = None
    n_without_intensity = 0
    if correct_trend:
        value = remove_intensity_trend(dar, intensity_column=intensity_column, n_bins=n_trend_bins)
        trend_bins_used = int(value.attrs["trend_bins_used"])
        n_without_intensity = int((tested & value.isna()).sum())
    peak_values = pd.DataFrame({"peak_id": dar["peak_id"].to_numpy(), "value": value.to_numpy(),
                                "raw_log2FC": lfc.where(tested).to_numpy()}).dropna(subset=["value"])

    used = edges.loc[:, ["peak_id", gene_column, "distance_to_tss"]].copy()
    n_edges_in = len(used)
    used[gene_column] = used[gene_column].astype("string").str.strip()
    used = used.dropna(subset=[gene_column])
    used = used[used[gene_column] != ""]
    n_edges_without_gene = n_edges_in - len(used)
    n_edges_no_distance_excluded = 0
    n_edges_too_far = 0
    if max_abs_distance_to_tss is not None:
        distance = pd.to_numeric(used["distance_to_tss"], errors="coerce")
        n_edges_no_distance_excluded = int(distance.isna().sum())
        n_edges_too_far = int((distance.abs() > max_abs_distance_to_tss).sum())
        used = used[distance.abs() <= max_abs_distance_to_tss]
    joined = used.merge(peak_values, on="peak_id", how="inner")
    n_edges_peak_not_tested = len(used) - len(joined)
    if joined.empty:
        raise AtacSetTestError("No peak-gene edge links a tested peak to a gene; nothing to test.")

    joined = joined.rename(columns={gene_column: "gene"})
    joined["symbol_as_mapped"] = joined["gene"]
    if not match_case:
        joined["gene"] = joined["gene"].str.upper()
    n_edges_used = len(joined)
    joined = joined.drop_duplicates(["peak_id", "gene"])            # the same peak-gene pair listed twice is one edge
    n_duplicate_pairs = n_edges_used - len(joined)
    joined["is_positive"] = joined["value"] > 0
    joined["is_negative"] = joined["value"] < 0
    per_gene = joined.groupby("gene", sort=True).agg(
        n_peaks=("peak_id", "size"),
        gene_mean_log2FC=("value", "mean"),
        raw_mean_log2FC=("raw_log2FC", "mean"),
        n_peaks_positive=("is_positive", "sum"),
        n_peaks_negative=("is_negative", "sum"),
    )
    universe_size = len(per_gene)
    n_case_collisions = (
        0 if match_case else int(joined.groupby("gene")["symbol_as_mapped"].nunique().gt(1).sum())
    )
    if universe_size < MIN_UNIVERSE_GENES:
        raise AtacSetTestError(
            f"Only {universe_size} genes have a tested peak; at least {MIN_UNIVERSE_GENES} are needed "
            "for a permutation background."
        )
    gene_values = per_gene["gene_mean_log2FC"].to_numpy()
    background = set(per_gene.index)

    nulls: dict[int, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    detail_frames: list[pd.DataFrame] = []
    for name, symbols in sets.items():
        genes = symbols if match_case else list(dict.fromkeys(symbol.upper() for symbol in symbols))
        matched = [gene for gene in genes if gene in background]
        row: dict[str, Any] = {
            "set_name": name, "status": "tested", "n_set_genes": len(genes),
            "n_genes_with_peaks": len(matched), "n_genes_not_in_background": len(genes) - len(matched),
            "n_peaks": np.nan, "mean_log2FC": np.nan, "fold_change": np.nan, "null_mean_log2FC": np.nan,
            "null_low_log2FC": np.nan, "null_high_log2FC": np.nan, "shift_vs_random_log2FC": np.nan,
            "empirical_p": np.nan, "padj_sets": np.nan, "trend_corrected": bool(correct_trend),
        }
        if not genes:
            row["status"] = "empty_set"
        elif len(matched) < min_genes:
            row["status"] = "too_few_genes"
        else:
            subset = per_gene.loc[matched]
            observed = float(subset["gene_mean_log2FC"].mean())
            size = len(matched)
            if size not in nulls:
                nulls[size] = _null_means(gene_values, size, n_permutations, seed)
            null = nulls[size]
            center = float(null.mean())
            extreme = int(np.sum(np.abs(null - center) >= abs(observed - center) - _FLOAT_TOLERANCE))
            row.update({
                "n_peaks": int(subset["n_peaks"].sum()), "mean_log2FC": observed, "fold_change": 2.0 ** observed,
                "null_mean_log2FC": center,
                "null_low_log2FC": float(np.percentile(null, 2.5)),
                "null_high_log2FC": float(np.percentile(null, 97.5)),
                "shift_vs_random_log2FC": observed - center,
                "empirical_p": (extreme + 1) / (n_permutations + 1),
            })
            detail = subset.reset_index().rename(columns={"index": "gene"})
            detail.insert(0, "set_name", name)
            detail_frames.append(detail)
        rows.append(row)

    table = pd.DataFrame(rows)
    testable = table["status"].eq("tested")
    if testable.any():
        table.loc[testable, "padj_sets"] = _benjamini_hochberg(table.loc[testable, "empirical_p"].to_numpy())
    detail_columns = ["set_name", "gene", "n_peaks", "gene_mean_log2FC", "raw_mean_log2FC",
                      "n_peaks_positive", "n_peaks_negative", "peak_ids", "symbol_as_mapped"]
    if detail_frames:
        gene_detail = pd.concat(detail_frames, ignore_index=True)
        wanted = joined[joined["gene"].isin(set(gene_detail["gene"]))]
        peak_paths = wanted.groupby("gene")["peak_id"].agg(lambda column: "; ".join(sorted(column.astype(str))))
        symbol_paths = wanted.groupby("gene")["symbol_as_mapped"].agg(
            lambda column: "; ".join(sorted(set(column.astype(str)))))
        gene_detail["peak_ids"] = gene_detail["gene"].map(peak_paths)
        gene_detail["symbol_as_mapped"] = gene_detail["gene"].map(symbol_paths)
        gene_detail = gene_detail[detail_columns]
    else:
        gene_detail = pd.DataFrame(columns=detail_columns)
    gene_detail["representative_peak_rule"] = "mean_over_all_tested_peaks_mapped_to_gene"

    summary: dict[str, Any] = {
        "statistic_definition": STATISTIC_DEFINITION,
        "statistic_definition_ja": STATISTIC_DEFINITION_JA,
        "background_definition": BACKGROUND_DEFINITION,
        "background_definition_ja": BACKGROUND_DEFINITION_JA,
        "background_size": universe_size,
        "settings": {
            "correct_trend": bool(correct_trend), "intensity_column": intensity_column if correct_trend else None,
            "trend_bins_requested": n_trend_bins if correct_trend else None, "trend_bins_used": trend_bins_used,
            "n_permutations": n_permutations, "seed": seed, "min_genes": min_genes,
            "max_abs_distance_to_tss": max_abs_distance_to_tss, "gene_column": gene_column,
            "match_case": bool(match_case),
        },
        "gene_set_source": dict(gene_set_source) if gene_set_source is not None else None,
        "inputs_digest": inputs_digest(dar, edges, gene_column=gene_column, intensity_column=intensity_column),
        "counts": {
            "dar_peaks": len(dar), "dar_peaks_tested": int(tested.sum()),
            "dar_peaks_not_tested": int((~tested).sum()), "tested_peaks_without_intensity": n_without_intensity,
            "edges_in": n_edges_in, "edges_without_gene": n_edges_without_gene,
            "edges_excluded_by_distance": n_edges_too_far,
            "edges_without_distance_excluded": n_edges_no_distance_excluded,
            "edges_on_untested_peaks": n_edges_peak_not_tested, "edges_duplicate_pairs_dropped": n_duplicate_pairs,
            "edges_used": len(joined),
            "sets_input": len(sets), "sets_tested": int(testable.sum()),
            "symbols_merged_by_case_conversion": n_case_collisions,
        },
        "set_tests_are_new_tests": (
            "Set-level p-values are new tests on peak log2 fold changes. They are independent of ATAC and RNA padj "
            "and are never combined with them."
        ),
        "caveats": list(CAVEATS),
        "caveats_ja": list(CAVEATS_JA),
    }
    return AtacSetTestResult(table=table, gene_detail=gene_detail, summary=summary)
