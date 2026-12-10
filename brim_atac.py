"""Streamlit-free ATAC-seq input, DAR, annotation, mapping, and export logic."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any, BinaryIO, Mapping, Sequence, TextIO

import numpy as np
import pandas as pd


REFERENCE_DIR = Path(__file__).resolve().parent / "references" / "genome_annotations"
# chr1:100-200 (BRIM, IGV), chr1-100-200 (Signac) and chr1_100_200 are all common peak identifiers.
PEAK_PATTERN = re.compile(r"^\s*(\S+?)\s*[:_-]\s*(\d+)\s*[_-]\s*(\d+)\s*$")
# Peak-table columns that carry numbers but are not samples (a GRanges data frame has width/strand/score).
_PEAK_ANNOTATION_COLUMNS = {"width", "strand", "score", "summit", "length"}
_COORDINATE_ALIASES = {"chrom": ("chrom", "chr", "chromosome", "seqnames"),
                       "start": ("start", "chromstart"), "end": ("end", "chromend")}
NORMALIZATIONS = {
    "deseq2_median_of_ratios",
    "total_reads_in_peaks",
    "user_supplied_size_factors",
}
DAR_ALIASES = {
    "chrom": ("chrom", "chr", "chromosome"),
    "start": ("start", "chromstart"),
    "end": ("end", "chromend", "stop"),
    "log2FoldChange": ("log2foldchange", "log2fc", "logfc"),
    "padj": ("padj", "fdr", "qvalue", "adj.p.val"),
    "pvalue": ("pvalue", "p.value", "pval"),
    "baseMean": ("basemean", "mean", "base_mean"),
    "stat": ("stat", "waldstat", "wald_stat"),
    "peak_id": ("peak_id", "peak", "region"),
}


class ATACError(ValueError):
    """Base class for stable ATAC validation errors."""

    code = "ATAC_ERROR"


class PeakCountMatrixError(ATACError):
    """Raised for an invalid peak count matrix."""

    code = "PEAK_COUNT_MATRIX_INVALID"


class DARSchemaError(ATACError):
    """Raised for an invalid DAR table."""

    code = "DAR_SCHEMA_INVALID"


class CoordinateSystemError(ATACError):
    """Raised for unsupported or invalid coordinates."""

    code = "COORDINATE_SYSTEM_INVALID"


class GenomeBuildError(ATACError):
    """Raised for an unsupported genome build."""

    code = "GENOME_BUILD_UNSUPPORTED"


class ReferenceAnnotationError(ATACError):
    """Raised when a pinned annotation is unavailable or invalid."""

    code = "REFERENCE_ANNOTATION_INVALID"


class InsufficientSampleError(ATACError):
    """Raised when a contrast has fewer than two samples in either group."""

    code = "INSUFFICIENT_SAMPLES"


@dataclass(frozen=True)
class ValidationResult:
    """Schema-validation details with the standardized table when valid."""

    valid: bool
    data: pd.DataFrame | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    transforms: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class TransformLog:
    """Record an explicit coordinate/chromosome conversion."""

    name: str
    applied: bool
    affected_rows: int
    total_rows: int
    success_rate: float
    details: Mapping[str, Any] = field(default_factory=dict)


def _transform_record(name: str, affected_rows: int, total_rows: int,
                      details: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "applied": affected_rows > 0,
        "affected_rows": affected_rows,
        "total_rows": total_rows,
        "success_rate": 1.0,
        "details": dict(details),
    }


def _read_frame(file_obj: BinaryIO | TextIO | bytes | str, sep: str, *, dtype=None, compression="infer") -> pd.DataFrame:
    if sep not in {",", "\t"}:
        raise ValueError("Separator must be comma or tab.")
    if isinstance(file_obj, bytes):
        file_obj = io.BytesIO(file_obj)
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    return pd.read_csv(file_obj, sep=sep, dtype=dtype, compression=compression)


MIN_PEAKS_FOR_MEDIAN_OF_RATIOS = 20


def _validated_counts(values: pd.DataFrame) -> pd.DataFrame:
    """Validate original count values before converting to signed int64."""
    maximum = np.iinfo(np.int64).max
    def convert(value: Any) -> int:
        message = "Counts must be non-negative integers without missing values and within int64 range."
        if isinstance(value, (bool, np.bool_)):
            raise PeakCountMatrixError(message)
        # Floats at this boundary can already have lost an adjacent integer.
        if isinstance(value, (float, np.floating)):
            precision = np.finfo(type(value)).nmant + 1
            if abs(value) >= 2**precision:
                raise PeakCountMatrixError("Large floating-point counts cannot be validated exactly; supply integer values.")
        token = str(value).strip()
        if len(token) > 256 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", token):
            raise PeakCountMatrixError(message)
        try:
            number = Decimal(token)
            if (not number.is_finite() or number < 0 or number > maximum
                    or number != number.to_integral_value()):
                raise PeakCountMatrixError(message)
            return int(number)
        except (InvalidOperation, ValueError, OverflowError):
            raise PeakCountMatrixError(message) from None
    return pd.DataFrame({column: [convert(value) for value in values[column].to_numpy()]
                         for column in values.columns}, index=values.index, dtype=np.int64)


def _coordinate_integer(value: Any, label: str) -> int:
    """Parse a coordinate without first rounding through floating point."""
    message = f"{label} must contain integers within int64 range; {label} >= 0 is required."
    if isinstance(value, (bool, np.bool_)):
        raise CoordinateSystemError(message)
    if isinstance(value, (float, np.floating)):
        if abs(value) >= 2 ** (np.finfo(type(value)).nmant + 1):
            raise CoordinateSystemError(f"{label} floating-point value cannot be validated exactly.")
    token = str(value).strip()
    if len(token) > 256 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", token):
        raise CoordinateSystemError(message)
    try:
        number = Decimal(token)
        if (not number.is_finite() or number < 0 or number > np.iinfo(np.int64).max
                or number != number.to_integral_value()):
            raise CoordinateSystemError(message)
        return int(number)
    except (InvalidOperation, ValueError, OverflowError):
        raise CoordinateSystemError(message) from None


def _window_size(value: Any, label: str) -> Fraction:
    """Keep fractional window boundaries exact rather than rounding them."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating, Decimal)):
        raise ValueError(f"{label} must be a finite non-negative number.")
    if isinstance(value, (float, np.floating)) and abs(value) >= 2 ** (np.finfo(type(value)).nmant + 1):
        raise ValueError(f"{label} floating-point value cannot be validated exactly.")
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number < 0 or number > np.iinfo(np.int64).max or number.as_tuple().exponent < -256:
            raise ValueError(f"{label} must be a finite non-negative number within the supported range.")
        return Fraction(number)
    except (InvalidOperation, OverflowError):
        raise ValueError(f"{label} must be a finite non-negative number.") from None


def _read_frame_pair(file_obj: BinaryIO | TextIO | bytes | str, sep: str, *, include_header=False):
    """Parse inferred and textual views of exactly the same input snapshot."""
    compression = "infer"
    if not isinstance(file_obj, bytes) and not hasattr(file_obj, "read"):
        from pandas.io.common import infer_compression
        compression = infer_compression(str(file_obj), "infer")
    if isinstance(file_obj, bytes):
        snapshot = file_obj
    elif hasattr(file_obj, "read"):
        if hasattr(file_obj, "seekable") and file_obj.seekable():
            file_obj.seek(0)
        snapshot = file_obj.read()
    else:
        snapshot = Path(file_obj).read_bytes()
    source = io.StringIO(snapshot) if isinstance(snapshot, str) else io.BytesIO(snapshot)
    if include_header:
        source.seek(0)
        header = pd.read_csv(source, sep=sep, header=None, nrows=1, dtype=str,
                             keep_default_na=False, compression=compression).iloc[0].tolist()
    pair = (_read_frame(source, sep, compression=compression),
            _read_frame(source, sep, dtype=str, compression=compression))
    return (*pair, header) if include_header else pair


def parse_peak_coordinates(index_or_columns: pd.Index | pd.Series | pd.DataFrame | Sequence[str],
                           coordinate_system: str = "0-based") -> pd.DataFrame:
    """Parse peak coordinates using the declared coordinate-system rules.

    Returned coordinates remain in the declared system. Callers that accept
    1-based closed input convert it to BRIM's 0-based half-open standard only
    after this validation succeeds.
    """
    if coordinate_system not in {"0-based", "1-based"}:
        raise CoordinateSystemError("coordinate_system must be '0-based' or '1-based'.")
    if isinstance(index_or_columns, pd.DataFrame):
        missing = {"chrom", "start", "end"}.difference(index_or_columns.columns)
        if missing:
            raise CoordinateSystemError("Missing coordinate columns: " + ", ".join(sorted(missing)))
        result = index_or_columns[["chrom", "start", "end"]].copy()
    else:
        values = pd.Index(index_or_columns).astype(str)
        parsed = values.to_series(index=range(len(values))).str.extract(PEAK_PATTERN)
        if parsed.isna().any().any():
            bad = values[parsed.isna().any(axis=1).to_numpy()].tolist()[:5]
            raise CoordinateSystemError("Invalid peak coordinate(s): " + ", ".join(bad))
        parsed.columns = ["chrom", "start", "end"]
        result = parsed
    # A missing chromosome (empty cell or NA) must not become the text "nan".
    result["chrom"] = result["chrom"].where(result["chrom"].notna(), "").astype(str).str.strip()
    for column in ("start", "end"):
        result[column] = pd.Series([_coordinate_integer(value, column)
                                    for value in result[column].to_numpy()],
                                   index=result.index, dtype=np.int64)
    if (result["chrom"] == "").any():
        raise CoordinateSystemError("Coordinates require non-empty chrom.")
    if coordinate_system == "0-based":
        if (result["start"] < 0).any() or (result["end"] <= result["start"]).any():
            raise CoordinateSystemError("Coordinates require start >= 0 and end > start.")
    elif (result["start"] < 1).any() or (result["end"] < result["start"]).any():
        raise CoordinateSystemError("1-based closed coordinates require start >= 1 and end >= start.")
    result["peak_id"] = result["chrom"] + ":" + result["start"].astype(str) + "-" + result["end"].astype(str)
    return result.reset_index(drop=True)


def _check_sample_headers(names: Sequence[Any]) -> None:
    """Reject blank, duplicated or coordinate-like sample names before pandas renames them."""
    cleaned = [str(name).strip() for name in names]
    if any(name == "" for name in cleaned):
        raise PeakCountMatrixError("Sample names must not be empty.")
    duplicated = sorted({name for name in cleaned if cleaned.count(name) > 1})
    if duplicated:
        raise PeakCountMatrixError("Duplicate sample names: " + ", ".join(duplicated))
    reserved = sorted({name for name in cleaned if name.lower() in {"chrom", "start", "end", "peak_id"}})
    if reserved:
        raise PeakCountMatrixError("Sample names must not reuse coordinate column names: " + ", ".join(reserved))


def _text_peak_id_column(raw_tokens: pd.DataFrame):
    """Return the name of a non-numeric 'peak_id' column (an identifier, not a sample), if present."""
    for column in raw_tokens.columns:
        if str(column).strip().lower() == "peak_id":
            if pd.to_numeric(raw_tokens[column], errors="coerce").isna().any():
                return column
    return None


def read_peak_count_matrix(file_obj: BinaryIO | TextIO | bytes | str, sep: str,
                           coordinate_column_mode: str, coordinate_system: str) -> pd.DataFrame:
    """Read and validate an integer peak-by-sample count matrix."""
    if coordinate_system not in {"0-based", "1-based"}:
        raise CoordinateSystemError("coordinate_system must be '0-based' or '1-based'.")
    # Preserve the historical coordinate dtype inference, but read count
    # tokens separately so pandas cannot round them before validation.
    raw, raw_tokens, header = _read_frame_pair(file_obj, sep, include_header=True)
    if coordinate_column_mode == "index":
        _check_sample_headers(header[1:])
    elif coordinate_column_mode == "columns":
        remaining = list(header)
        # BRIM's own export (ATAC/peak_counts.csv) carries a text peak_id column beside the coordinates;
        # accept it as an identifier.  A numeric column named peak_id would be a sample, so it is not dropped.
        peak_id_column = _text_peak_id_column(raw_tokens)
        if peak_id_column is not None:
            remaining = [name for name in remaining if name != peak_id_column]
        for name, aliases in _COORDINATE_ALIASES.items():
            for position, column in enumerate(remaining):
                if str(column).strip().lower() in aliases:
                    del remaining[position]
                    break
        annotation = [str(c).strip() for c in remaining if str(c).strip().lower() in _PEAK_ANNOTATION_COLUMNS]
        if annotation:
            raise PeakCountMatrixError("These columns are peak annotation, not samples; remove them from the file: "
                                       + ", ".join(annotation))
        _check_sample_headers(remaining)
    if coordinate_column_mode == "index":
        if raw.shape[1] < 2:
            raise PeakCountMatrixError("Index mode requires a coordinate column and samples.")
        coordinates = parse_peak_coordinates(raw.iloc[:, 0].astype(str), coordinate_system)
        values = raw_tokens.iloc[:, 1:].copy()
    elif coordinate_column_mode == "columns":
        lowered = {str(column).strip().lower(): column for column in raw.columns}
        source_columns = []
        for name, aliases in _COORDINATE_ALIASES.items():
            found = next((lowered[alias] for alias in aliases if alias in lowered), None)
            if found is None:
                raise PeakCountMatrixError("Column mode requires chrom, start, and end.")
            source_columns.append(found)
        coordinate_source = raw[source_columns].copy()
        coordinate_source[source_columns[1:]] = raw_tokens[source_columns[1:]]
        coordinates = parse_peak_coordinates(coordinate_source.set_axis(["chrom", "start", "end"], axis=1), coordinate_system)
        values = raw_tokens.drop(columns=source_columns + ([peak_id_column] if peak_id_column is not None else []))
    else:
        raise PeakCountMatrixError("coordinate_column_mode must be 'index' or 'columns'.")
    transforms: list[dict[str, Any]] = []
    if coordinate_system == "1-based":
        coordinates["start"] -= 1
        if (coordinates["start"] < 0).any():
            raise CoordinateSystemError("1-based coordinates require start >= 1.")
        coordinates["peak_id"] = (
            coordinates["chrom"] + ":" + coordinates["start"].astype(str)
            + "-" + coordinates["end"].astype(str)
        )
        transforms.append(_transform_record(
            "one_based_closed_to_zero_based_half_open", len(coordinates), len(coordinates),
            {"source": "1-based closed", "target": "0-based half-open"},
        ))
    if values.empty or values.columns.duplicated().any():
        raise PeakCountMatrixError("At least one uniquely named sample column is required"
                                   + (" (the table has a header but no peak rows)." if values.shape[1] and values.empty else "."))
    numeric = _validated_counts(values)
    if not (numeric > 0).any(axis=0).all():
        raise PeakCountMatrixError("Every sample must have a positive library size.")
    numeric.columns = [str(name).strip() for name in numeric.columns]      # same names as the RNA reader, so groups pre-fill
    result = pd.concat([coordinates, numeric.astype(np.int64).reset_index(drop=True)], axis=1)
    if result["peak_id"].duplicated().any():
        raise PeakCountMatrixError("Duplicate peak coordinates are not allowed.")
    result.attrs["transforms"] = transforms
    return result


def _classify_dar(result: pd.DataFrame, padj_threshold: float,
                  lfc_threshold: float) -> pd.DataFrame:
    if not 0 <= padj_threshold <= 1:
        raise ValueError("padj_threshold must be between 0 and 1.")
    if lfc_threshold < 0:
        raise ValueError("lfc_threshold must be non-negative.")
    tested = ~result["padj_is_na"] & ~result["lfc_is_na"]
    significant = (
        tested
        & result["padj"].lt(padj_threshold)
        & result["log2FoldChange"].abs().ge(lfc_threshold)
        & result["log2FoldChange"].ne(0)
    )
    result["is_significant"] = significant
    result["accessibility_direction"] = "not_significant"
    result.loc[~tested, "accessibility_direction"] = "not_tested"
    result.loc[significant & result["log2FoldChange"].gt(0), "accessibility_direction"] = "opening"
    result.loc[significant & result["log2FoldChange"].lt(0), "accessibility_direction"] = "closing"
    return result


def _standard_dar(data: pd.DataFrame, source_mode: str, padj_threshold: float,
                  lfc_threshold: float, *, preserve_na_flags: bool = False) -> pd.DataFrame:
    result = data.copy()
    if not preserve_na_flags:
        result["padj_is_na"] = result["padj"].isna()
        result["lfc_is_na"] = result["log2FoldChange"].isna()
    result["padj"] = result["padj"].fillna(1.0)
    result["log2FoldChange"] = result["log2FoldChange"].fillna(0.0)
    if "pvalue" not in result:
        result["pvalue"] = np.nan
    for column in ("baseMean", "stat"):
        if column not in result:
            result[column] = np.nan
    result["source_mode"] = source_mode
    if "input_row" not in result:
        result["input_row"] = np.arange(len(result), dtype=np.int64)
    result = _classify_dar(result, padj_threshold, lfc_threshold)
    standard_columns = [
        "peak_id", "chrom", "start", "end", "log2FoldChange", "pvalue", "padj",
        "padj_is_na", "lfc_is_na", "is_significant", "accessibility_direction",
        "baseMean", "stat", "input_row", "source_mode",
    ]
    optional_columns = [column for column in ("gene", "annotation") if column in result]
    return result[standard_columns + optional_columns]


def _validate_size_factors(size_factors: Mapping[str, float] | pd.Series | None,
                           samples: pd.Index) -> pd.Series:
    if size_factors is None:
        raise ValueError("User-supplied size factors are required for the selected normalization.")
    factors = pd.Series(size_factors, dtype=float)
    missing = samples.difference(factors.index)
    extra = factors.index.difference(samples)
    if len(missing) or len(extra):
        details = []
        if len(missing):
            details.append("missing: " + ", ".join(map(str, missing)))
        if len(extra):
            details.append("unexpected: " + ", ".join(map(str, extra)))
        raise ValueError("Size factor sample mismatch (" + "; ".join(details) + ").")
    factors = factors.loc[samples]
    if not np.isfinite(factors).all() or factors.le(0).any():
        raise ValueError("Size factors must be finite positive numbers.")
    return factors / float(np.exp(np.log(factors).mean()))


def _fit_deseq2_with_fixed_size_factors(dds: Any, factors: pd.Series) -> None:
    """Run PyDESeq2's public fitting stages with externally selected factors."""
    dds.obs["size_factors"] = factors.loc[dds.obs_names].to_numpy()
    dds.layers["normed_counts"] = dds.X / dds.obs["size_factors"].to_numpy()[:, None]
    dds.var["_normed_means"] = dds.layers["normed_counts"].mean(axis=0)
    dds.fit_genewise_dispersions()
    dds.fit_dispersion_trend()
    dds.fit_dispersion_prior()
    dds.fit_MAP_dispersions()
    dds.fit_LFC()
    dds.calculate_cooks()
    if dds.refit_cooks:
        dds.refit()
    dds.cooks_outlier()


def run_dar(counts_df: pd.DataFrame, metadata: pd.DataFrame, ref_condition: str,
            test_condition: str, normalization: str, n_cpus: int,
            padj_threshold: float, lfc_threshold: float,
            prefilter_enabled: bool = False, prefilter_total_count: int = 10,
            size_factors: Mapping[str, float] | pd.Series | None = None, *,
            allow_single_replicate: bool = False) -> pd.DataFrame:
    """Estimate DARs with an explicitly selected normalization method."""
    if normalization not in NORMALIZATIONS:
        raise ValueError("Unsupported normalization. Explicitly select a documented method.")
    if type(allow_single_replicate) is not bool:
        raise ValueError("allow_single_replicate must be a boolean.")
    if n_cpus < 1:
        raise ValueError("n_cpus must be at least 1.")
    if prefilter_total_count < 0:
        raise ValueError("prefilter_total_count must be non-negative.")
    required = {"peak_id", "chrom", "start", "end"}
    if not required.issubset(counts_df.columns):
        raise PeakCountMatrixError("Count matrix must include standardized peak coordinates.")
    if ref_condition == test_condition:
        raise ValueError("Reference and test conditions must differ.")
    if "condition" not in metadata or metadata.index.duplicated().any():
        raise PeakCountMatrixError("Metadata requires a condition column and unique sample names.")
    if counts_df["peak_id"].duplicated().any():
        raise PeakCountMatrixError("Duplicate peak_id values are not allowed.")
    parse_peak_coordinates(counts_df[["chrom", "start", "end"]])
    sample_columns = [column for column in counts_df.columns if column not in required]
    selected_metadata = metadata.loc[metadata["condition"].isin([ref_condition, test_condition])].copy()
    group_counts = selected_metadata["condition"].value_counts()
    if any(group_counts.get(group, 0) < 1 for group in (ref_condition, test_condition)):
        raise InsufficientSampleError("Both contrast groups must contain at least one sample.")
    if not allow_single_replicate and any(group_counts.get(group, 0) < 2 for group in (ref_condition, test_condition)):
        raise InsufficientSampleError("DAR requires at least two samples in each contrast group.")
    if sum(group_counts.get(group, 0) for group in (ref_condition, test_condition)) <= 2:
        raise InsufficientSampleError("DAR cannot estimate dispersion when both groups have only one sample. Add biological replicates.")
    missing = selected_metadata.index.difference(sample_columns)
    if len(missing):
        raise PeakCountMatrixError("Metadata samples missing from count matrix: " + ", ".join(map(str, missing)))
    values = _validated_counts(counts_df.set_index("peak_id").loc[:, selected_metadata.index])
    if prefilter_enabled:
        keep = pd.Series((sum(map(int, row)) >= prefilter_total_count
                          for row in values.itertuples(index=False, name=None)), index=values.index)
    else:
        keep = pd.Series(True, index=values.index)
    filtered = values.loc[keep]
    if filtered.empty:
        raise PeakCountMatrixError("Pre-filtering removed every peak.")
    library_totals = [sum(map(int, filtered[column])) for column in filtered.columns]
    if any(total == 0 for total in library_totals):
        raise PeakCountMatrixError("Every selected sample must retain a positive library size after filtering.")
    # PyDESeq2 uses floating point calculations; larger totals cannot be
    # represented as consecutive integers in float64. Fail before the engine.
    if (any(total > 2**53 for total in library_totals)
            or any(sum(map(int, row)) > 2**53 for row in filtered.itertuples(index=False, name=None))):
        raise PeakCountMatrixError("Selected count totals exceed the safe integer range for float64 analysis.")
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    dds = DeseqDataSet(counts=filtered.T, metadata=selected_metadata, design="~condition",
                       refit_cooks=True, n_cpus=n_cpus)
    if normalization == "deseq2_median_of_ratios":
        if size_factors is not None:
            raise ValueError("size_factors may only be supplied with user_supplied_size_factors.")
        dds.deseq2()
        fitted_factors = pd.Series(dds.obs["size_factors"], index=dds.obs_names, dtype=float)
    else:
        if normalization == "total_reads_in_peaks":
            if size_factors is not None:
                raise ValueError("size_factors may only be supplied with user_supplied_size_factors.")
            libraries = pd.Series(library_totals, index=filtered.columns, dtype=float)
            fitted_factors = libraries / float(np.exp(np.log(libraries).mean()))
        else:
            fitted_factors = _validate_size_factors(size_factors, selected_metadata.index)
        _fit_deseq2_with_fixed_size_factors(dds, fitted_factors)
    stats = DeseqStats(dds, contrast=["condition", test_condition, ref_condition], n_cpus=n_cpus)
    stats.summary()
    raw = stats.results_df.copy()
    source_rows = pd.Series(np.arange(len(counts_df), dtype=np.int64), index=counts_df["peak_id"])
    coordinates = counts_df.set_index("peak_id").loc[raw.index, ["chrom", "start", "end"]]
    coordinates["input_row"] = source_rows.loc[raw.index].to_numpy()
    result = _standard_dar(coordinates.join(raw).reset_index(), "count_matrix",
                           padj_threshold, lfc_threshold).sort_values("padj", kind="stable")
    minimum_n = min(group_counts[ref_condition], group_counts[test_condition])
    if minimum_n == 1:
        warnings = ["At least one group has n=1; its within-group variability cannot be assessed. At least 3 independent biological samples per group are recommended. Sample counts reflect assigned columns, not proven independence. / 1検体の群では群内のばらつきを評価できません。各群3検体以上を推奨します。列数は生物学的独立性を保証しません。"]
    elif minimum_n == 2:
        warnings = ["At least one group has n=2; dispersion estimates are unstable and results are exploratory. At least 3 independent biological samples per group are recommended. Sample counts reflect assigned columns, not proven independence. / 2検体の群では推定が不安定になり得ます。各群3検体以上を推奨します。列数は生物学的独立性を保証しません。"]
    elif minimum_n == 3:
        warnings = ["At least one group has n=3; statistical power is limited for ATAC-seq."]
    else:
        warnings = []
    sample_size_warning = bool(warnings)
    if normalization == "deseq2_median_of_ratios" and len(filtered) < MIN_PEAKS_FOR_MEDIAN_OF_RATIOS:
        # The median of ratios needs many peaks that do not change.  With a handful, one real change moves the
        # size factors and a constant peak can come out as significantly "closing" (or the true change vanishes).
        warnings = [*warnings, (
            f"Only {len(filtered)} peaks were analysed; DESeq2 median-of-ratios size factors are unreliable below "
            f"{MIN_PEAKS_FOR_MEDIAN_OF_RATIOS} peaks, so log2FC and padj may be wrong. Use total reads in peaks or supply size factors, "
            f"or analyse more peaks. / 解析したピークが{len(filtered)}個しかなく、DESeq2のmedian-of-ratiosによる"
            f"サイズ因子は{MIN_PEAKS_FOR_MEDIAN_OF_RATIOS}個未満では信頼できません。log2FCとpadjが誤る可能性があります。")]
    result.attrs["warnings"] = warnings
    result.attrs["sample_size_warning"] = sample_size_warning
    result.attrs["minimum_group_size"] = int(minimum_n)
    result.attrs["normalization"] = normalization
    result.attrs["size_factors"] = {str(sample): float(fitted_factors.loc[sample])
                                    for sample in selected_metadata.index}
    result.attrs["prefilter"] = {"enabled": prefilter_enabled, "total_count_threshold": prefilter_total_count,
                                  "input_peaks": len(values), "excluded_peaks": int((~keep).sum()),
                                  "analyzed_peaks": len(filtered)}
    result.attrs["samples_by_condition"] = {str(key): int(value) for key, value in group_counts.items()}
    result.attrs["transforms"] = list(counts_df.attrs.get("transforms", ()))
    return result


def read_dar_table(file_obj: BinaryIO | TextIO | bytes | str, sep: str,
                   padj_threshold: float, lfc_threshold: float,
                   coordinate_system: str,
                   column_map: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Read a DAR table; ``column_map`` maps standard names to source names."""
    raw, raw_tokens, header = _read_frame_pair(file_obj, sep, include_header=True)
    flag_names = {"padj_is_na", "lfc_is_na"}
    flag_headers = [str(name).strip().casefold() for name in header
                    if str(name).strip().casefold() in flag_names]
    if len(flag_headers) != len(set(flag_headers)):
        raise DARSchemaError("Duplicate DAR NA flag columns are not allowed.")
    for target, source in (column_map or {}).items():
        if str(target).strip().casefold() in flag_names or str(source).strip().casefold() in flag_names:
            raise DARSchemaError("NA flag columns cannot be remapped.")
    flag_mapping = {name: str(name).strip().casefold() for name in raw.columns
                    if str(name).strip().casefold() in flag_names}
    raw = raw.rename(columns=flag_mapping)
    raw_tokens = raw_tokens.rename(columns=flag_mapping)
    mapping = {source: target for target, source in (column_map or {}).items()}
    renamed = raw.rename(columns=mapping)
    tokens = raw_tokens.rename(columns=mapping)
    if renamed.columns.duplicated().any():
        raise DARSchemaError("Column mapping creates duplicate DAR columns.")
    normalized = {str(column).strip().lower(): column for column in renamed.columns}
    for target, aliases in DAR_ALIASES.items():
        if target not in renamed:
            matches = [normalized[alias] for alias in aliases if alias in normalized]
            if len(matches) == 1:
                renamed = renamed.rename(columns={matches[0]: target})
                tokens = tokens.rename(columns={matches[0]: target})
    for column in ("start", "end", "padj_is_na", "lfc_is_na"):
        if column in renamed and column in tokens:
            renamed[column] = tokens[column]
    validation = validate_dar_table(renamed, coordinate_system, padj_threshold, lfc_threshold)
    if not validation.valid:
        raise DARSchemaError("; ".join(validation.errors))
    return validation.data


def validate_dar_table(df: pd.DataFrame, coordinate_system: str,
                       padj_threshold: float, lfc_threshold: float) -> ValidationResult:
    """Validate and standardize an analyzed DAR table without dropping NA padj."""
    errors = []
    if df.columns.duplicated().any():
        return ValidationResult(False, errors=("Duplicate DAR columns are not allowed.",))
    if len(df) == 0:
        return ValidationResult(False, errors=("The DAR table contains no peaks (header only?).",))
    flag_names = {"padj_is_na", "lfc_is_na"}
    normalized_flags = [str(c).strip().casefold() for c in df.columns
                        if str(c).strip().casefold() in flag_names]
    if len(normalized_flags) != len(set(normalized_flags)):
        return ValidationResult(False, errors=("Duplicate DAR NA flag columns are not allowed.",))
    df = df.rename(columns={c: str(c).strip().casefold() for c in df.columns
                            if str(c).strip().casefold() in flag_names})
    present_flags = flag_names.intersection(df.columns)
    if present_flags and present_flags != flag_names:
        return ValidationResult(False, errors=("Both DAR NA flag columns are required together.",))
    explicit_flags = bool(present_flags)
    required = {"chrom", "start", "end", "log2FoldChange", "padj"}
    missing = required.difference(df.columns)
    if missing:
        return ValidationResult(False, errors=("Missing required columns: " + ", ".join(sorted(missing)),))
    if coordinate_system not in {"0-based", "1-based"}:
        return ValidationResult(False, errors=("coordinate_system must be '0-based' or '1-based'.",))
    result = df.copy()
    if explicit_flags:
        for flag in ("padj_is_na", "lfc_is_na"):
            def parse_flag(value):
                if isinstance(value, (bool, np.bool_)):
                    return bool(value)
                if isinstance(value, str) and value.strip().casefold() in {"true", "false"}:
                    return value.strip().casefold() == "true"
                raise ValueError
            try:
                result[flag] = result[flag].map(parse_flag).astype(bool)
            except ValueError:
                return ValidationResult(False, errors=(f"{flag} must contain only true or false.",))
    for column in ("log2FoldChange", "padj", "pvalue", "baseMean", "stat"):
        if column not in result:
            continue
        original = result[column]
        converted = pd.to_numeric(original, errors="coerce")
        if pd.api.types.is_bool_dtype(original):
            errors.append(f"{column} must be numeric when provided.")
        elif (original.notna() & converted.isna()).any():
            errors.append(f"{column} must be numeric when provided.")
        result[column] = converted
    if result["chrom"].isna().any() or result["chrom"].astype(str).str.strip().eq("").any():
        errors.append("chrom must be non-empty and non-missing.")
    try:
        coordinates = parse_peak_coordinates(result[["chrom", "start", "end"]], coordinate_system)
        result["start"] = coordinates["start"].to_numpy()
        result["end"] = coordinates["end"].to_numpy()
    except CoordinateSystemError as exc:
        errors.append(str(exc))
    if explicit_flags:
        for flag, column, placeholder in (("padj_is_na", "padj", 1.0),
                                           ("lfc_is_na", "log2FoldChange", 0.0)):
            values = result[column]
            is_missing = values.isna()
            finite = np.isfinite(values.fillna(np.inf))
            valid = ((result[flag] & (is_missing | (finite & values.eq(placeholder)))) |
                     (~result[flag] & ~is_missing & finite))
            if not valid.all():
                errors.append(f"{flag} conflicts with {column} or its value is not finite.")
    else:
        finite_lfc = np.isfinite(result["log2FoldChange"].fillna(np.inf))
        if not finite_lfc.all():
            errors.append("log2FoldChange must be finite. Rows with a missing log2FoldChange (for example zero-count "
                          "peaks from DESeq2) need explicit padj_is_na / lfc_is_na flag columns.")
    if result["padj"].dropna().lt(0).any() or result["padj"].dropna().gt(1).any():
        errors.append("padj must be between 0 and 1 or NA.")
    if "pvalue" in result and (result["pvalue"].dropna().lt(0).any() or result["pvalue"].dropna().gt(1).any()):
        errors.append("pvalue must be between 0 and 1 or NA.")
    if "baseMean" in result and (result["baseMean"].dropna().lt(0).any()
                                  or not np.isfinite(result["baseMean"].dropna()).all()):
        errors.append("baseMean must be finite, non-negative, or NA.")
    if "stat" in result and not np.isfinite(result["stat"].dropna()).all():
        errors.append("stat must be finite or NA.")
    transforms = []
    if coordinate_system == "1-based" and not errors:
        result["start"] -= 1
        transforms.append(_transform_record(
            "one_based_closed_to_zero_based_half_open", len(result), len(result),
            {"source": "1-based closed", "target": "0-based half-open"},
        ))
    if not errors and ((result["start"] < 0).any() or (result["end"] <= result["start"]).any()):
        errors.append("Coordinates require start >= 0 and end > start.")
    if errors:
        return ValidationResult(False, errors=tuple(dict.fromkeys(errors)), transforms=tuple(transforms))
    result["start"] = result["start"].astype(np.int64)
    result["end"] = result["end"].astype(np.int64)
    if "peak_id" not in result:
        result["peak_id"] = (result["chrom"].astype(str) + ":" + result["start"].astype(str)
                             + "-" + result["end"].astype(str))
    if (result["peak_id"].isna().any() or result["peak_id"].astype(str).str.strip().eq("").any()):
        return ValidationResult(False, errors=("peak_id must be non-empty and non-missing.",))
    if result["peak_id"].duplicated().any():
        return ValidationResult(False, errors=("Duplicate peak_id values are not allowed.",))
    if explicit_flags:
        transforms.append(_transform_record(
            "dar_explicit_na_flags", len(result), len(result),
            {"source": "explicit_standard_columns", "padj_source": "explicit",
             "lfc_source": "explicit", "padj_na_rows": int(result["padj_is_na"].sum()),
             "lfc_na_rows": int(result["lfc_is_na"].sum()), "total_rows": len(result)},
        ))
    standardized = _standard_dar(result, "dar_table", padj_threshold, lfc_threshold,
                                 preserve_na_flags=explicit_flags)
    standardized.attrs["transforms"] = list(transforms)
    return ValidationResult(True, standardized, transforms=tuple(transforms))


def standardize_chromosomes(df: pd.DataFrame, build: str) -> tuple[pd.DataFrame, TransformLog]:
    """Explicitly standardize chromosome names for a selected build."""
    aliases = {"GRCh38": "hg38", "GRCm38": "mm10"}
    selected = aliases.get(build, build)
    if selected not in {"hg38", "mm10"}:
        raise GenomeBuildError("Supported builds are hg38/GRCh38 and mm10/GRCm38.")
    result = df.copy()
    if "chrom" not in result:
        raise CoordinateSystemError("chrom column is required.")
    if result["chrom"].isna().any():
        raise CoordinateSystemError("Chromosome names must not be missing.")
    original = result["chrom"].astype(str)
    if original.str.strip().eq("").any():
        raise CoordinateSystemError("Chromosome names must not be empty.")
    normalized = original.str.strip().str.replace(r"^chr", "", regex=True, flags=re.IGNORECASE)
    lowered = normalized.str.lower()
    normalized = normalized.mask(lowered.isin(["x", "y"]), normalized.str.upper())
    normalized = normalized.mask(lowered.isin(["m", "mt"]), "M")
    result["chrom"] = "chr" + normalized
    changed = result["chrom"] != original
    if "peak_id" in result and changed.any():
        if not {"start", "end"}.issubset(result.columns):
            raise CoordinateSystemError("start and end are required to update peak_id during chromosome conversion.")
        result["original_peak_id"] = result["peak_id"]
        # Only coordinate-style identifiers (chr1:100-200) follow the chromosome rename; a user's own IDs
        # ("peak_1") are kept, so a mapping file keyed by them still matches.
        # Only rows whose chromosome actually changed are rebuilt, so a row's ID never depends on other rows.
        coordinate_style = result["peak_id"].astype(str).str.match(PEAK_PATTERN) & changed
        rebuilt = (result["chrom"] + ":" + result["start"].astype(str)
                   + "-" + result["end"].astype(str))
        result["peak_id"] = result["peak_id"].where(~coordinate_style, rebuilt)
        if result["peak_id"].duplicated().any():
            raise CoordinateSystemError("Chromosome conversion produced duplicate peak_id values.")
    log = TransformLog("chromosome_names", bool(changed.any()), int(changed.sum()), len(result), 1.0,
                       {"build": selected, "rule": "add chr prefix; MT -> chrM"})
    return result, log


def load_gene_annotation(build: str) -> pd.DataFrame:
    """Load and checksum the pinned GENCODE table for an explicit build."""
    aliases = {"GRCh38": "hg38", "GRCm38": "mm10"}
    selected = aliases.get(build, build)
    if selected not in {"hg38", "mm10"}:
        raise GenomeBuildError("Supported builds are hg38/GRCh38 and mm10/GRCm38.")
    try:
        manifest = json.loads((REFERENCE_DIR / "manifest.json").read_text(encoding="utf-8"))
        record = manifest["files"][selected]
        path = REFERENCE_DIR / record["file"]
        reference_bytes = path.read_bytes()
        digest = hashlib.sha256(reference_bytes).hexdigest()
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ReferenceAnnotationError(f"Cannot load reference metadata for {selected}.") from error
    if digest != record["sha256"]:
        raise ReferenceAnnotationError(f"Reference checksum mismatch for {selected}.")
    reference_text = gzip.decompress(reference_bytes)
    table = pd.read_csv(io.BytesIO(reference_text), sep="\t")
    expected = {"chrom", "tss", "strand", "gene_id", "gene_symbol", "gene_type"}
    if not expected.issubset(table.columns) or table.empty or table["gene_id"].duplicated().any():
        raise ReferenceAnnotationError(f"Invalid reference table for {selected}.")
    tokens = pd.read_csv(io.BytesIO(reference_text), sep="\t", dtype=str)
    try:
        table["tss"] = [_coordinate_integer(value, "tss") for value in tokens["tss"].to_numpy()]
    except CoordinateSystemError as error:
        raise ReferenceAnnotationError(str(error)) from error
    table["reference_build"] = record["build"]
    table["reference_release"] = record["release"]
    table.attrs["reference"] = record
    return table


def _value(record: Any, name: str, default: Any = None) -> Any:
    return getattr(record, name, default)


def _edge(peak: Any, gene: Any, method: str, distance: int) -> dict[str, Any]:
    return {"peak_id": peak.peak_id, "chrom": peak.chrom, "start": int(peak.start), "end": int(peak.end),
            "gene_id": gene.gene_id, "gene_symbol": gene.gene_symbol, "mapping_method": method,
            "mapping_evidence_type": "distance_based_candidate" if method == "nearest_tss" else "promoter_overlap",
            "distance_to_tss": int(distance), "gene_strand": gene.strand,
            "reference_build": _value(gene, "reference_build"),
            "reference_release": _value(gene, "reference_release"),
            "atac_log2FoldChange": _value(peak, "log2FoldChange"),
            "atac_padj": _value(peak, "padj"),
            "atac_padj_is_na": _value(peak, "padj_is_na"),
            "atac_lfc_is_na": _value(peak, "lfc_is_na"),
            "user_mapping_score": None, "user_mapping_source": None}


EDGE_COLUMNS = [
    "peak_id", "chrom", "start", "end", "gene_id", "gene_symbol", "mapping_method",
    "mapping_evidence_type", "distance_to_tss", "gene_strand", "reference_build",
    "reference_release", "atac_log2FoldChange", "atac_padj", "atac_padj_is_na",
    "atac_lfc_is_na", "user_mapping_score", "user_mapping_source",
]


def read_peak_gene_mapping(file_obj: BinaryIO | TextIO | bytes | str, sep: str,
                           peaks: pd.DataFrame, coordinate_system: str | None = None) -> pd.DataFrame:
    """Read user-supplied links with explicit coordinate conversion when needed.

    Coordinate triples require a declared source coordinate system. ``peak_id``
    inputs are matched to the already-standardized DAR peak IDs and therefore
    do not accept an independent coordinate-system declaration.
    """
    raw, raw_tokens = _read_frame_pair(file_obj, sep)
    normalized = {str(column).strip().lower(): column for column in raw.columns}
    gene_column = next((normalized[name] for name in ("gene", "gene_id", "gene_symbol")
                        if name in normalized), None)
    if gene_column is None:
        raise ATACError("User mapping requires a gene, gene_id, or gene_symbol column.")
    peak_column = next((normalized[name] for name in ("peak_id", "peak") if name in normalized), None)
    if peak_column is None:
        coordinate_columns = [normalized.get(name) for name in ("chrom", "start", "end")]
        if any(column is None for column in coordinate_columns):
            raise ATACError("User mapping requires peak_id or chrom, start, and end columns.")
        if coordinate_system not in {"0-based", "1-based"}:
            raise CoordinateSystemError(
                "User mappings with chrom, start, and end require coordinate_system '0-based' or '1-based'."
            )
        coordinates = raw.loc[:, coordinate_columns].copy()
        coordinates[coordinate_columns[1:]] = raw_tokens[coordinate_columns[1:]]
        coordinates.columns = ["chrom", "start", "end"]
        parsed = parse_peak_coordinates(coordinates, coordinate_system)
        transforms: list[dict[str, Any]] = []
        if coordinate_system == "1-based":
            parsed["start"] -= 1
            parsed["peak_id"] = (
                parsed["chrom"] + ":" + parsed["start"].astype(str) + "-" + parsed["end"].astype(str)
            )
            transforms.append(_transform_record(
                "one_based_closed_to_zero_based_half_open", len(parsed), len(parsed),
                {"source": "1-based closed", "target": "0-based half-open", "input": "user_peak_gene_mapping"},
            ))
        raw["_peak_id"] = parsed["peak_id"].to_numpy()
        peak_column = "_peak_id"
    else:
        if coordinate_system is not None:
            raise CoordinateSystemError(
                "User mappings with peak_id use standardized DAR peak IDs; do not declare a coordinate system."
            )
        transforms = []
    if raw[peak_column].isna().any() or raw[peak_column].astype(str).str.strip().eq("").any():
        raise ATACError("User mapping peak identifiers must be non-empty.")
    if raw[gene_column].isna().any() or raw[gene_column].astype(str).str.strip().eq("").any():
        raise ATACError("User mapping genes must be non-empty.")
    if "peak_id" not in peaks:
        raise CoordinateSystemError("ATAC results require peak_id before user mapping.")
    peak_rows = peaks.set_index("peak_id", drop=False)
    unknown = sorted(set(raw[peak_column].astype(str)) - set(peak_rows.index.astype(str)))
    if unknown:
        shown = ", ".join(unknown[:5]) + (f" (and {len(unknown) - 5} more)" if len(unknown) > 5 else "")
        raise ATACError(
            "User mapping contains peak IDs that are absent from the validated DAR table: " + shown
            + ". Chromosome names in the DAR table are standardized to 'chr1' style, so a coordinate-style ID such as "
            "'1:100-200' will not match; use the DAR table's peak_id (see original_peak_id for the uploaded IDs)."
        )
    evidence_column = normalized.get("evidence_type")
    score_column = normalized.get("score")
    source_column = normalized.get("source")
    rows = []
    for _, values in raw.iterrows():
        peak = peak_rows.loc[str(values[peak_column])]
        gene = str(values[gene_column]).strip()
        evidence = "custom" if evidence_column is None else str(values[evidence_column])
        rows.append({
            "peak_id": peak["peak_id"], "chrom": peak["chrom"], "start": int(peak["start"]),
            "end": int(peak["end"]), "gene_id": gene, "gene_symbol": gene,
            "mapping_method": "user_provided", "mapping_evidence_type": evidence,
            "distance_to_tss": None, "gene_strand": None, "reference_build": None,
            "reference_release": None, "atac_log2FoldChange": peak.get("log2FoldChange"),
            "atac_padj": peak.get("padj"), "atac_padj_is_na": peak.get("padj_is_na"),
            "atac_lfc_is_na": peak.get("lfc_is_na"),
            "user_mapping_score": None if score_column is None else values[score_column],
            "user_mapping_source": None if source_column is None else values[source_column],
        })
    result = pd.DataFrame(rows, columns=EDGE_COLUMNS)
    # A repeated mapping row is one edge, not two (counts, provenance and later joins would double it).
    result = result.drop_duplicates(
        ["peak_id", "gene_id", "mapping_evidence_type", "user_mapping_score", "user_mapping_source"], ignore_index=True)
    result.attrs["coordinate_system"] = coordinate_system
    result.attrs["transforms"] = transforms
    return result


def map_peaks_to_promoters(peaks: pd.DataFrame, genes: pd.DataFrame, upstream: int,
                           downstream: int) -> pd.DataFrame:
    """Return every strand-aware promoter overlap as a separate edge."""
    upstream = _window_size(upstream, "upstream")
    downstream = _window_size(downstream, "downstream")
    peaks, genes = _validate_mapping_inputs(peaks, genes)
    rows = []
    for chrom, chromosome_peaks in peaks.groupby("chrom", sort=False):
        chromosome_genes = genes.loc[genes["chrom"] == chrom].copy()
        if chromosome_genes.empty:
            continue
        strands = {}
        for strand in ("+", "-"):
            strand_genes = chromosome_genes.loc[chromosome_genes["strand"] == strand].sort_values("tss")
            strands[strand] = ([int(value) for value in strand_genes["tss"]], list(strand_genes.itertuples(index=False)))
        for peak in chromosome_peaks.itertuples(index=False):
            for strand, (tss_values, gene_records) in strands.items():
                if strand == "+":
                    low, high = int(peak.start) - downstream, int(peak.end) + upstream
                else:
                    low, high = int(peak.start) - upstream, int(peak.end) + downstream
                left = bisect_left(tss_values, low)
                right = bisect_left(tss_values, high)
                for gene in gene_records[left:right]:
                    rows.append(_edge(peak, gene, "promoter", 0 if peak.start <= gene.tss < peak.end
                                      else min(abs(peak.start - gene.tss), abs(peak.end - 1 - gene.tss))))
    return pd.DataFrame(rows, columns=EDGE_COLUMNS)


def map_peaks_to_nearest_tss(peaks: pd.DataFrame, genes: pd.DataFrame, max_distance: int) -> pd.DataFrame:
    """Map peaks to all equally nearest TSS genes within an explicit distance."""
    max_distance = _window_size(max_distance, "max_distance")
    peaks, genes = _validate_mapping_inputs(peaks, genes)
    rows = []
    for chrom, chromosome_peaks in peaks.groupby("chrom", sort=False):
        chromosome_genes = genes.loc[genes["chrom"] == chrom].sort_values("tss")
        if chromosome_genes.empty:
            continue
        tss = [int(value) for value in chromosome_genes["tss"]]
        records = list(chromosome_genes.itertuples(index=False))
        for peak in chromosome_peaks.itertuples(index=False):
            left = bisect_left(tss, int(peak.start))
            right = bisect_left(tss, int(peak.end))
            candidates = list(range(left, right))
            if not candidates:
                if left:
                    left_start = bisect_left(tss, tss[left - 1])
                    candidates.extend(range(left_start, left))
                if right < len(tss):
                    right_end = bisect_right(tss, tss[right])
                    candidates.extend(range(right, right_end))
            distances = {index: (0 if peak.start <= tss[index] < peak.end else
                                 min(abs(peak.start - tss[index]), abs(peak.end - 1 - tss[index])))
                         for index in set(candidates)}
            if distances:
                nearest = min(distances.values())
                if nearest <= max_distance:
                    for index in sorted(i for i, distance in distances.items() if distance == nearest):
                        rows.append(_edge(peak, records[index], "nearest_tss", nearest))
    return pd.DataFrame(rows, columns=EDGE_COLUMNS)


def _validate_mapping_inputs(peaks: pd.DataFrame, genes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    peak_columns = {"peak_id", "chrom", "start", "end"}
    gene_columns = {"chrom", "tss", "strand", "gene_id", "gene_symbol"}
    if not peak_columns.issubset(peaks.columns):
        raise CoordinateSystemError("Peaks require peak_id, chrom, start, and end columns.")
    if not gene_columns.issubset(genes.columns):
        raise ReferenceAnnotationError("Genes require chrom, tss, strand, gene_id, and gene_symbol columns.")
    if peaks["peak_id"].duplicated().any():
        raise CoordinateSystemError("Duplicate peak_id values are not allowed for mapping.")
    parsed = parse_peak_coordinates(peaks[["chrom", "start", "end"]])
    peaks = peaks.copy()
    peaks[["start", "end"]] = parsed[["start", "end"]].to_numpy()
    genes = genes.copy()
    if not genes["strand"].isin(["+", "-"]).all():
        raise ReferenceAnnotationError("Gene strands must be '+' or '-'.")
    try:
        genes["tss"] = [_coordinate_integer(value, "tss") for value in genes["tss"].to_numpy()]
    except CoordinateSystemError as exc:
        raise ReferenceAnnotationError(str(exc)) from exc
    if genes["gene_id"].isna().any() or genes["gene_id"].astype(str).str.strip().eq("").any():
        raise ReferenceAnnotationError("gene_id must be non-empty and non-missing.")
    return peaks, genes


def merge_peak_gene_evidence(*edge_tables: pd.DataFrame) -> pd.DataFrame:
    """Merge only duplicate peak-gene evidence, preserving every biological edge."""
    nonempty = [table.copy() for table in edge_tables if table is not None and not table.empty]
    if not nonempty:
        return pd.DataFrame()
    combined = pd.concat(nonempty, ignore_index=True)
    key = ["peak_id", "gene_id"]
    if not set(key + ["mapping_method", "mapping_evidence_type"]).issubset(combined.columns):
        raise ValueError("Edge tables require peak_id, gene_id, mapping_method, and mapping_evidence_type.")
    # Vectorised: the first row of each (peak, gene) group is the representative row.
    # Only groups with more than one row need their method/evidence lists merged.
    combined["mapping_method"] = combined["mapping_method"].astype(str)
    combined["mapping_evidence_type"] = combined["mapping_evidence_type"].astype(str)
    merged = combined.drop_duplicates(key, keep="first").reset_index(drop=True)
    if combined.duplicated(key, keep=False).any():
        # Evidence for one peak-gene pair may come from several sources (user mapping, promoter, nearest TSS).  The
        # first row is the representative, but fields it lacks (distance, strand, build) are filled from the others.
        first_present = combined.groupby(key, sort=False, dropna=False).first()
        indexed = merged.set_index(key)
        indexed = indexed.fillna(first_present.reindex(indexed.index))
        if "gene_symbol" in indexed:
            symbols = combined.loc[combined["gene_symbol"].astype(str) != combined["gene_id"].astype(str)]
            symbols = symbols.drop_duplicates(key).set_index(key)["gene_symbol"]
            ids = indexed.index.get_level_values("gene_id").astype(str)
            placeholder = indexed["gene_symbol"].astype(str).to_numpy() == ids.to_numpy()
            better = symbols.reindex(indexed.index)
            use = placeholder & better.notna().to_numpy()
            indexed.loc[use, "gene_symbol"] = better[use].to_numpy()
        merged = indexed.reset_index()[list(combined.columns)]
    methods = [[value] for value in merged["mapping_method"]]
    evidence = [[value] for value in merged["mapping_evidence_type"]]
    repeated = combined.loc[combined.duplicated(key, keep=False)]
    if not repeated.empty:
        position = {pair: index for index, pair in enumerate(zip(merged["peak_id"], merged["gene_id"]))}
        for pair, group in repeated.groupby(key, sort=False, dropna=False):
            index = position[pair]
            methods[index] = list(dict.fromkeys(group["mapping_method"]))
            evidence[index] = list(dict.fromkeys(group["mapping_evidence_type"]))
    merged["mapping_methods"] = methods
    merged["mapping_evidence_types"] = evidence
    merged["mapping_method"] = [items[0] if len(items) == 1 else "multiple" for items in methods]
    merged["edge_id"] = [f"edge_{number}" for number in range(1, len(merged) + 1)]
    return merged


def summarize_atac_qc(peaks: pd.DataFrame, edges: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize counts and explicit settings without inferring thresholds."""
    mapped = set(edges["peak_id"]) if edges is not None and not edges.empty else set()
    input_peaks = len(peaks)
    summary = {
        "input_peaks": input_peaks,
        "mapped_peaks": len(mapped),
        "unmapped_peaks": input_peaks - len(mapped),
        "mapping_coverage": len(mapped) / input_peaks if input_peaks else 0.0,
        "mapping_edges": 0 if edges is None else len(edges),
        "settings": dict(settings),
    }
    if "padj_is_na" in peaks:
        summary["padj_is_na"] = int(peaks["padj_is_na"].astype(bool).sum())
    if "accessibility_direction" in peaks:
        summary["accessibility_directions"] = {
            str(key): int(value) for key, value in peaks["accessibility_direction"].value_counts().items()
        }
    if edges is not None and not edges.empty and "mapping_method" in edges:
        summary["mapping_methods"] = {
            str(key): int(value) for key, value in edges["mapping_method"].value_counts().items()
        }
    return summary


def export_peaks_as_bed(dar_df: pd.DataFrame, direction: str,
                        thresholds: Mapping[str, float]) -> str:
    """Export significant opening, closing, or all peaks as 0-based BED."""
    if direction not in {"opening", "closing", "all"}:
        raise ValueError("direction must be opening, closing, or all.")
    padj = float(thresholds["padj"])
    lfc = float(thresholds["log2FoldChange"])
    if not 0 <= padj <= 1 or lfc < 0:
        raise ValueError("BED thresholds require padj in [0, 1] and non-negative log2FoldChange.")
    if direction == "all":
        selected = dar_df
    else:
        tested = ~dar_df["padj_is_na"].astype(bool)
        if "lfc_is_na" in dar_df:
            tested &= ~dar_df["lfc_is_na"].astype(bool)
        selected = dar_df.loc[tested & dar_df["padj"].lt(padj)]
        if direction == "opening":
            selected = selected.loc[selected["log2FoldChange"].ge(lfc)
                                    & selected["log2FoldChange"].gt(0)]
        else:
            selected = selected.loc[selected["log2FoldChange"].le(-lfc)
                                    & selected["log2FoldChange"].lt(0)]
    for column in ("chrom", "peak_id"):
        if selected[column].astype(str).str.contains(r"\s", regex=True).any():
            raise ValueError(f"BED export requires {column} values without whitespace (tab, space or line breaks).")
    return "".join(f"{row.chrom}\t{int(row.start)}\t{int(row.end)}\t{row.peak_id}\n"
                   for row in selected.itertuples(index=False))
