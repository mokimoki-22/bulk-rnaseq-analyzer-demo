"""ATAC signal tracks around a locus, read from bigWig files.

A DAR table says which peaks changed; a signal track shows the coverage the peaks were counted from.  Looking at
the tracks of every sample next to the peaks is the quickest way to see whether a call rests on a clear shift,
on one noisy replicate, or on nothing at all.

The reader is pure Python (``struct``, ``zlib``, NumPy).  It needs no ``pyBigWig``, no genome FASTA, no BAM and no
external binary, so Windows portable distribution is unaffected (AGENTS.md I-4.2), and it makes no network call
(I-4.1).  Only the requested window is read through the file's index.
bigWig files are treated as untrusted input: every offset and size is checked against the file size, and the work one
request may do is capped (bytes read and unpacked, tree items scanned, sections painted), so a damaged or hostile
file ends in an error instead of a hang.

Streamlit-free (I-3.1).  Everything is descriptive.  Nothing here tests, rescales a p-value, or says why a signal
differs (I-1.2, I-5.4).  The scale factors only equalise genome-wide signal totals; they are not the size factors
used for the DAR test.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Mapping, Sequence

import numpy as np
import pandas as pd

import brim_multiomics
from brim_atac import ATACError

BIGWIG_MAGIC = 0x888FFC26
BIGBED_MAGIC = 0x8789F2EB
_CHROM_TREE_MAGIC = 0x78CA8C91
_INDEX_TREE_MAGIC = 0x2468ACE0

MAX_REGION_BP = 2_000_000
MAX_BINS = 20_000
DEFAULT_BIN_SIZE = 100
DEFAULT_PADDING = 5_000
NORMALIZATIONS = ("total_signal", "none")
_MAX_BLOCK_BYTES = 16 * 1024 * 1024      # one data block, compressed or unpacked (real blocks are a few kilobytes)
_MAX_TREE_NODES = 2_000_000
_MAX_TREE_ITEMS = 1_000_000              # items listed by the tree nodes one walk may read (real files: a few hundred)
_MAX_NODE_BYTES = 16 * 1024 * 1024       # one tree node
_MAX_BLOCKS_PER_QUERY = 50_000
_MAX_READ_BYTES = 256 * 1024 * 1024      # bytes one request may read and unpack, over all files
_MAX_SECTIONS_PER_REQUEST = 200_000      # sections one request may paint, over all files
MAX_TRACK_SAMPLES = 24
_MAX_KEY_SIZE = 512

CAVEATS = (
    "These tracks are the signal in the bigWig files you gave, shown as the mean per bin. They are descriptive: no test is "
    "run on them, and the DAR table's statistics come from the peak counts, not from this picture.",
    "'total_signal' scaling multiplies each sample so that its genome-wide summed signal equals the mean of the plotted "
    "samples. It is not the size-factor normalization of the DAR test, and it changes with the set of samples plotted. "
    "Choose 'none' if the files are already normalized.",
    "A base with no entry in the file is drawn as 0. The covered fraction of each window is reported so that an empty "
    "window (wrong chromosome naming or genome build) is not mistaken for a closed region.",
    "With few samples per group, a visible difference between two tracks is not evidence by itself.",
)
CAVEATS_JA = (
    "この図は、指定したbigWigファイルの信号をbinごとの平均で表したものです。記述的な表示であり、検定は行いません。"
    "DAR表の統計はpeakのカウントから計算されたもので、この図からではありません。",
    "「total_signal」の補正は、各サンプルのゲノム全体の信号の合計が、描画するサンプルの平均に等しくなるように掛け算します。"
    "DAR検定のsize factorによる正規化ではなく、描画するサンプルの組み合わせによって変わります。"
    "ファイルがすでに正規化済みなら「none」を選んでください。",
    "ファイルに記録の無い塩基は0として描きます。染色体名やゲノムビルドの取り違えで空の窓が「閉じた領域」に見えないよう、"
    "各窓のカバー率を併記します。",
    "群あたりのサンプルが少ないとき、2本のトラックに見える違いは、それだけでは根拠になりません。",
)


class BigWigError(ATACError):
    """Raised when a bigWig file or a locus request cannot be used."""

    code = "BIGWIG_INVALID"


@dataclass(frozen=True)
class BigWigSummary:
    """The file's own genome-wide summary (bases covered and signal statistics)."""

    bases_covered: int
    minimum: float
    maximum: float
    sum_data: float
    sum_squares: float


class ReadBudget:
    """Bytes and sections one request may handle, shared by every file of that request.

    A crafted file can make a few kilobytes expand into a lot of work, or claim large blocks that cost a read each; the
    per-block cap alone does not stop many blocks (or many index entries) from adding up.  Both the bytes read from the
    file and the bytes unpacked are charged, and so is every section that is painted.  (The bases painted into one window
    are bounded separately, in ``BigWigFile.read``: a conforming file paints each base at most once.)
    """

    def __init__(self, bytes_left: int = _MAX_READ_BYTES, sections_left: int = _MAX_SECTIONS_PER_REQUEST):
        self.bytes_left = int(bytes_left)
        self.sections_left = int(sections_left)

    def spend(self, size: int, name: str) -> None:
        self.bytes_left -= size
        if self.bytes_left < 0:
            raise BigWigError(f"{name}: the requested window holds more data than is allowed in one request "
                              f"({_MAX_READ_BYTES // (1024 * 1024)} MiB read or unpacked); use a smaller window.")

    def spend_sections(self, count: int, name: str) -> None:
        self.sections_left -= count
        if self.sections_left < 0:
            raise BigWigError(f"{name}: the requested window has more data sections than is allowed in one request; "
                              "use a smaller window.")


class BigWigFile:
    """Random-access reader for one bigWig file (path or any seekable binary file object)."""

    def __init__(self, source: str | os.PathLike | BinaryIO, *, name: str | None = None):
        self._owns_file = isinstance(source, (str, os.PathLike))
        if self._owns_file:
            path = os.fspath(source)
            try:
                self._file = open(path, "rb")
            except OSError as exc:
                raise BigWigError(f"Cannot open the bigWig file {os.path.basename(path)}: {exc.strerror or exc}.") from exc
            self.name = name or os.path.basename(path)
        else:
            self._file = source
            self.name = name or str(getattr(source, "name", "") or "bigWig")
        self.chroms: dict[str, int] = {}
        self._chrom_ids: dict[str, int] = {}
        self.summary: BigWigSummary | None = None
        try:
            self._size = int(self._file.seek(0, os.SEEK_END))
            self._read_header()
        except BigWigError:
            self.close()
            raise
        except (struct.error, OSError, ValueError, OverflowError) as exc:
            self.close()
            raise BigWigError(f"{self.name} is not a readable bigWig file ({type(exc).__name__}: {exc}).") from exc

    def close(self) -> None:
        if self._owns_file and not self._file.closed:
            self._file.close()

    def __enter__(self) -> "BigWigFile":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @property
    def byte_size(self) -> int:
        return self._size

    def _read_at(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self._size:
            raise BigWigError(f"{self.name} is truncated or damaged (a read at byte {offset} is outside the file).")
        self._file.seek(offset)
        data = self._file.read(length)
        if len(data) != length:
            raise BigWigError(f"{self.name} is truncated or damaged (short read at byte {offset}).")
        return data

    def _read_header(self) -> None:
        head = self._read_at(0, 64) if self._size >= 64 else b""
        if len(head) < 64:
            raise BigWigError(f"{self.name} is too small to be a bigWig file.")
        if struct.unpack("<I", head[:4])[0] == BIGWIG_MAGIC:
            endian = "<"
        elif struct.unpack(">I", head[:4])[0] == BIGWIG_MAGIC:
            endian = ">"
        elif BIGBED_MAGIC in (struct.unpack("<I", head[:4])[0], struct.unpack(">I", head[:4])[0]):
            raise BigWigError(f"{self.name} is a bigBed file, not a bigWig file.")
        else:
            raise BigWigError(f"{self.name} is not a bigWig file (wrong file signature).")
        self._endian = endian
        (version, _zoom_levels, chrom_tree, _data_offset, index_offset, _field_count, _defined_fields, _autosql,
         summary_offset, buffer_size, _extension) = struct.unpack(endian + "HHQQQHHQQIQ", head[4:64])
        if version not in (3, 4):
            raise BigWigError(f"{self.name} has bigWig version {version}; only versions 3 and 4 are supported.")
        self._compressed = buffer_size > 0
        self._index_offset = index_offset
        self._read_chromosomes(chrom_tree)
        if summary_offset:
            bases, low, high, total, squares = struct.unpack(endian + "Qdddd", self._read_at(summary_offset, 40))
            self.summary = BigWigSummary(int(bases), float(low), float(high), float(total), float(squares))
        header = self._read_at(index_offset, 48)
        if struct.unpack(endian + "I", header[:4])[0] != _INDEX_TREE_MAGIC:
            raise BigWigError(f"{self.name} has a damaged data index.")

    def _read_chromosomes(self, tree_offset: int) -> None:
        endian = self._endian
        header = self._read_at(tree_offset, 32)
        magic, _block, key_size, value_size, _items, _reserved = struct.unpack(endian + "IIIIQQ", header)
        if magic != _CHROM_TREE_MAGIC or value_size != 8 or not 0 < key_size <= _MAX_KEY_SIZE:
            raise BigWigError(f"{self.name} has a damaged chromosome table.")
        stack = [tree_offset + 32]
        visited: set[int] = set()
        items_scanned = 0
        while stack:
            offset = stack.pop()
            if offset in visited or len(visited) >= _MAX_TREE_NODES:
                raise BigWigError(f"{self.name} has a damaged chromosome table (the tree loops or is too large).")
            visited.add(offset)
            is_leaf, _reserved_byte, count = struct.unpack(endian + "BBH", self._read_at(offset, 4))
            item_size = key_size + 8
            items_scanned += count
            if items_scanned > _MAX_TREE_ITEMS or count * item_size > _MAX_NODE_BYTES:
                raise BigWigError(f"{self.name} has a damaged chromosome table (the tree loops or is too large).")
            payload = self._read_at(offset + 4, count * item_size)
            for index in range(count):
                item = payload[index * item_size:(index + 1) * item_size]
                key = item[:key_size].split(b"\0", 1)[0].decode("utf-8", errors="replace")
                if is_leaf:
                    chrom_id, size = struct.unpack(endian + "II", item[key_size:])
                    self.chroms[key] = int(size)
                    self._chrom_ids[key] = int(chrom_id)
                else:
                    stack.append(struct.unpack(endian + "Q", item[key_size:])[0])
        if not self.chroms:
            raise BigWigError(f"{self.name} lists no chromosomes.")

    def _blocks(self, chrom_id: int, start: int, end: int) -> list[tuple[int, int]]:
        endian = self._endian
        blocks: list[tuple[int, int]] = []
        stack = [self._index_offset + 48]
        visited: set[int] = set()
        items_scanned = 0
        while stack:
            offset = stack.pop()
            if offset in visited or len(visited) >= _MAX_TREE_NODES:
                raise BigWigError(f"{self.name} has a damaged data index (the tree loops or is too large).")
            visited.add(offset)
            is_leaf, _reserved_byte, count = struct.unpack(endian + "BBH", self._read_at(offset, 4))
            item_size = 32 if is_leaf else 24
            items_scanned += count
            if items_scanned > _MAX_TREE_ITEMS:
                raise BigWigError(f"{self.name} has a damaged data index (the tree loops or is too large).")
            payload = self._read_at(offset + 4, count * item_size)
            for index in range(count):
                item = payload[index * item_size:(index + 1) * item_size]
                if is_leaf:
                    first_chrom, first_base, last_chrom, last_base, data_offset, data_size = struct.unpack(
                        endian + "IIIIQQ", item)
                else:
                    first_chrom, first_base, last_chrom, last_base, data_offset = struct.unpack(endian + "IIIIQ", item)
                    data_size = 0
                ends_before = last_chrom < chrom_id or (last_chrom == chrom_id and last_base <= start)
                starts_after = first_chrom > chrom_id or (first_chrom == chrom_id and first_base >= end)
                if ends_before or starts_after:
                    continue
                if is_leaf:
                    blocks.append((int(data_offset), int(data_size)))
                    if len(blocks) > _MAX_BLOCKS_PER_QUERY:
                        raise BigWigError(f"{self.name}: the requested window touches too many data blocks.")
                else:
                    stack.append(int(data_offset))
        return sorted(set(blocks))

    def _block_bytes(self, offset: int, size: int, budget: ReadBudget) -> bytes:
        if size <= 0 or size > _MAX_BLOCK_BYTES:
            raise BigWigError(f"{self.name} has a data block of an impossible size ({size} bytes).")
        budget.spend(size, self.name)                      # the read itself costs time, whatever it unpacks to
        raw = self._read_at(offset, size)
        if not self._compressed:
            return raw
        decompressor = zlib.decompressobj()
        try:
            data = decompressor.decompress(raw, _MAX_BLOCK_BYTES)
        except zlib.error as exc:
            raise BigWigError(f"{self.name} has a damaged compressed data block ({exc}).") from exc
        if decompressor.unconsumed_tail:
            raise BigWigError(f"{self.name} has a data block that decompresses to more than {_MAX_BLOCK_BYTES} bytes.")
        if not decompressor.eof:                               # a cut-off stream would otherwise be read as a shorter block
            raise BigWigError(f"{self.name} has a truncated compressed data block.")
        return data

    def read(self, chrom: str, start: int, end: int, *, budget: ReadBudget | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-base signal for ``[start, end)`` (0-based, half-open) and a mask of bases that have an entry.

        Bases without an entry are 0 in the signal and False in the mask; so are bases past the end of the chromosome.
        """
        if chrom not in self.chroms:
            raise BigWigError(f"{chrom} is not a chromosome of {self.name}.")
        if not (isinstance(start, (int, np.integer)) and isinstance(end, (int, np.integer))) or start < 0 or end <= start:
            raise BigWigError("A window needs integer coordinates with 0 <= start < end.")
        if end - start > MAX_REGION_BP:
            raise BigWigError(f"A window can be at most {MAX_REGION_BP:,} bases.")
        start, end = int(start), int(end)
        values = np.zeros(end - start, dtype=np.float32)
        covered = np.zeros(end - start, dtype=bool)
        chrom_id = self._chrom_ids[chrom]
        budget = budget or ReadBudget()
        room = [end - start]                           # bases that may still be painted: a conforming file paints each base once
        for offset, size in self._blocks(chrom_id, start, end):
            data = self._block_bytes(offset, size, budget)
            if self._compressed:
                budget.spend(len(data), self.name)
            self._paint_block(data, chrom_id, start, end, values, covered, budget, room)
        bad = ~np.isfinite(values)                     # NaN and infinity are not signal
        if bad.any():
            values[bad] = 0.0
            covered[bad] = False
        return values, covered

    def _paint_block(self, data: bytes, chrom_id: int, start: int, end: int, values: np.ndarray,
                     covered: np.ndarray, budget: ReadBudget, room: list[int]) -> None:
        endian = self._endian
        position = 0
        while position < len(data):
            if len(data) - position < 24:
                raise BigWigError(f"{self.name} has a damaged data block (section header cut short).")
            section_chrom, section_start, _section_end, step, span, kind, _reserved, count = struct.unpack_from(
                endian + "IIIIIBBH", data, position)
            position += 24
            budget.spend_sections(1, self.name)
            item_size = {1: 12, 2: 8, 3: 4}.get(kind)
            if item_size is None:
                raise BigWigError(f"{self.name} has an unknown data section type ({kind}).")
            if position + count * item_size > len(data):
                raise BigWigError(f"{self.name} has a damaged data block (items run past the block).")
            if section_chrom == chrom_id and count:
                if kind == 1:
                    items = np.frombuffer(data, dtype=np.dtype([("s", endian + "u4"), ("e", endian + "u4"),
                                                                ("v", endian + "f4")]), count=count, offset=position)
                    starts, ends, signal = items["s"], items["e"], items["v"]
                elif kind == 2:
                    items = np.frombuffer(data, dtype=np.dtype([("s", endian + "u4"), ("v", endian + "f4")]),
                                          count=count, offset=position)
                    starts, signal = items["s"], items["v"]
                    ends = starts.astype(np.int64) + span
                else:
                    signal = np.frombuffer(data, dtype=endian + "f4", count=count, offset=position)
                    starts = section_start + np.arange(count, dtype=np.int64) * step
                    ends = starts + span
                starts = starts.astype(np.int64)
                ends = np.asarray(ends).astype(np.int64)
                chosen = (ends > start) & (starts < end) & (ends > starts)
                if chosen.any():
                    low = np.maximum(starts[chosen], start)
                    high = np.minimum(ends[chosen], end)
                    if len(low) > 1 and np.any(low[1:] < high[:-1]):
                        raise BigWigError(f"{self.name} has entries that overlap or are out of order; a bigWig file must not.")
                    lengths = high - low
                    room[0] -= int(lengths.sum())
                    if room[0] < 0:                    # more bases than the window holds: sections cover the same bases again
                        raise BigWigError(f"{self.name} has entries that overlap or are out of order; a bigWig file must not.")
                    first_slot = np.cumsum(lengths) - lengths
                    slots = np.arange(int(lengths.sum())) + np.repeat(low - start - first_slot, lengths)
                    values[slots] = np.repeat(signal[chosen].astype(np.float32), lengths)
                    covered[slots] = True
            position += count * item_size


def file_sha256(path: str | os.PathLike, *, chunk: int = 8 * 1024 * 1024) -> str:
    """SHA-256 of a file, read in chunks (for provenance)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def resolve_chromosome(bigwig: BigWigFile, chrom: str) -> str:
    """The name of ``chrom`` in this bigWig, allowing a missing or extra ``chr`` prefix."""
    chrom = str(chrom).strip()
    if chrom in bigwig.chroms:
        return chrom
    other = chrom[3:] if chrom.lower().startswith("chr") else "chr" + chrom
    if other in bigwig.chroms:
        return other
    examples = ", ".join(sorted(bigwig.chroms)[:5])
    raise BigWigError(f"{chrom} is not in {bigwig.name} (it has, for example: {examples}). "
                      "Check that the bigWig files and the peak table use the same genome build and chromosome names.")


def parse_region(text: str) -> dict[str, Any]:
    """Parse ``chr:start-end`` as a genome browser writes it (1-based, inclusive; commas allowed).

    Returns 0-based half-open coordinates, as BRIM uses everywhere, and records the conversion (I-2.2).
    """
    number = r"(\d{1,12}|\d{1,3}(?:,\d{3}){1,4})"    # plain digits, or digits grouped by thousands commas (bounded)
    match = re.fullmatch(r"\s*([A-Za-z0-9_.\-]+)\s*:\s*" + number + r"\s*[-–]\s*" + number + r"\s*", str(text or ""))
    if not match:
        raise BigWigError("Write the region as chromosome:start-end, for example chr1:1,000,000-1,050,000.")
    first, last = int(match.group(2).replace(",", "")), int(match.group(3).replace(",", ""))
    if first < 1 or last < first:
        raise BigWigError("The region needs 1 <= start <= end.")
    return {"chrom": match.group(1), "start": first - 1, "end": last,
            "conversion": {"source": "1-based closed (genome browser text)", "target": "0-based half-open"}}


def locus_for_gene(edges: pd.DataFrame, gene: str, *, padding: int = DEFAULT_PADDING,
                   max_span: int = MAX_REGION_BP) -> dict[str, Any]:
    """The window covering every peak mapped to ``gene`` (case-insensitive), plus ``padding`` on both sides.

    The span of the mapped peaks is used because a peak-gene edge carries the peak's coordinates but not the gene's TSS
    position.  If the symbol maps to peaks on several chromosomes, the chromosome with most peaks is used and the others are
    counted in ``n_peaks_other_chromosomes``.  Nothing is aggregated or removed from ``edges`` (I-2.1).
    """
    if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
        raise BigWigError("The padding must be a non-negative integer number of bases.")
    for column in ("peak_id", "chrom", "start", "end", "gene_symbol"):
        if column not in edges.columns:
            raise BigWigError(f"The peak-gene table has no {column} column; annotate the peaks first.")
    rows, missing = brim_multiomics.filter_by_gene_symbols(edges, [gene])
    if missing or rows.empty:
        raise BigWigError(f"No peak is mapped to {str(gene).strip()!r} with the current annotation.")
    counts = rows["chrom"].value_counts()
    chrom = str(counts.index[0])
    own = rows.loc[rows["chrom"] == chrom]
    low, high = int(own["start"].min()), int(own["end"].max())
    start, end = max(0, low - padding), high + padding
    if high - low > max_span:
        raise BigWigError(f"The peaks of {str(gene).strip()!r} span {high - low:,} bases, more than the {max_span:,} that can be drawn at once. "
                          "Use a region instead.")
    if end - start > max_span:
        raise BigWigError(f"With the padding, the window for {str(gene).strip()!r} would be {end - start:,} bases, more than the "
                          f"{max_span:,} that can be drawn at once. Reduce the padding.")
    return {"chrom": chrom, "start": start, "end": end, "gene": str(own["gene_symbol"].iloc[0]),
            "padding": padding, "n_peaks": int(own["peak_id"].nunique()), "peak_ids": list(own["peak_id"].astype(str).unique()),
            "n_peaks_other_chromosomes": int(len(rows) - len(own)),
            "rule": "span of the peaks mapped to the gene, plus padding"}


def _chromosome_key(name: str) -> str:
    name = str(name).strip()
    return (name[3:] if name.lower().startswith("chr") else name).lower()


def peaks_in_region(results: pd.DataFrame, chrom: str, start: int, end: int) -> pd.DataFrame:
    """DAR rows overlapping ``[start, end)`` with a plain ``status`` for drawing.

    ``status`` is ``not_tested`` where the result is missing (never read as "not significant", I-1.1), ``opening`` or
    ``closing`` for a significant peak with a non-zero log2 fold change, and ``not_significant`` otherwise.  The input is not
    modified; a table without ``is_significant`` marks no peak significant.
    """
    for column in ("peak_id", "chrom", "start", "end", "log2FoldChange"):
        if column not in results.columns:
            raise BigWigError(f"The DAR table has no {column} column.")
    keys = results["chrom"].map(_chromosome_key)
    inside = results.loc[(keys == _chromosome_key(chrom)) & (results["end"] > start) & (results["start"] < end)].copy()
    lfc = pd.to_numeric(inside["log2FoldChange"], errors="coerce")
    untested = lfc.isna()
    for flag in ("padj_is_na", "lfc_is_na"):
        if flag in inside.columns:
            untested = untested | inside[flag].astype(bool)
    significant = inside["is_significant"].astype(bool) if "is_significant" in inside.columns else pd.Series(False, index=inside.index)
    status = pd.Series("not_significant", index=inside.index, dtype="object")
    status[significant & lfc.gt(0)] = "opening"
    status[significant & lfc.lt(0)] = "closing"
    status[untested] = "not_tested"
    inside["status"] = status
    keep = [column for column in ("peak_id", "chrom", "start", "end", "log2FoldChange", "padj", "status") if column in inside.columns]
    return inside[keep].sort_values(["start", "end"]).reset_index(drop=True)


def peaks_digest(peaks: pd.DataFrame) -> str:
    """Fingerprint of the peaks drawn with a track (so a stale picture is never exported)."""
    digest = hashlib.sha256()
    for row in peaks.itertuples(index=False):
        digest.update(repr(tuple(row)).encode("utf-8"))
    return digest.hexdigest()


def bin_mean(values: np.ndarray, bin_size: int) -> np.ndarray:
    """Mean per ``bin_size`` bases; the last bin averages only the bases it contains."""
    count = len(values)
    bins = -(-count // bin_size)
    padded = np.zeros(bins * bin_size, dtype=np.float64)
    padded[:count] = values
    lengths = np.full(bins, bin_size, dtype=np.float64)
    lengths[-1] = count - bin_size * (bins - 1)
    return padded.reshape(bins, bin_size).sum(axis=1) / lengths


@dataclass(frozen=True)
class TrackSample:
    """One bigWig file with the sample name and group it is drawn under."""

    name: str
    group: str
    bigwig: BigWigFile


@dataclass(frozen=True)
class LocusTracks:
    table: pd.DataFrame
    samples: pd.DataFrame
    region: dict[str, Any]
    settings: dict[str, Any]
    caveats: tuple[str, ...] = field(default=CAVEATS)
    caveats_ja: tuple[str, ...] = field(default=CAVEATS_JA)

    @property
    def y_max(self) -> float:
        return float(self.table["signal"].max()) if len(self.table) else 0.0

    @property
    def summary(self) -> dict[str, Any]:
        samples = [{key: (None if isinstance(value, float) and not np.isfinite(value) else value) for key, value in row.items()}
                   for row in self.samples.to_dict(orient="records")]
        return {"region": self.region, "settings": self.settings,
                "samples": samples, "caveats": list(self.caveats),
                "caveats_ja": list(self.caveats_ja), "unit": "mean signal per bin of the bigWig values",
                "statistics_run": False}


def read_locus_tracks(samples: Sequence[TrackSample], chrom: str, start: int, end: int, *, bin_size: int = DEFAULT_BIN_SIZE,
                      normalization: str = "total_signal") -> LocusTracks:
    """Signal of every sample over ``[start, end)``, averaged per bin and (optionally) scaled to equal genome-wide totals."""
    if not samples:
        raise BigWigError("Add at least one bigWig file.")
    if len(samples) > MAX_TRACK_SAMPLES:
        raise BigWigError(f"{len(samples)} files were given; at most {MAX_TRACK_SAMPLES} tracks can be drawn at once.")
    if normalization not in NORMALIZATIONS:
        raise BigWigError(f"normalization must be one of {', '.join(NORMALIZATIONS)}.")
    if not isinstance(bin_size, int) or isinstance(bin_size, bool) or bin_size < 1:
        raise BigWigError("bin_size must be a positive integer number of bases.")
    names = [sample.name for sample in samples]
    if len(set(names)) != len(names):
        raise BigWigError("Two files have the same sample name; rename one so that the tracks can be told apart.")
    start, end = int(start), int(end)
    if start < 0 or end <= start:
        raise BigWigError("The region needs 0 <= start < end.")
    if end - start > MAX_REGION_BP:
        raise BigWigError(f"The region is {end - start:,} bases; at most {MAX_REGION_BP:,} can be drawn at once.")
    n_bins = -(-(end - start) // bin_size)
    if n_bins > MAX_BINS:
        raise BigWigError(f"{n_bins:,} bins would be drawn; use a bin size of at least {-(-(end - start) // MAX_BINS)} bases "
                          f"or a smaller region (at most {MAX_BINS:,} bins).")
    sums: dict[str, float] = {}
    if normalization == "total_signal":
        for sample in samples:
            summary = sample.bigwig.summary
            if summary is None or not (np.isfinite(summary.sum_data) and summary.sum_data > 0):
                raise BigWigError(f"{sample.name} has no usable genome-wide summary, so 'total_signal' cannot be used; choose 'none'.")
            sums[sample.name] = summary.sum_data
        reference_total = float(np.mean(list(sums.values())))
    pieces = []
    rows = []
    budget = ReadBudget()
    for sample in samples:
        resolved = resolve_chromosome(sample.bigwig, chrom)
        size = sample.bigwig.chroms[resolved]
        values, covered = sample.bigwig.read(resolved, start, end, budget=budget)
        scale = reference_total / sums[sample.name] if normalization == "total_signal" else 1.0
        raw = bin_mean(values, bin_size)
        edges_low = start + np.arange(n_bins, dtype=np.int64) * bin_size
        pieces.append(pd.DataFrame({
            "sample": sample.name, "group": sample.group, "chrom": chrom, "bin_start": edges_low,
            "bin_end": np.minimum(edges_low + bin_size, end), "signal_raw": raw, "signal": raw * scale}))
        rows.append({
            "sample": sample.name, "group": sample.group, "file_name": sample.bigwig.name,
            "file_bytes": sample.bigwig.byte_size, "chrom_in_file": resolved,
            "covered_fraction": float(covered.mean()), "past_chromosome_end_bases": int(max(0, end - max(size, start))),
            "genome_wide_signal_sum": sums.get(sample.name), "scale_factor": scale,
            "window_max_signal": float((raw * scale).max()),
        })
    table = pd.concat(pieces, ignore_index=True)
    settings = {"bin_size": bin_size, "normalization": normalization, "n_bins": n_bins,
                "scale_reference": "mean genome-wide signal sum of the plotted samples" if normalization == "total_signal" else None}
    region = {"chrom": chrom, "start": start, "end": end, "coordinates": "0-based half-open"}
    return LocusTracks(table=table, samples=pd.DataFrame(rows), region=region, settings=settings)
