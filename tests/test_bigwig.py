"""Pure-Python bigWig reader and locus tracks (brim_bigwig) on small spec-following files written by the tests."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import struct

import numpy as np
import pandas as pd
import pytest

import brim_bigwig as bw
from brim_bigwig import BigWigError, BigWigFile
from bigwig_support import write_bigwig

SIZES = {"chr1": 5_000, "chr2": 3_000}
BEDGRAPH = {"chr1": [(100, 200, 1.0), (200, 250, 2.5), (400, 500, 4.0), (1_000, 1_100, 0.5)], "chr2": [(0, 50, 8.0)]}


def _file(tmp_path, name="a.bw", **options):
    return write_bigwig(tmp_path / name, options.pop("sizes", SIZES), options.pop("intervals", BEDGRAPH), **options)


def _expected(intervals, start, end):
    values = np.zeros(end - start, dtype=np.float32)
    covered = np.zeros(end - start, dtype=bool)
    for s, t, v in intervals:
        low, high = max(s, start), min(t, end)
        if low < high:
            values[low - start:high - start] = v
            covered[low - start:high - start] = True
    return values, covered


@pytest.mark.parametrize("options", [
    {}, {"compress": False}, {"endian": ">"}, {"endian": ">", "compress": False},
    {"items_per_block": 1}, {"items_per_block": 2, "index_block_size": 2}, {"items_per_block": 1, "index_block_size": 2},
])
def test_bedgraph_windows_match_the_intervals_for_every_file_shape(tmp_path, options):
    path = _file(tmp_path, **options)
    with BigWigFile(path) as reader:
        assert reader.chroms == SIZES
        for chrom, start, end in (("chr1", 0, 5_000), ("chr1", 150, 450), ("chr1", 199, 201), ("chr1", 1_050, 1_060),
                                  ("chr1", 4_000, 4_900), ("chr2", 0, 100), ("chr2", 49, 51)):
            values, covered = reader.read(chrom, start, end)
            want_values, want_covered = _expected(BEDGRAPH[chrom], start, end)
            assert np.array_equal(values, want_values) and np.array_equal(covered, want_covered), (chrom, start, end)


def test_half_open_edges_are_not_off_by_one(tmp_path):
    with BigWigFile(_file(tmp_path)) as reader:
        values, covered = reader.read("chr1", 99, 101)
        assert values.tolist() == [0.0, 1.0] and covered.tolist() == [False, True]       # [100, 200) starts at base 100
        values, covered = reader.read("chr1", 199, 201)
        assert values.tolist() == [1.0, 2.5]                                              # base 199 ends one, 200 starts the next
        assert not reader.read("chr1", 500, 600)[1].any()                                 # [400, 500) does not cover base 500


@pytest.mark.parametrize("kind", ["varstep", "fixedstep"])
@pytest.mark.parametrize("endian", ["<", ">"])
def test_variable_and_fixed_step_sections(tmp_path, kind, endian):
    intervals = {"chr1": [(100, 110, 1.0), (110, 120, 2.0), (120, 130, 3.0)], "chr2": [(500, 510, 7.0)]}
    if kind == "varstep":
        intervals["chr1"] = [(100, 110, 1.0), (140, 150, 2.0), (200, 210, 3.0)]
    path = _file(tmp_path, kind=kind, endian=endian, intervals=intervals)
    with BigWigFile(path) as reader:
        for chrom, start, end in (("chr1", 90, 220), ("chr2", 495, 520)):
            values, covered = reader.read(chrom, start, end)
            want_values, want_covered = _expected(intervals[chrom], start, end)
            assert np.array_equal(values, want_values) and np.array_equal(covered, want_covered)


def test_many_chromosomes_use_a_multi_level_chromosome_tree(tmp_path):
    sizes = {f"chr{i}": 1_000 for i in range(1, 11)}
    intervals = {name: [(10 * i, 10 * i + 5, float(i))] for i, name in enumerate(sizes, start=1)}
    path = _file(tmp_path, sizes=sizes, intervals=intervals, chrom_block_size=3, index_block_size=3, items_per_block=1)
    with BigWigFile(path) as reader:
        assert reader.chroms == sizes
        for i, name in enumerate(sizes, start=1):
            values, covered = reader.read(name, 0, 200)
            assert values.sum() == pytest.approx(5.0 * i) and covered.sum() == 5


def test_summary_matches_the_data(tmp_path):
    with BigWigFile(_file(tmp_path)) as reader:
        summary = reader.summary
        assert summary.bases_covered == 100 + 50 + 100 + 100 + 50
        assert summary.minimum == 0.5 and summary.maximum == 8.0
        assert summary.sum_data == pytest.approx(100 * 1.0 + 50 * 2.5 + 100 * 4.0 + 100 * 0.5 + 50 * 8.0)


def test_reads_work_on_an_open_file_object_and_nan_is_not_signal(tmp_path):
    path = _file(tmp_path, intervals={"chr1": [(10, 20, float("nan")), (20, 30, 2.0)], "chr2": []}, sizes=SIZES)
    with open(path, "rb") as handle:
        reader = BigWigFile(io.BytesIO(handle.read()), name="memory.bw")
        values, covered = reader.read("chr1", 0, 40)
        assert reader.name == "memory.bw" and values[10:20].sum() == 0 and not covered[10:20].any() and covered[20:30].all()


def test_windows_past_the_chromosome_end_are_zero_and_uncovered(tmp_path):
    with BigWigFile(_file(tmp_path)) as reader:
        values, covered = reader.read("chr2", 2_990, 3_100)
        assert len(values) == 110 and not covered.any() and not values.any()


@pytest.mark.parametrize("payload, message", [
    (b"", "too small"), (b"x" * 100, "wrong file signature"), (struct.pack("<I", 0x8789F2EB) + b"\0" * 100, "bigBed"),
])
def test_files_that_are_not_bigwig_are_refused(tmp_path, payload, message):
    path = tmp_path / "bad.bw"
    path.write_bytes(payload)
    with pytest.raises(BigWigError, match=message):
        BigWigFile(path)


def test_truncated_files_fail_cleanly_wherever_they_are_cut(tmp_path):
    good = _file(tmp_path).read_bytes()
    for cut in (10, 63, 70, 100, 150, len(good) - 5):
        path = tmp_path / f"cut{cut}.bw"
        path.write_bytes(good[:cut])
        with pytest.raises(BigWigError):
            with BigWigFile(path) as reader:
                reader.read("chr1", 0, 5_000)
                reader.read("chr2", 0, 3_000)


def test_a_damaged_compressed_block_and_a_decompression_bomb_are_refused(tmp_path, monkeypatch):
    path = _file(tmp_path, items_per_block=1)
    data = bytearray(path.read_bytes())
    with BigWigFile(path) as reader:
        offset, size = reader._blocks(0, 100, 200)[0]
    data[offset + 3:offset + 9] = b"\xff" * 6
    broken = tmp_path / "broken.bw"
    broken.write_bytes(bytes(data))
    with BigWigFile(broken) as reader, pytest.raises(BigWigError, match="damaged compressed"):
        reader.read("chr1", 100, 200)
    dense = _file(tmp_path, "dense.bw", intervals={"chr1": [(10 * i, 10 * i + 10, 1.0) for i in range(100)], "chr2": []})
    with BigWigFile(dense) as reader:
        assert reader.read("chr1", 0, 1_000)[0].sum() == 1_000                            # fine under the real cap
        _offset, packed = reader._blocks(0, 0, 1_000)[0]
    assert packed < 500 < 24 + 100 * 12                                                    # packs small, unpacks larger than the test cap
    monkeypatch.setattr(bw, "_MAX_BLOCK_BYTES", 500)
    with BigWigFile(dense) as reader, pytest.raises(BigWigError, match="decompresses to more than"):
        reader.read("chr1", 0, 1_000)
    monkeypatch.setattr(bw, "_MAX_BLOCK_BYTES", 10)
    with BigWigFile(path) as reader, pytest.raises(BigWigError, match="impossible size"):
        reader.read("chr1", 100, 200)


def test_an_index_that_loops_is_refused(tmp_path):
    path = _file(tmp_path, items_per_block=1, index_block_size=2)
    data = bytearray(path.read_bytes())
    index_offset = struct.unpack("<Q", bytes(data[24:32]))[0]     # fullIndexOffset
    root = index_offset + 48
    is_leaf, _r, count = struct.unpack("<BBH", bytes(data[root:root + 4]))
    assert is_leaf == 0 and count == 2
    struct.pack_into("<Q", data, root + 4 + 16, root)                # first child offset -> the root itself
    path.write_bytes(bytes(data))
    with BigWigFile(path) as reader, pytest.raises(BigWigError, match="loops"):
        reader.read("chr1", 0, 5_000)


def test_unknown_section_type_and_items_running_past_the_block_are_refused(tmp_path):
    path = _file(tmp_path, compress=False, items_per_block=1)
    for field_offset, value, message in ((20, 9, "unknown data section"), (22, 60_000, "items run past")):
        data = bytearray(path.read_bytes())
        with BigWigFile(path) as reader:
            block_offset, _size = reader._blocks(0, 100, 200)[0]
        struct.pack_into("<B" if field_offset == 20 else "<H", data, block_offset + field_offset, value)
        damaged = tmp_path / f"damaged{field_offset}.bw"
        damaged.write_bytes(bytes(data))
        with BigWigFile(damaged) as reader, pytest.raises(BigWigError, match=message):
            reader.read("chr1", 100, 200)


def test_bad_windows_and_unknown_chromosomes_are_refused(tmp_path):
    with BigWigFile(_file(tmp_path)) as reader:
        for chrom, start, end in (("chrX", 0, 10), ("chr1", -1, 10), ("chr1", 10, 10), ("chr1", 0, bw.MAX_REGION_BP + 1)):
            with pytest.raises(BigWigError):
                reader.read(chrom, start, end)
        with pytest.raises(BigWigError, match="integer"):
            reader.read("chr1", 0.5, 10)


def test_resolve_chromosome_allows_a_missing_or_extra_chr_prefix(tmp_path):
    with BigWigFile(_file(tmp_path)) as with_prefix, BigWigFile(_file(tmp_path, "n.bw", sizes={"1": 5_000, "2": 3_000},
                                                                  intervals={"1": [(0, 10, 1.0)], "2": []})) as without:
        assert bw.resolve_chromosome(with_prefix, "chr1") == "chr1" and bw.resolve_chromosome(with_prefix, "1") == "chr1"
        assert bw.resolve_chromosome(without, "chr2") == "2" and bw.resolve_chromosome(without, "2") == "2"
        with pytest.raises(BigWigError, match="same genome build"):
            bw.resolve_chromosome(with_prefix, "chrZ")


def test_file_sha256_matches_hashlib(tmp_path):
    path = _file(tmp_path)
    assert bw.file_sha256(path, chunk=64) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_parse_region_converts_genome_browser_text_to_half_open_and_rejects_the_rest():
    region = bw.parse_region(" chr1:1,001 - 2,000 ")
    assert (region["chrom"], region["start"], region["end"]) == ("chr1", 1_000, 2_000)
    assert region["conversion"]["target"] == "0-based half-open"
    assert bw.parse_region("chr2:5-5")["start"] == 4 and bw.parse_region("chr2:5-5")["end"] == 5
    for bad in ("", "chr1", "chr1:0-10", "chr1:20-10", "chr1:a-b", None):
        with pytest.raises(BigWigError):
            bw.parse_region(bad)


def _edges():
    return pd.DataFrame({
        "peak_id": ["p1", "p2", "p3", "p4", "p5"], "chrom": ["chr1", "chr1", "chr1", "chr7", "chr2"],
        "start": [1_000, 1_800, 90_000, 500, 10], "end": [1_200, 2_000, 90_400, 700, 60],
        "gene_symbol": ["Il1b", "Il1b", "Far", "Il1b", "Mmp9"],
    })


def test_locus_for_gene_spans_the_peaks_plus_padding_and_keeps_the_rows():
    edges = _edges()
    before = edges.copy()
    locus = bw.locus_for_gene(edges, "il1b", padding=500)
    assert (locus["chrom"], locus["start"], locus["end"]) == ("chr1", 500, 2_500)       # the two chr1 peaks win over the chr7 one
    assert locus["n_peaks"] == 2 and locus["n_peaks_other_chromosomes"] == 1 and locus["gene"] == "Il1b"
    pd.testing.assert_frame_equal(edges, before)
    assert bw.locus_for_gene(edges, "Mmp9", padding=100)["start"] == 0                   # never below 0


def test_locus_for_gene_refuses_unknown_genes_huge_spans_and_bad_tables():
    edges = _edges()
    with pytest.raises(BigWigError, match="No peak is mapped"):
        bw.locus_for_gene(edges, "Nope")
    spread = pd.concat([edges, edges.iloc[[0]].assign(peak_id="p9", start=9_000_000, end=9_000_200)])
    with pytest.raises(BigWigError, match="Use a region"):
        bw.locus_for_gene(spread, "Il1b")
    with pytest.raises(BigWigError, match="chrom column"):
        bw.locus_for_gene(edges.drop(columns="chrom"), "Il1b")
    with pytest.raises(BigWigError, match="padding"):
        bw.locus_for_gene(edges, "Il1b", padding=-1)


def _dar():
    return pd.DataFrame({
        "peak_id": ["a", "b", "c", "d", "e", "f"], "chrom": ["chr1"] * 5 + ["chr2"],
        "start": [100, 300, 500, 700, 5_000, 100], "end": [200, 400, 600, 800, 5_100, 200],
        "log2FoldChange": [2.0, -2.0, 0.1, np.nan, 3.0, 1.0], "padj": [0.01, 0.01, 0.9, np.nan, 0.01, 0.01],
        "padj_is_na": [False, False, False, True, False, False], "lfc_is_na": [False, False, False, True, False, False],
        "is_significant": [True, True, False, False, True, True],
    })


def test_peaks_in_region_assigns_a_status_and_never_reads_missing_as_not_significant():
    dar = _dar()
    before = dar.copy()
    peaks = bw.peaks_in_region(dar, "chr1", 150, 750)
    assert peaks["peak_id"].tolist() == ["a", "b", "c", "d"]
    assert peaks["status"].tolist() == ["opening", "closing", "not_significant", "not_tested"]
    pd.testing.assert_frame_equal(dar, before)
    assert bw.peaks_in_region(dar, "1", 0, 1_000)["peak_id"].tolist() == ["a", "b", "c", "d"]    # chr prefix is ignored
    assert bw.peaks_in_region(dar, "chr1", 200, 300).empty                                     # half-open: touches only at the edges
    no_flags = dar.drop(columns=["is_significant", "padj_is_na", "lfc_is_na"])
    assert set(bw.peaks_in_region(no_flags, "chr1", 0, 1_000)["status"]) == {"not_significant", "not_tested"}
    with pytest.raises(BigWigError, match="log2FoldChange"):
        bw.peaks_in_region(dar.drop(columns="log2FoldChange"), "chr1", 0, 10)


def test_peaks_digest_changes_with_any_drawn_value():
    peaks = bw.peaks_in_region(_dar(), "chr1", 0, 1_000)
    changed = peaks.copy()
    changed.loc[0, "log2FoldChange"] = 2.5
    assert bw.peaks_digest(peaks) == bw.peaks_digest(peaks.copy()) and bw.peaks_digest(peaks) != bw.peaks_digest(changed)


def test_bin_mean_averages_only_the_bases_in_the_last_bin():
    assert bw.bin_mean(np.arange(10, dtype=np.float32), 4).tolist() == [1.5, 5.5, 8.5]
    assert bw.bin_mean(np.ones(8), 8).tolist() == [1.0]


def _samples(tmp_path, totals=(1.0, 2.0)):
    """Two samples with the same shape but different overall depth, plus one in a different chromosome naming."""
    files = []
    for index, factor in enumerate(totals):
        path = _file(tmp_path, f"s{index}.bw", intervals={"chr1": [(100, 200, 1.0 * factor), (200, 300, 3.0 * factor)], "chr2": []})
        files.append(path)
    return files


def test_total_signal_scaling_equalises_the_genome_wide_sums_and_none_leaves_the_signal(tmp_path):
    paths = _samples(tmp_path)
    with BigWigFile(paths[0]) as low, BigWigFile(paths[1]) as high:
        samples = [bw.TrackSample("ctrl", "Control", low), bw.TrackSample("treated", "Treatment", high)]
        scaled = bw.read_locus_tracks(samples, "chr1", 0, 400, bin_size=100)
        plain = bw.read_locus_tracks(samples, "chr1", 0, 400, bin_size=100, normalization="none")
        info = scaled.samples.set_index("sample")
        mean_total = np.mean([low.summary.sum_data, high.summary.sum_data])
        assert info.loc["ctrl", "scale_factor"] == pytest.approx(mean_total / low.summary.sum_data)
        assert info.loc["treated", "scale_factor"] == pytest.approx(mean_total / high.summary.sum_data)
        by_sample = scaled.table.pivot(index="bin_start", columns="sample", values="signal")
        assert np.allclose(by_sample["ctrl"], by_sample["treated"])                          # the same shape once depth is equalised
        raw = plain.table.pivot(index="bin_start", columns="sample", values="signal")
        assert np.allclose(raw["treated"], 2 * raw["ctrl"]) and (plain.samples["scale_factor"] == 1.0).all()
        assert np.allclose(scaled.table["signal_raw"], plain.table["signal"])            # raw signal is kept next to the scaled one
        assert scaled.y_max == pytest.approx(scaled.table["signal"].max()) and list(scaled.table["bin_start"].unique()) == [0, 100, 200, 300]


def test_tracks_report_coverage_bins_and_a_json_safe_summary(tmp_path):
    paths = _samples(tmp_path)
    with BigWigFile(paths[0]) as reader:
        tracks = bw.read_locus_tracks([bw.TrackSample("ctrl", "Control", reader)], "chr1", 50, 350, bin_size=100)
        assert tracks.table["bin_end"].tolist() == [150, 250, 350] and tracks.table["bin_start"].tolist() == [50, 150, 250]
        assert tracks.samples.loc[0, "covered_fraction"] == pytest.approx(200 / 300)
        assert tracks.region == {"chrom": "chr1", "start": 50, "end": 350, "coordinates": "0-based half-open"}
        text = json.dumps(tracks.summary, allow_nan=False)
        assert "statistics_run" in text and tracks.summary["statistics_run"] is False
        assert len(tracks.caveats) == len(tracks.caveats_ja) == 4
        empty = bw.read_locus_tracks([bw.TrackSample("ctrl", "Control", reader)], "chr1", 3_000, 3_300, bin_size=100)
        assert empty.samples.loc[0, "covered_fraction"] == 0.0                           # an empty window is reported, not hidden


def test_tracks_accept_files_with_different_chromosome_naming(tmp_path):
    prefixed = _file(tmp_path, "p.bw")
    bare = _file(tmp_path, "b.bw", sizes={"1": 5_000}, intervals={"1": [(100, 200, 1.0)]})
    with BigWigFile(prefixed) as first, BigWigFile(bare) as second:
        tracks = bw.read_locus_tracks([bw.TrackSample("p", "Control", first), bw.TrackSample("b", "Treatment", second)],
                                      "chr1", 0, 300, bin_size=100, normalization="none")
        assert tracks.samples.set_index("sample")["chrom_in_file"].to_dict() == {"p": "chr1", "b": "1"}


def test_invalid_track_requests_are_refused(tmp_path):
    with BigWigFile(_file(tmp_path)) as reader:
        sample = bw.TrackSample("a", "Control", reader)
        for kwargs, message in (({"samples": []}, "at least one"), ({"normalization": "cpm"}, "normalization"),
                                ({"bin_size": 0}, "bin_size"), ({"start": 10, "end": 10}, "start < end"),
                                ({"end": 10_000_000}, "at most"), ({"bin_size": 1, "end": 40_000}, "bin size of at least"),
                                ({"samples": [sample, sample]}, "same sample name")):
            arguments = {"samples": [sample], "chrom": "chr1", "start": 0, "end": 1_000, "bin_size": 100}
            arguments.update(kwargs)
            with pytest.raises(BigWigError, match=message):
                bw.read_locus_tracks(arguments.pop("samples"), arguments.pop("chrom"), arguments.pop("start"),
                                     arguments.pop("end"), **arguments)


def test_total_signal_needs_a_summary(tmp_path):
    with BigWigFile(_file(tmp_path)) as reader:
        reader.summary = None
        with pytest.raises(BigWigError, match="genome-wide summary"):
            bw.read_locus_tracks([bw.TrackSample("a", "Control", reader)], "chr1", 0, 1_000)


def test_module_is_streamlit_free_and_makes_no_network_calls():
    source = inspect.getsource(bw)
    assert "streamlit" not in source and "session_state" not in source
    assert not any(word in source for word in ("requests", "urllib", "socket", "http."))


# --- audit follow-ups: input that is only text, work limits, overlapping entries, guards that nothing exercised -------------

@pytest.mark.parametrize("bad", ["chr1:,-5", "chr1:1-,", "chr1:1,,,-2", "chr1:1,00-5", "chr1:1,2,3-9", "chr1:-", "chr1:1--2"])
def test_region_text_with_misplaced_commas_is_refused_with_the_normal_message(bad):
    with pytest.raises(BigWigError, match="chromosome:start-end"):
        bw.parse_region(bad)


def test_region_text_accepts_plain_and_comma_grouped_numbers_and_the_en_dash():
    assert bw.parse_region("chr1:1000000-1050000")["end"] == 1_050_000
    assert bw.parse_region("chr1:1,000,000-1,050,000")["start"] == 999_999
    assert bw.parse_region("chr1:5–10")["end"] == 10


def test_an_index_with_repeated_entries_for_one_block_does_not_repeat_the_work(tmp_path):
    path = _file(tmp_path, items_per_block=1)
    data = bytearray(path.read_bytes())
    index_offset = struct.unpack("<Q", bytes(data[24:32]))[0]
    leaf = index_offset + 48 + 4
    entries = [bytes(data[leaf + 32 * i:leaf + 32 * (i + 1)]) for i in range(5)]
    data[leaf + 32:leaf + 64] = entries[0]                         # entry 1 now points at the same block as entry 0
    data[leaf + 64:leaf + 96] = entries[0]
    path.write_bytes(bytes(data))
    with BigWigFile(path) as reader:
        blocks = reader._blocks(0, 0, 5_000)
        assert len(blocks) == len(set(blocks)) == 2                 # four entries touch chr1, but only two distinct blocks


def test_one_request_cannot_unpack_more_than_its_budget(tmp_path, monkeypatch):
    path = _file(tmp_path, items_per_block=1)
    with BigWigFile(path) as reader:
        with pytest.raises(BigWigError, match="more data than is allowed"):
            reader.read("chr1", 0, 5_000, budget=bw.ReadBudget(40))
        assert reader.read("chr1", 0, 5_000, budget=bw.ReadBudget(10_000))[1].any()
    original = bw.ReadBudget
    monkeypatch.setattr(bw, "ReadBudget", lambda: original(60))     # shared by all files of one request
    with BigWigFile(path) as first, BigWigFile(_file(tmp_path, "b.bw", items_per_block=1)) as second:
        samples = [bw.TrackSample("a", "Control", first), bw.TrackSample("b", "Treatment", second)]
        with pytest.raises(BigWigError, match="more data than is allowed"):
            bw.read_locus_tracks(samples, "chr1", 0, 1_200, bin_size=100, normalization="none")


@pytest.mark.parametrize("intervals", [[(0, 100, 1.0), (50, 150, 2.0)], [(100, 200, 1.0), (0, 50, 2.0)]])
def test_overlapping_or_unsorted_entries_are_refused(tmp_path, intervals):
    path = _file(tmp_path, intervals={"chr1": intervals, "chr2": []})
    with BigWigFile(path) as reader, pytest.raises(BigWigError, match="overlap or are out of order"):
        reader.read("chr1", 0, 300)


def test_too_many_files_for_one_picture_are_refused(tmp_path):
    with BigWigFile(_file(tmp_path)) as reader:
        samples = [bw.TrackSample(f"s{i}", "Control", reader) for i in range(bw.MAX_TRACK_SAMPLES + 1)]
        with pytest.raises(BigWigError, match="at most 24"):
            bw.read_locus_tracks(samples, "chr1", 0, 1_000, normalization="none")
        assert len(bw.read_locus_tracks(samples[:-1], "chr1", 0, 1_000, normalization="none").samples) == bw.MAX_TRACK_SAMPLES


def test_the_gene_window_message_blames_the_padding_when_the_padding_is_the_cause():
    edges = pd.DataFrame({"peak_id": ["p1", "p2"], "chrom": ["chr1", "chr1"], "start": [1_000_000, 3_500_000], "end": [1_000_200, 3_500_200],
                          "gene_symbol": ["G", "G"]})
    with pytest.raises(BigWigError, match="Use a region"):         # the peaks alone are 2.5 Mb apart
        bw.locus_for_gene(edges, "G", padding=0)
    near = edges.assign(start=[1_000_000, 2_400_000], end=[1_000_200, 2_400_200])
    assert bw.locus_for_gene(near, "G", padding=0)["end"] - 1_000_000 == 1_400_200
    with pytest.raises(BigWigError, match="Reduce the padding"):    # the peaks fit (1.4 Mb); the padding makes it too wide
        bw.locus_for_gene(near, "G", padding=400_000)


def _patched(tmp_path, name, edit, **options):
    path = _file(tmp_path, name, **options)
    data = bytearray(path.read_bytes())
    edit(data)
    path.write_bytes(bytes(data))
    return path


def test_damaged_headers_and_trees_are_refused_by_their_own_guards(tmp_path, monkeypatch):
    def zero_count(data):
        struct.pack_into("<H", data, 138, 0)                        # the chromosome leaf now lists nothing

    def tiny_key(data):
        struct.pack_into("<I", data, 112, 0)                        # key size 0

    def huge_key(data):
        struct.pack_into("<I", data, 112, 5_000)                    # key size beyond the limit

    def bad_index_magic(data):
        index_offset = struct.unpack("<Q", bytes(data[24:32]))[0]
        data[index_offset:index_offset + 4] = b"\0\0\0\0"

    def chromosome_loop(data):
        struct.pack_into("<Q", data, 144, 136)                      # first child of the chromosome root -> the root itself

    for label, edit, options, message in (
        ("empty", zero_count, {}, "lists no chromosomes"), ("key0", tiny_key, {}, "damaged chromosome table"),
        ("keybig", huge_key, {}, "damaged chromosome table"), ("magic", bad_index_magic, {}, "damaged data index"),
        ("loop", chromosome_loop, {"sizes": {"chr1": 5_000, "chr2": 3_000, "chr3": 100}, "intervals": {}, "chrom_block_size": 2},
         "loops or is too large"),
    ):
        path = _patched(tmp_path, f"{label}.bw", edit, **options)
        with pytest.raises(BigWigError, match=message):
            BigWigFile(path)
    # a window that touches more blocks than allowed, and a tree with more nodes than allowed
    path = _file(tmp_path, "many.bw", items_per_block=1, index_block_size=2)
    monkeypatch.setattr(bw, "_MAX_BLOCKS_PER_QUERY", 2)
    with BigWigFile(path) as reader, pytest.raises(BigWigError, match="too many data blocks"):
        reader.read("chr1", 0, 5_000)
    monkeypatch.setattr(bw, "_MAX_BLOCKS_PER_QUERY", 50_000)
    monkeypatch.setattr(bw, "_MAX_TREE_NODES", 1)
    with BigWigFile(path) as reader, pytest.raises(BigWigError, match="loops or is too large"):
        reader.read("chr1", 0, 5_000)


def test_a_window_that_starts_past_the_chromosome_end_is_counted_in_full(tmp_path):
    with BigWigFile(_file(tmp_path)) as reader:
        sample = [bw.TrackSample("a", "Control", reader)]
        beyond = bw.read_locus_tracks(sample, "chr2", 3_100, 3_300, bin_size=100, normalization="none").samples.iloc[0]
        straddle = bw.read_locus_tracks(sample, "chr2", 2_900, 3_100, bin_size=100, normalization="none").samples.iloc[0]
        inside = bw.read_locus_tracks(sample, "chr2", 0, 100, bin_size=100, normalization="none").samples.iloc[0]
    assert (beyond["past_chromosome_end_bases"], straddle["past_chromosome_end_bases"], inside["past_chromosome_end_bases"]) == (200, 100, 0)


# --- second audit round: bounded work on hostile files, charges for what is read, guards nothing exercised ------------------

def test_region_text_with_absurdly_many_digits_is_a_normal_error_not_a_value_error():
    for bad in ("chr1:" + "9" * 5000 + "-" + "9" * 5000, "chr1:1-" + "9" * 13, "chr1:1,000,000,000,000,000-2"):
        with pytest.raises(BigWigError, match="chromosome:start-end"):
            bw.parse_region(bad)
    assert bw.parse_region("chr1:1-999999999999")["end"] == 999_999_999_999


def test_what_is_read_and_what_is_unpacked_are_both_charged(tmp_path):
    path = _file(tmp_path, intervals={"chr1": [(i * 10, i * 10 + 10, 1.0) for i in range(400)], "chr2": []})
    with BigWigFile(path) as reader:
        (offset, size), = reader._blocks(0, 0, 5_000)
        unpacked = len(reader._block_bytes(offset, size, bw.ReadBudget()))
        exact = size + unpacked
        assert size < unpacked                                         # the block is compressed, so the two charges differ
        reader.read("chr1", 0, 5_000, budget=bw.ReadBudget(exact))
        for too_little in (exact - 1, unpacked, size):
            with pytest.raises(BigWigError, match="more data than is allowed"):
                reader.read("chr1", 0, 5_000, budget=bw.ReadBudget(too_little))


def test_sections_are_counted_against_the_request(tmp_path):
    path = _file(tmp_path, items_per_block=1, one_block=True)         # five sections in one block
    with BigWigFile(path) as reader:
        reader.read("chr1", 0, 5_000, budget=bw.ReadBudget(sections_left=5))
        with pytest.raises(BigWigError, match="more data sections"):
            reader.read("chr1", 0, 5_000, budget=bw.ReadBudget(sections_left=4))


def test_a_block_that_holds_sections_of_several_chromosomes_paints_only_the_asked_one(tmp_path):
    same_place = {"chr1": [(100, 200, 1.0)], "chr2": [(100, 200, 9.0)]}      # identical coordinates, different values
    path = _file(tmp_path, intervals=same_place, one_block=True)
    with BigWigFile(path) as reader:
        for chrom, expected in (("chr1", 1.0), ("chr2", 9.0)):
            values, covered = reader.read(chrom, 0, 300)
            assert covered[100:200].all() and values[100:200].tolist() == [expected] * 100 and covered.sum() == 100


def test_items_that_run_backwards_or_have_no_length_are_skipped_and_one_base_of_overlap_is_refused(tmp_path):
    path = _file(tmp_path, intervals={"chr1": [(100, 50, 1.0), (150, 150, 3.0), (200, 300, 4.0)], "chr2": []})
    with BigWigFile(path) as reader:
        values, covered = reader.read("chr1", 0, 400)
        assert covered.sum() == 100 and values[200:300].tolist() == [4.0] * 100
    touching = _file(tmp_path, "touch.bw", intervals={"chr1": [(0, 100, 1.0), (100, 200, 2.0)], "chr2": []})
    with BigWigFile(touching) as reader:
        assert reader.read("chr1", 0, 300)[1].sum() == 200                 # neighbours that only touch are fine
    one_base = _file(tmp_path, "one.bw", intervals={"chr1": [(0, 101, 1.0), (100, 200, 2.0)], "chr2": []})
    with BigWigFile(one_base) as reader, pytest.raises(BigWigError, match="overlap or are out of order"):
        reader.read("chr1", 0, 300)


def test_a_tree_that_lists_too_many_items_is_refused_before_it_is_read(tmp_path, monkeypatch):
    path = _file(tmp_path, items_per_block=1)                          # two chromosomes; five index entries
    with BigWigFile(path) as reader:
        assert reader.read("chr1", 0, 5_000)[1].any()
    monkeypatch.setattr(bw, "_MAX_TREE_ITEMS", 4)                      # the index lists five entries
    with BigWigFile(path) as reader, pytest.raises(BigWigError, match="damaged data index"):
        reader.read("chr1", 0, 5_000)
    monkeypatch.setattr(bw, "_MAX_TREE_ITEMS", 1)                      # the chromosome tree lists two chromosomes
    with pytest.raises(BigWigError, match="damaged chromosome table"):
        BigWigFile(path)


def test_a_tree_node_that_claims_more_bytes_than_allowed_is_refused(tmp_path, monkeypatch):
    path = _file(tmp_path)
    monkeypatch.setattr(bw, "_MAX_NODE_BYTES", 8)                      # one chromosome leaf item is key size + 8 bytes
    with pytest.raises(BigWigError, match="damaged chromosome table"):
        BigWigFile(path)


# --- third audit round: bounded painting, truncated blocks, infinite values -------------------------------------------------

def test_many_sections_that_each_cover_the_window_are_refused_instead_of_painting_it_again_and_again(tmp_path):
    import time

    sections = {"chr1": [(0, 4_000_000, 1.0)] * 400, "chr2": []}                # 400 identical sections of one huge entry
    path = _file(tmp_path, sizes={"chr1": 4_000_000, "chr2": 3_000}, intervals=sections, items_per_block=1, one_block=True)
    with BigWigFile(path) as reader:
        began = time.perf_counter()
        with pytest.raises(BigWigError, match="overlap or are out of order"):
            reader.read("chr1", 0, 500_000)
        assert time.perf_counter() - began < 3.0


def test_a_conforming_file_with_many_sections_still_paints_every_base_once(tmp_path):
    items = [(i * 10, i * 10 + 10, float(i)) for i in range(2_000)]
    path = _file(tmp_path, sizes={"chr1": 20_000, "chr2": 3_000}, intervals={"chr1": items, "chr2": []}, items_per_block=7, one_block=True)
    with BigWigFile(path) as reader:
        values, covered = reader.read("chr1", 0, 20_000)
    assert covered.all() and values[0] == 0.0 and values[19_995] == 1_999.0 and values[10 * 123 + 4] == 123.0


def test_a_cut_off_compressed_block_is_an_error_and_not_a_shorter_block(tmp_path):
    path = _file(tmp_path, intervals={"chr1": [(i * 10, i * 10 + 10, 1.0) for i in range(400)], "chr2": []})
    with BigWigFile(path) as reader:
        (offset, size), = reader._blocks(0, 0, 5_000)
        assert reader._block_bytes(offset, size, bw.ReadBudget())
        for cut in (1, 4, size // 2):
            with pytest.raises(BigWigError, match="truncated compressed"):
                reader._block_bytes(offset, size - cut, bw.ReadBudget())


def test_infinite_values_are_not_signal_and_an_infinite_summary_cannot_scale(tmp_path):
    path = _file(tmp_path, intervals={"chr1": [(0, 100, float("inf")), (100, 200, 2.0), (200, 300, float("-inf"))], "chr2": []})
    with BigWigFile(path) as reader:
        values, covered = reader.read("chr1", 0, 300)
        assert np.isfinite(values).all() and values[:100].sum() == 0 and not covered[:100].any() and covered[100:200].all()
        assert not covered[200:300].any()
        assert reader.summary is not None and not np.isfinite(reader.summary.sum_data)          # (infinity minus infinity)
        tracks = bw.read_locus_tracks([bw.TrackSample("a", "Control", reader)], "chr1", 0, 300, bin_size=100, normalization="none")
    assert np.isfinite(tracks.table["signal"].to_numpy()).all()


def test_a_summary_total_of_positive_infinity_cannot_be_used_to_scale(tmp_path):
    path = _file(tmp_path, intervals={"chr1": [(0, 100, float("inf")), (100, 200, 2.0)], "chr2": []})
    with BigWigFile(path) as reader:
        assert reader.summary is not None and reader.summary.sum_data == float("inf")
        with pytest.raises(BigWigError, match="genome-wide summary"):
            bw.read_locus_tracks([bw.TrackSample("a", "Control", reader)], "chr1", 0, 300, bin_size=100)
