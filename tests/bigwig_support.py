"""A small, spec-following bigWig writer for tests (no real data, no third-party library).

It writes the common header, the total-summary block, the chromosome B+ tree, the data blocks and the R-tree index, with
no zoom levels.  The writer can be made to produce every shape the reader has to handle: bedGraph / variableStep /
fixedStep sections, little- or big-endian, compressed or not, and multi-level chromosome and index trees (small
``block_size`` values force depth).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Mapping, Sequence

BIGWIG_MAGIC = 0x888FFC26
CHROM_TREE_MAGIC = 0x78CA8C91
INDEX_TREE_MAGIC = 0x2468ACE0


def write_bigwig(path, chrom_sizes: Mapping[str, int], intervals: Mapping[str, Sequence[tuple[int, int, float]]], *,
                 kind: str = "bedgraph", endian: str = "<", compress: bool = True, items_per_block: int = 1024,
                 chrom_block_size: int = 256, index_block_size: int = 256, one_block: bool = False) -> Path:
    """Write ``intervals`` (chrom -> sorted, non-overlapping (start, end, value)) as a bigWig file at ``path``.

    ``one_block=True`` puts every section (all chromosomes) into a single data block, as some writers do."""
    path = Path(path)
    e = endian
    names = list(chrom_sizes)
    key_size = max(len(name) for name in names)
    chrom_ids = {name: index for index, name in enumerate(names)}

    # data blocks (each holds exactly one section unless one_block)
    blocks = []                                    # (first_chrom, first_base, last_chrom, last_base, payload)
    covered = total = squares = 0.0
    low, high = float("inf"), float("-inf")
    for name in names:
        items = list(intervals.get(name, []))
        for first in range(0, len(items), items_per_block):
            chunk = items[first:first + items_per_block]
            section_start, section_end = chunk[0][0], chunk[-1][1]
            if kind == "bedgraph":
                body = b"".join(struct.pack(e + "IIf", s, t, v) for s, t, v in chunk)
                header = struct.pack(e + "IIIIIBBH", chrom_ids[name], section_start, section_end, 0, 0, 1, 0, len(chunk))
            else:
                spans = {t - s for s, t, _ in chunk}
                assert len(spans) == 1, "variableStep / fixedStep sections need equal spans"
                span = spans.pop()
                if kind == "varstep":
                    body = b"".join(struct.pack(e + "If", s, v) for s, _, v in chunk)
                    header = struct.pack(e + "IIIIIBBH", chrom_ids[name], section_start, section_end, 0, span, 2, 0, len(chunk))
                else:
                    assert all(chunk[i][1] == chunk[i + 1][0] for i in range(len(chunk) - 1)), "fixedStep must be contiguous"
                    body = b"".join(struct.pack(e + "f", v) for _, _, v in chunk)
                    header = struct.pack(e + "IIIIIBBH", chrom_ids[name], section_start, section_end, span, span, 3, 0, len(chunk))
            blocks.append((chrom_ids[name], section_start, chrom_ids[name], section_end, header + body))
            for s, t, v in chunk:
                covered += t - s
                total += v * (t - s)
                squares += v * v * (t - s)
                low, high = min(low, v), max(high, v)
    if not blocks:
        low = high = 0.0
    if one_block and blocks:
        blocks = [(blocks[0][0], blocks[0][1], blocks[-1][2], blocks[-1][3], b"".join(block[4] for block in blocks))]
    raw_sizes = [len(block[4]) for block in blocks]
    buffer_size = max(raw_sizes) if compress and raw_sizes else 0
    payloads = [zlib.compress(block[4]) if compress else block[4] for block in blocks]

    # layout
    summary_offset = 64
    chrom_tree_offset = summary_offset + 40
    chrom_leaf_item = key_size + 8
    chrom_leaves = [names[i:i + chrom_block_size] for i in range(0, len(names), chrom_block_size)]
    chrom_leaf_sizes = [4 + len(group) * chrom_leaf_item for group in chrom_leaves]
    chrom_root_size = 0 if len(chrom_leaves) == 1 else 4 + len(chrom_leaves) * chrom_leaf_item
    chrom_blob = struct.pack(e + "IIIIQQ", CHROM_TREE_MAGIC, chrom_block_size, key_size, 8, len(names), 0)
    first_leaf = chrom_tree_offset + 32 + chrom_root_size
    leaf_offsets = [first_leaf + sum(chrom_leaf_sizes[:i]) for i in range(len(chrom_leaves))]
    if chrom_root_size:
        chrom_blob += struct.pack(e + "BBH", 0, 0, len(chrom_leaves))
        for group, offset in zip(chrom_leaves, leaf_offsets):
            chrom_blob += group[0].encode().ljust(key_size, b"\0") + struct.pack(e + "Q", offset)
    for group in chrom_leaves:
        chrom_blob += struct.pack(e + "BBH", 1, 0, len(group))
        for name in group:
            chrom_blob += name.encode().ljust(key_size, b"\0") + struct.pack(e + "II", chrom_ids[name], chrom_sizes[name])

    data_offset = chrom_tree_offset + len(chrom_blob)
    cursor = data_offset + 4
    block_positions = []
    for payload in payloads:
        block_positions.append((cursor, len(payload)))
        cursor += len(payload)
    index_offset = cursor

    # R-tree: leaf level first, then parents until one root remains; stored root first.
    level = [(blocks[i][0], blocks[i][1], blocks[i][2], blocks[i][3], block_positions[i]) for i in range(len(blocks))]
    levels = []                                     # each: list of nodes; node = (is_leaf, [entries])
    current = [(True, level[i:i + index_block_size]) for i in range(0, len(level), index_block_size)] or [(True, [])]
    levels.append(current)
    while len(current) > 1:
        parents = []
        for i in range(0, len(current), index_block_size):
            entries = current[i:i + index_block_size]
            parents.append((False, entries))
        levels.append(parents)
        current = parents
    node_size = lambda node: 4 + len(node[1]) * (32 if node[0] else 24)
    order = list(reversed(levels))                  # root level first
    offsets = {}
    position = index_offset + 48
    for nodes in order:
        for node in nodes:
            offsets[id(node)] = position
            position += node_size(node)
    index_blob = b""
    for nodes in order:
        for node in nodes:
            is_leaf, entries = node
            index_blob += struct.pack(e + "BBH", 1 if is_leaf else 0, 0, len(entries))
            for entry in entries:
                if is_leaf:
                    first_chrom, first_base, last_chrom, last_base, (offset, size) = entry
                    index_blob += struct.pack(e + "IIIIQQ", first_chrom, first_base, last_chrom, last_base, offset, size)
                else:
                    child_entries = entry[1]
                    def span(node_entries, leaf):
                        if leaf:
                            return (node_entries[0][0], node_entries[0][1], node_entries[-1][2], node_entries[-1][3])
                        children = [span(child[1], child[0]) for child in node_entries]
                        return (children[0][0], children[0][1], children[-1][2], children[-1][3])
                    fc, fb, lc, lb = span(child_entries, entry[0])
                    index_blob += struct.pack(e + "IIIIQ", fc, fb, lc, lb, offsets[id(entry)])
    first_chrom = blocks[0][0] if blocks else 0
    index_header = struct.pack(e + "IIQIIIIQII", INDEX_TREE_MAGIC, index_block_size, len(blocks), first_chrom,
                               blocks[0][1] if blocks else 0, blocks[-1][2] if blocks else 0,
                               blocks[-1][3] if blocks else 0, 0, items_per_block, 0)

    header = struct.pack(e + "IHHQQQHHQQIQ", BIGWIG_MAGIC, 4, 0, chrom_tree_offset, data_offset, index_offset, 0, 0, 0,
                         summary_offset, buffer_size, 0)
    summary = struct.pack(e + "Qdddd", int(covered), low, high, total, squares)
    body = header + summary + chrom_blob + struct.pack(e + "I", len(blocks)) + b"".join(payloads) + index_header + index_blob
    path.write_bytes(body)
    return path
