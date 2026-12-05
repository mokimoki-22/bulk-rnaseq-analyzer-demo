"""Phase 7 reference preparation for the opt-in multi-omics path.

Pinned values come from the mm10 record in the reference manifest at commit
28690ce. Reference updates must review and update these values together.
A matching hash confirms bytes, not provenance or biological equivalence.
"""
import csv
import gzip
import hashlib
import io
import re

FIELDS = ('chrom', 'tss', 'strand', 'gene_id', 'gene_symbol', 'gene_type')
MAP_FIELDS = ('source_gene_id', 'version', 'canonical_gene_id')
ID = re.compile(r'(ENSMUSG[0-9]{11})\.([0-9]+)\Z')
M25_GZIP_SHA256 = 'fa27e7baf96ca3cb20ff5997983eb49aaa23b90d85b2dbf4a31072c2750717e7'
M25_ROWS = 55401


def _csv_bytes(fields, rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8')


def parse_eight_csv(data):
    """Read derived bytes without treating literal 'NA' as a missing value."""
    if type(data) is not bytes:
        raise ValueError('Reference must be bytes')
    reader = csv.DictReader(io.StringIO(data.decode('utf-8'), newline=''), strict=True)
    if reader.fieldnames != list(FIELDS + ('reference_build', 'reference_release')):
        raise ValueError('Unexpected derived columns')
    rows = []
    for row in reader:
        if set(row) != set(reader.fieldnames) or any(value is None for value in row.values()):
            raise ValueError('Invalid derived row')
        if not re.fullmatch(r'0|[1-9][0-9]*', row['tss']) or int(row['tss']) > 2**63 - 1:
            raise ValueError('Invalid derived TSS')
        row['tss'] = int(row['tss'])
        rows.append(row)
    return rows


def verified_gene_frame(data, expected_sha256):
    """Create a reference DataFrame from the exact verified bytes.

    This only verifies content identity; the caller must bind the expected hash
    to a successfully prepared reference and validate state on each use.
    """
    import pandas as pd

    if (type(data) is not bytes or not isinstance(expected_sha256, str)
            or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256)
            or hashlib.sha256(data).hexdigest() != expected_sha256):
        raise ValueError('Derived reference hash mismatch')
    rows = parse_eight_csv(data)
    if not rows:
        raise ValueError('Derived reference is empty')
    frame = pd.DataFrame.from_records(rows, columns=FIELDS + ('reference_build', 'reference_release'))
    if (not frame['reference_build'].eq('mm10').all()
            or not frame['reference_release'].eq('M25').all()):
        raise ValueError('Derived reference build/release mismatch')
    return frame


def prepare_mm10_snapshot(gzip_bytes):
    """Prepare the reviewed M25 bytes using pinned identity, not caller claims."""
    return prepare_reference(gzip_bytes, M25_GZIP_SHA256, expected_rows=M25_ROWS,
                             compressed_limit=8 * 1024 * 1024, expanded_limit=64 * 1024 * 1024)


def prepare_reference(gzip_bytes, expected_sha256, *, expected_rows, compressed_limit, expanded_limit):
    """Verify a fixed gzip snapshot and derive deterministic reference CSVs.

    The expected hash and row count must come from the reviewed reference record,
    not from the uploaded bytes. Returned hashes do not establish origin.
    """
    if type(gzip_bytes) is not bytes or not gzip_bytes or len(gzip_bytes) > compressed_limit:
        raise ValueError('Invalid compressed reference size or type')
    if not isinstance(expected_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256):
        raise ValueError('Invalid expected hash')
    if hashlib.sha256(gzip_bytes).hexdigest() != expected_sha256:
        raise ValueError('Reference hash mismatch')
    if type(expected_rows) is not int or expected_rows < 1 or expanded_limit < 1:
        raise ValueError('Invalid reference limits')
    with gzip.GzipFile(fileobj=io.BytesIO(gzip_bytes)) as handle:
        raw = handle.read(expanded_limit + 1)
        if len(raw) > expanded_limit:
            raise ValueError('Expanded reference is too large')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''), delimiter='\t', strict=True)
    if reader.fieldnames != list(FIELDS):
        raise ValueError('Unexpected reference columns')
    rows, id_map, source_ids, canonical_ids = [], [], set(), set()
    for row in reader:
        if len(rows) >= expected_rows or set(row) != set(FIELDS):
            raise ValueError('Unexpected row count or shape')
        if any(not isinstance(row[k], str) for k in FIELDS):
            raise ValueError('Missing reference cell')
        match = ID.fullmatch(row['gene_id'])
        if not match or row['gene_id'] in source_ids or match[1] in canonical_ids:
            raise ValueError('Invalid or colliding gene ID')
        if (not row['chrom'].strip() or not re.fullmatch(r'0|[1-9][0-9]*', row['tss'])
                or int(row['tss']) > 2**63 - 1 or row['strand'] not in ('+', '-')):
            raise ValueError('Invalid reference coordinate or strand')
        source_ids.add(row['gene_id'])
        canonical_ids.add(match[1])
        rows.append({**row, 'gene_id': match[1]})
        id_map.append(dict(source_gene_id=row['gene_id'], version=match[2], canonical_gene_id=match[1]))
    if len(rows) != expected_rows:
        raise ValueError('Unexpected row count')
    six = _csv_bytes(FIELDS, rows)
    mapping = _csv_bytes(MAP_FIELDS, id_map)
    eight = _csv_bytes(FIELDS + ('reference_build', 'reference_release'),
                       [{**row, 'reference_build': 'mm10', 'reference_release': 'M25'} for row in rows])
    return {'six_csv': six, 'id_map_csv': mapping, 'eight_csv': eight,
            'source_sha256': expected_sha256, 'rows': len(rows),
            'changed_rows': len(rows), 'six_sha256': hashlib.sha256(six).hexdigest(),
            'id_map_sha256': hashlib.sha256(mapping).hexdigest(),
            'eight_sha256': hashlib.sha256(eight).hexdigest(),
            'source_build': 'GRCm38', 'analysis_build': 'mm10', 'reference_release': 'M25'}
