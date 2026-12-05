import csv
import gzip
import hashlib
import io
import unittest
from unittest.mock import patch

from phase7_id_reference import parse_eight_csv, prepare_reference, prepare_mm10_snapshot, verified_gene_frame

HEADER = 'chrom\ttss\tstrand\tgene_id\tgene_symbol\tgene_type\n'
ROW = 'chr1\t0\t+\tENSMUSG00000000001.2\t\tprotein_coding\n'


def prepare(text, **kwargs):
    data = gzip.compress(text.encode('utf-8'), mtime=0)
    options = dict(expected_rows=1, compressed_limit=10000, expanded_limit=10000)
    options.update(kwargs)
    return prepare_reference(data, hashlib.sha256(data).hexdigest(), **options)


class ReferenceTests(unittest.TestCase):
    def test_preserves_non_id_fields_and_zero_tss(self):
        result = prepare(HEADER + ROW)
        data = list(csv.DictReader(io.StringIO(result['eight_csv'].decode('utf-8'))))
        self.assertEqual(data, [dict(chrom='chr1', tss='0', strand='+',
                                    gene_id='ENSMUSG00000000001', gene_symbol='',
                                    gene_type='protein_coding', reference_build='mm10', reference_release='M25')])
        self.assertEqual(result['changed_rows'], 1)

    def test_collision_after_stripping_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'colliding'):
            prepare(HEADER + ROW + ROW.replace('.2', '.3'), expected_rows=2)

    def test_bad_hash_corruption_and_limits_rejected(self):
        data = gzip.compress((HEADER + ROW).encode(), mtime=0)
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            prepare_reference(data, '0' * 64, expected_rows=1, compressed_limit=10000, expanded_limit=10000)
        corrupt = data[:-4]
        with self.assertRaises((EOFError, OSError)):
            prepare_reference(corrupt, hashlib.sha256(corrupt).hexdigest(), expected_rows=1,
                              compressed_limit=10000, expanded_limit=10000)
        with self.assertRaisesRegex(ValueError, 'too large'):
            prepare(HEADER + ROW, expanded_limit=10)

    def test_invalid_id_and_row_count_rejected(self):
        with self.assertRaisesRegex(ValueError, 'gene ID'):
            prepare(HEADER + ROW.replace('ENSMUSG00000000001.2', 'bad'))
        with self.assertRaisesRegex(ValueError, 'row count'):
            prepare(HEADER + ROW, expected_rows=2)

    def test_coordinate_bounds_and_missing_chromosome(self):
        prepare(HEADER + ROW.replace('\t0\t', f'\t{2**63 - 1}\t'))
        with self.assertRaisesRegex(ValueError, 'coordinate'):
            prepare(HEADER + ROW.replace('\t0\t', f'\t{2**63}\t'))
        with self.assertRaisesRegex(ValueError, 'coordinate'):
            prepare(HEADER + ROW.replace('chr1', ''))

    def test_round_trip_distinguishes_empty_and_na(self):
        second = ROW.replace('00000000001.2', '00000000002.2').replace('\t\t', '\tNA\t')
        result = prepare(HEADER + ROW + second, expected_rows=2)
        rows = parse_eight_csv(result['eight_csv'])
        self.assertEqual([row['gene_symbol'] for row in rows], ['', 'NA'])
        self.assertEqual([row['tss'] for row in rows], [0, 0])

    def test_verified_frames_share_exact_bytes_and_reject_tampering(self):
        second = ROW.replace('00000000001.2', '00000000002.2').replace('\t\t', '\tNA\t')
        result = prepare(HEADER + ROW + second, expected_rows=2)
        data, digest = result['eight_csv'], result['eight_sha256']
        ui_frame = verified_gene_frame(data, digest)
        comparison_frame = verified_gene_frame(data, digest)
        self.assertTrue(ui_frame.equals(comparison_frame))
        self.assertEqual(ui_frame['gene_symbol'].tolist(), ['', 'NA'])
        self.assertEqual(ui_frame['tss'].tolist(), [0, 0])
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            verified_gene_frame(data.replace(b'NA', b'NN'), digest)

    def test_pinned_entry_rejects_unrelated_gzip(self):
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            prepare_mm10_snapshot(gzip.compress((HEADER + ROW).encode(), mtime=0))

    def test_pinned_entry_uses_reviewed_record(self):
        data = gzip.compress((HEADER + ROW).encode(), mtime=0)
        digest = hashlib.sha256(data).hexdigest()
        with patch('phase7_id_reference.M25_GZIP_SHA256', digest), patch('phase7_id_reference.M25_ROWS', 1):
            self.assertEqual(prepare_mm10_snapshot(data)['source_sha256'], digest)


if __name__ == '__main__':
    unittest.main()
