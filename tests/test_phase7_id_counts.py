import unittest
from unittest.mock import patch
from p7_rna_ids import validate_mouse_gene_ids
from p7_id_counts import parse_id_counts


class RnaIdsTests(unittest.TestCase):
    def test_valid_ids_remain_unchanged(self):
        ids = ['ENSMUSG00000000001', 'ENSMUSG00000000002.3']
        self.assertIsNone(validate_mouse_gene_ids(ids))
        self.assertEqual(ids, ['ENSMUSG00000000001', 'ENSMUSG00000000002.3'])

    def test_collisions_and_invalid_ids_are_rejected(self):
        for ids in ([], ['BAD'], [None], ['ENSMUSG00000000001', 'ENSMUSG00000000001.3'],
                    ['ENSMUSG00000000001.1', 'ENSMUSG00000000001.2']):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate_mouse_gene_ids(ids)

    def test_large_count_and_library_sum_are_rejected(self):
        for data in (b'gene,s1\nENSMUSG00000000001,9007199254740993\n',
                     b'gene,s1\nENSMUSG00000000001,9007199254740992\nENSMUSG00000000002,1\n'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_id_counts(data, 'mouse', ',')

    def test_realistic_gene_count_synthetic(self):
        rows = ['gene_id,s1,s2,s3,s4,s5,s6']
        rows.extend(f'ENSMUSG{i:011d},1,2,3,4,5,6' for i in range(43629))
        result = parse_id_counts(('\n'.join(rows) + '\n').encode(), 'mouse', ',')
        self.assertEqual(len(result['gene_ids']), 43629)
        self.assertEqual(result['counts'][-1], [1, 2, 3, 4, 5, 6])

    def test_configured_small_limits_reject_only_after_boundary(self):
        data = b'gene_id,s1,s2\nENSMUSG00000000001,1,2\nENSMUSG00000000002,3,4\n'
        with patch('p7_id_counts.LIMIT_ROWS', 2), patch('p7_id_counts.LIMIT_CELLS', 4):
            self.assertEqual(len(parse_id_counts(data, 'mouse', ',')['gene_ids']), 2)
        with patch('p7_id_counts.LIMIT_ROWS', 1):
            with self.assertRaises(ValueError):
                parse_id_counts(data, 'mouse', ',')
        with patch('p7_id_counts.LIMIT_CELLS', 3):
            with self.assertRaises(ValueError):
                parse_id_counts(data, 'mouse', ',')
        with patch('p7_id_counts.LIMIT_BYTES', len(data) - 1):
            with self.assertRaises(ValueError):
                parse_id_counts(data, 'mouse', ',')


if __name__ == '__main__':
    unittest.main()
