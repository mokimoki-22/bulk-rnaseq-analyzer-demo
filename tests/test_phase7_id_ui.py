import unittest
import json
import gzip
import hashlib
import zipfile
from pathlib import Path
from unittest.mock import patch
import phase7_id_reference as p7_id_reference
import brim_atac

APP = str(Path(__file__).resolve().parents[1] / 'Bulk_RNAseq_Analyzer.py')
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest


class IdentifierModeTests(unittest.TestCase):
    def test_extra_variables_do_not_carry_to_new_rna_input(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.button(key='mode_single').click().run()
        app.checkbox(key='p7_id_mode').check().run()
        data = b'gene,s1,s2\nENSMUSG00000000001,1,2\n'
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.set_value(('first.csv', data, 'text/csv')).run()
        app.button(key='p7_validate_rna').click().run()
        app.number_input(key='n_extra_vars').set_value(1).run()
        app.text_input(key='extra_var_name_0').set_value('age').run()
        app.text_input(key='extra_var_age_s1').set_value('99').run()
        app.text_input(key='extra_var_age_s2').set_value('88').run()
        self.assertIn('age', app.session_state['metadata'].columns)
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.set_value(('second.csv', data, 'text/csv')).run()
        app.button(key='p7_validate_rna').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.number_input(key='n_extra_vars').value, 0)
        self.assertNotIn('age', app.session_state['metadata'].columns)
        for key in ('extra_var_name_0', 'extra_var_age_s1', 'extra_var_age_s2'):
            with self.assertRaises(KeyError):
                app.session_state[key]

    @patch('plotly.basedatatypes.BaseFigure.to_image', return_value=b'fake-image')
    def test_reference_map_tamper_invalidates_mapping_before_export(self, _mock_image):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.checkbox(key='p7_id_mode').check().run()
        app.radio(key='atac_input_mode').set_value('dar_table').run()
        dar = b'chrom,start,end,log2FoldChange,padj\nchr1,0,10,-2,0.01\n'
        app.file_uploader(key='atac_dar_table_file').set_value(('dar.csv', dar, 'text/csv')).run()
        app.text_input(key='atac_dar_reference_condition').set_value('G1').run()
        app.text_input(key='atac_dar_test_condition').set_value('G2').run()
        app.button(key='atac_validate_dar').click().run()
        app.radio(key='atac_species').set_value('Mouse').run()
        ref = (b'chrom\ttss\tstrand\tgene_id\tgene_symbol\tgene_type\n'
               b'chr1\t0\t+\tENSMUSG00000000000.1\tGeneA\tprotein_coding\n')
        compressed = gzip.compress(ref, mtime=0)
        with patch.object(p7_id_reference, 'M25_GZIP_SHA256', hashlib.sha256(compressed).hexdigest()), \
             patch.object(p7_id_reference, 'M25_ROWS', 1):
            app.file_uploader(key='p7_ref_upload').set_value(('ref.gz', compressed, 'application/gzip')).run()
            app.button(key='atac_annotate').click().run()
        self.assertIsNotNone(app.session_state['atac_peak_gene_edges'])
        app.session_state['p7_reference_id_map'] = b'changed'
        captured = {}
        original = zipfile.ZipFile.writestr
        def capture(zip_file, name, data, *args, **kwargs):
            captured[name] = data
            return original(zip_file, name, data, *args, **kwargs)
        with patch.object(zipfile.ZipFile, 'writestr', capture):
            app.run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state['atac_peak_gene_edges'])
        self.assertNotIn('ATAC/reference_id_map.csv', captured)
        self.assertNotIn('ATAC/peak_gene_edges.csv', captured)
        self.assertIsNotNone(app.session_state['atac_results'])

    def test_annotation_failure_clears_partial_mapping(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.checkbox(key='p7_id_mode').check().run()
        app.radio(key='atac_input_mode').set_value('dar_table').run()
        dar = b'chrom,start,end,log2FoldChange,padj\n1,0,10,-2,0.01\n'
        app.file_uploader(key='atac_dar_table_file').set_value(('dar.csv', dar, 'text/csv')).run()
        app.text_input(key='atac_dar_reference_condition').set_value('G1').run()
        app.text_input(key='atac_dar_test_condition').set_value('G2').run()
        app.button(key='atac_validate_dar').click().run()
        app.radio(key='atac_species').set_value('Mouse').run()
        report = dict(app.session_state['atac_validation_report'])
        report['user_mapping'] = {'source': 'obsolete mapping'}
        app.session_state['atac_validation_report'] = report
        prior_dar = app.session_state['atac_results'].copy(deep=True)
        prior_attrs = dict(app.session_state['atac_results'].attrs)
        ref = (b'chrom\ttss\tstrand\tgene_id\tgene_symbol\tgene_type\n'
               b'chr1\t0\t+\tENSMUSG00000000000.1\tGeneA\tprotein_coding\n')
        compressed = gzip.compress(ref, mtime=0)
        captured = {}
        original = zipfile.ZipFile.writestr
        def capture(zip_file, name, data, *args, **kwargs):
            captured[name] = data
            return original(zip_file, name, data, *args, **kwargs)
        with patch.object(p7_id_reference, 'M25_GZIP_SHA256', hashlib.sha256(compressed).hexdigest()), \
             patch.object(p7_id_reference, 'M25_ROWS', 1), \
             patch.object(brim_atac, 'summarize_atac_qc', side_effect=RuntimeError('synthetic failure')), \
             patch.object(zipfile.ZipFile, 'writestr', capture):
            app.file_uploader(key='p7_ref_upload').set_value(('ref.gz', compressed, 'application/gzip')).run()
            app.button(key='atac_annotate').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('synthetic failure' in item.value for item in app.error))
        for key in ('atac_peak_gene_edges', 'atac_unmapped_peaks', 'p7_reference_bytes',
                    'atac_reference_metadata', 'integration_gene_results'):
            self.assertIsNone(app.session_state[key], key)
        self.assertIsNotNone(app.session_state['atac_results'])
        pd.testing.assert_frame_equal(app.session_state['atac_results'], prior_dar)
        self.assertEqual(app.session_state['atac_results'].attrs, prior_attrs)
        self.assertNotIn('user_mapping', app.session_state['atac_validation_report'])
        self.assertIn('ATAC/atac_validation.json', captured)
        self.assertNotIn('obsolete mapping', str(captured.get('ATAC/atac_validation.json')))

    def test_empty_mapping_stops_with_message(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.checkbox(key='p7_id_mode').check().run()
        app.radio(key='atac_input_mode').set_value('dar_table').run()
        dar = b'chrom,start,end,log2FoldChange,padj\nchr2,0,10,-2,0.01\n'
        app.file_uploader(key='atac_dar_table_file').set_value(('dar.csv', dar, 'text/csv')).run()
        app.text_input(key='atac_dar_reference_condition').set_value('G1').run()
        app.text_input(key='atac_dar_test_condition').set_value('G2').run()
        app.button(key='atac_validate_dar').click().run()
        app.radio(key='atac_species').set_value('Mouse').run()
        ref = (b'chrom\ttss\tstrand\tgene_id\tgene_symbol\tgene_type\n'
               b'chr1\t0\t+\tENSMUSG00000000000.1\tGeneA\tprotein_coding\n')
        compressed = gzip.compress(ref, mtime=0)
        with patch.object(p7_id_reference, 'M25_GZIP_SHA256', hashlib.sha256(compressed).hexdigest()), \
             patch.object(p7_id_reference, 'M25_ROWS', 1):
            app.file_uploader(key='p7_ref_upload').set_value(('ref.gz', compressed, 'application/gzip')).run()
            app.button(key='atac_annotate').click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any('No peak' in item.value or '対応するpeakと遺伝子がありません' in item.value for item in app.error))
        self.assertIsNone(app.session_state['atac_peak_gene_edges'])
        self.assertIsNone(app.session_state['p7_reference_bytes'])
        self.assertIsNotNone(app.session_state['atac_results'])

    @patch('plotly.basedatatypes.BaseFigure.to_image', return_value=b'fake-image')
    def test_synthetic_id_upload_to_deg(self, _mock_image):
        rng = np.random.default_rng(42)
        frame = pd.DataFrame(rng.poisson(80, (120, 6)),
                             index=[f'ENSMUSG{i:011d}' for i in range(120)],
                             columns=[f's{i}' for i in range(1, 7)])
        data = frame.to_csv(index_label='gene_id').encode()
        app = AppTest.from_file(APP, default_timeout=120).run()
        app.button(key='mode_single').click().run()
        app.checkbox(key='p7_id_mode').check().run()
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.set_value(('rna.csv', data, 'text/csv')).run()
        app.button(key='p7_validate_rna').click().run()
        for sample in ('s3', 's4', 's5', 's6'):
            app.selectbox(key=f'gs_{sample}').set_value('G2').run()
        analyze = next(button for button in app.button if button.label == 'Analyze')
        self.assertFalse(analyze.disabled)
        analyze.click().run(timeout=120)
        self.assertFalse(app.exception)
        result = app.session_state['deg_results']
        self.assertIsNotNone(result, [item.value for item in app.error])
        self.assertEqual(set(result.index), set(frame.index))
        self.assertEqual(app.session_state['rna_contrast'], {'reference': 'G1', 'test': 'G2'})
        self.assertEqual(app.session_state['external_service_events'], [])
        self.assertTrue(any('n=2' in warning for warning in result.attrs['warnings']))
        app.radio(key='atac_input_mode').set_value('dar_table').run()
        dar = b'chrom,start,end,log2FoldChange,padj\nchr1,0,10,-2,0.01\n'
        app.file_uploader(key='atac_dar_table_file').set_value(('dar.csv', dar, 'text/csv')).run()
        app.text_input(key='atac_dar_reference_condition').set_value('G1').run()
        app.text_input(key='atac_dar_test_condition').set_value('G2').run()
        app.button(key='atac_validate_dar').click().run()
        app.session_state['atac_results'].attrs['warnings'] = ['synthetic ATAC warning']
        app.radio(key='atac_species').set_value('Mouse').run()
        ref = (b'chrom\ttss\tstrand\tgene_id\tgene_symbol\tgene_type\n'
               b'chr1\t0\t+\tENSMUSG00000000000.1\tGeneA\tprotein_coding\n')
        compressed = gzip.compress(ref, mtime=0)
        with patch.object(p7_id_reference, 'M25_GZIP_SHA256', hashlib.sha256(compressed).hexdigest()), \
             patch.object(p7_id_reference, 'M25_ROWS', 1):
            app.file_uploader(key='p7_ref_upload').set_value(('reference.gz', compressed, 'application/gzip')).run()
            app.button(key='atac_annotate').click().run()
            app.run()
        self.assertFalse(app.exception)
        self.assertIsNotNone(app.session_state['atac_peak_gene_edges'])
        self.assertIsNotNone(app.session_state['p7_reference_bytes'])
        self.assertTrue(any('matching uses the retained' in item.value or 'Ensembl遺伝子IDで照合' in item.value for item in app.info))
        self.assertFalse(any(item.key == 'integration_rna_gene_id_type' for item in app.radio))
        self.assertFalse(app.button(key='integration_run').disabled)
        app.button(key='integration_run').click().run()
        self.assertFalse(app.exception)
        self.assertIsNotNone(app.session_state['integration_gene_results'])
        self.assertEqual(app.session_state['integration_settings']['rna_gene_id_type'], 'gene_id')
        self.assertFalse(any(item.key == 'integration_run_ora' for item in app.button))
        self.assertTrue(app.session_state['integration_provenance']['rna_id_transforms'])
        self.assertIn('do not prove', app.session_state['integration_provenance']['reference_release_notice'])
        captured = {}
        original = zipfile.ZipFile.writestr
        def capture(zip_file, name, data, *args, **kwargs):
            captured[name] = data
            return original(zip_file, name, data, *args, **kwargs)
        with patch.object(zipfile.ZipFile, 'writestr', capture):
            app.button(key='p7_compare_preview').click().run()
        self.assertFalse(app.exception)
        self.assertFalse(any('Partial comparison unavailable' in item.value or '部分比較を実行できません' in item.value for item in app.error))
        tables = [item.value for item in app.dataframe]
        comparison = next(table for table in tables
                          if 'full_brim_comparison_status' in table.columns)
        self.assertEqual(comparison['gene_id'].tolist(), ['ENSMUSG00000000000'])
        self.assertEqual(comparison['full_brim_comparison_status'].tolist(), ['atac_only'])
        self.assertIn('Partial_Comparison/gene_comparison.csv', captured)
        self.assertIn('ATAC/reference_id_map.csv', captured)
        self.assertEqual(captured['gene_comparison.csv'], captured['Partial_Comparison/gene_comparison.csv'])
        self.assertEqual(captured['provenance.json'], captured['Partial_Comparison/provenance.json'])
        partial_provenance = json.loads(captured['Partial_Comparison/provenance.json'])
        self.assertEqual(partial_provenance['result_type'], 'partial_comparison_not_formal_validation')
        self.assertEqual(partial_provenance['reference']['derived_sha256'], app.session_state['p7_reference_hash'])
        self.assertEqual(partial_provenance['reference']['source_build'], 'GRCm38')
        self.assertEqual(partial_provenance['reference']['analysis_build'], 'mm10')
        self.assertIn('no coordinate conversion', partial_provenance['reference']['build_alias'])
        self.assertEqual(hashlib.sha256(captured['ATAC/reference_id_map.csv']).hexdigest(),
                         partial_provenance['reference']['id_map_sha256'])
        self.assertTrue(any('n=2' in warning for warning in partial_provenance['rna_warnings']))
        self.assertEqual(partial_provenance['atac_warnings'], ['synthetic ATAC warning'])
        self.assertIsNone(partial_provenance['atac_sample_conditions'])
        self.assertEqual(len(partial_provenance['rna_sample_conditions']), 6)
        self.assertEqual(partial_provenance['rna_sources'][0]['sha256'], hashlib.sha256(data).hexdigest())
        self.assertEqual(partial_provenance['atac_source']['sha256'], hashlib.sha256(dar).hexdigest())
        self.assertEqual([row['condition'] for row in partial_provenance['rna_sample_conditions']],
                         ['G1', 'G1', 'G2', 'G2', 'G2', 'G2'])
        captured.clear()
        with patch.object(zipfile.ZipFile, 'writestr', capture):
            app.run()
        self.assertIsNotNone(app.session_state['p7_partial_result'])
        self.assertIsNotNone(app.download_button(key='p7_download_partial'))
        self.assertIn('Partial_Comparison/gene_comparison.csv', captured)
        original_sources = app.session_state['rna_input_files']
        app.session_state['rna_input_files'] = [{'file_name': 'changed.csv', 'sha256': '0' * 64}]
        app.run()
        self.assertIsNone(app.session_state['p7_partial_result'])
        self.assertTrue(app.session_state['p7_partial_invalidated'])
        self.assertTrue(any('部分比較を再実行' in item.value or 'run the partial comparison again' in item.value for item in app.warning))
        app.session_state['rna_input_files'] = original_sources
        app.button(key='p7_compare_preview').click().run()
        self.assertIsNotNone(app.session_state['p7_partial_result'])
        app.session_state['atac_contrast'] = {'reference': 'G2', 'test': 'G1'}
        captured.clear()
        with patch.object(zipfile.ZipFile, 'writestr', capture):
            app.run()
        self.assertIsNone(app.session_state['p7_partial_result'])
        self.assertNotIn('Partial_Comparison/gene_comparison.csv', captured)
        app.session_state['atac_contrast'] = {'reference': 'G1', 'test': 'G2'}
        app.file_uploader(key='p7_ref_upload').clear().run()
        self.assertIsNone(app.session_state['atac_peak_gene_edges'])
        self.assertIsNone(app.session_state['integration_gene_results'])
        self.assertIsNone(app.session_state['p7_reference_bytes'])
        self.assertIsNotNone(app.session_state['deg_results'])

    def test_id_mode_blocks_sample_and_upload_until_implemented(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.button(key='mode_single').click().run()
        app.checkbox(key='p7_id_mode').check().run()
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.set_value(('rna.csv', b'gene,s1,s2\nENSMUSG00000000001,1,2\n', 'text/csv')).run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state['counts_df'])
        self.assertTrue(any('Experimental mouse ID input' in item.value or 'マウスID入力' in item.value for item in app.info))
        app.button(key='p7_validate_rna').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state['p7_candidate_counts_df'].index.tolist(), ['ENSMUSG00000000001'])
        self.assertEqual(app.session_state['counts_df'].index.tolist(), ['ENSMUSG00000000001'])
        self.assertEqual(app.session_state['rna_id_mapping'][0]['method'], 'retain_ensembl_gene_ids')
        self.assertEqual(app.session_state['external_service_events'], [])
        app.selectbox(key='gs_s2').set_value('G2').run()
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.set_value(('renamed.csv', b'gene,s1,s2\nENSMUSG00000000001,1,2\n', 'text/csv')).run()
        self.assertIsNone(app.session_state['counts_df'])
        app.button(key='p7_validate_rna').click().run()
        self.assertEqual(app.selectbox(key='gs_s2').value, 'G1')
        self.assertEqual(app.session_state['rna_input_files'][0]['file_name'], 'renamed.csv')
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.set_value(('rna.tsv', b'gene,s1,s2\nENSMUSG00000000001,1,2\n', 'text/plain')).run()
        self.assertIsNone(app.session_state['p7_candidate_counts_df'])
        self.assertIsNone(app.session_state['counts_df'])
        bad = b'gene,s1,s2\nENSMUSG00000000001,1,2\nENSMUSG00000000001.2,1,2\n'
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.set_value(('rna.csv', bad, 'text/csv')).run()
        self.assertIsNone(app.session_state['p7_candidate_counts_df'])
        app.button(key='p7_validate_rna').click().run()
        self.assertIsNone(app.session_state['p7_candidate_counts_df'])
        self.assertTrue(any('duplicate gene ID' in item.value or 'IDが重複' in item.value for item in app.error))
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.set_value(('rna.csv', b'gene,s1,s2\nENSMUSG00000000001,1,2\n', 'text/csv')).run()
        app.button(key='p7_validate_rna').click().run()
        self.assertIsNotNone(app.session_state['p7_candidate_counts_df'])
        upload = next(widget for widget in app.file_uploader if widget.label in ('Count Matrix', 'カウントマトリックス'))
        upload.clear().run()
        self.assertIsNone(app.session_state['p7_candidate_counts_df'])

    def test_mode_toggle_invalidates_rna_and_keeps_atac(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(app.exception)
        app.session_state['counts_df'] = pd.DataFrame({'s': [1]})
        app.session_state['qc_filtered_df'] = pd.DataFrame({'s': [1]})
        app.session_state['metadata'] = pd.DataFrame({'group': ['a']})
        app.session_state['conditions'] = ['a', 'b']
        app.session_state['deg_results'] = pd.DataFrame({'test': [1]})
        app.session_state['integration_gene_results'] = pd.DataFrame({'test': [1]})
        app.session_state['atac_peak_gene_edges'] = pd.DataFrame({'test': [1]})
        app.session_state['p7_reference_bytes'] = b'old'
        app.session_state['p7_reference_hash'] = 'old'
        app.session_state['atac_counts_df'] = pd.DataFrame({'atac': [2]})
        app.session_state['external_service_events'] = [{'service': 'old'}]
        app.session_state['external_service_history'] = [{'service': 'history'}]
        app.session_state['analysis_log'] = [{'time': 'previous', 'action': 'historical run', 'details': 'old'}]
        app.session_state['multi_study_names'] = ['old']
        app.session_state['gene_lengths'] = pd.Series([100])
        app.checkbox(key='p7_id_mode').check().run()
        self.assertFalse(app.exception)
        for key in ('counts_df', 'qc_filtered_df', 'metadata', 'deg_results', 'integration_gene_results',
                    'atac_peak_gene_edges', 'p7_reference_bytes', 'p7_reference_hash'):
            self.assertIsNone(app.session_state[key], key)
        self.assertEqual(app.session_state['conditions'], [])
        self.assertEqual(app.session_state['atac_counts_df'].iloc[0, 0], 2)
        self.assertEqual(app.session_state['external_service_events'], [])
        self.assertEqual(app.session_state['external_service_history'], [{'service': 'history'}])
        self.assertEqual(app.session_state['analysis_log'], [])
        self.assertEqual(app.session_state['p7_previous_analysis_log'][0]['action'], 'historical run')
        self.assertEqual(app.session_state['multi_study_names'], [])
        self.assertIsNone(app.session_state['gene_lengths'])
        self.assertTrue(app.button(key='mode_multi').disabled)
        app.session_state['atac_peak_gene_edges'] = pd.DataFrame({'test': [1]})
        app.session_state['p7_reference_bytes'] = b'id-mode'
        app.session_state['p7_reference_hash'] = 'id-mode'
        app.checkbox(key='p7_id_mode').uncheck().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.button(key='mode_multi').disabled)
        self.assertIsNone(app.session_state['counts_df'])
        self.assertIsNone(app.session_state['atac_peak_gene_edges'])
        self.assertIsNone(app.session_state['p7_reference_bytes'])

    def test_toggle_retains_atac_result_and_export_stays_available(self):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.radio(key='atac_input_mode').set_value('dar_table').run()
        data = b'chrom,start,end,log2FoldChange,padj\nchr1,90,110,-2,0.01\n'
        app.file_uploader(key='atac_dar_table_file').set_value(('dar.csv', data, 'text/csv')).run()
        app.text_input(key='atac_dar_reference_condition').set_value('WT').run()
        app.text_input(key='atac_dar_test_condition').set_value('KO').run()
        app.button(key='atac_validate_dar').click().run()
        self.assertIsNotNone(app.session_state['atac_results'])
        app.session_state['analysis_log'] = [{'time': 'previous', 'action': 'historical run', 'details': 'old'}]
        app.session_state['deg_results'] = pd.DataFrame({'old_rna_marker': [987]})
        captured = {}
        original = zipfile.ZipFile.writestr
        def capture(zip_file, name, data, *args, **kwargs):
            captured[name] = data
            return original(zip_file, name, data, *args, **kwargs)
        with patch.object(zipfile.ZipFile, 'writestr', capture):
            app.checkbox(key='p7_id_mode').check().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state['atac_results']), 1)
        self.assertEqual(app.session_state['analysis_log'], [])
        self.assertEqual(app.session_state['p7_previous_analysis_log'][0]['action'], 'historical run')
        self.assertIsNotNone(app.download_button(key='dl_zip_btn'))
        self.assertTrue(any('historical run' in item.value for item in app.markdown))
        manifest = json.loads(captured['Provenance/manifest.json'])
        self.assertNotIn('historical run', json.dumps(manifest))
        self.assertFalse(any(name.startswith('1.1_DEG') for name in captured))


if __name__ == '__main__':
    unittest.main()
