"""Partial mapping-comparison adapter; not a formal validation case."""
import hashlib
import pickle
from phase7_id_reference import verified_gene_frame


def compare_partial(reference_bytes, expected_reference_sha256, ui_reference_sha256,
                    rna, peaks, full_edges, settings, rna_contrast, atac_contrast):
    """Compare against the same verified reference and matching explicit contrasts.

    Caller still owns the session state lifecycle and must validate it before
    rendering or exporting. This partial check is not a formal validation case.
    """
    from validation.nearest_gene_comparator import compare_nearest

    if expected_reference_sha256 != ui_reference_sha256:
        raise ValueError('UI reference does not match comparison reference')
    if (not isinstance(rna_contrast, tuple) or len(rna_contrast) != 2
            or not all(isinstance(x, str) and x.strip() for x in rna_contrast)
            or rna_contrast[0] == rna_contrast[1] or rna_contrast != atac_contrast):
        raise ValueError('RNA and ATAC contrasts must match')
    genes = verified_gene_frame(reference_bytes, expected_reference_sha256)
    if (settings.get('genome_build') != 'mm10' or settings.get('reference_release') != 'M25'
            or settings.get('promoter_upstream') != 2000 or settings.get('promoter_downstream') != 500
            or settings.get('max_distance') != 100000):
        raise ValueError('Reference or mapping settings mismatch')
    return compare_nearest(rna, peaks, genes, full_edges, settings)


def capture_binding(reference_bytes, rna, peaks, full_edges, settings, rna_contrast, atac_contrast):
    """Fingerprint current inputs for later stale-state detection, not authentication."""
    if type(reference_bytes) is not bytes:
        raise ValueError('Reference must be immutable bytes')
    snapshot = (reference_bytes, rna, peaks, full_edges, settings, rna_contrast, atac_contrast)
    return hashlib.sha256(pickle.dumps(snapshot, protocol=5)).hexdigest()


def compare_bound(expected_binding, reference_bytes, expected_reference_sha256, ui_reference_sha256,
                  rna, peaks, full_edges, settings, rna_contrast, atac_contrast):
    """Fail closed when the caller's captured comparison inputs have changed."""
    current = capture_binding(reference_bytes, rna, peaks, full_edges, settings, rna_contrast, atac_contrast)
    if not isinstance(expected_binding, str) or current != expected_binding:
        raise ValueError('Comparison inputs changed since mapping')
    return compare_partial(reference_bytes, expected_reference_sha256, ui_reference_sha256,
                           rna, peaks, full_edges, settings, rna_contrast, atac_contrast)
