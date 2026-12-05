"""Validate mouse RNA gene identifiers before count preparation."""
import re

MOUSE_GENE = re.compile(r'(ENSMUSG[0-9]{11})(?:\.([0-9]+))?\Z')


def validate_mouse_gene_ids(index):
    """Validate without changing input IDs or silently merging duplicate rows."""
    source, canonical = set(), set()
    for identifier in index:
        if not isinstance(identifier, str):
            raise ValueError('Each RNA gene ID must be a string')
        match = MOUSE_GENE.fullmatch(identifier)
        if match is None:
            raise ValueError('RNA input requires mouse Ensembl gene IDs')
        if identifier in source or match[1] in canonical:
            raise ValueError('Duplicate RNA gene IDs after version removal')
        source.add(identifier)
        canonical.add(match[1])
    if not source:
        raise ValueError('RNA input contains no gene IDs')
