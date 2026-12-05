"""Validated mouse Ensembl ID count input for the opt-in multi-omics path."""
import csv
import hashlib
import io
import re
from decimal import Decimal, InvalidOperation

LIMIT_BYTES = 50 * 1024 * 1024
LIMIT_ROWS = 100_000
LIMIT_CELLS = 5_000_000
MAX_COUNT = 2**53
PATTERNS = {'human': re.compile(r'ENSG[0-9]{11}\Z'), 'mouse': re.compile(r'ENSMUSG[0-9]{11}(?:\.[0-9]+)?\Z')}
NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z')


def check_quote_syntax(text, delimiter):
    """Experiment grammar: quoted fields and doubled quotes, no embedded newlines."""
    state = 'start'
    i = 0
    while i < len(text):
        ch = text[i]
        if state == 'quoted':
            if ch in '\r\n':
                raise ValueError('quoted multiline field unsupported')
            if ch == '"':
                if i + 1 < len(text) and text[i + 1] == '"':
                    i += 1
                else:
                    state = 'after_quote'
        elif ch in (delimiter, '\r', '\n'):
            state = 'start'
        elif ch == '"' and state == 'start':
            state = 'quoted'
        elif ch == '"' or state == 'after_quote':
            raise ValueError('invalid quotation')
        else:
            state = 'plain'
        i += 1
    if state == 'quoted':
        raise ValueError('invalid quotation')


def parse_id_counts(snapshot, species, delimiter):
    if type(snapshot) is not bytes or len(snapshot) > LIMIT_BYTES:
        raise ValueError('bytes required within experimental size limit')
    if species not in PATTERNS or delimiter not in (',', '\t'):
        raise ValueError('unsupported species or delimiter')
    digest = hashlib.sha256(snapshot).hexdigest()
    try:
        text = snapshot.decode('utf-8-sig')
        check_quote_syntax(text, delimiter)
        rows = csv.reader(io.StringIO(text, newline=''), delimiter=delimiter, strict=True)
        header = next(rows)
        if len(header) < 2:
            raise ValueError('missing samples')
        samples = header[1:]
        if (any(not x or x != x.strip() or any(ord(c) < 32 or ord(c) == 127 for c in x) for x in samples)
                or len(set(samples)) != len(samples) or header[0] in samples):
            raise ValueError('empty, whitespace or duplicate sample')
        identifiers, counts, seen = [], [], set()
        library_totals = [0] * len(samples)
        for row in rows:
            if len(identifiers) >= LIMIT_ROWS or len(row) != len(header):
                raise ValueError('row count or width invalid')
            if (len(identifiers) + 1) * len(samples) > LIMIT_CELLS:
                raise ValueError('count cell limit exceeded')
            gene = row[0]
            canonical = gene.split('.', 1)[0]
            if not PATTERNS[species].fullmatch(gene) or canonical in seen:
                raise ValueError('unsupported or duplicate gene ID')
            seen.add(canonical)
            values = []
            for token in row[1:]:
                if len(token) > 128 or not NUMBER.fullmatch(token):
                    raise ValueError('unsupported numeric syntax')
                exponent = re.search(r'[eE]([+-]?[0-9]+)\Z', token)
                if exponent and (len(exponent.group(1).lstrip('+-')) > 4 or abs(int(exponent.group(1))) > 1000):
                    raise ValueError('numeric exponent exceeds experiment limit')
                try:
                    number = Decimal(token)
                except InvalidOperation as exc:
                    raise ValueError('invalid count') from exc
                if not number.is_finite() or number < 0 or number != number.to_integral_value() or number > MAX_COUNT:
                    raise ValueError('count must be nonnegative integer within experiment limit')
                values.append(int(number))
            if sum(values) > MAX_COUNT:
                raise ValueError('gene total exceeds experiment limit')
            for index, value in enumerate(values):
                library_totals[index] += value
                if library_totals[index] > MAX_COUNT:
                    raise ValueError('sample total exceeds experiment limit')
            identifiers.append(gene)
            counts.append(values)
        if not identifiers:
            raise ValueError('missing genes')
        if any(total == 0 for total in library_totals):
            raise ValueError('zero library')
    except (UnicodeDecodeError, csv.Error, StopIteration) as exc:
        raise ValueError('invalid input encoding or CSV') from exc
    return {'sha256': digest, 'species': species, 'samples': samples, 'gene_ids': identifiers, 'counts': counts}
