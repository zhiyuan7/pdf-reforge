"""Compare literal prose tokens with native PDF script geometry; review only."""
from collections import Counter, defaultdict
from pathlib import Path
import re

from book_pipeline.ingestion.source import corrected_content

REVIEW_METHOD = 'native_literal_scripts_greek_and_latin_math_v15'
REVIEW_LIMITS = ('Adjacent one-letter base and one alphanumeric script span only; '
                 'literal Greek candidates require matching whole-group counts in '
                 'recognized native math fonts, including existing math leaves; '
                 'upright uppercase Greek may use CMR/CMBX without an italic occurrence; '
                 'bundled Greek and Latin caption candidates require complete explicit caption '
                 'boxes separate from the image and other caption boxes; '
                 'isolated Latin candidates include standalone CMBX vectors and MSBM blackboard capitals; '
                 'connected CMBX factors count only with matching explicit adjacent bold TeX factors '
                 'or a single bold two-letter group starting with a capital; '
                 'all Latin candidates require known math fonts and complete '
                 'whole-group letter counts in a supported TeX subset; '
                 'two-letter literal products require a protected bold matrix, '
                 'exact native bold tokens and complete factor counts; '
                 'named functions with bracketed bullet placeholders require complete native '
                 'calls, CMR brackets and a CMSY placeholder on one source line; '
                 'missing inline call-prefix candidates require a bare parenthesized '
                 'math leaf, a complete common-box group and fewer saved calls than '
                 'native math-italic names with roman opening parentheses; '
                 'candidates require original-page comparison and do not prove '
                 'the absence of other lost mathematics.')
_LETTER = r'A-Za-z\u0370-\u03ff'


def _script_pairs(line):
    if tuple(line.get('dir', (1, 0))) != (1, 0):
        return
    spans = line.get('spans', [])
    for base, script in zip(spans, spans[1:]):
        if not (re.fullmatch(r'\s*['+_LETTER+r']\s*', base['text'])
                and re.fullmatch(r'['+_LETTER+r'0-9]+', script['text'])
                and 0 < script['size'] < .8*base['size']):
            continue
        shift = script['origin'][1]-base['origin'][1]
        if not (.08*base['size'] < abs(shift) < .8*base['size']
                and -.1*base['size'] <= script['bbox'][0]-base['bbox'][2] <= .25*base['size']):
            continue
        yield base['text'].strip()+script['text'], base, script, shift


def native_script_issues(index, corrections=()):
    """Report literal tokens whose original letters have displaced scripts.

    Require Chinese prose and a native token inside its source box. Code,
    image metadata and existing math leaves are excluded. Keep all original
    bytes and use validated editorial text for matching current candidates.
    """
    from book_pipeline.publishing.native_operator_review import (
        native_literal_operator_issues, native_missing_call_prefix_issues)
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    pages = defaultdict(list)
    for atom in index.atoms:
        if (atom['kind'] != 'text' or atom['role'] not in {
                'text', 'paragraph', 'image_caption', 'chart_caption', 'table_caption'}
                or not atom.get('bbox')):
            continue
        text = corrected_content(atom, edits[atom['id']])
        if re.search(r'[\u3400-\u9fff]', text):
            pages[atom['page']].append((atom, text))
    if not pages:
        return (native_literal_greek_issues(index, corrections)
                + native_literal_latin_issues(index, corrections)
                + native_literal_operator_issues(index, corrections)
                + native_missing_call_prefix_issues(index, corrections))
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number, atoms in sorted(pages.items()):
            page = pdf[number]
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines', []):
                    for token, base, script, shift in _script_pairs(line):
                        pattern = re.compile(r'(?<!['+_LETTER+r'0-9])'+re.escape(token)
                                             +r'(?!['+_LETTER+r'0-9])')
                        x = (base['bbox'][0]+script['bbox'][2])/2/page.rect.width
                        y = (base['bbox'][1]+script['bbox'][3])/2/page.rect.height
                        for atom, text in atoms:
                            box = atom['bbox']
                            if not (box[0]-.002 < x < box[2]+.002
                                    and box[1]-.002 < y < box[3]+.002 and pattern.search(text)):
                                continue
                            rows.append(dict(page=number+1, atom=atom['id'], token=token,
                                script_position='subscript' if shift > 0 else 'superscript',
                                translated_text=text, original_base=base, original_script=script))
    return (rows + native_literal_greek_issues(index, corrections)
            + native_literal_latin_issues(index, corrections)
            + native_literal_operator_issues(index, corrections)
            + native_missing_call_prefix_issues(index, corrections))


def _tex_latin_counts(formula):
    """Count an explicit TeX subset; labels and operator names are not variables."""
    from book_pipeline.ingestion.math_fonts import GREEK
    tokens = re.findall(r'%[^\n]*|\\[A-Za-z]+|\\.|[{}]|[^\\{}%]+', formula)
    styles = {'mathcal', 'mathbb', 'mathbf', 'boldsymbol', 'bm', 'mathrm', 'mathit', 'mathnormal'}
    hidden = {'text', 'operatorname', 'tag'}
    commands = set(GREEK) | {'frac', 'sqrt', 'left', 'right', 'sum', 'prod', 'int',
                            'infty', 'cdot', 'times', 'leq', 'geq', 'partial', 'nabla',
                            'ldots', 'cdots', 'in', 'notin', 'forall', 'det'}
    counts = Counter()

    def group(pos, skip=False, nested=False):
        while pos < len(tokens):
            token = tokens[pos]; pos += 1
            if token.startswith('%'):
                continue
            if token == '}':
                if not nested: raise ValueError('unmatched group')
                return pos
            if token == '{':
                pos = group(pos, skip, True)
            elif token.startswith('\\'):
                name = token[1:]
                if name in styles | hidden:
                    while pos < len(tokens) and tokens[pos].isspace(): pos += 1
                    if pos == len(tokens) or tokens[pos] != '{':
                        raise ValueError('unbraced style or label')
                    pos = group(pos+1, skip or name in hidden, True)
                elif name not in commands and re.match(r'[A-Za-z]', name):
                    raise ValueError('unsupported command')
            elif not skip:
                counts.update(re.findall(r'[A-Za-z]', token))
        if nested: raise ValueError('unclosed group')
        return pos

    try:
        group(0)
    except ValueError:
        return None
    return counts


def native_literal_latin_issues(index, corrections=()):
    """Report isolated prose letters with native math-font evidence; never repair.

    Compare the complete paragraph, including existing math leaves. Counts
    cannot identify a translated occurrence's font, script or semantic role.
    Ordinary words, code, unknown TeX commands and missing geometry abstain.
    """
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    roles = {'text', 'paragraph', 'image_caption', 'chart_caption',
             'table_caption', 'aside_text', 'page_footnote'}
    pattern = re.compile(r'(?<![A-Za-z0-9])([A-Za-z])(?![A-Za-z0-9])')
    pages = defaultdict(list)
    from book_pipeline.publishing.caption_math_review import inline_review_groups
    for atoms in inline_review_groups(index):
        if any(a['role'] not in roles or not a.get('bbox')
               or a['kind'] not in {'text', 'math'} for a in atoms):
            continue
        texts = [(a, corrected_content(a, edits[a['id']])) for a in atoms]
        if not any(re.search(r'[\u3400-\u9fff]', t) for a, t in texts if a['kind'] == 'text'):
            continue
        literal, existing = Counter(), Counter()
        for atom, text in texts:
            if atom['kind'] == 'text':
                literal.update(pattern.findall(text))
            else:
                counts = _tex_latin_counts(text)
                if counts is None:
                    break
                existing.update(counts)
        else:
            if literal:
                # Adjacent bold factors can share a native CMBX span (Az).
                # Account for that span only when the protected mathematics
                # explicitly contains the same adjacent single-letter factors.
                # Hidden text/labels and comments cannot supply this evidence.
                products = set()
                for atom, text in texts:
                    if atom['kind'] != 'math' or re.search(
                            r'%|\\(?:text|operatorname|tag)\b', text):
                        continue
                    factor = r'\\mathbf\s*\{\s*([A-Za-z])\s*\}'
                    for match in re.finditer(r'(?:'+factor+r'\s*){2,4}', text):
                        products.add(''.join(re.findall(factor, match[0])))
                    # A native matrix product may be protected in one font
                    # group rather than one group per factor. Keep the same
                    # exact-token evidence, bounded to two letters with a
                    # matrix-like initial capital; a bold word is insufficient.
                    for match in re.finditer(
                            r'\\mathbf\s*\{\s*([A-Z])\s*([A-Za-z])\s*\}', text):
                        products.add(match[1]+match[2])
                pages[atoms[0]['page']].append((texts, literal, existing, products))
    if not pages:
        return native_literal_product_issues(index, corrections)
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number, groups in sorted(pages.items()):
            page = pdf[number]
            spans = [s for b in page.get_text('rawdict')['blocks']
                     for l in b.get('lines', []) if tuple(l.get('dir', (1, 0))) == (1, 0)
                     for s in l['spans']]
            for texts, literal, existing, products in groups:
                boxes = [a['bbox'] for a, _ in texts]
                box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                       max(b[2] for b in boxes), max(b[3] for b in boxes)]
                clip = pymupdf.Rect(*(v*(page.rect.width if n % 2 == 0 else page.rect.height)
                                         for n, v in enumerate(box)))
                native = defaultdict(list)
                for span in spans:
                    font = re.sub(r'^[A-Z]{6}\+', '', span['font'])
                    # Bold upright vectors use CMBX rather than CMMI. Only
                    # isolated letters qualify: a bold prose word must never
                    # supply matching counts for a flattened variable.
                    text = ''.join(c['c'] for c in span['chars'])
                    isolated = {m.start() for m in pattern.finditer(text)}
                    offset = 0
                    for char in span['chars']:
                        symbol = char['c']
                        if (symbol in literal and clip.contains(char['bbox'])
                                and (re.fullmatch(r'CMMI(?:B)?\d+', font)
                                     or symbol.isupper() and re.fullmatch(r'(?:CMSY|MSBM)\d+', font)
                                     or (offset in isolated or text.strip() in products)
                                     and re.fullmatch(r'CMBX\d+', font))):
                            native[symbol].append(dict(font=font, bbox=list(char['bbox'])))
                        offset += len(symbol)
                for symbol, count in literal.items():
                    glyphs = native[symbol]
                    if not glyphs or len(glyphs) != count + existing[symbol]:
                        continue
                    for atom, text in texts:
                        if atom['kind'] == 'text' and symbol in pattern.findall(text):
                            rows.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                                reason='possible_literal_latin_math', token=symbol,
                                translated_text=text, literal_count=count,
                                existing_math_count=existing[symbol], native_count=len(glyphs),
                                original_glyphs=glyphs))
    return rows + native_literal_product_issues(index, corrections)


def native_literal_product_issues(index, corrections=()):
    """Expose flattened matrix products with native evidence; never repair.

    A joined AB/Ax token must not disappear from review simply because the
    single-letter diagnostic excludes words. Require an independently
    protected bold initial matrix in this paragraph. Uppercase second factors
    also need an isolated native bold occurrence, excluding bold acronyms.
    Complete paragraph counts include both literal tokens and math leaves.
    """
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    token = re.compile(r'(?<![A-Za-z0-9])(?:[A-Z][A-Za-z]|[A-Za-z])(?![A-Za-z0-9])')
    pages = defaultdict(list)
    roles = {'text', 'paragraph', 'image_caption', 'chart_caption',
             'table_caption', 'aside_text', 'page_footnote'}
    for positions in index.groups.values():
        atoms = [index.atoms[n] for n in positions]
        if (len({a['page'] for a in atoms}) != 1
                or any(a['kind'] not in {'text', 'math'} or a['role'] not in roles
                       or not a.get('bbox') for a in atoms)):
            continue
        texts = [(a, corrected_content(a, edits[a['id']])) for a in atoms]
        if not any(re.search(r'[\u3400-\u9fff]', t) for a, t in texts if a['kind'] == 'text'):
            continue
        literal, existing, matrices, candidates = Counter(), Counter(), set(), []
        for atom, text in texts:
            if atom['kind'] == 'text':
                for match in token.finditer(text):
                    literal.update(match[0])
                    if len(match[0]) == 2:
                        candidates.append((atom, text, match[0]))
            else:
                counts = _tex_latin_counts(text)
                if counts is None:
                    break
                existing.update(counts)
                if not re.search(r'%|\\(?:text|operatorname|tag)\b', text):
                    matrices.update(re.findall(r'\\mathbf\s*\{\s*([A-Z])\s*\}', text))
        else:
            candidates = [c for c in candidates if c[2][0] in matrices]
            if candidates:
                pages[atoms[0]['page']].append((texts, literal, existing, candidates))
    if not pages:
        return []
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number, groups in sorted(pages.items()):
            page = pdf[number]
            spans = [s for b in page.get_text('rawdict')['blocks']
                     for l in b.get('lines', []) if tuple(l.get('dir', (1, 0))) == (1, 0)
                     for s in l['spans']]
            for texts, literal, existing, candidates in groups:
                boxes = [a['bbox'] for a, _ in texts]
                clip = pymupdf.Rect(min(b[0] for b in boxes)*page.rect.width,
                    min(b[1] for b in boxes)*page.rect.height,
                    max(b[2] for b in boxes)*page.rect.width,
                    max(b[3] for b in boxes)*page.rect.height)
                native, joined, isolated = defaultdict(list), set(), set()
                for span in spans:
                    font = re.sub(r'^[A-Z]{6}\+', '', span['font'])
                    text = ''.join(c['c'] for c in span['chars']).strip()
                    bold = bool(re.fullmatch(r'CMBX\d+', font))
                    if bold and re.fullmatch(r'[A-Z][A-Za-z]', text) and all(
                            clip.contains(c['bbox']) for c in span['chars'] if c['c'].strip()):
                        joined.add(text)
                    if bold and re.fullmatch(r'[A-Za-z]', text) and all(
                            clip.contains(c['bbox']) for c in span['chars'] if c['c'].strip()):
                        isolated.add(text)
                    for char in span['chars']:
                        symbol = char['c']
                        if symbol in literal and clip.contains(char['bbox']) and (
                                re.fullmatch(r'CMMI(?:B)?\d+', font)
                                or bold and re.fullmatch(r'[A-Za-z]|[A-Z][A-Za-z]', text)):
                            native[symbol].append(dict(symbol=symbol, font=font, bbox=list(char['bbox'])))
                for atom, text, product in candidates:
                    if (product not in joined
                            or product[1].isupper() and product[1] not in isolated
                            or any(len(native[c]) != literal[c]+existing[c] for c in product)):
                        continue
                    rows.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                        reason='possible_literal_latin_product', token=product,
                        translated_text=text,
                        factor_counts={c:dict(literal=literal[c], existing_math=existing[c],
                                             native=len(native[c])) for c in product},
                        original_glyphs=[g for c in dict.fromkeys(product) for g in native[c]]))
    return rows


def native_literal_greek_issues(index, corrections=()):
    """Find math-font Greek serialized as prose, without inferring a repair.

    A paragraph box may contain both a bare symbol and already protected math.
    Account for the complete group before associating native glyph evidence
    with the remaining literal occurrences. Counts do not locate an occurrence
    or determine its weight when scalar and vector forms are mixed. Uppercase
    Greek uses upright CMR/CMBX in TeX, so it need not have an italic occurrence.
    """
    from book_pipeline.ingestion.math_fonts import GREEK, tex_greek_weight
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    pages = defaultdict(list)
    roles = {'text', 'paragraph', 'image_caption', 'chart_caption',
             'table_caption', 'aside_text', 'page_footnote'}
    from book_pipeline.publishing.caption_math_review import inline_review_groups
    for atoms in inline_review_groups(index):
        if any(a['role'] not in roles or not a.get('bbox')
               or a['kind'] not in {'text', 'math'} for a in atoms):
            continue
        texts = [(a, corrected_content(a, edits[a['id']])) for a in atoms]
        literal, existing = Counter(), Counter()
        supported = True
        for atom, text in texts:
            if atom['kind'] == 'text':
                literal.update(c for c in text if c in GREEK.values())
            else:
                counts = tex_greek_weight(text)
                if counts is None:
                    supported = False
                    break
                existing.update(counts[0])
        if supported and literal and any(re.search(r'[\u3400-\u9fff]', t)
                                        for a, t in texts if a['kind'] == 'text'):
            pages[atoms[0]['page']].append((texts, literal, existing))
    if not pages:
        return []
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number, groups in sorted(pages.items()):
            page = pdf[number]
            spans = [s for b in page.get_text('rawdict')['blocks']
                     for l in b.get('lines', []) if tuple(l.get('dir', (1, 0))) == (1, 0)
                     for s in l['spans']]
            for texts, literal, existing in groups:
                boxes = [a['bbox'] for a, _ in texts]
                box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                       max(b[2] for b in boxes), max(b[3] for b in boxes)]
                clip = pymupdf.Rect(*(v*(page.rect.width if n % 2 == 0 else page.rect.height)
                                         for n, v in enumerate(box)))
                native = defaultdict(list)
                for span in spans:
                    font = re.sub(r'^[A-Z]{6}\+', '', span['font'])
                    for char in span['chars']:
                        symbol = char['c'].replace('Ω', 'Ω')
                        if symbol in literal and clip.contains(char['bbox']):
                            native[symbol].append(dict(font=font, bbox=list(char['bbox'])))
                for symbol, count in literal.items():
                    glyphs = native[symbol]
                    if (len(glyphs) != count + existing[symbol] or not glyphs
                            or any(not re.fullmatch(r'CM(?:MI(?:B)?|BX|R)\d+', g['font'])
                                   for g in glyphs)
                            or not symbol.isupper() and not any(
                                re.fullmatch(r'CMMI(?:B)?\d+', g['font']) for g in glyphs)):
                        continue
                    for atom, text in texts:
                        if atom['kind'] == 'text' and symbol in text:
                            rows.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                                reason='possible_literal_greek_math', token=symbol,
                                translated_text=text, literal_count=count,
                                existing_math_count=existing[symbol], native_count=len(glyphs),
                                native_bold_count=sum(bool(re.fullmatch(r'CM(?:MIB|BX)\d+', g['font']))
                                                      for g in glyphs),
                                original_glyphs=glyphs))
    return rows
