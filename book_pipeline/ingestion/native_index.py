"""Recover a reviewed back-of-book index from live PDF lines, before translation.

The caller selects the section. Dense locators, two separated columns and
consistent indentation are required; ordinary prose/tables fail closed.
"""
import re

METHOD = 'native_index_lines_columns_indent_v2_native_prefix'
LOCATORS = re.compile(r',\s*(\d+(?:[–−-]\d+)?(?:,\s*\d+(?:[–−-]\d+)?)*)\s*$')
TRANSLATED_LOCATORS = re.compile(r'[,，]\s*\d+(?:[–−-]\d+)?(?:[,，]\s*\d+(?:[–−-]\d+)?)*\s*$')
REFERENCE = re.compile(r'^(.+?), see( also)? (.+)$')
TRANSLATED_REFERENCE = re.compile(r'^(.+?)[,，]\s*(另见|见)\s*(.+)$')


def validate_index_target(original, translated, target):
    """Bind a reviewed exact cross-reference target without guessing aliases."""
    match = REFERENCE.fullmatch(original)
    if (not match or not isinstance(target, dict)
            or set(target) != {'original', 'translated'}
            or target['original'] != match[3]
            or not isinstance(target['translated'], str)
            or not target['translated'].strip()
            or any(char in target['translated'] for char in '\n\r⟪⟫')):
        raise ValueError('Invalid exact index target binding')
    if translated is not None:
        result = TRANSLATED_REFERENCE.fullmatch(translated)
        if (not result or result[2] != ('另见' if match[2] else '见')
                or result[3] != target['translated']):
            raise ValueError('Index cross-reference target or relation changed')


def index_alias(text):
    """A case-sensitive abbreviated cross-reference is itself the index key."""
    match = REFERENCE.fullmatch(text)
    alias = match[1] if match else ''
    return alias if re.fullmatch(r'(?=.*[A-Z.])[A-Za-z][A-Za-z0-9./-]*',alias) else None


def preserve_index_alias(original, translated):
    alias = index_alias(original)
    if not alias:
        return translated
    match = TRANSLATED_REFERENCE.fullmatch(translated)
    if not match:
        raise ValueError('Index alias lost its cross-reference boundary')
    expected = '另见' if REFERENCE.fullmatch(original)[2] else '见'
    if match[2] != expected:
        raise ValueError('Index alias changed its cross-reference relation')
    return alias+'，'+expected+match[3]


def leading_math_prefix(spans):
    """Only a small lowered second live run proves a leading subscript."""
    if len(spans) < 2:
        return None
    a,b = spans[:2]
    if (not re.fullmatch(r'[A-Za-zℓ]',a['text']) or not re.fullmatch(r'[A-Za-z0-9∞]',b['text'])
            or 'CM' not in a['font'] or b['size'] >= a['size']*.85
            or b['origin'][1]-a['origin'][1] < .3):
        return None
    base = r'\ell' if a['text']=='ℓ' else a['text']
    sub = r'\infty' if b['text']=='∞' else b['text']
    return dict(text=a['text']+b['text'],tex=base+'_{'+sub+'}')


def recover_index_pages(document, page_numbers):
    """Return replacement blocks keyed by physical page number; never edit PDF.

    Preserve every live line in column order, including unnumbered parent terms
    and cross references. Parent context continues across columns and pages.
    """
    if not page_numbers or page_numbers != list(range(page_numbers[0], page_numbers[-1]+1)):
        raise ValueError('Index review requires consecutive physical pages')
    result, parents = {}, []
    for number in page_numbers:
        page = document[number-1]
        width, height = page.rect.width, page.rect.height
        lines = []
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                text = ''.join(s['text'] for s in line['spans']).strip()
                if text and line.get('dir') == (1., 0.):
                    lines.append(dict(text=text, bbox=list(line['bbox']),
                                      size=max(s['size'] for s in line['spans']),
                                      leading_math=leading_math_prefix(line['spans'])))
        titles = [r for r in lines if r['text'].casefold() in {'index', '索引'}
                  and r['size'] >= 14 and r['bbox'][1] < height*.4]
        if number == page_numbers[0] and len(titles) != 1:
            raise ValueError('Reviewed index must start at a live section title')
        top = titles[0]['bbox'][3] if titles else height*.16
        rows = [r for r in lines if r['bbox'][1] > top and r['bbox'][3] < height*.88]
        # Two column starts are stable modal x positions. Indented children
        # cannot supply the gutter: the gap must exceed a tenth of page width.
        xs = sorted({round(r['bbox'][0], 1) for r in rows})
        gaps = [(b-a, a, b) for a,b in zip(xs,xs[1:])]
        if not gaps or max(gaps)[0] < width*.1:
            raise ValueError('Index columns are ambiguous on page '+str(number))
        _, left, right = max(gaps)
        split = (left+right)/2
        columns = [[r for r in rows if (r['bbox'][0] < split) == (c == 0)] for c in (0,1)]
        if any(not col for col in columns) or any(r['bbox'][2] > right+1 for r in columns[0]):
            raise ValueError('Overlapping index columns')
        if len(rows) < 20 or sum(bool(LOCATORS.search(r['text'])) for r in rows) < len(rows)*.6:
            raise ValueError('Insufficient index locator evidence')
        blocks = []
        def add(role, text, box, **meta):
            normalized = [v/(width if i%2 == 0 else height) for i,v in enumerate(box)]
            blocks.append(dict(index=len(blocks),type=role,bbox=normalized,
                               content=[dict(type='text',content=text,bbox=normalized)],**meta))
        if titles:
            add('doc_title', titles[0]['text'], titles[0]['bbox'], level=1)
        for c,col in enumerate(columns):
            base = min(r['bbox'][0] for r in col)
            offsets = sorted({round(r['bbox'][0]-base, 1) for r in col})
            # Cluster subpoint glyph offsets; real indent stops differ by ems.
            stops = []
            for offset in offsets:
                if not stops or offset-stops[-1] > 2:
                    stops.append(offset)
            if len(stops) > 5:
                raise ValueError('Index indentation requires review')
            for row in sorted(col,key=lambda r:r['bbox'][1]):
                depth = min(range(len(stops)),key=lambda i:abs(stops[i]-(row['bbox'][0]-base)))
                term = LOCATORS.sub('', row['text']).strip()
                context = [p for d,p in parents if d < depth]
                parents = [(d,p) for d,p in parents if d < depth] + [(depth,term)]
                add('index_entry',row['text'],row['bbox'],source_index=dict(
                    method=METHOD,column=c,depth=depth,original_text=row['text'],
                    leading_math=row['leading_math'],
                    ancestors=context,locator=LOCATORS.search(row['text'])[1]
                    if LOCATORS.search(row['text']) else '',
                    parent_without_locator=not LOCATORS.search(row['text']) and ', see ' not in row['text']))
        for row in lines:
            if row['bbox'][1] >= height*.88:
                add('footer',row['text'],row['bbox'])
            elif row['bbox'][3] < top and row not in titles:
                add('page_number' if row['text'].isdigit() else 'header',row['text'],row['bbox'])
        result[number] = blocks
    return result
