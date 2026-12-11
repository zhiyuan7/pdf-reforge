"""Recover explicitly labelled formula grids from source geometry."""
import re

from book_pipeline.ingestion.math_syntax import formula_tags
from book_pipeline.ingestion.source import corrected_content


def horizontal_math_rows(index, decisions, barriers=(), skipped=()):
    """Keep consecutive (a), (b), ... cells on their evidenced source row.

    Require isolated display groups, disjoint horizontal boxes, aligned tops,
    consecutive explicit item labels and an enclosing prose column. A semantic
    boundary, exclusion, page, panel or ambiguous layout stops the row. No math
    is rewritten; individual cells still use the normal measured math renderer.
    """
    edits = {}
    for edit in decisions.get('corrections', []):
        edits.setdefault(edit['atom'], []).append(edit)
    repairs = decisions.get('formula_repairs', {})
    pending, rows = [], []

    def flush():
        if 2 <= len(pending) <= 4:
            boxes = [item['bbox'] for item in pending]
            left, right = boxes[0][0], boxes[-1][2]
            page = pending[0]['page']
            columns = [a.get('block_bbox') or a.get('bbox') for a in index.atoms
                       if a['page'] == page and a['kind'] == 'text'
                       and a['block_type'] in {'text', 'paragraph'} and not a.get('source_panel')]
            columns = [b for b in columns if b and b[0] <= left and right <= b[2]]
            column = max(columns, key=lambda b:b[2]-b[0], default=None)
            if column:
                width, cursor, cells = column[2]-column[0], column[0], []
                for item in pending:
                    box = item['bbox']
                    cells.append(dict(atom=item['id'], bbox=box,
                                      gap=(box[0]-cursor)/width, width=(box[2]-box[0])/width))
                    cursor = box[2]
                first, last = (index.ids[item['id']] for item in (pending[0], pending[-1]))
                rows.append(dict(method='source_horizontal_labelled_math_row',
                                 lo=index.prefix[first], hi=index.prefix[last+1],
                                 page=page, column_bbox=column, cells=cells))
        pending.clear()

    for n, atom in enumerate(index.atoms):
        lo, hi = index.prefix[n:n+2]
        content = repairs.get(atom['id'], corrected_content(atom, edits.get(atom['id'], [])))
        label = re.match(r'^\s*\\(?:text|mathrm)\{\(([a-z]|[0-9]{1,2})\)\}', content)
        box = atom.get('bbox')
        eligible = (atom['kind'] == 'display_math' and label and len(content) <= 800
                    and not formula_tags(content) and r'\tag' not in content
                    and index.groups[atom['group']] == [n]
                    and box and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
                    and box[2]-box[0] <= .4 and box[3]-box[1] <= .12
                    and not any(lo < b < hi for b in barriers)
                    and not any(a < hi and z > lo for a,z,*_ in skipped))
        if not eligible:
            flush()
            continue
        value = label[1]
        ordinal = ord(value) if value.isalpha() else int(value)
        if pending:
            previous = pending[-1]
            a = previous['bbox']
            overlap = min(a[3],box[3])-max(a[1],box[1])
            if (lo in barriers or previous['page'] != atom['page']
                    or previous.get('source_panel') != atom.get('source_panel')
                    or a[2]+.005 > box[0]
                    or overlap < .8*min(a[3]-a[1],box[3]-box[1])
                    or abs(a[1]-box[1]) > .25*max(a[3]-a[1],box[3]-box[1])
                    or ordinal != previous['_row_ordinal']+1
                    or value.isalpha() != previous['_row_alpha']):
                flush()
        pending.append({**atom, '_row_ordinal':ordinal, '_row_alpha':value.isalpha()})
    flush()
    return (rows + native_connected_math_rows(index, decisions, barriers, skipped)
            + native_adjacent_matrix_rows(index, decisions, barriers, skipped))


def native_adjacent_matrix_rows(index, decisions, barriers=(), skipped=()):
    """Keep two adjacent native matrices on their evidenced printed baseline.

    No connector is invented. Both equals signs, an empty intervening gap and
    the optional final equation number must be present in the source PDF.
    Require an enclosing body column and preserve each complete math atom.
    An OCR-labelled saved page requires explicit prose review as well as the
    same live glyph checks; a raster page cannot provide these witnesses.
    """
    from pathlib import Path
    from book_pipeline.structure.headings import valid_box
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    changed = {r['atom'] for r in decisions.get('corrections', [])}
    changed.update(decisions.get('formula_repairs', {}))
    reviewed = set(decisions.get('reviewed_prose_pages', ()))
    def native_evidence(atom):
        return (atom.get('extraction_method') == 'native' or
                (atom.get('extraction_method') == 'ocr' and atom['page']+1 in reviewed))
    rows = []
    import pymupdf
    with pymupdf.open(source) as pdf:
        for n in range(len(index.atoms)-1):
            atoms = index.atoms[n:n+2]
            lo, hi = index.prefix[n], index.prefix[n+2]
            if (len({a['page'] for a in atoms}) != 1
                    or not 0 <= atoms[0]['page'] < len(pdf)
                    or any(a['kind'] != 'display_math' or not native_evidence(a)
                           or a.get('source_panel') or a.get('recovery_issue') or a['id'] in changed
                           or index.groups[a['group']] != [n+i] or not valid_box(a.get('bbox'))
                           or len(a['content']) > 1600 or a['content'].count('=') != 1
                           or re.match(r'^\s*\\(?:text|mathrm)\s*\{\([a-z0-9]+\)\}', a['content'])
                           or not re.search(r'\\begin\s*\{(?:array|[bp]matrix)\}', a['content'])
                           for i, a in enumerate(atoms))
                    or any(lo < b < hi for b in barriers)
                    or any(a < hi and lo < z for a, z, *_ in skipped)):
                continue
            tags = [formula_tags(a['content']) for a in atoms]
            if (tags[0] or r'\tag' in atoms[0]['content'] or len(tags[1]) > 1
                    or atoms[1]['content'].count(r'\tag') != len(tags[1])
                    or (tags[1] and atoms[1]['content'][tags[1][0]['end']:].strip())):
                continue
            a, b = [v['bbox'] for v in atoms]
            if (not .02 <= b[0]-a[2] <= .2
                    or not all(.04 <= box[2]-box[0] <= .4 and .025 <= box[3]-box[1] <= .16
                               for box in (a, b))
                    or abs(a[1]-b[1]) > .01 or abs(a[3]-b[3]) > .01):
                continue
            page = pdf[atoms[0]['page']]
            glyphs = [dict(ch, size=s['size']) for block in page.get_text('rawdict')['blocks']
                for line in block.get('lines', []) if line.get('dir') == (1., 0.)
                for s in line['spans'] for ch in s['chars'] if ch['c'].strip()]
            def within(box, pad=.6):
                rect = pymupdf.Rect(*(v*(page.rect.width if i%2==0 else page.rect.height)
                                        for i, v in enumerate(box))) + (-pad, -pad, pad, pad)
                return [ch for ch in glyphs if rect.contains(pymupdf.Point(
                    (ch['bbox'][0]+ch['bbox'][2])/2, (ch['bbox'][1]+ch['bbox'][3])/2))]
            equals = [[ch for ch in within(box) if ch['c']=='='] for box in (a, b)]
            if any(len(cs) != 1 for cs in equals):
                continue
            evidence = [cs[0] for cs in equals]
            size = min(ch['size'] for ch in evidence)
            if (max(ch['size'] for ch in evidence) > 1.15*size
                    or abs(evidence[0]['origin'][1]-evidence[1]['origin'][1]) > .35*size
                    or within([a[2]+.002, min(a[1],b[1]), b[0]-.002, max(a[3],b[3])], 0)):
                continue
            native_lines = [''.join(ch['c'] for ch in sorted(within(box), key=lambda ch:ch['bbox'][0])
                if abs(ch['origin'][1]-eq['origin'][1])<.35*size)
                for box, eq in zip((a,b), evidence)]
            if (re.search(r'\([0-9]+(?:\.[0-9]+)*\)$', native_lines[0])
                    or (not tags[1] and re.search(r'\([0-9]+(?:\.[0-9]+)*\)$', native_lines[1]))):
                continue
            if tags[1]:
                tag = tags[1][0]['tex']
                number = re.fullmatch(r'\\tag\{([0-9]+(?:\.[0-9]+)*)\}', tag)
                near = [ch for ch in within(b) if abs(ch['origin'][1]-evidence[1]['origin'][1])<.35*size
                        and ch['bbox'][0] > evidence[1]['bbox'][2]]
                line = ''.join(ch['c'] for ch in sorted(near, key=lambda ch:ch['bbox'][0]))
                if not number or not line.endswith('('+number[1]+')'):
                    continue
            columns = [v['bbox'] for v in index.atoms if v['page']==atoms[0]['page']
                and v['kind']=='text' and v['role'] in {'text','paragraph'}
                and native_evidence(v) and not v.get('source_panel')
                and not v.get('recovery_issue') and valid_box(v.get('bbox'))
                and v['bbox'][0] <= a[0] and b[2] <= v['bbox'][2]
                and .3 <= v['bbox'][2]-v['bbox'][0] <= .85
                and v['bbox'][3]-v['bbox'][1] <= .2 and len(within(v['bbox']))>=20]
            column = max(columns, key=lambda v:v[2]-v[0], default=None)
            if not column:
                continue
            width, cursor, cells = column[2]-column[0], column[0], []
            for atom in atoms:
                box = atom['bbox']
                cells.append(dict(atom=atom['id'], bbox=box, gap=(box[0]-cursor)/width,
                                  width=(box[2]-box[0])/width))
                cursor=box[2]
            rows.append(dict(method='native_adjacent_horizontal_matrix_row',lo=lo,hi=hi,
                page=atoms[0]['page'],column_bbox=column,cells=cells,vertical_alignment='c',
                native_relation_baselines=[ch['origin'] for ch in evidence]))
    return [r for r in rows if not any(q is not r and q['lo'] < r['hi'] and r['lo'] < q['hi']
                                     for q in rows)]


def native_connected_math_rows(index, decisions, barriers=(), skipped=()):
    """Keep two independent displays and their native conjunction on one row.

    Require the PDF's actual equals signs and conjunction on one baseline,
    horizontally disjoint boxes, and an enclosing body column. Coordinates
    alone cannot promote an isolated word or successive displays into a row.
    """
    from pathlib import Path
    from book_pipeline.structure.headings import valid_box

    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    changed = {r['atom'] for r in decisions.get('corrections', [])}
    changed.update(decisions.get('formula_repairs', {}))
    connectors = {'and': {'and', '和', '与', '及'}, 'or': {'or', '或'}}
    connector_values = set.union(*connectors.values())
    rows = []
    import pymupdf
    with pymupdf.open(source) as pdf:
        page_chars = {}
        for n in range(len(index.atoms)-2):
            atoms = index.atoms[n:n+3]
            left, connector, right = atoms
            lo, hi = index.prefix[n], index.prefix[n+3]
            if (left['kind'] != 'display_math' or right['kind'] != 'display_math'
                    or connector['kind'] != 'text' or connector['role'] not in {'text', 'paragraph'}
                    or connector['content'].strip() not in connector_values
                    or len({a['page'] for a in atoms}) != 1
                    or any(a.get('extraction_method') != 'native' or a.get('source_panel')
                           or a.get('recovery_issue') or a['id'] in changed
                           or index.groups[a['group']] != [n+i]
                           or not valid_box(a.get('bbox')) for i, a in enumerate(atoms))
                    or any(lo < b < hi for b in barriers)
                    or any(a < hi and lo < z for a, z, *_ in skipped)
                    or any(len(a['content']) > 1600 or formula_tags(a['content'])
                           or r'\tag' in a['content'] for a in (left, right))):
                continue
            a, b, c = (atom['bbox'] for atom in atoms)
            if (not (.005 <= b[0]-a[2] <= .12 and .005 <= c[0]-b[2] <= .12)
                    or not all(.02 <= box[3]-box[1] <= .18 and .06 <= box[2]-box[0] <= .4
                               for box in (a, c))
                    or min(a[3], c[3])-max(a[1], c[1]) < .8*max(a[3]-a[1], c[3]-c[1])
                    or not max(a[1], c[1]) <= b[1] < b[3] <= min(a[3], c[3])
                    or b[2]-b[0] > .07 or b[3]-b[1] > .03):
                continue
            page = pdf[left['page']]
            if left['page'] not in page_chars:
                page_chars[left['page']] = [dict(ch, size=s['size'])
                    for block in page.get_text('rawdict')['blocks']
                    for line in block.get('lines', []) if line.get('dir') == (1., 0.)
                    for s in line['spans'] for ch in s['chars'] if ch['c'].strip()]
            chars = page_chars[left['page']]

            def within(box):
                rect = pymupdf.Rect(*(v*(page.rect.width if i%2==0 else page.rect.height)
                                        for i, v in enumerate(box))) + (-.6, -.6, .6, .6)
                return [ch for ch in chars if rect.contains(pymupdf.Point(
                    (ch['bbox'][0]+ch['bbox'][2])/2, (ch['bbox'][1]+ch['bbox'][3])/2))]

            native = within(b)
            word = ''.join(ch['c'] for ch in sorted(native, key=lambda ch: ch['bbox'][0]))
            equals = [[ch for ch in within(box) if ch['c'] == '='] for box in (a, c)]
            if (word not in connectors or connector['content'].strip() not in connectors[word]
                    or not native or any(len(cs) != 1 for cs in equals)):
                continue
            evidence = [equals[0][0], *native, equals[1][0]]
            size = min(ch['size'] for ch in evidence)
            if (max(ch['origin'][1] for ch in evidence)-min(ch['origin'][1] for ch in evidence) > .4*size
                    or max(ch['size'] for ch in evidence) > 1.15*size):
                continue
            columns = [atom['bbox'] for atom in index.atoms
                if atom['page'] == left['page'] and atom['kind'] == 'text'
                and atom['role'] in {'text', 'paragraph'} and atom.get('extraction_method') == 'native'
                and not atom.get('source_panel') and not atom.get('recovery_issue')
                and valid_box(atom.get('bbox')) and atom['bbox'][0] <= a[0]
                and c[2] <= atom['bbox'][2] and .3 <= atom['bbox'][2]-atom['bbox'][0] <= .85
                and atom['bbox'][3]-atom['bbox'][1] <= .2 and len(within(atom['bbox'])) >= 20]
            column = max(columns, key=lambda box: box[2]-box[0], default=None)
            if not column:
                continue
            width, cursor, cells = column[2]-column[0], column[0], []
            for atom in atoms:
                box = atom['bbox']
                cells.append(dict(atom=atom['id'], bbox=box, gap=(box[0]-cursor)/width,
                                  width=(box[2]-box[0])/width))
                cursor = box[2]
            rows.append(dict(method='native_connected_horizontal_math_row', lo=lo, hi=hi,
                page=left['page'], column_bbox=column, cells=cells, vertical_alignment='c',
                native_connector=word, native_relation_baselines=[ch['origin'] for ch in evidence]))
    # Two competing triples in a longer chain share a display. Neither may
    # consume that atom twice or leave the remaining conjunction stranded.
    return [r for r in rows if not any(q is not r and q['lo'] < r['hi'] and r['lo'] < q['hi']
                                     for q in rows)]
