"""Keep source-evidenced native equation rows out of a single shrinking box."""
from pathlib import Path
import re

from book_pipeline.ingestion.math_syntax import formula_tags, math_compatibility
from book_pipeline.structure.headings import valid_box


def single_alignment_row(content):
    """Unwrap one flat aligned row, retaining its relation and final tag."""
    if len(content) > 600 or math_compatibility(content)[0] != content:
        return None
    tags = formula_tags(content)
    if len(tags) > 1 or (tags and content[tags[0]['end']:].strip()):
        return None
    body = (content[:tags[0]['start']] if tags else content).strip()
    wrapped = re.fullmatch(r'\\begin\{aligned\}(.*?)\\end\{aligned\}', body, re.S)
    if wrapped:
        body = wrapped[1].strip()
    checked = re.sub(r'\\text\{(?:argmin|argmax)\}', '', body)
    if re.search(r'\\(?:begin|end|text|substack)\b|\\\\|(?<!\\)%', checked):
        return None
    depth, relations, cells, i = 0, [], [], 0
    while i < len(body):
        if body[i] == '\\':
            command = re.match(r'\\(?:[A-Za-z]+|.)', body[i:])
            i += len(command[0]) if command else 1
            continue
        if body[i] == '{': depth += 1
        elif body[i] == '}': depth -= 1
        elif not depth and body[i] == '=': relations.append(i)
        elif not depth and body[i] == '&': cells.append(i)
        if depth < 0: return None
        i += 1
    if depth or len(relations) != 1:
        return None
    eq = relations[0]
    continuation = not body[:eq].replace('&', '').strip()
    if (not body[eq+1:].strip()
            or (eq and body[eq-1] in '<>!=')
            or cells != ([eq-1] if wrapped else [])):
        return None
    if not wrapped:
        body = body[:eq] + '&' + body[eq:]
    return dict(body=body, tag=tags[0]['tex'] if tags else '', wrapped=bool(wrapped),
                continuation=continuation)


def native_aligned_display_runs(index, decisions, barriers=(), skipped=(), *, start=None):
    """Join split single-row environments only with live equation baselines.

    Existing mathematical bytes and source anchors remain per atom. Nested
    environments, edits, independent equation numbers and uncertain native
    geometry retain their ordinary rendering.
    """
    pdf_path = index.source.get('source_pdf')
    if not pdf_path or not Path(pdf_path).is_file(): return []
    changed = {r['atom'] for r in decisions.get('corrections', [])}
    changed.update(decisions.get('formula_repairs', {}))
    barriers = set(barriers)
    pending, runs = [], []
    import pymupdf
    with pymupdf.open(pdf_path) as pdf:
        def flush():
            chain = (pending and not pending[0][1]['continuation']
                     and all(r['continuation'] for _, r in pending[1:]))
            if (2 <= len(pending) <= 6
                    and (chain or any(r['wrapped'] for _, r in pending))
                    and not pending[0][1]['continuation']):
                atoms = [index.atoms[n] for n, _ in pending]
                page = pdf[atoms[0]['page']]
                boxes = [pymupdf.Rect(a['bbox'][0]*page.rect.width, a['bbox'][1]*page.rect.height,
                                     a['bbox'][2]*page.rect.width, a['bbox'][3]*page.rect.height)
                         for a in atoms]
                union = pymupdf.Rect(boxes[0])
                for b in boxes[1:]: union |= b
                equals = [(c, s['size']) for b in page.get_text('rawdict')['blocks']
                          for l in b.get('lines', []) if l.get('dir') == (1., 0.)
                          for s in l['spans'] for c in s['chars'] if c['c'] == '='
                          and union.contains(pymupdf.Rect(c['bbox']).tl +
                                             (pymupdf.Rect(c['bbox']).br-pymupdf.Rect(c['bbox']).tl)*.5)]
                size = max((s for _, s in equals), default=0)
                equals = sorted((c for c, s in equals if s >= .85*size), key=lambda c:c['origin'][1])
                valid = (len(equals) == len(atoms) and union.height <= .25*page.rect.height
                         and max((c['origin'][0] for c in equals), default=0)
                         - min((c['origin'][0] for c in equals), default=0) <= .5*size)
                if valid:
                    valid = all(box.contains(pymupdf.Point((c['bbox'][0]+c['bbox'][2])/2,
                                                          (c['bbox'][1]+c['bbox'][3])/2))
                                for box, c in zip(boxes, equals))
                    valid &= all(.7*size <= b['origin'][1]-a['origin'][1] <= 4*size
                                 for a, b in zip(equals, equals[1:]))
                if valid:
                    first, last = pending[0][0], pending[-1][0]
                    runs.append(dict(method='native_split_aligned_display_rows',
                        lo=index.prefix[first], hi=index.prefix[last+1], page=atoms[0]['page'],
                        atoms=[a['id'] for a in atoms], rows=len(atoms), environment='align*',
                        alignment_rows={a['id']:r for a, (_, r) in zip(atoms, pending)},
                        native_relation_baselines=[c['origin'] for c in equals]))
            pending.clear()

        first = index.ids[index.address(start)['atom']] if start is not None else 0
        candidates = index.atoms[first:first+6] if start is not None else index.atoms
        for n, atom in enumerate(candidates, first):
            lo, hi = index.prefix[n:n+2]
            box = atom.get('bbox')
            row = single_alignment_row(atom['content']) if atom['kind']=='display_math' else None
            eligible = (row and atom.get('extraction_method') == 'native'
                and not atom.get('recovery_issue') and atom['id'] not in changed
                and index.groups[atom['group']] == [n] and valid_box(box)
                and box[3]-box[1] <= .06 and 0 <= atom['page'] < len(pdf)
                and not any(lo < b < hi for b in barriers)
                and not any(a < hi and z > lo for a, z, *_ in skipped))
            if not eligible:
                flush(); continue
            if pending:
                prev = index.atoms[pending[-1][0]]
                if (len(pending)==6 or lo in barriers or prev['page']!=atom['page']
                        or prev.get('source_panel')!=atom.get('source_panel')
                        or box[1] <= prev['bbox'][1] or box[1]-prev['bbox'][3] > .04):
                    flush()
            pending.append((n, row))
            if row['tag']: flush()
        flush()
    return runs


def spaced_rows(body):
    """Candidate rows separated by top-level spacing, never inside a group."""
    stack, cuts, i = [], [], 0
    while i < len(body):
        char = body[i]
        if char == '\\':
            command = re.match(r'\\(?:[a-zA-Z]+|.)', body[i:])
            if command:
                if command[0] in {r'\quad', r'\qquad'} and not stack:
                    cuts.append((i, i+len(command[0])))
                i += len(command[0]); continue
        if char in '{[(':
            stack.append(char)
        elif char in '}])':
            if not stack or stack.pop() != {'}':'{', ']':'[', ')':'('}[char]:
                return [body]
        i += 1
    if stack or not cuts:
        return [body]
    rows, start = [], 0
    for lo, hi in cuts:
        rows.append(body[start:lo]); start = hi
    return [*rows, body[start:]]


def _top_level_relations(body):
    """Locate literal equal signs outside balanced TeX and math groups."""
    stack, relations, i = [], [], 0
    while i < len(body):
        char = body[i]
        if char == '\\':
            command = re.match(r'\\(?:[a-zA-Z]+|.)', body[i:])
            i += len(command[0]) if command else 1
            continue
        if char in '{[(':
            stack.append(char)
        elif char in '}])':
            if not stack or stack.pop() != {'}': '{', ']': '[', ')': '('}[char]:
                return None
        elif char == '=' and not stack:
            relations.append(i)
        i += 1
    return None if stack else relations


def _tag_alignment_rows(body):
    aligned = re.fullmatch(r'\\begin\{aligned\}(.*?)\\end\{aligned\}', body, re.S)
    if aligned:
        if re.search(r'\\(?:begin|end|text|substack)\b', aligned[1]):
            return None
        return 'aligned', aligned[1].split(r'\\')
    array = re.fullmatch(r'\\begin\{array\}\{\s*r\s*c\s*l\s*\}(.*?)\\end\{array\}', body, re.S)
    if not array or re.search(r'\\(?:text|substack)\b', array[1]):
        return None
    # Only one-column inner arrays are admitted. Their row breaks belong to
    # the matrix, not the outer derivation; ambiguous environments abstain.
    rows, start, depth = [], 0, 0
    tokens = re.finditer(r'\\begin\{([^}]+)\}(?:\{([^}]+)\})?|\\end\{([^}]+)\}|\\\\', array[1])
    for token in tokens:
        if token[1]:
            if depth or token[1] != 'array' or (token[2] or '').strip() != 'c':
                return None
            depth = 1
        elif token[3]:
            if depth != 1 or token[3] != 'array':
                return None
            depth = 0
        elif not depth:
            rows.append(array[1][start:token.start()]); start = token.end()
    if depth:
        return None
    rows.append(array[1][start:])
    return 'array', rows


def native_bottom_aligned_tag(atom, content, source_pdf, *, reviewed=False):
    """Retain a multiline display's final-row number when live glyphs prove it.

    A trailing TeX tag alone says nothing about its vertical position. Require
    one aligned or relation-column array, one native relation per row and an
    exact numeric label on the last relation's baseline. Edited, scanned and
    ambiguous displays keep their existing layout.
    """
    if (atom['kind'] != 'display_math'
            or atom.get('extraction_method') not in ({'native', 'ocr'} if reviewed else {'native'})
            or content != atom['content'] or atom.get('recovery_issue')
            or not source_pdf or not Path(source_pdf).is_file()
            or not valid_box(atom.get('bbox')) or len(content) > 3000
            or re.search(r'(?<!\\)%', content)):
        return None
    tags = formula_tags(content)
    if len(tags) != 1 or content[tags[0]['end']:].strip():
        return None
    number = re.fullmatch(r'\\tag\{([0-9]+(?:\.[0-9]+)*)\}', tags[0]['tex'])
    body = content[:tags[0]['start']].strip()
    alignment = _tag_alignment_rows(body)
    if not number or not alignment:
        return None
    environment, rows = alignment
    if not 2 <= len(rows) <= 12:
        return None
    for row in rows:
        relations = _top_level_relations(row)
        cells = row.split('&')
        valid_cells = (len(cells) == 2 and row[:relations[0]].rstrip().endswith('&')
                       if environment == 'aligned' and relations else
                       len(cells) == 3 and cells[1].strip() == '=')
        if (not relations or len(relations) != 1 or not valid_cells
                or environment == 'array' and row.count('=') != 1
                or not row[relations[0]+1:].strip()
                or row.lstrip().startswith('[')):
            return None
    import pymupdf
    with pymupdf.open(source_pdf) as pdf:
        if not 0 <= atom['page'] < len(pdf):
            return None
        page = pdf[atom['page']]
        b = atom['bbox']
        box = pymupdf.Rect(b[0]*page.rect.width, b[1]*page.rect.height,
                           b[2]*page.rect.width, b[3]*page.rect.height) + (-.75, -.75, .75, .75)
        lines = [[(c, s['size']) for s in line['spans'] for c in s['chars']
                  if box.contains(pymupdf.Rect(c['bbox']).tl +
                                  (pymupdf.Rect(c['bbox']).br-pymupdf.Rect(c['bbox']).tl)*.5)]
                 for block in page.get_text('rawdict')['blocks']
                 for line in block.get('lines', []) if line.get('dir') == (1., 0.)]
    equals = [(c, s) for line in lines for c, s in line if c['c'] == '=']
    size = max((s for _, s in equals), default=0)
    equals = sorted((c for c, s in equals if s >= .85*size), key=lambda c:c['origin'][1])
    if (len(equals) != len(rows)
            or max(c['origin'][0] for c in equals)-min(c['origin'][0] for c in equals) > .5*size
            or any(not .7*size <= b['origin'][1]-a['origin'][1] <= 4*size
                   for a, b in zip(equals, equals[1:]))):
        return None
    label = '(' + number[1] + ')'
    matches = []
    for line in lines:
        text = ''.join(c['c'] for c, _ in line)
        for match in re.finditer(re.escape(label), text):
            chars = line[match.start():match.end()]
            if all(.85*size <= s <= 1.15*size
                   and c['origin'][0] > max(e['origin'][0] for e in equals)+size
                   for c, s in chars):
                matches.append(chars)
    if len(matches) != 1 or any(abs(c['origin'][1]-equals[-1]['origin'][1]) > .25*size
                                for c, _ in matches[0]):
        return None
    return dict(content=content.replace(r'\begin{'+environment+'}', r'\begin{'+environment+'}[b]', 1),
                environment=environment,
                native_relation_baselines=[c['origin'] for c in equals],
                native_tag_baseline=matches[0][0][0]['origin'][1])


def native_math_rows(atom, content, source_pdf):
    if (atom['kind'] != 'display_math' or atom.get('extraction_method') != 'native'
            or content != atom['content'] or atom.get('recovery_issue')
            or not source_pdf or not Path(source_pdf).is_file()
            or not valid_box(atom.get('bbox'))
            or re.search(r'\\(?:begin|end)\b|(?<!\\)[%&]', content)):
        return None
    # Tag offsets must refer to these exact bytes, before compatibility edits.
    if math_compatibility(content)[0] != content:
        return None
    tags = formula_tags(content)
    if len(tags) > 1 or (tags and content[tags[0]['end']:].strip()):
        return None
    body = content[:tags[0]['start']] if tags else content
    spacing = chain = False
    if r'\\' in body:
        lines = body.strip().split(r'\\')
        # Do not interpret mixed row delimiters or row-spacing arguments.
        if any('\n' in line.strip() or line.lstrip().startswith('[') for line in lines):
            return None
    else:
        lines = body.strip().splitlines()
        if len(lines) == 1:
            lines = spaced_rows(body.strip())
            spacing = len(lines) > 1
            if not spacing:
                # A native extractor can flatten a complete derivation without
                # leaving any row separator. Split only continuation equals;
                # the original aligned baselines must prove these cuts below.
                relations = _top_level_relations(body)
                if (relations and 2 <= len(relations) <= 12
                        and body[:relations[0]].strip()
                        and all(not p or body[p-1] not in '<>!=' for p in relations)):
                    cuts = [0, *relations[1:], len(body)]
                    lines = [body[a:b] for a, b in zip(cuts, cuts[1:])]
                    chain = True
    if not 2 <= len(lines) <= 12 or len(body) > 3000:
        return None
    rows, domains = [], []
    for line in lines:
        relations = _top_level_relations(line)
        if relations is None:
            return None
        if not relations:
            # Extraction sometimes serializes the right-hand domain as a
            # separate line. Its actual baseline must be proved below.
            domain = re.fullmatch(r'\s*([A-Za-z])\s*\\in\s*\\\{(.+)\\\}\s*', line)
            if (not domain or not rows or (domains and domains[-1][0] == len(rows)-1)
                    or not domain[2].strip() or re.search(r'\\(?:text|mathrm)\b', domain[2])):
                return None
            domains.append((len(rows)-1, domain[1], line))
            continue
        if len(relations) != 1:
            return None
        position = relations[0]
        if not line[position+1:].strip() or (position and line[position-1] in '<>!='):
            return None
        rows.append(line[:position] + '&' + line[position:])
    # Newlines alone are ordinary TeX whitespace. Independent native equals
    # signs must witness multiple physical baselines inside this formula box.
    import pymupdf
    with pymupdf.open(source_pdf) as pdf:
        if not 0 <= atom['page'] < len(pdf):
            return None
        page = pdf[atom['page']]
        b = atom['bbox']
        box = pymupdf.Rect(b[0]*page.rect.width, b[1]*page.rect.height,
                           b[2]*page.rect.width, b[3]*page.rect.height) + (-.75, -.75, .75, .75)
        glyphs = [(c, s['size']) for block in page.get_text('rawdict')['blocks']
                  for line in block.get('lines', []) if line.get('dir') == (1., 0.)
                  for s in line['spans'] for c in s['chars']
                  if box.contains(pymupdf.Point((c['bbox'][0]+c['bbox'][2])/2,
                                               (c['bbox'][1]+c['bbox'][3])/2))]
        equals = [(c['origin'][1], size, c['origin'][0]) for c, size in glyphs if c['c'] == '=']
    # Summation limits contain smaller equals signs on their own baselines.
    # Only full-size relations witness equation rows; nested full-size equals
    # still make the evidence ambiguous and retain the conservative fallback.
    if equals:
        size = max(size for _, size, _ in equals)
        equals = [(y, s, x) for y, s, x in equals if s >= .85*size]
    if len(equals) != len(rows):
        return None
    baselines = []
    for y, size, x in sorted(equals):
        if not baselines or y-baselines[-1] > .4*size:
            baselines.append(y)
    if len(baselines) < 2:
        return None
    # Spacing alone often denotes side-by-side equations. Recover rows only
    # when every relation is on its own baseline and their x positions align.
    if (spacing or domains or chain) and (len(baselines) != len(rows)
                    or max(x for _,_,x in equals)-min(x for _,_,x in equals) > .5*size):
        return None
    if chain and any(not .7*size <= b-a <= 4*size for a, b in zip(baselines, baselines[1:])):
        return None
    if chain:
        # Aligned independent definitions also have one equals per baseline.
        # A continuation must start at its equals in the original, with no
        # full-size left-hand expression that a flattened cut would strand
        # at the end of the preceding row.
        for y, _, x in sorted(equals)[1:]:
            if any(c['c'].strip() and s >= .85*size
                   and abs(c['origin'][1]-y) <= .3*size
                   and c['origin'][0] < x-.3*size for c, s in glyphs):
                return None
    if domains:
        members = sorted([(c['origin'][1], c['origin'][0]) for c, s in glyphs
                          if c['c'] == '∈' and s >= .85*size])
        if len(members) != len(domains):
            return None
        for (row, variable, text), (y, x) in zip(domains, members):
            if (abs(y-baselines[row]) > .25*size or x <= max(e[2] for e in equals)+size
                    or not any(c['c'] == variable and s >= .85*size
                               and abs(c['origin'][1]-y) <= .25*size
                               and 0 < x-c['origin'][0] < 2*size for c, s in glyphs)):
                return None
            rows[row] += ' &&' + text
    return r'\begin{aligned}' + r'\\'.join(rows) + r'\end{aligned}' + (
        content[tags[0]['start']:] if tags else '')
