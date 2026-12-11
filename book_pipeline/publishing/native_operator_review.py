"""Find flattened named functions with a native mathematical placeholder."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re

from book_pipeline.ingestion.source import corrected_content
from book_pipeline.publishing.caption_math_review import inline_review_groups


def native_missing_call_prefix_issues(index, corrections=()):
    """Flag fewer named calls in a complete inline group than in live ink.

    A parenthesized math leaf can have lost its function name at the prose
    boundary. Require a native math-italic name and roman opening delimiter,
    on one baseline inside the common paragraph box. Counts identify only a
    review candidate; they cannot identify the missing occurrence or repair it.
    """
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    pages = defaultdict(list)
    pattern = re.compile(r'(?<![A-Za-z])([A-Za-z]{2,12})\s*\(')
    for atoms in inline_review_groups(index):
        if (any(a['kind'] not in {'text', 'math'}
                or a['role'] not in {'text', 'paragraph', 'image_caption', 'chart_caption', 'table_caption'}
                or not a.get('bbox') or a.get('source_panel') or a.get('recovery_issue')
                for a in atoms)
                or len({tuple(a['bbox']) for a in atoms}) != 1):
            continue
        visible = [corrected_content(a, edits[a['id']]) for a in atoms]
        if (not any(a['kind'] == 'math' and re.match(r'\s*(?:\\left\s*)?\(', t)
                    for a, t in zip(atoms, visible))
                or not any(a['kind'] == 'text' and re.search(r'[\u3400-\u9fff]', t)
                           for a, t in zip(atoms, visible))):
            continue
        # Normalize only complete named wrappers. Unknown TeX may contain
        # additional calls and cannot establish a complete-name deficit.
        text = ''.join(re.sub(r'\s+', '', t) if a['kind'] == 'math' else t
                       for a, t in zip(atoms, visible))
        for _ in range(4):
            text = re.sub(r'\\(?:mathit|mathrm|operatorname|mathnormal|mathbf|boldsymbol|bm)'
                          r'\s*\{([A-Za-z]{1,12})\}', r'\1', text)
        text = re.sub(r'\\left\s*(?=\()', '', text)
        if re.search(r'\\(?:text|textrm|mbox|def|newcommand|input)\b|%', text):
            continue
        pages[atoms[0]['page']].append((atoms, text))
    if not pages:
        return []
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number, candidates in pages.items():
            page = pdf[number]
            lines = [line for b in page.get_text('rawdict')['blocks']
                     for line in b.get('lines', []) if tuple(line.get('dir', ())) == (1, 0)]
            for atoms, text in candidates:
                box = atoms[0]['bbox']
                # Native prose and math fonts can disagree by a fraction of
                # a point on descenders at the shared paragraph edge.
                clip = pymupdf.Rect(*(v*(page.rect.width if n%2 == 0 else page.rect.height)
                                      for n, v in enumerate(box))) + (-.3, -.3, .3, .3)
                calls = defaultdict(list)
                for line in lines:
                    glyphs = [(c, re.sub(r'^[A-Z]{6}\+', '', s['font']), s['size'])
                              for s in line['spans'] for c in s['chars']]
                    if any(len(c['c']) != 1 for c, _, _ in glyphs):
                        continue
                    native_text = ''.join(c['c'] for c, _, _ in glyphs)
                    for match in pattern.finditer(native_text):
                        owned = [(c, f, size) for c, f, size in glyphs[match.start():match.end()]
                                 if c['c'].strip()]
                        if (not owned or not all(clip.contains(pymupdf.Rect(c['bbox']))
                                                for c, _, _ in owned)
                                or not all(re.fullmatch(r'CMMI\d+', f)
                                           for _, f, _ in owned[:-1])
                                or not re.fullmatch(r'CMR\d+', owned[-1][1])):
                            continue
                        size = median(s for _, _, s in owned)
                        if (max(c['origin'][1] for c, _, _ in owned)
                                - min(c['origin'][1] for c, _, _ in owned) > .2*size
                                or any(not -.3*size <= b['bbox'][0]-a['bbox'][2] <= .35*size
                                       for (a, _, _), (b, _, _) in zip(owned, owned[1:]))):
                            continue
                        calls[match[1]].append([dict(symbol=c['c'], font=f, bbox=c['bbox'])
                                                for c, f, _ in owned])
                for name, evidence in calls.items():
                    count = sum(m[1] == name for m in pattern.finditer(text))
                    if count < len(evidence):
                        rows.append(dict(page=number+1, group=atoms[0]['group'],
                            atom=atoms[0]['id'], reason='possible_missing_inline_call_prefix',
                            token=name, native_call_count=len(evidence), saved_call_count=count,
                            translated_text=text, original_calls=evidence))
    return rows


def native_literal_operator_issues(index, corrections=()):
    """Report explicit Name[bullet] calls; never guess a replacement or style.

    Ordinary words and bracketed prose cannot prove a mathematical function.
    Require the complete call on one native baseline, a CMSY placeholder and
    CMR delimiters, with the whole glyph sequence inside the paragraph box.
    """
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    pattern = re.compile(r'(?<![A-Za-z0-9_])([A-Za-z]{2,24})\s*\[\s*[•∙·]\s*\]')
    pages = defaultdict(list)
    roles = {'text', 'paragraph', 'image_caption', 'chart_caption', 'table_caption'}
    for atoms in inline_review_groups(index):
        if (any(a['kind'] not in {'text', 'math'} or a['role'] not in roles
                or not a.get('bbox') or a.get('source_panel') or a.get('recovery_issue')
                for a in atoms)
                or len({tuple(a['bbox']) for a in atoms}) != 1):
            continue
        for atom in atoms:
            text = corrected_content(atom, edits[atom['id']])
            if atom['kind'] == 'text' and re.search(r'[\u3400-\u9fff]', text):
                for match in pattern.finditer(text):
                    pages[atom['page']].append((atom, match))
    if not pages:
        return []
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number, candidates in pages.items():
            page = pdf[number]
            lines = [line for b in page.get_text('rawdict')['blocks']
                     for line in b.get('lines', []) if tuple(line.get('dir', ())) == (1, 0)]
            for atom, match in candidates:
                box = atom['bbox']
                clip = pymupdf.Rect(box[0]*page.rect.width, box[1]*page.rect.height,
                                    box[2]*page.rect.width, box[3]*page.rect.height)
                native = []
                for line in lines:
                    glyphs = [(c, s['font']) for s in line['spans'] for c in s['chars']]
                    if any(len(c['c']) != 1 for c, _ in glyphs):
                        continue
                    text = ''.join(c['c'] for c, _ in glyphs)
                    for found in pattern.finditer(text):
                        if found[1] != match[1]:
                            continue
                        owned = [(c, font) for c, font in glyphs[found.start():found.end()]
                                 if c['c'].strip()]
                        if not owned or not all(clip.contains(pymupdf.Rect(c['bbox']))
                                                for c, _ in owned):
                            continue
                        size = median(s['size'] for s in line['spans']
                                      if re.search(r'[A-Za-z]', s['text'] if 'text' in s else
                                                   ''.join(c['c'] for c in s['chars'])))
                        if (max(c['origin'][1] for c, _ in owned)
                                - min(c['origin'][1] for c, _ in owned) > .2*size
                                or any(b['bbox'][0]-a['bbox'][2] > .8*size
                                       for (a, _), (b, _) in zip(owned, owned[1:]))):
                            continue
                        valid = True
                        for c, font in owned:
                            font = re.sub(r'^[A-Z]{6}\+', '', font)
                            required = (r'CMSY\d+' if c['c'] in '•∙·' else
                                        r'CMR\d+' if c['c'] in '[]' else
                                        r'(?:CM(?:R|BX)\d+|LMRoman\d+-(?:Regular|Bold))')
                            valid &= bool(re.fullmatch(required, font))
                        if valid:
                            native.append([dict(symbol=c['c'], font=font, bbox=c['bbox'])
                                           for c, font in owned])
                if native:
                    rows.append(dict(page=number+1, atom=atom['id'], group=atom['group'],
                        reason='possible_literal_named_math_operator', token=match[0],
                        translated_text=corrected_content(atom, edits[atom['id']]),
                        original_calls=native))
    return rows
