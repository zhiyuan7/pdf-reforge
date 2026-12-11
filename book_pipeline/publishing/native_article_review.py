"""Find protected English articles using independent native prose evidence."""
from collections import defaultdict
from pathlib import Path
import re

from book_pipeline.ingestion.source import corrected_content


def native_article_issues(index, corrections=()):
    """Request review, never remove a letter or infer its translated position.

    A lone upright A/a can be a genuine variable. Require all native instances
    in the complete group box to belong to known prose fonts and precede an
    ordinary lowercase word on the same line. Missing, clipped, rotated or
    mixed mathematical evidence abstains. Original paragraphs still need review.
    """
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return []
    edits = defaultdict(list)
    for row in corrections:
        edits[row['atom']].append(row)
    visible = lambda a: corrected_content(a, edits[a['id']])
    roles = {'text', 'paragraph', 'image_caption', 'chart_caption'}
    pages = defaultdict(list)
    for positions in index.groups.values():
        atoms = [index.atoms[n] for n in positions]
        if not any(a['kind'] == 'text' and a['role'] in roles
                   and re.search(r'[\u3400-\u9fff]', visible(a)) for a in atoms):
            continue
        boxes = [a['bbox'] for a in atoms if a.get('bbox')]
        if not boxes or any(a['role'] not in roles for a in atoms):
            continue
        # A union could borrow unrelated text between disjoint source regions.
        if any(tuple(b) != tuple(boxes[0]) for b in boxes):
            continue
        for atom in atoms:
            token = re.fullmatch(r'\s*\\(?:mathrm|text)\s*\{\s*([Aa])\s*\}\s*',
                                 visible(atom)) if atom['kind'] == 'math' else None
            if token:
                pages[atom['page']].append((atom, token[1], boxes[0]))
    if not pages:
        return []
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number, candidates in pages.items():
            page = pdf[number]
            lines = [line for b in page.get_text('rawdict')['blocks']
                     for line in b.get('lines', [])]
            for atom, token, box in candidates:
                clip = pymupdf.Rect(box[0]*page.rect.width, box[1]*page.rect.height,
                                    box[2]*page.rect.width, box[3]*page.rect.height)
                evidence, valid = [], True
                for line in lines:
                    glyphs = [(c, s['font']) for s in line['spans'] for c in s['chars']]
                    text = ''.join(c['c'] for c, _ in glyphs)
                    # Restrict offsets to single-codepoint glyphs. Ligatures or
                    # unknown mappings cannot supply the needed word boundary.
                    if any(len(c['c']) != 1 for c, _ in glyphs):
                        if clip.intersects(pymupdf.Rect(line['bbox'])):
                            valid = False
                        continue
                    for match in re.finditer(r'(?<![A-Za-z])'+token+r'(?![A-Za-z])', text):
                        char, font = glyphs[match.start()]
                        rect = pymupdf.Rect(char['bbox'])
                        if not clip.intersects(rect):
                            continue
                        if (not clip.contains(rect) or tuple(line.get('dir', (1, 0))) != (1, 0)
                                or not re.fullmatch(r'(?:[A-Z]{6}\+)?LMRoman\d+-(?:Regular|Italic|Bold|BoldItalic)', font)
                                or not re.match(r'\s+[a-z]{2,}\b', text[match.end():])):
                            valid = False
                            break
                        evidence.append(dict(text=text, font=font, bbox=char['bbox']))
                    if not valid:
                        break
                if valid and evidence:
                    rows.append(dict(atom=atom['id'], page=number+1, group=atom['group'],
                        reasons=['possible_native_prose_article_inside_math'],
                        formula=visible(atom), preceding_prose='', following_prose='',
                        original_articles=evidence))
    return rows
