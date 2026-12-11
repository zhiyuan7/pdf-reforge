"""Report mixed native ink whose translated offsets have no observed mapping.

Color can distinguish a prompt from its generated answer. Native character
offsets cannot be reused after translation; these rows request source review.
"""
from collections import Counter
from pathlib import Path
import re

from book_pipeline.publishing.native_lateral import native_groups

REVIEW_METHOD = 'reviewed_native_mixed_translation_ink_v1'


def native_mixed_ink_issues(index, corrections=(), styles=None, *, pages=()):
    source = index.source.get('source_pdf')
    if not pages or not source or not Path(source).is_file():
        return []
    from book_pipeline.publishing.native_examples import native_examples
    ink, _ = native_examples(index, changed={c['atom'] for c in corrections}, pages=pages)
    groups = [g for g in native_groups(index) if g['page']+1 in pages
              and len(g['atoms']) == 1 and g['atoms'][0]['kind'] == 'text'
              and g['atoms'][0]['role'] in {'text', 'paragraph'}
              and not g['atoms'][0].get('recovery_issue')
              and not any(c['atom'] == g['atoms'][0]['id'] for c in corrections)
              and re.search(r'[\u3400-\u9fff]', g['atoms'][0]['content'])]
    import pymupdf
    rows = []
    with pymupdf.open(source) as pdf:
        for number in sorted({g['page'] for g in groups}):
            if not 0 <= number < len(pdf):
                continue
            page = pdf[number]
            glyphs = [dict(c, color=s['color']) for b in page.get_text('rawdict')['blocks']
                      for l in b.get('lines', []) if l.get('dir') == (1., 0.)
                      for s in l['spans'] for c in s['chars'] if c['c'].strip()]
            for group in (g for g in groups if g['page'] == number):
                box = pymupdf.Rect(*(v*(page.rect.width if n%2 == 0 else page.rect.height)
                                        for n, v in enumerate(group['bbox'])))
                chars = [c for c in glyphs if box.contains(pymupdf.Point(
                    (c['bbox'][0]+c['bbox'][2])/2, (c['bbox'][1]+c['bbox'][3])/2))]
                # Do not let a clipped line lend a partial palette.
                if (not chars or any(not (box+(-.8, -.8, .8, .8)).contains(pymupdf.Rect(c['bbox']))
                                     for c in chars)):
                    continue
                counts = Counter(c['color'] for c in chars)
                colored = {color for color, count in counts.items() if count >= 3
                           and max((color >> s & 255) for s in (16, 8, 0))
                           - min((color >> s & 255) for s in (16, 8, 0)) > .08*255}
                if len(colored) < 2:
                    continue
                atom = group['atoms'][0]
                # All mappings supplied here already passed their exact-text
                # validators. Merely having one colored word is insufficient.
                mapped = {int(run['color'], 16) for run in (styles or {}).get(atom['id'], [])
                          if isinstance(run.get('color'), str) and run.get('evidence')}
                mapped.update(sum(round(v*255) << s for v, s in zip(run['color'], (16, 8, 0)))
                              for run in atom.get('source_text_runs') or ink.get(atom['id'], []))
                if colored <= mapped:
                    continue
                segments = []
                for c in chars:
                    if segments and segments[-1]['color'] == f"{c['color']:06X}":
                        segments[-1]['text'] += c['c']
                    else:
                        segments.append(dict(color=f"{c['color']:06X}", text=c['c']))
                rows.append(dict(reason='possible_unmapped_translated_mixed_ink',
                    group=group['group'], atom=atom['id'], source_page=number+1,
                    bbox=group['bbox'], native_segments=segments,
                    missing_colors=[f'{c:06X}' for c in sorted(colored-mapped)],
                    status='requires_complete_translation_and_original_color_boundary_review'))
    return rows
