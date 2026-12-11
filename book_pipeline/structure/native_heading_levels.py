"""Resolve unnumbered heading depth from numbered peers' live PDF fonts."""
from collections import Counter
from pathlib import Path
import re


def native_unnumbered_levels(index, rows):
    source = index.source.get('source_pdf')
    if not source or not Path(source).is_file():
        return rows
    import pymupdf
    blocks = {a['group']: a for a in index.atoms}
    with pymupdf.open(source) as pdf:
        page_chars = {}

        def style(row):
            atoms = list(index.fragments(row['lo'], row['hi']))
            if (len(row.get('source_groups', [])) != 1
                    or any(a['kind'] != 'text' or not a.get('bbox')
                           or a.get('recovery_issue') for a, _, _ in atoms)):
                return None
            a = atoms[0][0]
            page = pdf[a['page']]
            if a['page'] not in page_chars:
                page_chars[a['page']] = [(c, s) for b in page.get_text('rawdict')['blocks']
                    for l in b.get('lines', []) if l.get('dir') == (1., 0.)
                    for s in l['spans'] for c in s['chars'] if c['c'].isalpha()]
            box = pymupdf.Rect(*(v*(page.rect.width if n % 2 == 0 else page.rect.height)
                                   for n, v in enumerate(a['bbox']))) + (-.6, -.6, .6, .6)
            chars = [(c, s) for c, s in page_chars[a['page']]
                     if box.contains(pymupdf.Point((c['bbox'][0]+c['bbox'][2])/2,
                                                   (c['bbox'][1]+c['bbox'][3])/2))]
            if len(chars) < 3:
                return None
            styles = Counter((re.sub(r'^[A-Z]{6}\+', '', s['font']), round(s['size'], 1))
                             for c, s in chars)
            key, count = styles.most_common(1)[0]
            return key if count >= .95*len(chars) else None

        # Chapter boundaries prevent a style reused differently in another
        # chapter from supplying hierarchy. Two explicit peers must agree.
        chapter = None
        sections = {}
        for row in rows:
            if row['kind'] in {'part', 'chapter'}:
                chapter = row['anchor']
            sections.setdefault(chapter, []).append(row)
        for chapter_rows in sections.values():
            witnesses = {}
            for row in chapter_rows:
                if row.get('number') and row['kind'] not in {'part', 'chapter'}:
                    key = style(row)
                    if key:
                        witnesses.setdefault(key, []).append(row)
            for row in chapter_rows:
                if (row.get('number') or row['kind'] != 'subsection'
                        or blocks[row['group']]['block_type'] != 'paragraph_title'):
                    continue
                peers = witnesses.get(style(row), [])
                if len(peers) < 2 or len({r['heading_level'] for r in peers}) != 1:
                    continue
                peer = peers[0]
                if peer['heading_level'] >= row['heading_level']:
                    continue
                row.update(kind=peer['kind'], heading_level=peer['heading_level'],
                    native_level_evidence=dict(method='numbered_peer_native_heading_style',
                        font=style(row)[0], size=style(row)[1],
                        witnesses=[r['anchor'] for r in peers]))
    return rows
